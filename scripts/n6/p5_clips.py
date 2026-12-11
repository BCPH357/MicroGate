"""P5：E4 重播片段的自動挑選、flash 映像、PC 參考答案（計畫書 6.2）。

  .venv/Scripts/python.exe scripts/n6/p5_clips.py -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml
  → results/n6/P5_clips.csv、results/n6/P5_clips.md、results/n6/P5_reference/<ds>.npz（呼叫序列、PC 偵測框、orb_ncc 運算量）、
    results/n6/P5_flash/<ds>_clips.json（映像格式與 sha256）；映像本身 cache/n6_flash/<ds>_clips.bin（含資料集影像，不提交）

挑選準則（6.2 節）：
  1. 只用 ≤ 30 fps 的影片；每段長 L = round(6.5 × fps) 幀，從第 0 幀起每 1 秒一個候選起點。
  2. 方法 = 重播的 4 個有閘門的方法（fixed、frame_diff_T、orb_ncc、C+D*），參數 = 16 px、加限制、偵測器 F1 ≥ 0.95 的主結果，
     每段用「片段所在影片當留出時」挑出的設定（cfg_f<該影片的折>）。
  3. 目標 = 各方法在該資料集留出折的整體呼叫率。分數 = 4 個方法「片段呼叫率和目標的相對誤差」平均。
  4. 先用整支影片模擬的呼叫序列（P2 存的）篩：每支影片留分數最好的 4 段、全部取前 60 段；
     再對這 60 段「從頭開始」模擬（第一幀強制呼叫，和板上一樣），從中找 3 段（不同影片、總大小 ≤ 125,000,000 B）
     使 3 段合併的呼叫率分數最小。
"""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import itertools
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "n6"))

from gate_sim.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from gate_sim.detectors.yolov8_face import letterbox  # noqa: E402
from gate_sim.esl.data import Video, load_video  # noqa: E402
from gate_sim.esl.evaluate import FIELDS, eval_outputs  # noqa: E402
from gate_sim.esl.events import PAPER_DATASETS, all_rows, load_calls  # noqa: E402
from gate_sim.esl.folds import assign_folds  # noqa: E402
from gate_sim.esl.orb_ops import OPS, run_orb_ncc_ops  # noqa: E402
from gate_sim.esl.stage_c import _engine, outputs_for  # noqa: E402
from gate_sim.esl.sweep import make_refs  # noqa: E402
from gate_sim.methods.common import SeqData  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402

METHODS = ["every_frame", "fixed_best", "frame_diff_T", "orb_ncc", "C+D*"]
GATED = METHODS[1:]
SECONDS, MAX_FPS, LIMIT_BYTES, PER_VIDEO, SHORTLIST = 6.5, 30.5, 125_000_000, 4, 60
OUT = ROOT / "results" / "n6"
FLASH = ROOT / "cache" / "n6_flash"
MAGIC, VERSION, HDR = b"N6CLIPS\0", 1, 4096


def slice_video(v: Video, a: int, b: int) -> Video:
    s = v.seq
    seq = SeqData(dataset=s.dataset, video=s.video, fps_label="orig", fps=s.fps, frame_ids=np.arange(b - a), gray=s.gray[a:b],
                  ref_list=s.ref_list[a:b], ref_pad=s.ref_pad[a:b], ref_n=s.ref_n[a:b], small=s.small[a:b], diff_valid=s.diff_valid,
                  det_input_bytes=s.det_input_bytes, cfg=s.cfg)
    ma = np.array(v.maxarea[a:b])
    ma[0] = 0
    return Video(dataset=v.dataset, name=f"{v.name}@{a}", T=b - a, fps=v.fps, meta=v.meta, seq=seq, maxarea=ma,
                 statues_pix=v.statues_pix, wmin=v.wmin)


def det_f1(acc):
    tp, fp, fn = (acc[FIELDS.index(k)] for k in ("tp", "fp", "fn"))
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d else float("nan")


def fresh_start(cfg, v: Video, a: int, L: int, ids: dict):
    """片段 [a, a+L) 從頭模擬 5 個方法：回傳 {method: dict(called, reason, f1, ops?)}。"""
    vs = slice_video(v, a, a + L)
    refs = make_refs(vs)
    eng = _engine(cfg, vs, refs)
    out = {}
    for m in METHODS:
        r = ids[m][1]
        if m == "orb_ncc":
            p = dict(cfg["methods"]["orb_ncc"], N_empty=int(r.Ne))
            res, ops = run_orb_ncc_ops(vs.seq, p, float(r.thr), int(r.N), sample_every=10 ** 9)
            acc = eval_outputs(res.out_pad, res.out_n, refs, wmin=vs.wmin, hit=float(cfg["esl"]["hit_iou"]),
                               keep=float(cfg["esl"]["match_iou"]), ign_iou=float(cfg["esl"]["ignore_overlap_iou"]))
            out[m] = dict(called=res.called.copy(), reason=res.reason.copy(), f1=det_f1(acc), ops=ops)
        else:
            from types import SimpleNamespace
            rr = SimpleNamespace(**r.to_dict())
            _, _, calls = outputs_for(eng, vs, rr)
            called = np.zeros(L, bool)
            called[calls] = True
            acc, _, _, _ = eng.eval_calls(calls)
            out[m] = dict(called=called, reason=None, f1=det_f1(acc))
    return out


def selected_ids(cfg, ds):
    """{method: {fold: cfg_id}}，加限制、偵測器、主要目標。"""
    sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
    prim = float(cfg["esl"]["targets"]["primary_det"])
    s = sel[(sel.dataset == ds) & (sel.ref == "det") & (sel.constraint == "cap30") & ((sel.target - prim).abs() < 1e-9)]
    out = {"every_frame": {0: 0, 1: 0}}
    for m in GATED:
        r = s[s.method == m].iloc[0]
        out[m] = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
    return out


def targets(cfg, ds):
    h = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "heldout_all.csv")
    prim = float(cfg["esl"]["targets"]["primary_det"])
    h = h[(h.set == "main") & (h.dataset == ds) & (h.ref == "det") & (h.constraint == "cap30") & ((h.target - prim).abs() < 1e-9)]
    return {m: float(h[h.method == m].ho_call_rate.iloc[0]) for m in GATED}, {m: float(h[h.method == m].ho_f1.iloc[0]) for m in GATED}


def score(rates: dict, tgt: dict) -> float:
    return float(np.mean([abs(rates[m] - tgt[m]) / tgt[m] for m in GATED]))


def select_dataset(cfg, ds, log):
    folds = assign_folds(cfg, ds)
    tab = all_rows(cfg, ds)
    sid = selected_ids(cfg, ds)
    tgt, tgt_f1 = targets(cfg, ds)
    cache = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds
    cands = []
    for vname in sorted(folds):
        meta = json.loads((cache / vname / "meta.json").read_text(encoding="utf-8"))
        fps = float(meta["fps"])
        if fps > MAX_FPS:
            continue
        f = folds[vname]
        L = int(round(SECONDS * fps))
        T = int(meta["n_frames"])
        geo = meta["letterbox"]
        fbytes = geo["w2"] * geo["h2"] * 3
        cid, called, present = load_calls(cfg, ds, vname)
        rows_idx = {m: int(np.flatnonzero(cid == sid[m][f])[0]) for m in GATED}
        cs = {m: np.concatenate([[0], np.cumsum(called[rows_idx[m]])]) for m in GATED}
        pc = np.concatenate([[0], np.cumsum(present)])
        step = max(1, int(round(fps)))
        vc = []
        for a in range(0, T - L + 1, step):
            rates = {m: (cs[m][a + L] - cs[m][a]) / L for m in GATED}
            vc.append(dict(dataset=ds, video=vname, fold=f, fps=fps, start=a, L=L, frame_bytes=fbytes, bytes=fbytes * L,
                           present=(pc[a + L] - pc[a]) / L, score_ctx=score(rates, tgt), **{f"ctx_{m}": rates[m] for m in GATED}))
        vc.sort(key=lambda x: x["score_ctx"])
        cands += vc[:PER_VIDEO]
    cands.sort(key=lambda x: x["score_ctx"])
    short = cands[:SHORTLIST]
    log(f"[{ds}] {len(cands)} shortlisted-per-video candidates → fresh-start {len(short)}")
    vids = {}
    for i, c in enumerate(short):
        v = vids.get(c["video"]) or vids.setdefault(c["video"], load_video(cfg, ds, c["video"], need_gt=False))
        ids = {m: (sid[m][c["fold"]], tab.loc[sid[m][c["fold"]]]) for m in METHODS}
        fs = fresh_start(cfg, v, c["start"], c["L"], ids)
        c["fresh"] = fs
        for m in GATED:
            c[f"fresh_{m}"] = float(fs[m]["called"].mean())
            c[f"calls_{m}"] = int(fs[m]["called"].sum())
            c[f"f1_{m}"] = fs[m]["f1"]
        c["score_fresh"] = score({m: c[f"fresh_{m}"] for m in GATED}, tgt)
        if (i + 1) % 10 == 0:
            log(f"  [{ds}] fresh-start {i + 1}/{len(short)}")
    best, best_key = None, None
    for tri in itertools.combinations(range(len(short)), 3):
        cs3 = [short[i] for i in tri]
        if len({c["video"] for c in cs3}) < 3 or sum(c["bytes"] for c in cs3) > LIMIT_BYTES:
            continue
        Ltot = sum(c["L"] for c in cs3)
        rates = {m: sum(c[f"calls_{m}"] for c in cs3) / Ltot for m in GATED}
        sc = score(rates, tgt)
        key = (sc, max(abs(rates[m] - tgt[m]) / tgt[m] for m in GATED))
        if best_key is None or key < best_key:
            best, best_key = tri, key
    chosen = [short[i] for i in best]
    Ltot = sum(c["L"] for c in chosen)
    pooled = {m: sum(c[f"calls_{m}"] for c in chosen) / Ltot for m in GATED}
    log(f"[{ds}] chosen {[(c['video'], c['start']) for c in chosen]} score {best_key[0]:.4f} pooled {pooled}")
    return chosen, short, tgt, tgt_f1, sid


# ---------------------------------------------------------------- 影格、驗證、映像
def decode_clip(cfg, ds, vname, a, L):
    src = {s.name: s for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT)}[vname]
    meta = json.loads((resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds / vname / "meta.json")
                      .read_text(encoding="utf-8"))
    geo = meta["letterbox"]
    frames = []
    for i, rgb in enumerate(src.iter_frames()):
        if i >= a + L:
            break
        if i >= a:
            frames.append(letterbox(rgb, geo, int(cfg["detector"].get("letterbox_pad", 114))))
    return np.stack(frames), geo


def build_flash(ds, clips, frames_list):
    """映像：4096 B 標頭 + 每段 4096 對齊的影格資料（只存影像區，RGB888 逐列）。"""
    entries, blobs, off = [], [], HDR
    for c, (fr, geo) in zip(clips, frames_list):
        act = fr[:, geo["top"]: geo["top"] + geo["h2"], geo["left"]: geo["left"] + geo["w2"]]
        data = np.ascontiguousarray(act).tobytes()
        entries.append(dict(name=f"{c['video']}@{c['start']}", video=c["video"], start=int(c["start"]), n_frames=int(len(fr)),
                            fps=float(c["fps"]), act_w=int(geo["w2"]), act_h=int(geo["h2"]), left=int(geo["left"]), top=int(geo["top"]),
                            frame_bytes=int(geo["w2"] * geo["h2"] * 3), data_offset=int(off), data_bytes=len(data)))
        blobs.append((off, data))
        off = (off + len(data) + 4095) // 4096 * 4096
    hdr = bytearray(HDR)
    struct.pack_into("<8sIIHHB", hdr, 0, MAGIC, VERSION, len(entries), 320, 320, 114)
    for i, e in enumerate(entries):
        struct.pack_into("<24sIIHHHHII", hdr, 32 + 64 * i, e["name"].encode()[:24], int(round(e["fps"] * 1000)), e["n_frames"],
                         e["act_w"], e["act_h"], e["left"], e["top"], e["frame_bytes"], e["data_offset"])
    img = bytearray(off)
    img[:HDR] = hdr
    for o, d in blobs:
        img[o: o + len(d)] = d
    FLASH.mkdir(parents=True, exist_ok=True)
    p = FLASH / f"{ds}_clips.bin"
    p.write_bytes(bytes(img))
    meta = dict(file=str(p.relative_to(ROOT)).replace("\\", "/"), bytes=len(img), sha256=hashlib.sha256(img).hexdigest(),
                header=dict(magic=MAGIC.decode().strip("\0"), version=VERSION, header_bytes=HDR,
                            layout="u8[8] magic, u32 version, u32 n_clips, u16 frame_w, u16 frame_h, u8 pad_value; "
                                   "clip i at 32 + 64 i: char[24] name, u32 fps×1000, u32 n_frames, u16 act_w, u16 act_h, "
                                   "u16 left, u16 top, u32 frame_bytes, u32 data_offset (from image start); little endian"),
                clips=entries)
    (OUT / "P5_flash").mkdir(parents=True, exist_ok=True)
    (OUT / "P5_flash" / f"{ds}_clips.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def c_policy_check(cfg, ds, c, frames_rgb, tab, sid):
    """板上同款 C 策略（RGB 版 DLL）在重建的影格上跑，和 Python 從頭模擬的呼叫序列比。"""
    from p4_gate_check import F32P, I32P, KIND, load_lib, policy_cfg, ptr, run_policy

    lib = load_lib("rgb")
    v = load_video(cfg, ds, c["video"], need_gt=False)
    a, L = c["start"], c["L"]
    rp = np.ascontiguousarray(v.seq.ref_pad[a: a + L], np.float32)
    rn = np.ascontiguousarray(v.seq.ref_n[a: a + L], np.int32)
    res = {}
    for m in ("every_frame", "fixed_best", "frame_diff_T", "C+D*"):
        r = tab.loc[sid[m][c["fold"]]]
        pc = policy_cfg(r, cfg)
        called, _, _, err = run_policy(lib, pc, np.ascontiguousarray(frames_rgb), rp, rn)
        res[m] = int((called != c["fresh"][m]["called"]).sum()) + int(err)
    _ = (F32P, I32P, KIND)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "P5_clips.log", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    rows, md = [], {}
    for ds in PAPER_DATASETS:
        chosen, short, tgt, tgt_f1, sid = select_dataset(cfg, ds, log)
        tab = all_rows(cfg, ds)
        frames_list, ref = [], {}
        for j, c in enumerate(chosen):
            fr, geo = decode_clip(cfg, ds, c["video"], c["start"], c["L"])
            v = load_video(cfg, ds, c["video"], need_gt=False)
            y = np.asarray(v.seq.gray[c["start"]: c["start"] + c["L"]])
            yr = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr])
            pad_ok = bool((fr[:, : geo["top"]] == 114).all() and (fr[:, geo["top"] + geo["h2"]:] == 114).all()
                          and (fr[:, :, : geo["left"]] == 114).all() and (fr[:, :, geo["left"] + geo["w2"]:] == 114).all())
            c["decode_luma_mismatch_px"] = int((yr != y).sum()) if len(fr) == c["L"] else -1
            c["pad_ok"] = pad_ok
            c["act"] = f"{geo['w2']}×{geo['h2']}"
            c["c_policy_mismatch"] = c_policy_check(cfg, ds, c, fr, tab, sid)
            log(f"  [{ds}] clip {j}: {c['video']}@{c['start']} decode luma mismatch {c['decode_luma_mismatch_px']} px, pad ok {pad_ok}, "
                f"C policy (RGB) mismatch {c['c_policy_mismatch']}")
            frames_list.append((fr, geo))
            pre = f"c{j}_"
            ref[pre + "video"] = np.array(c["video"])
            ref[pre + "start"] = np.array(c["start"])
            ref[pre + "ref_pad"] = np.ascontiguousarray(v.seq.ref_pad[c["start"]: c["start"] + c["L"]], np.float32)
            ref[pre + "ref_n"] = np.ascontiguousarray(v.seq.ref_n[c["start"]: c["start"] + c["L"]], np.int32)
            for m in METHODS:
                ref[pre + f"{m}_cfg"] = np.array(sid[m][c["fold"]])
                ref[pre + f"{m}_called"] = c["fresh"][m]["called"]
                ref[pre + f"{m}_f1"] = np.array(c["fresh"][m]["f1"])
                if c["fresh"][m]["reason"] is not None:
                    ref[pre + f"{m}_reason"] = c["fresh"][m]["reason"]
            for k in OPS:
                ref[pre + f"orb_{k}"] = c["fresh"]["orb_ncc"]["ops"][k]
        meta = build_flash(ds, chosen, frames_list)
        (OUT / "P5_reference").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "P5_reference" / f"{ds}.npz", n_clips=len(chosen), **ref)
        log(f"[{ds}] flash image {meta['bytes']:,} B sha256 {meta['sha256'][:16]}…")
        for j, c in enumerate(chosen):
            rows.append({k: v for k, v in c.items() if k not in ("fresh",)} | {"clip": j, "dataset": ds})
        Ltot = sum(c["L"] for c in chosen)
        md[ds] = dict(target=tgt, target_f1=tgt_f1, pooled={m: sum(c[f"calls_{m}"] for c in chosen) / Ltot for m in GATED},
                      bytes=meta["bytes"], n_short=len(short), sha=meta["sha256"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "P5_clips.csv", index=False)
    (OUT / "P5_clips_summary.json").write_text(json.dumps(md, indent=1, default=float), encoding="utf-8")
    write_md(df, md)
    log(f"done ({time.time() - t0:.0f}s)")


def write_md(df, md):
    DS = {"ami": "AMI", "vw300": "300-VW"}
    LB = {"fixed_best": "fixed", "frame_diff_T": "frame_diff + 逾時", "orb_ncc": "orb_ncc", "C+D*": "C+D*"}
    L = ["# P5 重播片段（E4 用）", "",
         "由 `scripts/n6/p5_clips.py` 產生。挑選準則見該檔說明（計畫書 6.2 節）：≤ 30 fps、每段 round(6.5 × fps) 幀、3 段來自不同影片、"
         "每個資料集總大小 ≤ 125,000,000 B；4 個有閘門的方法「從頭開始」模擬的合併呼叫率，和該資料集留出折整體呼叫率的平均相對誤差最小。"
         "參數 = 16 px、加限制、偵測器 F1 ≥ 0.95，每段用片段所在影片當留出時挑出的設定。", ""]
    for ds, g in df.groupby("dataset", sort=False):
        m = md[ds]
        L += [f"## {DS[ds]}", "", "| 片段 | 影片 | 折 | 起點（幀） | 幀數 | 秒 | fps | 影像區 | 大小 | 有臉幀比例 | "
              + " | ".join(f"{LB[k]} 呼叫" for k in GATED) + " |", "|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(GATED)]
        for r in g.itertuples():
            L.append(f"| {r.clip} | {r.video} | {r.fold} | {r.start} | {r.L} | {r.L / r.fps:.2f} | {r.fps:g} | "
                     f"{r.act} | {r.bytes / 1e6:.1f} MB | {r.present:.0%} | "
                     + " | ".join(str(int(g.loc[r.Index, "calls_" + k])) for k in GATED) + " |")
        L += ["", "| 方法 | 3 段合併呼叫率（從頭模擬） | 整體留出折呼叫率 | 相對差 | 3 段的 F1（相對每幀都跑，逐段） | 整體留出折 F1 |", "|---|---|---|---|---|---|"]
        for k in GATED:
            f1s = " / ".join(f"{x:.3f}" for x in g["f1_" + k])
            L.append(f"| {LB[k]} | {m['pooled'][k]:.2%} | {m['target'][k]:.2%} | {(m['pooled'][k] - m['target'][k]) / m['target'][k]:+.1%} | "
                     f"{f1s} | {m['target_f1'][k]:.3f} |")
        L += ["", f"- flash 映像：`cache/n6_flash/{ds}_clips.bin`，{m['bytes']:,} B，sha256 `{m['sha']}`（格式：`results/n6/P5_flash/{ds}_clips.json`）。",
              "- 檢查：重新解碼的影格換算亮度和快取 y320 逐像素相同（不同的像素數："
              + "、".join(str(x) for x in g.decode_luma_mismatch_px) + "）；補邊全是 114："
              + "、".join("是" if x else "否" for x in g.pad_ok) + "。",
              "- 板上同款 C 策略（RGB 輸入）在重建影格上的呼叫序列和 Python 從頭模擬比，不同的幀數（every / fixed / frame_diff+逾時 / C+D*）："
              + "；".join(" / ".join(str(v) for v in d.values()) for d in g.c_policy_mismatch) + "。", ""]
    (OUT / "P5_clips.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
