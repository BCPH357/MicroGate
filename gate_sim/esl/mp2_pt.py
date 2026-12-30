"""MP2 最小版的 PC 端：逐張量 INT8 偵測器（MP2 的 NPU 不支援逐通道）和 N6 版（逐通道）比。

逐張量模型由 scripts/mp2/quant_pertensor.py 產生（N6 版的量化流程與校正資料，只把權重改逐張量）。
「N6 版」的框 = ESL 主實驗的偵測快取 cache/yolov8n_face_320/<ds>/<video>/dets.npz（同一個逐通道 QDQ 模型在 PC 上用
ONNX Runtime 跑的結果；E4 已核對它和 N6 板上的框一致）。不改任何已有的結果檔。

  detect   每支影片重新解碼、letterbox，跑逐張量版 → cache/mp2_pt/<ds>/<video>/dets.npz（格式同主快取）。
           每一幀都核對 letterbox 亮度和主快取的 y320 逐位相同（確認餵給兩個模型的是同一張影格）；
           抽查影片另外跑 N6 版，核對和主快取的 dets.npz 逐位相同（確認流程能重現 N6 版的框）。
  compare  逐幀比偵測結果 → results/mp2/pt_det_video.csv、pt_det_summary.csv、pt_iou_hist.csv
  calls    主表各方法在逐張量框上的呼叫序列（設定 = 主表該目標、該折挑出的設定，和 paper calls 同一組 cfg_id）
           → cache/mp2_pt/calls/<ds>/<video>.npz；抽查影片另外用 N6 版的框重跑，核對和 paper calls 逐位相同
  report   → results/mp2/pt_calls_video.csv、pt_calls_summary.csv、results/mp2/PERTENSOR.md

VIGIL 的呼叫只由閘門分數決定（vigil.sim_calls 的輸入只有分數 z），不讀偵測框，換偵測器不會改變它的呼叫序列；
every_frame 每幀都呼叫，也不變。這兩個不重播。

用法：python -m gate_sim.esl.mp2_pt $C detect --workers 14；compare；calls --workers 12；report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config, resolve_path
from ..video_io import list_videos
from .cache import cache_dir

DATASETS = ("ami", "vw300")
PT_MODEL = "models/yolov8n_face_320/yolov8n_face_320_qdq_int8_pertensor_stedgeai.onnx"
REPLAY_METHODS = ("fixed_best", "frame_diff_T", "statues_T", "kalman", "orb_ncc", "census_A")
BINS = np.round(np.arange(0, 1.0001, 0.01), 2)


def out_dir() -> Path:
    return PROJECT_ROOT / "results" / "mp2"


def pt_dir(cfg, ds, video=None) -> Path:
    d = resolve_path(cfg["paths"]["cache_dir"]) / "mp2_pt" / ds
    return d / video if video else d


def check_videos(cfg, ds) -> list:
    """抽查用：依名稱排序的第一支、中間一支、最後一支。"""
    v = sorted(s.name for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT))
    return sorted({v[0], v[len(v) // 2], v[-1]})


def load_box_list(path: Path, T: int) -> list:
    with np.load(path) as z:
        fr, bx, sc = z["frame"], z["boxes"], z["scores"]
    order = np.argsort(fr, kind="stable")
    fr, bx, sc = fr[order], bx[order], sc[order]
    sp = np.searchsorted(fr, np.arange(T + 1))
    return [bx[sp[t]: sp[t + 1]] for t in range(T)], [sc[sp[t]: sp[t + 1]] for t in range(T)]


# ---------------------------------------------------------------- detect
def job_detect(args):
    from ..detectors import make_detector

    cfg, ds, video, check = args
    t0 = time.time()
    src = next(s for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT) if s.name == video)
    d0 = cache_dir(cfg, ds, video)
    meta = json.loads((d0 / "meta.json").read_text(encoding="utf-8"))
    y = np.load(d0 / "y320.npy", mmap_mode="r")
    dcfg = dict(cfg["detector"])
    dcfg["model_path"] = PT_MODEL
    det = make_detector(dcfg)
    det6 = make_detector(cfg["detector"]) if check else None
    res = {k: ([], [], []) for k in (("pt", "n6") if check else ("pt",))}
    y_bad, n = 0, 0
    for i, rgb in enumerate(src.iter_frames()):
        lb = det.resize(rgb)
        if i >= len(y) or not np.array_equal(cv2.cvtColor(lb, cv2.COLOR_RGB2GRAY), y[i]):
            y_bad += 1
        for k, dd in (("pt", det), ("n6", det6)):
            if k not in res:
                continue
            b, s = dd.detect_resized(lb)
            res[k][0].extend([i] * len(b))
            res[k][1].extend(b)
            res[k][2].extend(s)
        n = i + 1
    out = pt_dir(cfg, ds, video)
    out.mkdir(parents=True, exist_ok=True)
    arr = {k: (np.array(f, np.int32), np.array(b, np.float32).reshape(-1, 4), np.array(s, np.float32)) for k, (f, b, s) in res.items()}
    info = dict(video=video, n_frames=n, n_frames_cache=int(meta["n_frames"]), y320_mismatch_frames=y_bad,
                letterbox_equal=det.geometry == meta["letterbox"], model=PT_MODEL, n_boxes_pt=int(len(arr["pt"][0])))
    if check:
        with np.load(d0 / "dets.npz") as z:
            same = all(np.array_equal(a, z[k]) and a.dtype == z[k].dtype for a, k in zip(arr["n6"], ("frame", "boxes", "scores")))
        info["n6_repro_identical"] = bool(same)
    tmp = out / "dets.tmp.npz"
    np.savez(tmp, frame=arr["pt"][0], boxes=arr["pt"][1], scores=arr["pt"][2])
    os.replace(tmp, out / "dets.npz")
    (out / "check.json").write_text(json.dumps(info, indent=1), encoding="utf-8")   # 最後寫，代表完成
    return video, time.time() - t0


def run_jobs(fn, jobs, names, workers, tag):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from ..run import run_isolated

    t0, cnt = time.time(), [0]

    def done(i, r):
        cnt[0] += 1
        print(f"  {tag} {cnt[0]}/{len(jobs)} {names[i]}: {r[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        run_isolated(fn, jobs, workers, done, resolve_path(cfg_paths_tmp()) / tag, names=names)
    print("done", flush=True)


def cfg_paths_tmp() -> str:
    return "cache/mp2_pt/_tmp"


def sizes_order(cfg, items):
    sz = [json.loads((cache_dir(cfg, ds, v) / "meta.json").read_text(encoding="utf-8"))["n_frames"] for ds, v in items]
    return list(np.argsort(sz)[::-1])


def cmd_detect(cfg, workers):
    items = []
    for ds in DATASETS:
        chk = set(check_videos(cfg, ds))
        for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            if not (pt_dir(cfg, ds, s.name) / "check.json").exists():
                items.append((ds, s.name, s.name in chk))
    order = sizes_order(cfg, [(d, v) for d, v, _ in items])
    jobs = [(cfg, items[i][0], items[i][1], items[i][2]) for i in order]
    names = [f"{items[i][0]}/{items[i][1]}" for i in order]
    print(f"detect: {len(jobs)} videos", flush=True)
    run_jobs(job_detect, jobs, names, workers, "detect")


# ---------------------------------------------------------------- compare
def e4_clips(ds) -> dict:
    """N6 E4 重播片段（P5 選的）：{影片: [(起點, 幀數)]}。拿來和 E4 的「板上框 vs PC 快取」放在同樣的幀上比。"""
    z = json.loads((PROJECT_ROOT / "results" / "n6" / "P5_flash" / f"{ds}_clips.json").read_text(encoding="utf-8"))
    out = {}
    for c in z["clips"]:
        out.setdefault(c["video"], []).append((int(c["start"]), int(c["n_frames"])))
    return out


def compare_video(cfg, ds, video, clips=()):
    from ..boxes import hungarian, iou_matrix, pad_boxes
    from .data import load_threshold
    from .evaluate import FIELDS, RefSpec, frame_counts

    T = json.loads((cache_dir(cfg, ds, video) / "meta.json").read_text(encoding="utf-8"))["n_frames"]
    a, sa = load_box_list(cache_dir(cfg, ds, video) / "dets.npz", T)        # N6 版
    b, sb = load_box_list(pt_dir(cfg, ds, video) / "dets.npz", T)          # 逐張量版
    na, nb = np.array([len(x) for x in a]), np.array([len(x) for x in b])
    ident = np.array([len(x) == len(y) and np.array_equal(x, y) for x, y in zip(a, b)])
    hist = np.zeros(len(BINS) - 1, np.int64)
    ious, dscore, n_pair = [], [], 0
    same05 = np.zeros(T, bool)
    inclip = np.zeros(T, bool)
    for st, nn in clips:
        inclip[st: st + nn] = True
    cl_iou, cl_px = [], []
    for t in range(T):
        if na[t] == 0 and nb[t] == 0:
            same05[t] = True
            continue
        M = iou_matrix(a[t], b[t])
        r, c = hungarian(M)
        v = M[r, c]
        keep = v > 0
        ious.extend(v[keep])
        dscore.extend(np.abs(sa[t][r[keep]] - sb[t][c[keep]]))
        n_pair += int(keep.sum())
        same05[t] = na[t] == nb[t] and (v >= 0.5).sum() == na[t]
        if inclip[t] and keep.any():
            cl_iou.extend(v[keep])
            cl_px.extend((np.abs(a[t][r[keep]] - b[t][c[keep]]).max(1) * 320.0))
    ious = np.array(ious)
    hist += np.histogram(np.clip(ious, 0, 1), bins=BINS)[0]
    # 主實驗的評估規則（N6 版當參考、16 px、IoU 0.5、匈牙利匹配）：FP + FN > 0 的幀 = 偵測結果不同
    e = cfg["esl"]
    thr = load_threshold(cfg)
    pa, nA = pad_boxes(a)
    pb, nB = pad_boxes(b)
    C = frame_counts(pb, nB, RefSpec(pa, nA, np.ones(T, bool)), 0, T, wmin=float(thr["wmin_norm"]), hit=float(e["hit_iou"]),
                     keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    fp, fn, tp = C[:, FIELDS.index("fp")], C[:, FIELDS.index("fn")], C[:, FIELDS.index("tp")]
    row = dict(dataset=ds, video=video, frames=T, n6_boxes=int(na.sum()), pt_boxes=int(nb.sum()),
               frames_identical=int(ident.sum()), frames_count_diff=int((na != nb).sum()),
               frames_n6_empty_pt_face=int(((na == 0) & (nb > 0)).sum()), frames_n6_face_pt_empty=int(((na > 0) & (nb == 0)).sum()),
               frames_diff_iou05=int((~same05).sum()), frames_diff_eval16=int(((fp + fn) > 0).sum()),
               eval16_tp=float(tp.sum()), eval16_fp=float(fp.sum()), eval16_fn=float(fn.sum()),
               pairs=n_pair, iou_lt05=int((ious < 0.5).sum()), iou_sum=float(ious.sum()),
               iou_median=float(np.median(ious)) if len(ious) else np.nan, iou_p01=float(np.quantile(ious, 0.01)) if len(ious) else np.nan,
               dscore_median=float(np.median(dscore)) if dscore else np.nan,
               clip_frames=int(inclip.sum()), clip_count_same=int((inclip & (na == nb)).sum()), clip_pairs=len(cl_iou),
               clip_min_iou=float(min(cl_iou)) if cl_iou else np.nan, clip_max_px=float(max(cl_px)) if cl_px else np.nan)
    return row, hist, ious


def cmd_compare(cfg):
    rows, H, allious = [], {}, {}
    for ds in DATASETS:
        H[ds] = np.zeros(len(BINS) - 1, np.int64)
        allious[ds] = []
        clips = e4_clips(ds)
        for s in sorted(list_videos(cfg["datasets"][ds], PROJECT_ROOT), key=lambda x: x.name):
            r, h, ious = compare_video(cfg, ds, s.name, clips.get(s.name, ()))
            rows.append(r)
            H[ds] += h
            allious[ds].append(ious)
    df = pd.DataFrame(rows)
    od = out_dir()
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / "pt_det_video.csv", index=False, encoding="utf-8")
    S = []
    for ds, g in df.groupby("dataset", sort=False):
        x = np.concatenate(allious[ds]) if allious[ds] else np.zeros(0)
        T = g.frames.sum()
        tp, fp, fn = g.eval16_tp.sum(), g.eval16_fp.sum(), g.eval16_fn.sum()
        S.append(dict(dataset=ds, videos=len(g), frames=int(T), n6_boxes=int(g.n6_boxes.sum()), pt_boxes=int(g.pt_boxes.sum()),
                      frac_identical=g.frames_identical.sum() / T, frac_count_diff=g.frames_count_diff.sum() / T,
                      frac_n6_empty_pt_face=g.frames_n6_empty_pt_face.sum() / T, frac_n6_face_pt_empty=g.frames_n6_face_pt_empty.sum() / T,
                      frac_diff_iou05=g.frames_diff_iou05.sum() / T, frac_diff_eval16=g.frames_diff_eval16.sum() / T,
                      eval16_f1=2 * tp / (2 * tp + fp + fn), eval16_precision=tp / (tp + fp), eval16_recall=tp / (tp + fn),
                      pairs=int(len(x)), iou_mean=float(x.mean()), iou_median=float(np.median(x)),
                      **{f"iou_p{q:02d}": float(np.quantile(x, q / 100)) for q in (1, 5, 10, 25)},
                      frac_iou_lt05=float((x < 0.5).mean()), frac_iou_lt09=float((x < 0.9).mean()), frac_iou_ge099=float((x >= 0.99).mean()),
                      worst_video_diff_eval16=float((g.frames_diff_eval16 / g.frames).max()),
                      median_video_diff_eval16=float((g.frames_diff_eval16 / g.frames).median()),
                      e4clip_frames=int(g.clip_frames.sum()), e4clip_count_same=int(g.clip_count_same.sum()),
                      e4clip_pairs=int(g.clip_pairs.sum()), e4clip_min_iou=float(g.clip_min_iou.min()), e4clip_max_px=float(g.clip_max_px.max())))
    sm = pd.DataFrame(S)
    sm.to_csv(od / "pt_det_summary.csv", index=False, encoding="utf-8")
    hd = pd.DataFrame({"bin_lo": BINS[:-1], "bin_hi": BINS[1:], **{ds: H[ds] for ds in DATASETS}})
    hd.to_csv(od / "pt_iou_hist.csv", index=False, encoding="utf-8")
    print(sm.T.to_string())


# ---------------------------------------------------------------- calls
def paper_calls_path(cfg, ds, video) -> Path:
    from .paper import pdir

    return pdir(cfg) / "calls" / ds / f"{video}.npz"


def job_calls(args):
    from ..boxes import pad_boxes
    from .data import load_video
    from .events import all_rows
    from .stage_c import _engine, outputs_for
    from .sweep import make_refs

    cfg, ds, video, check = args
    t0 = time.time()
    with np.load(paper_calls_path(cfg, ds, video)) as z:
        ids = [int(x) for x in z["cfg_id"]]
        T0 = int(z["T"])
        ref_calls = np.unpackbits(z["calls"], axis=1, count=T0).astype(bool)
    rows = all_rows(cfg, ds)

    def run(v):
        eng = _engine(cfg, v, make_refs(v))
        out = []
        for cid in ids:
            c = np.zeros(v.T, bool)
            c[outputs_for(eng, v, SimpleNamespace(**rows.loc[cid].to_dict()))[2]] = True
            out.append(c)
        return np.stack(out)

    info = {}
    if check:                                              # N6 版的框：必須和 paper calls 逐位相同
        v = load_video(cfg, ds, video)
        info["n6_repro_mismatch_frames"] = int((run(v) != ref_calls).sum())
        del v
    v = load_video(cfg, ds, video)
    assert v.T == T0
    dets, _ = load_box_list(pt_dir(cfg, ds, video) / "dets.npz", v.T)
    v.seq.ref_list = dets
    v.seq.ref_pad, v.seq.ref_n = pad_boxes(dets)
    calls = run(v)
    out = pt_dir(cfg, ds).parent / "calls" / ds / f"{video}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, cfg_id=np.array(ids), calls=np.packbits(calls, axis=1), T=v.T, info=json.dumps(info))
    os.replace(tmp, out)
    return video, time.time() - t0


def cmd_calls(cfg, workers):
    items = []
    for ds in DATASETS:
        chk = set(check_videos(cfg, ds))
        for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            if not (pt_dir(cfg, ds).parent / "calls" / ds / f"{s.name}.npz").exists():
                items.append((ds, s.name, s.name in chk))
    order = sizes_order(cfg, [(d, v) for d, v, _ in items])
    jobs = [(cfg, items[i][0], items[i][1], items[i][2]) for i in order]
    names = [f"{items[i][0]}/{items[i][1]}" for i in order]
    print(f"calls: {len(jobs)} videos", flush=True)
    run_jobs(job_calls, jobs, names, workers, "calls")


# ---------------------------------------------------------------- report
def main_rows(cfg) -> pd.DataFrame:
    from .paper import pdir

    p = pd.read_csv(pdir(cfg) / "paper_main.csv")
    return p[p.method.isin(REPLAY_METHODS) & p.reached].copy()


def cmd_report(cfg):
    from .folds import assign_folds

    od = out_dir()
    pm = main_rows(cfg)
    rows, checks = [], []
    for ds in DATASETS:
        folds = assign_folds(cfg, ds)
        for video in sorted(folds):
            with np.load(paper_calls_path(cfg, ds, video)) as z:
                T = int(z["T"])
                A = dict(zip((int(x) for x in z["cfg_id"]), np.unpackbits(z["calls"], axis=1, count=T).astype(bool)))
            with np.load(pt_dir(cfg, ds).parent / "calls" / ds / f"{video}.npz") as z:
                B = dict(zip((int(x) for x in z["cfg_id"]), np.unpackbits(z["calls"], axis=1, count=T).astype(bool)))
                info = json.loads(str(z["info"]))
            if info:
                checks.append(dict(dataset=ds, video=video, **info))
            f = folds[video]
            for r in pm[pm.dataset == ds].itertuples():
                cid = int(getattr(r, f"cfg_f{f}"))
                a, b = A[cid], B[cid]
                rows.append(dict(dataset=ds, ref=r.ref, target=r.target, method=r.method, video=video, fold=f, cfg_id=cid,
                                 frames=T, frames_diff=int((a != b).sum()), calls_n6=int(a.sum()), calls_pt=int(b.sum()),
                                 calls_only_n6=int((a & ~b).sum()), calls_only_pt=int((~a & b).sum())))
    df = pd.DataFrame(rows)
    df["frac_diff"] = df.frames_diff / df.frames
    df.to_csv(od / "pt_calls_video.csv", index=False, encoding="utf-8")
    g = df.groupby(["dataset", "ref", "target", "method"], sort=False)
    sm = g.agg(videos=("video", "size"), frames=("frames", "sum"), frames_diff=("frames_diff", "sum"),
               calls_n6=("calls_n6", "sum"), calls_pt=("calls_pt", "sum"),
               videos_any_diff=("frames_diff", lambda x: int((x > 0).sum())),
               video_frac_median=("frac_diff", "median"), video_frac_max=("frac_diff", "max")).reset_index()
    sm["frac_diff"] = sm.frames_diff / sm.frames
    sm["call_rate_n6"] = sm.calls_n6 / sm.frames
    sm["call_rate_pt"] = sm.calls_pt / sm.frames
    sm.to_csv(od / "pt_calls_summary.csv", index=False, encoding="utf-8")
    ck = pd.DataFrame(checks)
    ck.to_csv(od / "pt_calls_checks.csv", index=False, encoding="utf-8")
    write_md(cfg, sm, ck)
    print(sm.to_string(index=False))
    print(ck.to_string(index=False))


def write_md(cfg, sm, ck):
    od = out_dir()
    q = json.loads((od / "quant_pertensor.json").read_text(encoding="utf-8"))
    ds_sum = pd.read_csv(od / "pt_det_summary.csv")
    dchk = []
    for ds in DATASETS:
        for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            dchk.append(json.loads((pt_dir(cfg, ds, s.name) / "check.json").read_text(encoding="utf-8")) | {"dataset": ds})
    dchk = pd.DataFrame(dchk)
    L = ["# MP2 最小版（PC 端）：逐張量 INT8 偵測器 vs N6 版", "",
         "由 `python -m gate_sim.esl.mp2_pt ... report` 產生；數字都來自 `results/mp2/` 的 csv／json。", "",
         "## 量化", "",
         f"- 流程：`scripts/mp2/quant_pertensor.py`（ultralytics {q['versions']['ultralytics']}、ONNX Runtime {q['versions']['onnxruntime']}，"
         f"校正影格 {q['calib_frames']} 張，和 N6 版相同），只把 quantize_static 的 per_channel 改成 False。",
         f"- 重現 N6 版（per_channel=True）：節點相同 {q['repro']['nodes_equal']}、常數不同 {q['repro']['initializers_different']} 個"
         "（檔案只差中繼資料的匯出日期）。",
         f"- 逐張量版：運算子序列相同 {q['pertensor']['op_sequence_equal']}；權重／偏置的反量化 {q['pertensor']['weight_dq_total']} 個中，"
         f"逐通道 {q['pertensor']['weight_dq_perchannel_n6']} → {q['pertensor']['weight_dq_perchannel_pt']}；"
         f"激活值量化參數 {q['pertensor']['n_activation_q']} 個全部相同 {q['pertensor']['activation_qparams_equal']}；"
         f"權重量化參數以外改變的常數 {len(q['pertensor']['changed_outside_weight_qparams'])} 個。",
         f"- 還原後的權重和 N6 版相比的相對 RMSE：中位數 {q['pertensor']['dequant_weight_rel_rmse_vs_n6']['median']:.4f}、"
         f"P90 {q['pertensor']['dequant_weight_rel_rmse_vs_n6']['p90']:.4f}、最大 {q['pertensor']['dequant_weight_rel_rmse_vs_n6']['max']:.4f}"
         f"（`{q['pertensor']['dequant_weight_rel_rmse_vs_n6']['max_layer']}`）。", "",
         "## 偵測流程核對", "",
         f"- letterbox 亮度和主快取 y320 不同的幀：{int(dchk.y320_mismatch_frames.sum())}（共 {int(dchk.n_frames.sum())} 幀）；"
         f"幀數不符的影片 {int((dchk.n_frames != dchk.n_frames_cache).sum())} 支；letterbox 幾何不符 {int((~dchk.letterbox_equal.astype(bool)).sum())} 支。",
         f"- 抽查影片重跑 N6 版和主快取 dets.npz 逐位相同：{int(dchk.n6_repro_identical.fillna(False).astype(bool).sum())}/"
         f"{int(dchk.n6_repro_identical.notna().sum())} 支"
         f"（{', '.join(dchk[dchk.n6_repro_identical.notna()].dataset + '/' + dchk[dchk.n6_repro_identical.notna()].video)}）。", "",
         "## 偵測結果逐幀比（N6 版當參考）", "",
         "| 資料集 | 幀 | 完全相同 | 框數不同 | 不同（全部框、IoU 0.5） | 不同（評估規則：16 px、IoU 0.5） | 評估規則 F1 | 配對 IoU 中位數 | P1／P5／P10 | IoU < 0.5 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in ds_sum.itertuples():
        L.append(f"| {r.dataset} | {r.frames:,} | {r.frac_identical:.2%} | {r.frac_count_diff:.2%} | {r.frac_diff_iou05:.2%} | "
                 f"{r.frac_diff_eval16:.2%} | {r.eval16_f1:.4f} | {r.iou_median:.4f} | {r.iou_p01:.3f}／{r.iou_p05:.3f}／{r.iou_p10:.3f} | "
                 f"{r.frac_iou_lt05:.3%} |")
    L += ["", "**和 N6 板上的差異放在一起看（E4 重播片段的同一批幀）：** E4 量過「N6 板上的框 vs PC 快取（N6 版）」，"
          "AMI 框數相同 485/486、最小配對 IoU 0.798、座標最多差 5.56 px；300-VW 583/585、0.761、4.86 px（`docs/acceptance/P6_P9.md`）。"
          "逐張量版在同樣的片段幀上：", ""]
    for r in ds_sum.itertuples():
        L.append(f"- {r.dataset}：框數相同 {r.e4clip_count_same}/{r.e4clip_frames}、最小配對 IoU {r.e4clip_min_iou:.3f}、"
                 f"座標最多差 {r.e4clip_max_px:.2f} px（{r.e4clip_pairs} 個配對）")
    L += ["", "- 「完全相同」= 框數、座標都逐位相同；「不同（全部框）」= 框數不同或有框配不到 IoU ≥ 0.5；"
          "「評估規則」= 主實驗以偵測器為參考的規則（N6 版當參考，FP + FN > 0 的幀）。IoU 分佈 = 匈牙利配對（IoU > 0）的配對。",
          "- 直方圖：`results/mp2/pt_iou_hist.csv`；逐影片：`results/mp2/pt_det_video.csv`。", "",
          "## 閘門呼叫序列（主表各目標的設定）", "",
          f"- 重播核對：抽查影片用 N6 版的框重跑，和 paper calls 不同的格數 = {int(ck.n6_repro_mismatch_frames.sum()) if len(ck) else 'n/a'}"
          f"（{len(ck)} 支）。",
          "- VIGIL：呼叫只由閘門分數決定，不讀偵測框，呼叫序列不變（不重播）；every_frame 也不變。", "",
          "| 資料集 | 參考 | 目標 | 方法 | 呼叫序列不同的幀 | 有差異的影片 | 影片中位數／最大 | 呼叫率 N6 版 → 逐張量版 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sm.itertuples():
        L.append(f"| {r.dataset} | {r.ref} | {r.target:g} | {r.method} | {r.frac_diff:.3%} | {r.videos_any_diff}/{r.videos} | "
                 f"{r.video_frac_median:.3%}／{r.video_frac_max:.3%} | {r.call_rate_n6:.4f} → {r.call_rate_pt:.4f} |")
    L += ["", "- 逐影片：`results/mp2/pt_calls_video.csv`（每支影片用它當留出折時的設定）。", ""]
    (od / "PERTENSOR.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["detect", "compare", "calls", "report"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "detect":
        cmd_detect(cfg, a.workers)
    elif a.cmd == "compare":
        cmd_compare(cfg)
    elif a.cmd == "calls":
        cmd_calls(cfg, a.workers)
    else:
        cmd_report(cfg)


if __name__ == "__main__":
    main()
