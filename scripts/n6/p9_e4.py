"""P9／E4 → E3：端到端重播（計畫書第 5、6 節）。

板上：每個資料集 3 段片段 × 6 個方法（every_frame、fixed_best、frame_diff_T、orb_ncc、C+D*、census_A），每個方法重播 3 次，
依原生幀率排時間槽。參數 = P5 選的設定（片段所在折以外那一折挑的）；orb_ncc 的呼叫時機照 PC 序列。

PC 端檢查：
  1. 偵測器逐幀框比對（E0）：板上 every_frame 的框 vs PC 快取（同一個 QDQ 模型，onnxruntime）。
  2. 決定性：3 次重播的呼叫序列相同；呼叫幀的框和 every_frame 同一幀的框逐位元相同。
  3. 呼叫序列：用板上 every_frame 的框當偵測結果，在 PC 上用同一份 C 程式（P4 的 RGB 版 DLL）重模擬 → 和板上逐幀比。
     另外列出和 P5 的 PC 參考序列（PC 偵測框）差幾幀。
  4. 最長不呼叫 ≤ 29（板上實測）。
  5. F1@0.5（相對板上 every_frame）；orb_ncc 的 F1 取自 PC 模擬（計畫書 6.4）。
  .venv/Scripts/python.exe scripts/n6/p9_e4.py [--datasets ami vw300] [--methods census_A]
  --methods 只跑指定方法（every_frame 的框改從既有 E4 紀錄讀），E4_summary.json 只取代這些方法的列。
  census_A 的參數與 PC 參考序列在 P5_reference/<ds>_census_A.npz（scripts/n6/p5_census_A.py）。
→ results/n6/E4_logs/、results/n6/E4_summary.json、results/n6/E3_frames.csv（E3 用）
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n6_bench as B  # noqa: E402
from n6_common import OUT, ROOT, clip_frames, compare_boxes, flash_meta  # noqa: E402

from gate_sim.boxes import pad_boxes  # noqa: E402
from gate_sim.config import load_config  # noqa: E402
from gate_sim.esl.evaluate import FIELDS, RefSpec, eval_outputs  # noqa: E402
from gate_sim.esl.events import all_rows  # noqa: E402

CFGS = ["configs/base.yaml", "configs/esl.yaml", "configs/esl_w16.yaml"]
METHODS = ["every_frame", "fixed_best", "frame_diff_T", "orb_ncc", "C+D*", "census_A"]
NREP = 3
LOGS = OUT / "E4_logs"
REC = struct.Struct("<HBB7I3Ifi40f10f2I")   # 最後兩欄 tim_late、tim_load 是 P10 路徑才有（2026-12-21 加），這裡不用


def det_f1(acc):
    tp, fp, fn = (acc[FIELDS.index(k)] for k in ("tp", "fp", "fn"))
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d else float("nan")


def f1_vs(ref_list, out_list, wmin):
    T = len(ref_list)
    rp, rn = pad_boxes(ref_list)
    op, on = pad_boxes(out_list)
    acc = eval_outputs(op, on, {"det": RefSpec(rp, rn, np.ones(T, bool))}, wmin=wmin, hit=0.5, keep=0.3, ign_iou=0.5)
    return det_f1(acc)


def carry(called, boxes_at):
    out, cur = [], np.zeros((0, 4), np.float32)
    for t in range(len(called)):
        if called[t]:
            cur = boxes_at[t]
        out.append(cur)
    return out


def max_gap(called):
    idx = np.nonzero(called)[0]
    T = len(called)
    gaps = np.diff(np.concatenate([idx, [T]])) - 1
    return int(gaps.max()) if len(gaps) else T


def policy_bytes(cfg, tab, cfg_id):
    from p4_gate_check import policy_cfg

    pc = policy_cfg(tab.loc[cfg_id], cfg)
    b = bytes(pc)
    assert len(b) == 48
    return b, pc


def parse(res, data):
    assert res["rec_bytes"] == REC.size, (res["rec_bytes"], REC.size)
    rows, boxes = [], []
    for i in range(res["n_rec"]):
        v = REC.unpack_from(data, i * REC.size)
        frame, rep, reason = v[0:3]
        late, tl, tg, ta, tb, tc, tk = v[3:10]
        it, pts, pyr = v[10:13]
        ncc, n = v[13], v[14]
        bx = np.array(v[15:55], np.float32).reshape(10, 4)[:n]
        sc = np.array(v[55:65], np.float32)[:n]
        rows.append(dict(frame=frame, rep=rep, reason=reason, called=int(reason != 0), late=late, t_load=tl, t_gate=tg, t_a=ta,
                         t_b=tb, t_c=tc, t_key=tk, lk_iters=it, lk_pts=pts, pyr_px=pyr, ncc=ncc, n=n))
        boxes.append((bx, sc))
    return pd.DataFrame(rows), boxes


def load_ef_boxes(ds, c, T):
    """既有 E4 紀錄裡 every_frame 第 0 次重播每幀的框。"""
    z = np.load(LOGS / f"e4_{ds}_c{c}_every_frame_boxes.npz")
    return [z[f"r0_t{t}"] for t in range(T)]


def run_dataset(cfg, ds, methods=METHODS):
    from p4_gate_check import load_lib, run_policy

    B.flash_clips(ds)
    ref = dict(np.load(OUT / "P5_reference" / f"{ds}.npz"))
    pa = OUT / "P5_reference" / f"{ds}_census_A.npz"
    if pa.exists():
        ref.update({k: v for k, v in np.load(pa).items() if k != "n_clips"})
    tab = all_rows(cfg, ds)
    lib = load_lib("rgb")
    meta = flash_meta(ds)["clips"]
    wmin = float(cfg["esl"]["wmin_px"]) / 320.0
    LOGS.mkdir(parents=True, exist_ok=True)
    out = []
    for c in range(int(ref["n_clips"])):
        T = int(meta[c]["n_frames"])
        frames = clip_frames(ds, c)
        pc_ref = [ref[f"c{c}_ref_pad"][t][: ref[f"c{c}_ref_n"][t]] for t in range(T)]
        ef_boxes = None if "every_frame" in methods else load_ef_boxes(ds, c, T)
        for m in [x for x in METHODS if x in methods]:
            tag = f"e4_{ds}_c{c}_{m.replace('+', 'p').replace('*', 's')}"
            cid = int(ref[f"c{c}_{m}_cfg"])
            if m == "orb_ncc":
                kind = 9
                pl = bytes(48) + ref[f"c{c}_orb_ncc_called"].astype(np.uint8).tobytes() + ref[f"c{c}_orb_ncc_reason"].astype(np.uint8).tobytes()
                pc = None
            else:
                pb, pc = policy_bytes(cfg, tab, cid)
                kind = int(pc.kind)
                pl = pb
            res, data = B.run(4, [c, kind, NREP, 1, 0], pl, out_bytes=NREP * T * REC.size + 4096, tag=tag, timeout=1800)
            df, boxes = parse(res, data)
            df.insert(0, "method", m)
            df.insert(0, "clip", c)
            df.insert(0, "dataset", ds)
            df["cpu_hz"] = res["cpu_hz"]
            df["period"] = res["info"][0]
            df.to_csv(LOGS / f"{tag}.csv", index=False)
            np.savez_compressed(LOGS / f"{tag}_boxes.npz", **{f"r{r}_t{t}": boxes[i][0] for i, (r, t) in enumerate(zip(df.rep, df.frame))
                                                               if df.called.iloc[i]})
            reps = [df[df.rep == r].sort_values("frame") for r in range(NREP)]
            called = [x.called.to_numpy().astype(bool) for x in reps]
            bx_rep0 = {int(t): boxes[i][0] for i, (r, t) in enumerate(zip(df.rep, df.frame)) if r == 0}
            row = dict(dataset=ds, clip=c, clip_name=meta[c]["name"], method=m, cfg_id=cid, frames=T, err=res["err"],
                       wall_s=res["wall_s"], reps_identical=all(np.array_equal(called[0], x) for x in called[1:]),
                       calls=int(called[0].sum()), call_rate=float(called[0].mean()), max_gap=max_gap(called[0]))
            if m == "every_frame":
                ef_boxes = [bx_rep0[t] for t in range(T)]
                ef_sc = {int(t): boxes[i][1] for i, (r, t) in enumerate(zip(df.rep, df.frame)) if r == 0}
                pairs = [(ef_boxes[t], ef_sc[t], pc_ref[t], np.ones(len(pc_ref[t]), np.float32)) for t in range(T)]
                cb = compare_boxes(pairs)
                cb.pop("max_score_diff")
                row["board_vs_pc_boxes"] = cb
                # 每幀都跑時，3 次重播每幀的框逐位元相同
                row["boxes_identical_across_reps"] = all(
                    np.array_equal(boxes[i][0], bx_rep0[int(t)]) for i, (r, t) in enumerate(zip(df.rep, df.frame)))
            else:
                # 呼叫幀的框和 every_frame 同一幀相同（偵測器決定性）
                row["call_boxes_match_every_frame"] = all(np.array_equal(boxes[i][0], ef_boxes[int(t)])
                                                          for i, (r, t) in enumerate(zip(df.rep, df.frame)) if df.called.iloc[i])
            pc_called = ref[f"c{c}_{m}_called"].astype(bool)
            row["diff_vs_pc_reference"] = int((called[0] != pc_called).sum())
            if pc is not None:
                rp, rn = pad_boxes(ef_boxes)
                rs_called, _, _, err = run_policy(lib, pc, np.ascontiguousarray(frames), rp, rn)
                row["resim_mismatch"] = int((rs_called != called[0]).sum())
                row["resim_err"] = int(err)
                row["f1_board"] = f1_vs(ef_boxes, carry(called[0], ef_boxes), wmin)
                row["f1_pc_check"] = f1_vs(pc_ref, carry(pc_called, pc_ref), wmin)
            row["f1_pc_p5"] = float(ref[f"c{c}_{m}_f1"])
            out.append(row)
            print(json.dumps(row, ensure_ascii=False, default=float), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ami", "vw300"])
    ap.add_argument("--methods", nargs="*", default=METHODS)
    a = ap.parse_args(argv)
    cfg = load_config([str(ROOT / c) for c in CFGS])
    B.build()
    rows = []
    summ_p = OUT / "E4_summary.json"
    old = json.loads(summ_p.read_text(encoding="utf-8")) if summ_p.exists() else []
    old = [r for r in old if not (r["dataset"] in a.datasets and r["method"] in a.methods)]
    for ds in a.datasets:
        rows += run_dataset(cfg, ds, a.methods)
    allr = old + rows
    summ_p.write_text(json.dumps(allr, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
