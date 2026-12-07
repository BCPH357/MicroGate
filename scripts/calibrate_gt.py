"""算「特徵點外接框 → 偵測器框慣例」的固定換算，寫到 cache/<detector>/<dataset>/gt_calib.json。

只用「偵測器剛好一個框、且和特徵點框 IoU > 0.3」的幀，取四個邊偏移量（以特徵點框寬高正規化）的中位數。
同時輸出偵測器（每幀都跑）對人工標註的表現，當作所有方法的上限參考。

用法：python scripts/calibrate_gt.py --dataset vw300
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_sim.boxes import iou_pairwise  # noqa: E402
from gate_sim.cache import load_cache, load_gt_cache  # noqa: E402
from gate_sim.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from gate_sim.gt import apply_calib, calib_path  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--match_iou", type=float, default=0.3)
    args = ap.parse_args()
    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    vids = list_videos(cfg["datasets"][args.dataset], PROJECT_ROOT)
    offs, per_video = [], []
    cache = []
    for v in vids:
        g = load_gt_cache(cfg, args.dataset, v.name)
        if g is None:
            continue
        lm_all, ngt, valid = g
        _, _, boxes = load_cache(cfg, args.dataset, v.name)
        T = min(len(boxes), len(valid))
        lm = lm_all[:T, 0]                       # 換算係數只用「標註一張臉、偵測器一個框」的幀
        one = np.array([len(boxes[t]) == 1 for t in range(T)])
        det = np.array([boxes[t][0] if len(boxes[t]) == 1 else np.zeros(4, np.float32) for t in range(T)])
        m = valid[:T] & one & (ngt[:T] == 1)
        iou = iou_pairwise(det.astype(np.float64), lm.astype(np.float64))
        m &= iou > args.match_iou
        w = np.maximum(lm[:, 2] - lm[:, 0], 1e-6)
        h = np.maximum(lm[:, 3] - lm[:, 1], 1e-6)
        o = np.stack([(det[:, 0] - lm[:, 0]) / w, (det[:, 1] - lm[:, 1]) / h,
                      (det[:, 2] - lm[:, 2]) / w, (det[:, 3] - lm[:, 3]) / h], 1)
        offs.append(o[m])
        cache.append((v.name, lm_all[:T], ngt[:T], valid[:T], boxes[:T]))
    allo = np.concatenate(offs)
    a = np.median(allo, 0)
    calib = {"a1": float(a[0]), "a2": float(a[1]), "a3": float(a[2]), "a4": float(a[3]),
             "n_frames_used": int(len(allo)), "match_iou": args.match_iou,
             "iqr": [float(x) for x in (np.percentile(allo, 75, 0) - np.percentile(allo, 25, 0))]}
    root = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"]
    p = calib_path(root, args.dataset)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(calib, indent=1), encoding="utf-8")

    # 偵測器每幀都跑 vs 人工標註（換算前 / 換算後）
    lines = [f"# {args.dataset}：偵測器（每幀都跑）對人工標註", "",
             f"換算係數（中位數，相對特徵點框寬高）：a1={a[0]:+.3f}, a2={a[1]:+.3f}, a3={a[2]:+.3f}, a4={a[3]:+.3f}；"
             f"用了 {len(allo)} 幀；四邊偏移量的 IQR：{', '.join(f'{x:.3f}' for x in calib['iqr'])}", "",
             "| 影片 | 標註臉×幀 | 偵測器有框的比例 | IoU≥0.5 命中率（換算後） | 平均 IoU（換算前） | 平均 IoU（換算後） |",
             "|---|---|---|---|---|---|"]
    tot = np.zeros(4)
    for name, lm, ngt, valid, boxes in cache:
        cal = apply_calib(lm, calib)
        best_raw, best_cal, has = [], [], []      # 每張標註臉一筆
        for t in range(len(valid)):
            if not valid[t]:
                continue
            for i in range(int(ngt[t])):
                b = boxes[t].astype(np.float64)
                has.append(len(b) > 0)
                if len(b) == 0:
                    best_raw.append(0.0)
                    best_cal.append(0.0)
                    continue
                best_raw.append(iou_pairwise(b, np.repeat(lm[t, i:i + 1].astype(np.float64), len(b), 0)).max())
                best_cal.append(iou_pairwise(b, np.repeat(cal[t, i:i + 1].astype(np.float64), len(b), 0)).max())
        nv = len(has)
        if nv == 0:
            continue
        best_raw, best_cal, has = np.array(best_raw), np.array(best_cal), np.array(has)
        hit = float((best_cal >= 0.5).mean())
        lines.append(f"| {name} | {nv} | {has.mean():.3f} | {hit:.3f} | {best_raw.mean():.3f} | {best_cal.mean():.3f} |")
        tot += [nv, has.sum(), (best_cal >= 0.5).sum(), best_cal.sum()]
    lines += ["", f"**全部**：{int(tot[0])} 個標註臉×幀；偵測器有框 {tot[1] / tot[0]:.3f}；IoU≥0.5 命中 {tot[2] / tot[0]:.3f}；"
              f"平均 IoU（換算後）{tot[3] / tot[0]:.3f}", ""]
    out = resolve_path(cfg["paths"]["results_dir"]) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / "DETECTOR_VS_GT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(calib, indent=1))
    print(lines[-2])


if __name__ == "__main__":
    main()
