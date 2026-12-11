"""步驟 0b–0d：標註換算、最小評估臉尺寸、沒標到的臉（不評估區域）。

0b  人工標註（300-VW 68 點外接框、ChokePoint 眼睛粗略框）→ YOLO 框慣例的固定換算：
    box = [x1 + a1·w, y1 + a2·h, x2 + a3·w, y2 + a4·h]，a = 「標註一張臉、YOLO 一個框、IoU > 0.3」的幀上四邊偏移的中位數。
    ChokePoint 另外只用兩眼距 ≥ 40 px 的臉（和先前 BlazeFace 版本相同，避免門檻 0c 自己用到自己）。
    → cache/<det>/<ds>/gt_calib.json、results/esl/<ds>/DETECTOR_VS_GT.md
0c  ChokePoint 的「兩眼距 ≥ 40 px」→ 眼睛粗略框寬 = 2·IOD → 換算後框寬 = 2·IOD·(1 + a3 − a1)（原圖 px）
    → × 320/800 = 320 輸入上的框寬門檻；三個資料集共用。小於門檻的參考框、輸出框都不評估。
    → cache/<det>/min_face.json
0d  ChokePoint、300-VW：YOLO 每幀結果中 ≥ 門檻、和所有換算後標註框 IoU < 0.3 的框 = 沒標到的臉 → 不評估區域。
    → cache/<det>/<ds>/<video>/ignore.npz、results/esl/0d_unlabeled_faces.{md,csv}

用法：python -m gate_sim.esl.gt_prep -c configs/base.yaml -c configs/esl.yaml
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from ..boxes import iou_matrix, iou_pairwise
from ..config import PROJECT_ROOT, load_config, resolve_path

from ..video_io import list_videos
from .cache import cache_dir
from .data import esl_root, ignore_name, load_calib, load_dets, load_gt_lb, load_threshold, wmin_px_of

GT_DATASETS = ("chokepoint", "vw300")


def _videos(cfg, ds):
    return [v.name for v in list_videos(cfg["datasets"][ds], PROJECT_ROOT)]


def _meta(cfg, ds, v):
    return json.loads((cache_dir(cfg, ds, v) / "meta.json").read_text(encoding="utf-8"))


def calibrate(cfg, ds, min_iod_px):
    offs = []
    for v in _videos(cfg, ds):
        meta = _meta(cfg, ds, v)
        T = meta["n_frames"]
        g = load_gt_lb(cfg, ds, v, meta, None)
        if g is None:
            continue
        lm, _, n, valid = g
        dets = load_dets(cfg, ds, v, T)
        one = np.array([len(b) == 1 for b in dets])
        det = np.array([b[0] if len(b) == 1 else np.zeros(4, np.float32) for b in dets], np.float64)
        lm0 = lm[:, 0].astype(np.float64)
        m = valid & one & (n == 1)
        if ds == "chokepoint":
            w0 = meta["letterbox"]["w0"]
            raw = np.load(cache_dir(cfg, ds, v) / "gt.npz")["lm_boxes"][:T, 0]
            iod = (raw[:, 2] - raw[:, 0]) * w0 / 2.0           # 眼睛粗略框寬 = 2·IOD
            m &= iod >= min_iod_px
        iou = iou_pairwise(det, lm0)
        m &= iou > 0.3
        w = np.maximum(lm0[:, 2] - lm0[:, 0], 1e-9)
        h = np.maximum(lm0[:, 3] - lm0[:, 1], 1e-9)
        o = np.stack([(det[:, 0] - lm0[:, 0]) / w, (det[:, 1] - lm0[:, 1]) / h,
                      (det[:, 2] - lm0[:, 2]) / w, (det[:, 3] - lm0[:, 3]) / h], 1)
        offs.append(o[m])
    allo = np.concatenate(offs)
    a = np.median(allo, 0)
    calib = {"a1": float(a[0]), "a2": float(a[1]), "a3": float(a[2]), "a4": float(a[3]), "n_frames_used": int(len(allo)),
             "match_iou": 0.3, "iqr": [float(x) for x in np.percentile(allo, 75, 0) - np.percentile(allo, 25, 0)],
             "detector": cfg["detector"]["name"]}
    if ds == "chokepoint":
        calib["min_iod_px_for_calib"] = min_iod_px
    p = esl_root(cfg) / ds / "gt_calib.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(calib, indent=1), encoding="utf-8")
    return calib


def detector_vs_gt(cfg, ds, calib, wmin):
    lines = [f"# {ds}：YOLOv8n-Face 320 INT8（每幀都跑）對人工標註", "",
             f"換算係數（中位數，相對標註框寬高）：a1={calib['a1']:+.3f}, a2={calib['a2']:+.3f}, a3={calib['a3']:+.3f}, "
             f"a4={calib['a4']:+.3f}；用了 {calib['n_frames_used']} 幀；四邊偏移量的 IQR：{', '.join(f'{x:.3f}' for x in calib['iqr'])}",
             "", f"座標：letterbox 320 輸入；「≥ 門檻」= 換算後框寬 ≥ {wmin * 320:.1f} px（步驟 0c）。", "",
             "| 影片 | 標註臉×幀 | ≥ 門檻 | YOLO 有框的比例 | IoU≥0.5 命中率（換算後） | 命中率（≥ 門檻的臉） | 平均 IoU（換算前） | 平均 IoU（換算後） |",
             "|---|---|---|---|---|---|---|---|"]
    tot = np.zeros(6)
    for v in _videos(cfg, ds):
        meta = _meta(cfg, ds, v)
        T = meta["n_frames"]
        g = load_gt_lb(cfg, ds, v, meta, calib)
        if g is None:
            continue
        lm, cal, n, valid = g
        dets = load_dets(cfg, ds, v, T)
        raw_best, cal_best, has, big = [], [], [], []
        for t in np.flatnonzero(valid):
            b = dets[t].astype(np.float64)
            for i in range(int(n[t])):
                has.append(len(b) > 0)
                big.append((cal[t, i, 2] - cal[t, i, 0]) >= wmin)
                if len(b) == 0:
                    raw_best.append(0.0)
                    cal_best.append(0.0)
                    continue
                raw_best.append(iou_matrix(b, lm[t, i:i + 1]).max())
                cal_best.append(iou_matrix(b, cal[t, i:i + 1]).max())
        if not has:
            continue
        raw_best, cal_best, has, big = map(np.array, (raw_best, cal_best, has, big))
        hit = cal_best >= 0.5
        lines.append(f"| {v} | {len(has)} | {big.sum()} | {has.mean():.3f} | {hit.mean():.3f} | "
                     f"{hit[big].mean() if big.any() else float('nan'):.3f} | {raw_best.mean():.3f} | {cal_best.mean():.3f} |")
        tot += [len(has), has.sum(), hit.sum(), cal_best.sum(), big.sum(), hit[big].sum()]
    lines += ["", f"**全部**：{int(tot[0])} 個標註臉×幀（≥ 門檻 {int(tot[4])}）；YOLO 有框 {tot[1] / tot[0]:.3f}；"
              f"IoU≥0.5 命中 {tot[2] / tot[0]:.3f}（≥ 門檻的臉 {tot[5] / max(tot[4], 1):.3f}）；平均 IoU（換算後）{tot[3] / tot[0]:.3f}", ""]
    out = resolve_path(cfg["paths"]["results_dir"]) / ds
    out.mkdir(parents=True, exist_ok=True)
    (out / "DETECTOR_VS_GT.md").write_text("\n".join(lines), encoding="utf-8")
    return {"faces": int(tot[0]), "faces_big": int(tot[4]), "has_box": tot[1] / tot[0], "hit": tot[2] / tot[0],
            "hit_big": tot[5] / max(tot[4], 1)}


def min_face(cfg, calib_choke):
    iod = float(cfg["esl"]["min_iod_px"])
    w0 = 800.0
    scale = 320.0 / w0
    w_orig = 2 * iod * (1 + calib_choke["a3"] - calib_choke["a1"])
    wmin_px = w_orig * scale
    out = {"min_iod_px": iod, "eye_box_width_orig_px": 2 * iod, "a1": calib_choke["a1"], "a3": calib_choke["a3"],
           "box_width_orig_px": w_orig, "chokepoint_scale_to_320": scale, "wmin_px": wmin_px, "wmin_norm": wmin_px / 320.0,
           "formula": "wmin_px = 2*IOD*(1 + a3 - a1) * 320/800"}
    p = esl_root(cfg) / "min_face.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def ignore_regions(cfg, ds, wmin, thr_iou, fname="ignore.npz"):
    rows = []
    for v in _videos(cfg, ds):
        meta = _meta(cfg, ds, v)
        T = meta["n_frames"]
        g = load_gt_lb(cfg, ds, v, meta, json.loads((esl_root(cfg) / ds / "gt_calib.json").read_text(encoding="utf-8")))
        lm, cal, n, valid = g
        dets = load_dets(cfg, ds, v, T)
        fr, bx = [], []
        n_det_big = 0
        for t in np.flatnonzero(valid):
            b = dets[t]
            if len(b) == 0:
                continue
            bigm = (b[:, 2] - b[:, 0]) >= wmin
            if not bigm.any():
                continue
            bb = b[bigm]
            n_det_big += len(bb)
            if n[t] > 0:
                iou = iou_matrix(bb, cal[t, : n[t]])
                un = iou.max(1) < thr_iou
            else:
                un = np.ones(len(bb), bool)
            for box in bb[un]:
                fr.append(t)
                bx.append(box)
        np.savez(cache_dir(cfg, ds, v) / fname, frame=np.array(fr, np.int32),
                 boxes=np.array(bx, np.float32).reshape(-1, 4))
        rows.append({"dataset": ds, "video": v, "eval_frames": int(valid.sum()), "yolo_boxes_ge_thr": n_det_big,
                     "unlabeled_boxes": len(fr), "frames_with_unlabeled": len(set(fr)),
                     "gt_frames_with_face": int(((n > 0) & valid).sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    """--datasets 可分次跑：ChokePoint 必須先跑（它的換算係數決定門檻 0c），300-VW 之後再跑；0d 表格每次依已完成的資料集重寫。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("--datasets", nargs="*", default=list(GT_DATASETS))
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    e = cfg["esl"]
    out = resolve_path(cfg["paths"]["results_dir"])
    px = wmin_px_of(cfg)                              # 設定檔指定門檻（例如 esl_w16.yaml）：沿用 0b 係數，只重做 0d
    out.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        if px is None:
            calib = calibrate(cfg, ds, float(e["min_iod_px"]))
            print(ds, json.dumps(calib, indent=1), flush=True)
            if ds == "chokepoint":
                print(json.dumps(min_face(cfg, calib), indent=1), flush=True)
        else:
            calib = load_calib(cfg, ds)
            print(ds, f"門檻 {px:g} px（設定檔）；沿用 0b 係數", json.dumps(calib), flush=True)
        mf = load_threshold(cfg)
        wmin = mf["wmin_norm"]
        print(ds, json.dumps(detector_vs_gt(cfg, ds, calib, wmin), indent=1), flush=True)
        df = ignore_regions(cfg, ds, wmin, float(e["ignore_match_iou"]), ignore_name(px))
        df.to_csv(out / f"0d_unlabeled_faces_{ds}.csv", index=False)
    parts = [out / f"0d_unlabeled_faces_{ds}.csv" for ds in GT_DATASETS]
    df = pd.concat([pd.read_csv(p) for p in parts if p.exists()], ignore_index=True)
    df.to_csv(out / "0d_unlabeled_faces.csv", index=False)
    agg = df.groupby("dataset")[["eval_frames", "yolo_boxes_ge_thr", "unlabeled_boxes", "frames_with_unlabeled",
                                 "gt_frames_with_face"]].sum()
    lines = ["# 0d：YOLO 偵測到、≥ 門檻、但對不上任何人工標註的框（列為不評估區域）", "",
             f"門檻：框寬 ≥ {mf['wmin_px']:.1f} px（320 輸入）；「對不上」= 和所有換算後標註框 IoU < {e['ignore_match_iou']}。"
             f"只看有標註的幀。來源：{cfg['paths']['results_dir']}/0d_unlabeled_faces.csv（逐影片）；"
             f"不評估區域檔：cache/<det>/<ds>/<video>/{ignore_name(px)}。", "",
             "| 資料集 | 評估幀 | 標註有臉的幀 | YOLO ≥ 門檻的框 | 沒標到的框 | 佔 YOLO 框 | 含沒標到框的幀 | 佔評估幀 |", "|---|---|---|---|---|---|---|---|"]
    for ds, r in agg.iterrows():
        lines.append(f"| {ds} | {r.eval_frames} | {r.gt_frames_with_face} | {r.yolo_boxes_ge_thr} | {r.unlabeled_boxes} | "
                     f"{r.unlabeled_boxes / max(r.yolo_boxes_ge_thr, 1):.3f} | {r.frames_with_unlabeled} | "
                     f"{r.frames_with_unlabeled / max(r.eval_frames, 1):.3f} |")
    (out / "0d_unlabeled_faces.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
