"""0c 補充：YOLO 對人工標註的召回率 vs 臉大小（320 輸入上的框寬），ChokePoint 和 300-VW 分開。

  python -m gate_sim.esl.size_recall -c configs/base.yaml -c configs/esl.yaml
    → results/esl/0c_recall_vs_size.csv（逐框寬區間）、0c_recall_vs_size_faces.csv.gz（逐臉）、
      0c_recall_vs_size.png、0c_recall_vs_size.md

做法：每個有標註的幀，把換算後的標註框（0b 係數）和 YOLO 框（conf ≥ 0.5、NMS 後，就是快取裡的偵測）做一對一匹配
（匈牙利，最大化 IoU），IoU ≥ 0.5 算召回（另外記 IoU ≥ 0.3）。臉大小 = 換算後標註框寬 × 320（letterbox 輸入像素）。
「召回率 ≥ 0.9 的最小框寬」= 最小的區間下緣 w，使得 w 以上每個樣本數 ≥ MIN_N 的區間召回率都 ≥ 0.9。
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from ..boxes import hungarian, iou_matrix
from ..config import PROJECT_ROOT, load_config
from ..video_io import list_videos
from .analyze import esl_out
from .cache import cache_dir
from .data import load_calib, load_dets, load_gt_lb, load_threshold

DATASETS = ("chokepoint", "vw300")
EDGES = np.concatenate([np.arange(0, 80, 4), np.arange(80, 160, 10), np.arange(160, 340, 20)]).astype(float)
MIN_N = 100
TARGET = 0.9


def faces_of(cfg, ds) -> pd.DataFrame:
    calib = load_calib(cfg, ds)
    rows = []
    for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
        d = cache_dir(cfg, ds, src.name)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        T = int(meta["n_frames"])
        g = load_gt_lb(cfg, ds, src.name, meta, calib)
        if g is None:
            continue
        _, cal, n, valid = g
        dets = load_dets(cfg, ds, src.name, T)
        S = float(meta["letterbox"]["size"])
        for t in np.flatnonzero(valid & (n > 0)):
            G = cal[t, : n[t]].astype(np.float64)
            D = np.asarray(dets[t], np.float64)
            best = np.zeros(len(G))
            if len(D):
                iou = iou_matrix(G, D)
                r, c = hungarian(iou)
                best[r] = iou[r, c]
            for i in range(len(G)):
                rows.append((src.name, int(t), float((G[i, 2] - G[i, 0]) * S), float(best[i])))
    return pd.DataFrame(rows, columns=["video", "frame", "width_px", "iou"]).assign(dataset=ds)


def by_bin(f: pd.DataFrame) -> pd.DataFrame:
    b = np.clip(np.digitize(f.width_px, EDGES) - 1, 0, len(EDGES) - 2)
    out = []
    for i in range(len(EDGES) - 1):
        x = f.iou.to_numpy()[b == i]
        out.append({"lo": EDGES[i], "hi": EDGES[i + 1], "n": len(x),
                    "recall_iou50": float((x >= 0.5).mean()) if len(x) else np.nan,
                    "recall_iou30": float((x >= 0.3).mean()) if len(x) else np.nan})
    return pd.DataFrame(out)


def min_width(t: pd.DataFrame, col: str) -> float | None:
    ok = t[t.n >= MIN_N]
    good = ok[col].to_numpy() >= TARGET
    for i in range(len(ok)):
        if good[i:].all():
            return float(ok.lo.iloc[i])
    return None


def plot(tabs: dict, w90: dict, wcur: float, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
                         "font.family": ["Microsoft JhengHei", "DejaVu Sans"]})
    fig, axes = plt.subplots(2, len(tabs), figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    name = {"chokepoint": "ChokePoint", "vw300": "300-VW"}
    for j, (ds, t) in enumerate(tabs.items()):
        ax, axn = axes[0, j], axes[1, j]
        mid = (t.lo + t.hi) / 2
        rel = t.n >= MIN_N
        for col, c, lab, lw in (("recall_iou50", "#2a78d6", "IoU ≥ 0.5", 2.0), ("recall_iou30", "#eb6834", "IoU ≥ 0.3", 1.4)):
            ax.plot(mid[rel], t[col][rel], color=c, lw=lw, marker="o", ms=4, mec="#fcfcfb", mew=0.8, label=lab)
            ax.plot(mid[~rel & (t.n > 0)], t[col][~rel & (t.n > 0)], color=c, lw=0, marker="o", ms=4, mfc="none", alpha=0.6)
        ax.axhline(TARGET, color="#8a8984", lw=0.8, ls=(0, (3, 2)))
        ax.axvline(wcur, color="#52514e", lw=1.0, ls=(0, (4, 2)))
        ax.text(wcur, 0.02, f" 現在門檻 {wcur:.0f} px", color="#52514e", fontsize=8, va="bottom")
        w = w90.get(ds)
        if w is not None:
            ax.axvline(w, color="#2a78d6", lw=1.0, ls=":")
            ax.text(w, 0.12, f" 召回 ≥ 0.9 起點 {w:.0f} px", color="#0b0b0b", fontsize=8, va="bottom")
        ax.set_ylim(0, 1.02)
        ax.set_title(name[ds], fontsize=9.5)
        ax.grid(True, color="#e6e5e0", lw=0.6)
        if j == 0:
            ax.set_ylabel("召回率（YOLO 對換算後標註）")
            ax.legend(frameon=False, loc="lower right", fontsize=8)
        axn.bar(t.lo, t.n, width=(t.hi - t.lo) * 0.92, align="edge", color="#b8b7b1")
        axn.set_yscale("log")
        axn.set_xlabel("臉大小：換算後標註框寬（320 輸入，px）")
        if j == 0:
            axn.set_ylabel("臉數")
        axn.grid(True, axis="y", color="#e6e5e0", lw=0.6)
    fig.suptitle(f"YOLOv8n-Face 320 INT8 召回率 vs 臉大小（空心點 = 樣本 < {MIN_N}）", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = esl_out(cfg)
    wcur = float(load_threshold(cfg)["wmin_px"])
    faces, tabs, w90, w90_30 = [], {}, {}, {}
    for ds in DATASETS:
        f = faces_of(cfg, ds)
        faces.append(f)
        t = by_bin(f).assign(dataset=ds)
        tabs[ds] = t
        w90[ds] = min_width(t, "recall_iou50")
        w90_30[ds] = min_width(t, "recall_iou30")
        print(f"[{ds}] faces {len(f)}  w90(IoU0.5) {w90[ds]}  w90(IoU0.3) {w90_30[ds]}", flush=True)
    F = pd.concat(faces, ignore_index=True)
    F.to_csv(out / "0c_recall_vs_size_faces.csv.gz", index=False)
    tab = pd.concat(tabs.values(), ignore_index=True)
    tab.to_csv(out / "0c_recall_vs_size.csv", index=False)
    plot(tabs, w90, wcur, out / "0c_recall_vs_size.png")

    L = ["# 0c 補充：YOLO 召回率 vs 臉大小", "",
         "臉大小 = 換算後（0b 係數）標註框寬，單位是 320 letterbox 輸入像素。召回 = 一對一匹配（匈牙利）後 IoU ≥ 0.5"
         "（括號內為 IoU ≥ 0.3）。「召回 ≥ 0.9 的最小框寬」= 最小的區間下緣 w，使得 w 以上每個樣本 ≥ "
         f"{MIN_N} 的區間召回率都 ≥ {TARGET}。來源：`results/esl/0c_recall_vs_size.csv`（逐區間）、"
         "`results/esl/0c_recall_vs_size_faces.csv.gz`（逐臉）。", "",
         "| 資料集 | 標註臉 | 召回 ≥ 0.9 的最小框寬（IoU ≥ 0.5） | （IoU ≥ 0.3） | 全部臉召回 | 框寬 ≥ 現在門檻 "
         f"{wcur:.1f} px 的臉 | 其召回 |", "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        f = F[F.dataset == ds]
        big = f.width_px >= wcur
        fmt = lambda w: "—" if w is None else f"{w:.0f} px"  # noqa: E731
        L.append(f"| {ds} | {len(f):,} | {fmt(w90[ds])} | {fmt(w90_30[ds])} | {(f.iou >= 0.5).mean():.3f} "
                 f"({(f.iou >= 0.3).mean():.3f}) | {big.sum():,}（{big.mean():.1%}） | {(f.iou[big] >= 0.5).mean():.3f} |")
    L += ["", "逐區間：", "", "| 資料集 | 框寬 px | 臉數 | 召回 IoU ≥ 0.5 | 召回 IoU ≥ 0.3 |", "|---|---|---|---|---|"]
    for r in tab[tab.n > 0].itertuples():
        L.append(f"| {r.dataset} | {r.lo:.0f}–{r.hi:.0f} | {r.n:,} | {r.recall_iou50:.3f} | {r.recall_iou30:.3f} |")
    L += ["", "![recall vs size](0c_recall_vs_size.png)", ""]
    (out / "0c_recall_vs_size.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", out / "0c_recall_vs_size.md")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
