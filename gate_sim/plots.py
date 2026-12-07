"""畫圖：call_rate vs mean_iou（Pareto）與 new_face_latency vs call_rate。

用法：python -m gate_sim.plots [--runs results/runs.csv]
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .aggregate import METHOD_LABEL, aggregate, pareto_mask, read_runs  # noqa: E402
from .config import resolve_path  # noqa: E402

# 參考調色盤（淺色模式），固定順序指派；另以標記形狀做第二重編碼
SERIES = {
    "census_gate":   ("#2a78d6", "o"),
    "census_gate_B": ("#eb6834", "s"),
    "fixed_skip":    ("#1baf7a", "^"),
    "fixed_skip_E":  ("#1baf7a", "x"),     # fixed_skip 的變體：同色、虛線、x 標記
    "frame_diff":    ("#eda100", "D"),
    "orb_ncc":       ("#e87ba4", "v"),
    "kalman":        ("#008300", "P"),
}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FPS_TITLE = {"orig": "原始幀率", "15": "抽幀 15 fps", "10": "抽幀 10 fps", "15.0": "抽幀 15 fps", "10.0": "抽幀 10 fps"}


def _style():
    plt.rcParams.update({
        "font.family": ["Microsoft JhengHei", "Segoe UI", "sans-serif"],
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "axes.titlesize": 10, "axes.titlecolor": INK, "legend.frameon": False, "axes.unicode_minus": False,
    })


def _logx(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _frontier(ax, sub, ycol, better_high=True, label_last=False):
    """畫每個方法的前緣（線 + 標記）；回傳 legend handles。"""
    handles = []
    for m, (col, mk) in SERIES.items():
        s = sub[sub["method"] == m].dropna(subset=[ycol])
        if s.empty:
            continue
        y = s[ycol].to_numpy() if better_high else -s[ycol].to_numpy()
        pm = pareto_mask(s["call_rate"].to_numpy(), y)
        f = s[pm].sort_values("call_rate")
        h, = ax.plot(f["call_rate"], f[ycol], color=col, lw=2, marker=mk, ms=6, mec=SURFACE if mk != "x" else col, mew=1.2,
                     ls="--" if m == "fixed_skip_E" else "-", label=METHOD_LABEL[m], zorder=3)
        handles.append(h)
    return handles


def plot_pareto(agg: pd.DataFrame, out_png, dataset: str, zoom=((0.012, 0.6), None), ycol="mean_iou",
                ref_label="相對每幀都跑的參考框"):
    """上排：全範圍；下排：放大 call_rate 0.012~0.6 的主要區域。"""
    _style()
    a = agg[(agg["dataset"] == dataset) & (agg["method"] != "every_frame")]
    fps_list = [f for f in ["orig", "15", "10", "15.0", "10.0"] if f in set(a["fps_label"].astype(str))]
    fig, axes = plt.subplots(2, len(fps_list), figsize=(5.2 * len(fps_list), 8.6), squeeze=False)
    hd = {}
    cells = [(axes[0][i], fl, False) for i, fl in enumerate(fps_list)] + [(axes[1][i], fl, True) for i, fl in enumerate(fps_list)]
    for ax, fl, zoomed in cells:
        sub = a[a["fps_label"].astype(str) == fl]
        if zoomed:
            (x0, x1), _ = zoom
            sub = sub[(sub["call_rate"] >= x0) & (sub["call_rate"] <= x1)]
        # oracle 是對「每幀都跑偵測器」的上限；換成人工標註當參考時不是上限，不畫
        orc = sub[sub["method"] == "oracle"].dropna(subset=[ycol]) if ycol == "mean_iou" else sub.iloc[:0]
        sub = sub[sub["method"] != "oracle"]
        if len(orc):   # 上限參考：中性灰虛線，不佔類別色
            f = orc[pareto_mask(orc["call_rate"].to_numpy(), orc[ycol].to_numpy())].sort_values("call_rate")
            h, = ax.plot(f["call_rate"], f[ycol], color=INK2, lw=1.4, ls="--", zorder=2, label=METHOD_LABEL["oracle"])
            hd[h.get_label()] = h
        ax.scatter(sub["call_rate"], sub[ycol], s=6, color=AXIS, alpha=0.5, lw=0, zorder=1, label="全部參數組合")
        for h in _frontier(ax, sub, ycol):
            hd[h.get_label()] = h
        pm = pareto_mask(sub["call_rate"].to_numpy(), sub[ycol].to_numpy())
        ax.scatter(sub["call_rate"][pm], sub[ycol][pm], s=70, facecolors="none", edgecolors=INK, lw=1.0,
                   zorder=4, label="整體 Pareto 前緣")
        _logx(ax)
        if zoomed:
            ax.set_xlim(zoom[0][0], zoom[0][1])
            ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
            lo = sub[ycol].quantile(0.02) if len(sub) else 0.9
            ax.set_ylim(lo - 0.003, min(1.0, sub[ycol].max() + 0.004) if len(sub) else 1.0)
        ax.set_xlabel("call_rate（偵測器呼叫次數 / 幀數，log）")
        ax.set_title(f"{FPS_TITLE.get(fl, fl)}" + ("（放大：call_rate 0.012–0.6）" if zoomed else "（全範圍）"), loc="left")
    axes[0][0].set_ylabel(f"{ycol}（{ref_label}）")
    axes[1][0].set_ylabel(f"{ycol}（放大）")
    extra = [plt.Line2D([], [], ls="", marker="o", ms=4, color=AXIS, label="全部參數組合"),
             plt.Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=INK, label="整體 Pareto 前緣")]
    handles = [hd[METHOD_LABEL[m]] for m in list(SERIES) + ["oracle"] if METHOD_LABEL[m] in hd]
    fig.legend(handles=handles + extra, loc="upper center", ncol=len(handles) + 2, bbox_to_anchor=(0.5, 1.02),
               fontsize=8.5, handlelength=2.2, labelcolor=INK2)
    fig.suptitle(f"call_rate vs {ycol}：各方法的 Pareto 前緣（{dataset}，參考答案 = {ref_label}；所有影片幀加權彙總；every_frame 未畫出）",
                 x=0.01, ha="left", y=1.05, color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_latency(agg: pd.DataFrame, out_png, panels):
    """panels: list of (dataset, fps_label, title)"""
    _style()
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.6), squeeze=False)
    handles = []
    for ax, (ds, fl, title) in zip(axes[0], panels):
        sub = agg[(agg["dataset"] == ds) & (agg["fps_label"].astype(str) == fl) & (agg["method"] != "every_frame")]
        sub = sub.dropna(subset=["new_face_latency_mean"])
        ax.scatter(sub["call_rate"], sub["new_face_latency_mean"], s=6, color=AXIS, alpha=0.5, lw=0, zorder=1)
        handles = _frontier(ax, sub, "new_face_latency_mean", better_high=False) or handles
        _logx(ax)
        ax.set_xlabel("call_rate（log）")
        ax.set_title(title, loc="left")
    axes[0][0].set_ylabel("new_face_latency 平均（幀）")
    extra = [plt.Line2D([], [], ls="", marker="o", ms=4, color=AXIS, label="全部參數組合")]
    fig.legend(handles=handles + extra, loc="upper center", ncol=len(handles) + 1, bbox_to_anchor=(0.5, 1.02),
               fontsize=8.5, labelcolor=INK2)
    fig.suptitle("new_face_latency vs call_rate（線 = 各方法在每個 call_rate 下延遲最低的前緣）", x=0.01, ha="left",
                 y=1.09, color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--dataset", default="mcd_rppg")
    args = ap.parse_args(argv)
    runs = read_runs(resolve_path(args.runs))
    runs["fps_label"] = runs["fps_label"].astype(str)
    # 新臉延遲只在真的有臉進入的合成片段上量：空畫面進臉（enter_*、cutin_*）與已有臉時第二張臉進入（second_*）
    extra = []
    for name, pat in (("synthetic_entry", r"^(enter|cutin)_"), ("synthetic_second", r"^second_")):
        e = runs[(runs["dataset"] == "synthetic") & runs["video"].str.match(pat)].copy()
        e["dataset"] = name
        extra.append(e)
    agg = aggregate(pd.concat([runs] + extra, ignore_index=True))
    out = resolve_path(args.outdir)
    if args.dataset != "mcd_rppg":
        out = out / args.dataset
        out.mkdir(parents=True, exist_ok=True)
        plot_pareto(agg, out / "pareto_iou_vs_callrate.png", args.dataset)
        if "mean_iou_gt" in agg.columns and agg.loc[agg.dataset == args.dataset, "mean_iou_gt"].notna().any():
            plot_pareto(agg, out / "pareto_iou_gt_vs_callrate.png", args.dataset, zoom=((0.012, 0.6), None),
                        ycol="mean_iou_gt", ref_label="人工標註")
        sub = agg[(agg.dataset == args.dataset) & (agg.n_new_faces > 0)]
        if len(sub) and sub.new_face_latency_mean.notna().any():
            fls = [f for f in ["orig", "15.0", "10.0"] if f in set(sub.fps_label.astype(str))]
            plot_latency(agg, out / "latency_vs_callrate.png",
                         [(args.dataset, fl, f"{args.dataset} {FPS_TITLE.get(fl, fl)}：參考答案中新出現的臉軌跡") for fl in fls])
        print("plots written to", out)
        return
    plot_pareto(agg, out / "pareto_iou_vs_callrate.png", "mcd_rppg")
    panels = []
    if (agg["dataset"] == "synthetic_entry").any():
        panels.append(("synthetic_entry", "orig", "合成 enter_*/cutin_*：空畫面中有臉進入（30 fps）"))
    if (agg["dataset"] == "synthetic_second").any():
        panels.append(("synthetic_second", "orig", "合成 second_*：已有一張臉時第二張臉進入（30 fps）"))
    panels.append(("mcd_rppg", "orig", "MCD-rPPG 原始幀率（「新臉」幾乎都是偵測器漏框後重新出現）"))
    plot_latency(agg, out / "latency_vs_callrate.png", panels)
    print("plots written to", out)


if __name__ == "__main__":
    main()
