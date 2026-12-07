"""跨資料集比較：每個資料集的特徵中位數、oracle 空間、census 相對 fixed_skip(+空畫面重試) 的比值。

輸出 results/DATASET_COMPARISON.md 與 results/dataset_comparison.png。
目標 mean_iou 依資料集不同（各自的 fixed_skip 曲線範圍不同），用「fixed_skip_E 在 N = 某值時達到的 mean_iou」當共同尺度：
  例如 --anchor_n 10 → 每個資料集的目標 = 該資料集 fixed_skip_E(N=10) 的 mean_iou，
  再比較各方法達到同一目標所需的 call_rate。這樣不同難度的資料集可以放在一起看。

用法：python scripts/compare_datasets.py --spec mcd_rppg=results/runs.csv+results/mcd_oracle/runs.csv+results/mcd_oracle/runs_fse.csv \
          --spec vw300=results/vw300/runs.csv --spec ami=results/ami/runs.csv ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_dataset import video_features  # noqa: E402
from gate_sim.aggregate import METHOD_LABEL, add_fixed_best, aggregate, read_runs  # noqa: E402
from gate_sim.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from gate_sim.report import interp_callrate_at_iou, md_table  # noqa: E402

LABEL = {"mcd_rppg": "MCD-rPPG", "vw300": "300-VW", "ami": "AMI 近拍", "chokepoint": "ChokePoint"}
METHODS = ["oracle", "census_gate", "census_gate_B", "fixed_skip", "kalman", "orb_ncc", "frame_diff"]


def load(spec: str) -> tuple[str, pd.DataFrame]:
    ds, files = spec.split("=", 1)
    parts = [read_runs(resolve_path(f)) for f in files.split("+")]
    d = pd.concat(parts, ignore_index=True)
    d = d[d.dataset == ds]
    # 同一 (video, fps, method, params) 只留最後一份（後面的檔案覆蓋前面的）
    d = d.drop_duplicates(["video", "fps_label", "method", "params"], keep="last")
    return ds, add_fixed_best(d)


def _plot(rows, out_png, anchor_n):
    """點圖：每個資料集一列，x = 相對固定間隔的 call_rate 比值（log），各方法一種顏色＋形狀。"""
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gate_sim.plots import AXIS, INK, INK2, SERIES, SURFACE, _style

    _style()
    rows = [r for r in rows if r["錨點"] == f"fixed_skip N={anchor_n}"]
    meths = ["census_gate", "census_gate_B", "orb_ncc", "frame_diff"]
    fig, ax = plt.subplots(figsize=(7.6, 0.75 * len(rows) + 1.6))
    ys = np.arange(len(rows))[::-1]
    seen = set()
    offs = dict(zip(meths, [0.15, 0.05, -0.05, -0.15]))      # 同一列的方法上下錯開，避免重疊遮住
    for y, r in zip(ys, rows):
        ax.axhline(y, color=AXIS, lw=0.6, zorder=0)
        o = r[METHOD_LABEL["oracle"]]
        if o.startswith("×"):
            ax.scatter(float(o[1:]), y, marker="|", s=300, color=INK2, lw=2, zorder=3,
                       label=None if "oracle" in seen else "oracle（上限，偷看答案）")
            seen.add("oracle")
        for m in meths:
            v = r[METHOD_LABEL[m]]
            if not v.startswith("×"):
                continue
            col, mk = SERIES[m]
            ax.scatter(float(v[1:]), y + offs[m], color=col, marker=mk, s=70, edgecolor=SURFACE, lw=1.2, zorder=4,
                       label=None if m in seen else METHOD_LABEL[m])
            seen.add(m)
    ax.axvline(1.0, color=INK, lw=1.0, ls="--", zorder=1)
    ax.text(1.0, ys[0] + 0.55, " 固定間隔 = 1", color=INK2, fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.02, 3)
    ax.set_xticks([0.03, 0.1, 0.3, 0.5, 1, 2])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"×{v:g}"))
    ax.set_yticks(ys)
    ax.set_yticklabels([r["資料集"] + "\n（目標 mean_iou " + r["目標 mean_iou"] + "）" for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("達到同一 mean_iou 所需 call_rate ÷ 固定間隔（取較好的那種）；越左越省")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16 - 0.02 * len(rows)), ncol=5, fontsize=8, labelcolor=INK2)
    ax.set_title(f"各資料集上省下的呼叫（參考答案 = 每幀都跑偵測器；目標 = fixed_skip N={anchor_n} 的 mean_iou；原始幀率）",
                 loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--anchor_n", type=int, nargs="+", default=[5, 10, 30])
    ap.add_argument("--fps", default="orig")
    ap.add_argument("--baseline", default="fixed_best")
    ap.add_argument("--anchor_plot", type=int, default=5, help="圖上用哪個錨點 N")
    args = ap.parse_args()
    cfg = load_config([PROJECT_ROOT / "configs" / "base.yaml"])
    rows_ratio, rows_feat = [], []
    for spec in args.spec:
        ds, d = load(spec)
        a = aggregate(d[d.fps_label == args.fps])
        base = a[a.method == args.baseline]
        anchor = a[a.method == "fixed_skip"]
        for n in args.anchor_n:
            b = anchor[anchor.params == f"N={n}"]
            if b.empty:
                continue
            t = float(b.mean_iou.iloc[0])
            fx = interp_callrate_at_iou(base, t)[0]
            row = {"資料集": LABEL.get(ds, ds), "錨點": f"fixed_skip N={n}", "目標 mean_iou": f"{t:.4f}",
                   args.baseline: f"{fx:.4f}" if fx else "–"}
            for m in METHODS:
                cr, flag = interp_callrate_at_iou(a[a.method == m], t)
                row[METHOD_LABEL[m]] = "達不到" if cr is None else (f"×{cr / fx:.2f}" if fx else f"{cr:.4f}")
            rows_ratio.append(row)
        feats = pd.DataFrame([video_features(cfg, ds, v) for v in sorted(d.video.unique())])
        med = feats.median(numeric_only=True)
        rows_feat.append({"資料集": LABEL.get(ds, ds), "影片數": len(feats), "幀數": int(feats.frames.sum()),
                          "臉寬 px(128)": f"{med.face_w128:.1f}", "有框幀比例": f"{med.det_rate:.2f}",
                          "still_share": f"{med.still_share:.2f}", "drift_1s": f"{med.drift_1s:.3f}",
                          "偵測器抖動 move_med": f"{med.move_med:.3f}", "框外變化 bg_change": f"{med.bg_change:.2f}",
                          "框數改變/100 幀": f"{med.flicker_100:.2f}"})
        print("done", ds, flush=True)
    L = ["# 跨資料集比較（自動產生）", "",
         f"fps = {args.fps}；參考答案 = 每幀都跑偵測器。比值 = 該方法達到目標 mean_iou 所需 call_rate ÷ {args.baseline} 所需 call_rate（越小越省）。",
         "目標 mean_iou 以各資料集 fixed_skip 在固定 N 的 mean_iou 為錨點（N 越小目標越高），讓難度不同的資料集可以並列。",
         "oracle 是偷看答案的上限（動態規劃），不是可實作的方法。", "",
         "## 每個資料集的特徵（逐影片中位數）", "", md_table(pd.DataFrame(rows_feat)), "",
         "## 相同 mean_iou 下的 call_rate 比值", "", md_table(pd.DataFrame(rows_ratio)), ""]
    _plot(rows_ratio, resolve_path(cfg["paths"]["results_dir"]) / "dataset_comparison.png", args.anchor_plot)
    out = resolve_path(cfg["paths"]["results_dir"]) / "DATASET_COMPARISON.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
