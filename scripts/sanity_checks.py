"""健全性檢查（規格書「做完先確認」那一節），輸出 results/SANITY.md 與 results/sanity_pan_fails.png。

1. every_frame：call_rate = 1、mean_iou = 1、miss_rate = 0（讀 runs.csv 全部影片 × fps）。
2. census_gate：d 很大（24，Hamming 最大就是 24，永遠不會失效）應等於 fixed_skip；d = 0 應接近每幀都跑。
3. 靜止畫面：census_gate 的 call_rate 應接近 1/N。
4. 人臉平移：失效點數應隨位移增加，並在預期的幀觸發重跑。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gate_sim.cache import build_cache, is_cached, load_cache  # noqa: E402
from gate_sim.census import census_codes, hamming, gradient_mag, select_points  # noqa: E402
from gate_sim.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from gate_sim.methods.census_gate import CensusMemo, run_census_gate  # noqa: E402
from gate_sim.methods.common import DiffMemo, make_seq, VERIFY  # noqa: E402
from gate_sim.methods.simple import run_fixed_skip  # noqa: E402
from gate_sim.metrics import compute_metrics, ref_new_face_events  # noqa: E402
from gate_sim.plots import SERIES, _style, INK, INK2  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402


def seq_for(cfg, ds, name):
    meta, gray, boxes = load_cache(cfg, ds, name)
    ign = cfg["datasets"][ds].get("diff_ignore_rects", []) or []
    return make_seq(cfg, ds, name, "orig", meta["fps"], np.arange(meta["n_frames"]), gray, boxes,
                    meta["det_input_bytes"], ign)


def ok(b):
    return "✅ 通過" if b else "❌ 不通過"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--mcd_videos", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    p = cfg["methods"]["census_gate"]
    mcfg = cfg["metrics"]
    out_dir = resolve_path(cfg["paths"]["results_dir"])
    lines = ["# 健全性檢查", "", "由 `scripts/sanity_checks.py` 產生。", ""]

    # 合成片段的快取
    syn = list_videos(cfg["datasets"]["synthetic"], PROJECT_ROOT)
    for v in syn:
        if not is_cached(cfg, "synthetic", v.name):
            build_cache(cfg, "synthetic", v)

    # ---- 1. every_frame
    lines += ["## 1. every_frame 應為 call_rate = 1、mean_iou = 1、miss_rate = 0", ""]
    runs_path = resolve_path(args.runs)
    if runs_path.exists():
        r = pd.read_csv(runs_path, usecols=["dataset", "video", "fps_label", "method", "call_rate", "mean_iou", "miss_rate"])
        e = r[r.method == "every_frame"]
        good = (np.isclose(e.call_rate, 1) & (np.isclose(e.mean_iou, 1) | e.mean_iou.isna()) & ((e.miss_rate == 0) | e.miss_rate.isna()))
        lines += [f"- 檢查 {len(e)} 列（影片 × fps）：call_rate 範圍 [{e.call_rate.min():.4f}, {e.call_rate.max():.4f}]，"
                  f"mean_iou 範圍 [{e.mean_iou.min():.4f}, {e.mean_iou.max():.4f}]，miss_rate 最大 {e.miss_rate.max():.4f}。",
                  f"- 結果：{ok(bool(good.all()))}（不符合的列數：{int((~good).sum())}）", ""]
    else:
        lines += [f"- 找不到 {runs_path}，略過。", ""]

    # ---- 2. d 的兩個極端
    mcd = list_videos(cfg["datasets"]["mcd_rppg"], PROJECT_ROOT)[: args.mcd_videos]
    lines += ["## 2. census_gate 在 d 很大時應等於 fixed_skip；d = 0 時應接近每幀都跑", "",
              f"MCD-rPPG 前 {len(mcd)} 支影片、原始幀率、K=20、r=0.5、band=2。d=24 時 Hamming 距離（最大 24）不可能 > d。", "",
              "| 影片 | N | fixed_skip call_rate | census d=24 call_rate | 相同? | fixed_skip mean_iou | census d=24 mean_iou | census d=0 call_rate | census d=0, r=0.3 | census d=0, r=0.05 | 每幀有 bit 變化的點比例（相對前一幀，平均） |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    all_same, d0_rates, d0_m1_rates = True, [], []
    for v in mcd:
        seq = seq_for(cfg, "mcd_rppg", v.name)
        ev = ref_new_face_events(seq, mcfg["hit_iou"])
        dm = DiffMemo(seq)
        cm = CensusMemo(seq, 2, p["min_dist"], 32, 59)
        for N in (10, 30, 60):
            fs = compute_metrics(seq, run_fixed_skip(seq, N), ev, mcfg)
            big = compute_metrics(seq, run_census_gate(seq, cm, dm, 20, 0.5, 24, N, p["N_empty"]), ev, mcfg)
            zero = compute_metrics(seq, run_census_gate(seq, cm, dm, 20, 0.5, 0, N, p["N_empty"]), ev, mcfg)
            zero3 = compute_metrics(seq, run_census_gate(seq, cm, dm, 20, 0.3, 0, N, p["N_empty"]), ev, mcfg)
            zero05 = compute_metrics(seq, run_census_gate(seq, cm, dm, 20, 0.05, 0, N, p["N_empty"]), ev, mcfg)
            if N == 10:
                # 每幀相對前一幀：用第 0 幀的框挑 20 點，看每幀有多少比例的點 census 碼有任何 bit 改變
                g0 = seq.gray[0]
                ys, xs = select_points(g0, seq.to_px(seq.ref_list[0][0]), 20, 2, p["min_dist"], gradient_mag(g0))
                codes = census_codes(seq.gray[: min(seq.T, 600)], ys, xs)
                chg = float((hamming(codes[1:], codes[:-1]) > 0).mean())
            # 參考答案在某些幀沒有臉時，census_gate 會改用 N_empty，和 fixed_skip 不同屬預期
            same = abs(fs["call_rate"] - big["call_rate"]) < 1e-9
            empty_frames = int((seq.ref_n == 0).sum())
            all_same &= same or empty_frames > 0
            d0_rates.append(zero["call_rate"])
            d0_m1_rates.append(zero05["call_rate"])
            lines.append(f"| {v.name} | {N} | {fs['call_rate']:.4f} | {big['call_rate']:.4f} | {'是' if same else f'否（{empty_frames} 幀無臉，走 N_empty）'} "
                         f"| {fs['mean_iou']:.4f} | {big['mean_iou']:.4f} | {zero['call_rate']:.4f} | {zero3['call_rate']:.4f} "
                         f"| {zero05['call_rate']:.4f} | {chg:.3f} |")
    lines += ["", f"- d=24 與 fixed_skip：{ok(all_same)}",
              f"- d=0（r=0.5）的 call_rate：最小 {min(d0_rates):.3f}、中位數 {np.median(d0_rates):.3f}"
              f"（{ok(min(d0_rates) > 0.8)}，判準：> 0.8，即「接近每幀都跑」）",
              f"- d=0、r=0.05（M=1，任何一點有任何 bit 變就重跑）的 call_rate：最小 {min(d0_m1_rates):.3f}"
              f"（{ok(min(d0_m1_rates) > 0.8)}）",
              "- 解讀：每幀約有 26%–64% 的點 census 碼和前一幀不同（雜訊、50Hz 閃爍條紋），所以 M=1 時幾乎每幀都重跑；"
              "但 M=ceil(0.5K) 需要過半的點同時變，靜態受試者大多數幀達不到。規格書「d=0 應接近每幀都跑」只在 M 很小時成立。", ""]

    # ---- 3. 靜止畫面
    lines += ["## 3. 靜止畫面：census_gate 的 call_rate 應接近 1/N", "",
              "| 片段 | N | 1/N | K=8,d=2 | K=8,d=4 | K=32,d=2 | K=32,d=4 |", "|---|---|---|---|---|---|---|"]
    static_ok = True
    for v in [s for s in syn if s.name.startswith("static")]:
        seq = seq_for(cfg, "synthetic", v.name)
        dm = DiffMemo(seq)
        cm = CensusMemo(seq, 2, p["min_dist"], 32, 59)
        for N in (10, 30, 60):
            cells = []
            for K, d in ((8, 2), (8, 4), (32, 2), (32, 4)):
                res = run_census_gate(seq, cm, dm, K, 0.5, d, N, p["N_empty"])
                cr = res.called.mean()
                expect = math.ceil(seq.T / N) / seq.T
                if v.name.startswith("static_s"):
                    static_ok &= abs(cr - expect) < 1e-9
                cells.append(f"{cr:.4f}")
            lines.append(f"| {v.name} | {N} | {1 / N:.4f} | " + " | ".join(cells) + " |")
    lines += ["", f"- 無雜訊靜止片段的 call_rate 等於 ceil(T/N)/T：{ok(static_ok)}。"
              "有雜訊（σ=2）的片段列在表中供參考。", ""]

    # ---- 4. 平移
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    lines += ["## 4. 人臉平移：失效點數應隨位移增加，並在預期的幀觸發重跑", "",
              f"片段整張畫面以每幀 {cfg.get('synthetic_gen', {}).get('pan_speed_px', 0.5)} px（原始 640 寬）水平平移，"
              "換算到 128 寬的 census 解析度約每幀 0.1 px。",
              "左圖：以第 0 幀為模板、不重建模板，K=32、band=2，各 d 的失效點數隨位移變化。",
              "「預期觸發幀」= 用這條離線曲線算出失效點數第一次 ≥ M 的幀；census_gate 實際觸發的幀應與它相同，"
              "且等速平移下之後每次重跑的間隔應大致固定。", "",
              "| 片段 | d | M | 預期觸發幀（離線曲線） | 實際第一次觸發幀 | 觸發時位移 (px @128) | 之後的重跑間隔（幀） | 一致? |",
              "|---|---|---|---|---|---|---|---|"]
    pan_ok = True
    dcolors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    for ax, v in zip(axes, [s for s in syn if s.name.startswith("pan")]):
        seq = seq_for(cfg, "synthetic", v.name)
        meta, _, _ = load_cache(cfg, "synthetic", v.name)
        px_per_frame = float(cfg.get("synthetic_gen", {}).get("pan_speed_px", 0.5)) * seq.W / meta["orig_size"][0]
        g0 = seq.gray[0]
        ys, xs = select_points(g0, seq.to_px(seq.ref_list[0][0]), 32, 2, p["min_dist"], gradient_mag(g0))
        ham = hamming(census_codes(seq.gray, ys, xs), census_codes(g0, ys, xs)[None])
        disp = np.arange(seq.T) * px_per_frame
        M = math.ceil(0.5 * len(ys))
        dm = DiffMemo(seq)
        cm = CensusMemo(seq, 2, p["min_dist"], 32, 59)
        prev_first = -1
        for (d, colr) in zip((0, 2, 4, 6, 8), dcolors):
            fails = (ham > d).sum(1)
            ax.plot(disp, fails, color=colr, lw=2, label=f"d={d}")
            hit = np.flatnonzero(fails >= M)
            expect = int(hit[0]) if len(hit) else None
            res = run_census_gate(seq, cm, dm, 32, 0.5, d, 60, p["N_empty"])
            trig = np.flatnonzero(res.called & (res.reason == VERIFY))
            first = int(trig[0]) if len(trig) else None
            gaps = np.diff(np.flatnonzero(res.called)).tolist()
            same = (expect == first) if expect is not None and expect < 60 else (first is None or first >= 60)
            mono = first is None or first >= prev_first
            prev_first = first if first is not None else 10**9
            pan_ok &= same and mono
            lines.append(f"| {v.name} | {d} | {M} | {expect} | {first} | "
                         f"{(first * px_per_frame if first is not None else float('nan')):.2f} | {gaps[:8]}{' …' if len(gaps) > 8 else ''} | "
                         f"{'是' if same and mono else '否'} |")
        ax.axhline(M, color=INK2, lw=1, ls="--")
        ax.text(disp[-1], M + 0.4, f"M = {M}", ha="right", va="bottom", color=INK2, fontsize=8)
        ax.set_title(v.name, loc="left")
        ax.set_xlabel("相對第 0 幀的位移（px，128 寬解析度）")
    axes[0].set_ylabel(f"失效點數（共 {len(ys)} 點）")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("平移片段：census 失效點數 vs 位移（模板固定為第 0 幀）", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out_dir / "sanity_pan_fails.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    lines += ["", f"- 實際觸發幀與離線曲線一致，且 d 越大觸發越晚：{ok(pan_ok)}", "",
              "![平移片段的失效點數](sanity_pan_fails.png)", ""]

    (out_dir / "SANITY.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
