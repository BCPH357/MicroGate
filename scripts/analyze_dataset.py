"""資料集診斷：這個資料集對 census gate 有沒有利？為什麼？

輸出 results/<ds>/ANALYSIS.md 與 results/<ds>/video_features.csv：
  1. 整體「省呼叫的空間」：在目標 mean_iou 下，oracle（偷看答案的上限）、census A/B、fixed_skip 的 call_rate。
     oracle / fixed_skip 越小，代表任何內容觸發的 gate 能贏 fixed_skip 的空間越大。
  2. 逐影片特徵（全部從快取的「每幀都跑偵測器」結果與 128x128 灰階算，不用人工標註）：
       face_w128      臉框寬（128 解析度上的 px，中位數）
       det_rate       有框的幀比例；multi_rate 兩張以上框的幀比例
       flicker_100    每 100 幀框數改變幾次（偵測器不穩定 / 有人進出）
       move_med       相鄰幀框的 1 - IoU（中位數，只算前後幀都剛好一個框）
       drift_1s       相隔 1 秒的框 1 - IoU（平均）
       still_share    相隔 1 秒 IoU ≥ 0.9 的幀比例（「臉幾乎沒動」的時間比例）
       burst_top10    最大 10% 的逐幀位移占全部位移的比例（越大 = 動作越集中在少數時刻）
       bg_change      框外（擴 25%）的 16x16 粗圖，相隔 1 秒的平均灰階差（鏡頭在動 / 背景在動）
       new_per_min    參考答案中每分鐘新出現的臉軌跡數
  3. 逐影片優勢：
       d_iou_census   census A（整體挑的參數）在同一 call_rate 下比 fixed_skip 多的 mean_iou（逐影片內插）
       oracle_ratio   同一支影片上 oracle 與 fixed_skip 達到目標 mean_iou 所需 call_rate 的比值
     並列出優勢和特徵的 Spearman 相關，以及贏最多 / 輸最多的影片。

用法：python scripts/analyze_dataset.py --dataset vw300 --runs results/vw300/runs.csv [--target 0.95] [--fps orig]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_sim.aggregate import (METHOD_LABEL, add_fixed_best, aggregate, min_callrate_at_iou, pareto_mask, read_runs,  # noqa: E402
                                single_fixed_policy)
from gate_sim.boxes import iou_pairwise  # noqa: E402
from gate_sim.cache import load_cache  # noqa: E402
from gate_sim.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from gate_sim.metrics import ref_new_face_events  # noqa: E402
from gate_sim.methods.common import make_seq  # noqa: E402
from gate_sim.report import interp_callrate_at_iou, md_table  # noqa: E402


def video_features(cfg, ds, name):
    meta, gray, boxes = load_cache(cfg, ds, name)
    T, fps = meta["n_frames"], float(meta["fps"])
    n = np.array([len(b) for b in boxes])
    one = n == 1
    b1 = np.array([b[0] if len(b) == 1 else np.zeros(4, np.float32) for b in boxes], np.float64)
    W = gray.shape[2]
    w128 = np.concatenate([(b[:, 2] - b[:, 0]) * W for b in boxes if len(b)]) if n.any() else np.array([np.nan])
    both = one[1:] & one[:-1]
    move = 1 - iou_pairwise(b1[1:], b1[:-1])
    move = move[both]
    lag = max(1, int(round(fps)))
    both_l = one[lag:] & one[:-lag]
    drift = 1 - iou_pairwise(b1[lag:], b1[:-lag])
    drift = drift[both_l]
    # 逐幀位移（框中心位移 / 框寬）
    c = np.stack([(b1[:, 0] + b1[:, 2]) / 2, (b1[:, 1] + b1[:, 3]) / 2], 1)
    wd = np.maximum(b1[:, 2] - b1[:, 0], 1e-6)
    disp = np.linalg.norm(c[1:] - c[:-1], axis=1) / wd[:-1]
    disp = disp[both]
    if len(disp) > 10 and disp.sum() > 0:
        k = max(1, len(disp) // 10)
        burst = float(np.sort(disp)[-k:].sum() / disp.sum())
    else:
        burst = np.nan
    # 框外背景變化：16x16 粗圖，排除（擴 25% 的）參考框
    small = gray.reshape(T, 16, gray.shape[1] // 16, 16, gray.shape[2] // 16).mean((2, 4)) if gray.shape[1] % 16 == 0 \
        else None
    bg = np.nan
    if small is not None and T > lag:
        cy = (np.arange(16) + 0.5) / 16
        vals = []
        for t in range(lag, T, max(1, lag // 2)):
            m = np.ones((16, 16), bool)
            for bb in list(boxes[t]) + list(boxes[t - lag]):
                ex, ey = (bb[2] - bb[0]) * 0.25, (bb[3] - bb[1]) * 0.25
                m[np.ix_((cy >= bb[1] - ey) & (cy <= bb[3] + ey), (cy >= bb[0] - ex) & (cy <= bb[2] + ex))] = False
            if m.sum() >= 8:
                vals.append(np.abs(small[t] - small[t - lag])[m].mean())
        bg = float(np.mean(vals)) if vals else np.nan
    seq = make_seq(cfg, ds, name, "orig", fps, np.arange(T), gray, boxes, meta["det_input_bytes"])
    n_new = len(ref_new_face_events(seq, 0.5))
    return {
        "video": name, "frames": T, "fps": fps, "W": meta["orig_size"][0], "H": meta["orig_size"][1],
        "face_w128": float(np.nanmedian(w128)), "det_rate": float((n > 0).mean()), "multi_rate": float((n > 1).mean()),
        "flicker_100": float((np.diff(n) != 0).sum() / T * 100),
        "move_med": float(np.median(move)) if len(move) else np.nan,
        "drift_1s": float(np.mean(drift)) if len(drift) else np.nan,
        "still_share": float((drift <= 0.1).mean()) if len(drift) else np.nan,
        "burst_top10": burst, "bg_change": bg, "new_per_min": n_new / (T / fps / 60.0),
    }


BASE = "fixed_skip_E"


def per_video_interp(v_rows, target):
    """單支影片：沿 Pareto 前緣內插 mean_iou = target 所需 call_rate。"""
    cr, _ = interp_callrate_at_iou(v_rows, target)
    return cr


def _gt_section(r, df, target, fps, cols):
    """以人工標註為參考：整體比值 + 逐影片 ΔIoU（同 call_rate）與特徵的相關。"""
    g = r[r.method != "oracle"].copy()
    for a_, b_ in (("iou_sum", "iou_sum_gt"), ("n_iou_frames", "n_iou_frames_gt"), ("mean_iou", "mean_iou_gt"),
                   ("n_ref_faces", "n_gt_faces"), ("n_missed", "n_missed_gt"), ("miss_rate", "miss_rate_gt")):
        g[a_] = g[b_]
    a = aggregate(g)
    L = [f"## 5. 以人工標註為參考（fps={fps}，目標 mean_iou_gt ≥ {target}）", ""]
    ev = a[a.method == "every_frame"]
    if len(ev):
        L.append(f"每幀都跑偵測器對標註：mean_iou_gt = {ev.mean_iou.iloc[0]:.4f}、miss_rate_gt = {ev.miss_rate.iloc[0]:.4f}")
        L.append("")
    fx = interp_callrate_at_iou(a[a.method == BASE], target)[0]
    rows = []
    for m in dict.fromkeys(("census_gate", "census_gate_B", BASE, "fixed_skip", "fixed_skip_E", "kalman", "orb_ncc", "frame_diff")):
        cr, flag = interp_callrate_at_iou(a[a.method == m], target)
        rows.append({"方法": METHOD_LABEL[m], "達標所需 call_rate": "達不到" if cr is None else f"{flag}{cr:.4f}",
                     f"相對 {BASE}": f"×{cr / fx:.2f}" if (cr and fx) else "–"})
    L += [md_table(pd.DataFrame(rows)), ""]
    vbase = single_fixed_policy(a, target, interp_callrate_at_iou) if BASE == "fixed_best" else BASE
    out_rows = []
    for meth in ("census_gate", "census_gate_B"):
        pick = min_callrate_at_iou(a[a.method == meth], target)
        if pick is None:
            continue
        d = _paired_gt(g, meth, pick.params, vbase)
        if d.empty:
            continue
        from scipy.stats import wilcoxon

        p = wilcoxon(d.d_iou_gt).pvalue if (d.d_iou_gt != 0).any() else 1.0
        out_rows.append({"方法": METHOD_LABEL[meth], "參數": pick.params, "基準": METHOD_LABEL[vbase], "影片數": len(d),
                         "較好的影片": int((d.d_iou_gt > 0).sum()), "ΔIoU 中位數": f"{d.d_iou_gt.median():+.4f}", "p": f"{p:.2g}"})
        if meth == "census_gate":
            dA = d
    if out_rows:
        L += ["逐影片配對（同 call_rate 下 mean_iou_gt 的差；Wilcoxon 雙尾）：", "", md_table(pd.DataFrame(out_rows)), ""]
    if not out_rows or "dA" not in locals():
        return L
    dd = df.merge(dA, on="video")
    corr = [{"特徵": c_, "ρ vs d_iou_gt (census A)": f"{dd[c_].rank().corr(dd.d_iou_gt.rank()):+.2f}"} for c_ in cols if dd[c_].notna().sum() > 5]
    L += ["### 特徵和 d_iou_gt 的 Spearman 相關", "", md_table(pd.DataFrame(corr)), ""]
    return L


def _paired_gt(g, meth, params, vbase):
    d = []
    for v, rv in g.groupby("video"):
        fv = rv[rv.method == vbase].dropna(subset=["mean_iou"]).sort_values("call_rate")
        x, y = np.log(fv.call_rate.to_numpy()), fv.mean_iou.to_numpy()
        c = rv[(rv.method == meth) & (rv.params == params)]
        if len(c) and len(x) and x[0] <= np.log(c.call_rate.iloc[0]) <= x[-1] and not np.isnan(c.mean_iou.iloc[0]):
            d.append({"video": v, "d_iou_gt": float(c.mean_iou.iloc[0] - np.interp(np.log(c.call_rate.iloc[0]), x, y))})
    return pd.DataFrame(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--targets", nargs="*", type=float, default=None)
    ap.add_argument("--fps", default="orig")
    ap.add_argument("--label", default=None, help="資料集顯示名稱")
    ap.add_argument("--extra", default="", help="附加到報告最後的說明文字檔（可省略）")
    ap.add_argument("--baseline", default="fixed_best", help="比較基準（預設 fixed_best = fixed_skip 與 fixed_skip_E 的聯集）")
    ap.add_argument("--gt_target", type=float, default=None, help="有人工標註時：以標註為參考的目標 mean_iou")
    ap.add_argument("--groups", default="", help="影片分組的 json（{video: group}），會另外列出各組的整體比較")
    args = ap.parse_args()
    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    global BASE
    BASE = args.baseline
    ds = args.dataset
    label = args.label or ds
    out = resolve_path(cfg["paths"]["results_dir"]) / ds
    out.mkdir(parents=True, exist_ok=True)
    target = args.target or float(cfg["report"]["primary_iou"])
    targets = args.targets or cfg["report"]["iou_targets"]

    runs = read_runs(resolve_path(args.runs))
    if args.baseline == "fixed_best":
        runs = add_fixed_best(runs)
    runs["fps_label"] = runs["fps_label"].astype(str)
    runs = runs[runs.dataset == ds]
    agg = aggregate(runs)

    L = [f"# {label}：資料集診斷（自動產生）", "",
         f"來源：`{args.runs}`；參考答案 = 每幀都跑偵測器（第 5 節另用人工標註）。"
         "oracle = 偷看參考答案、用動態規劃挑關鍵幀（最小化 Σ(1-該幀分數) + λ×呼叫次數），"
         "不是可實作的方法；對所有「非關鍵幀沿用上次框」的方法，它是同呼叫數下的最佳解，"
         f"用來量「任何觸發規則最多能比 {BASE} 省多少」。", ""]

    # 1. 整體省呼叫空間
    L += ["## 1. 相同 mean_iou 下所需 call_rate（整體，幀加權）", "",
          f"比值 = 該方法 / {BASE}。oracle 的比值越小，這個資料集留給 gate 的空間越大。", ""]
    rows = []
    for fl in [f for f in ["orig", "15.0", "10.0"] if f in set(agg.fps_label)]:
        a = agg[agg.fps_label == fl]
        for t in targets:
            fx = interp_callrate_at_iou(a[a.method == BASE], t)[0]
            row = {"fps": fl, "目標 mean_iou": t, METHOD_LABEL.get(BASE, BASE): "–" if fx is None else f"{fx:.4f}"}
            for m0 in ("fixed_skip", "fixed_skip_E"):
                f0 = interp_callrate_at_iou(a[a.method == m0], t)[0]
                if m0 != BASE:
                    row[METHOD_LABEL[m0]] = "–" if f0 is None else f"{f0:.4f}"
            for m in ("oracle", "census_gate", "census_gate_B", "kalman", "orb_ncc", "frame_diff"):
                cr, flag = interp_callrate_at_iou(a[a.method == m], t)
                if cr is None:
                    row[METHOD_LABEL[m]] = "達不到"
                else:
                    row[METHOD_LABEL[m]] = f"{flag}{cr:.4f}" + (f"（×{cr / fx:.2f}）" if fx else "")
            rows.append(row)
    L += [md_table(pd.DataFrame(rows)), ""]

    # 2. 逐影片特徵
    vids = sorted(runs.video.unique())
    feats = pd.DataFrame([video_features(cfg, ds, v) for v in vids])

    # 3. 逐影片優勢
    r = runs[runs.fps_label == args.fps]
    a = agg[agg.fps_label == args.fps]
    pick = min_callrate_at_iou(a[a.method == "census_gate"], target)
    pickB = min_callrate_at_iou(a[a.method == "census_gate_B"], target)
    adv = []
    vbase = single_fixed_policy(a, target, interp_callrate_at_iou) if BASE == "fixed_best" else BASE
    for v in vids:
        rv = r[r.video == v]
        fv = rv[rv.method == vbase].dropna(subset=["mean_iou"]).sort_values("call_rate")
        x, y = np.log(fv.call_rate.to_numpy()), fv.mean_iou.to_numpy()
        row = {"video": v}
        for key, p in (("d_iou_census", pick), ("d_iou_census_B", pickB)):
            if p is None:
                row[key] = np.nan
                continue
            c = rv[(rv.method == p.method) & (rv.params == p.params)]
            if len(c) and x[0] <= np.log(c.call_rate.iloc[0]) <= x[-1]:
                row[key] = float(c.mean_iou.iloc[0] - np.interp(np.log(c.call_rate.iloc[0]), x, y))
            else:
                row[key] = np.nan
        fx = per_video_interp(rv[rv.method == vbase], target)
        oc = per_video_interp(rv[rv.method == "oracle"], target)
        cc = per_video_interp(rv[rv.method == "census_gate"], target)
        row["fixed_cr"] = fx
        row["oracle_ratio"] = oc / fx if (oc and fx) else np.nan
        row["census_best_ratio"] = cc / fx if (cc and fx) else np.nan   # 每支影片自己挑參數（樂觀）
        adv.append(row)
    adv = pd.DataFrame(adv)
    df = feats.merge(adv, on="video")
    df.to_csv(out / "video_features.csv", index=False)

    L += [f"## 2. 逐影片特徵（{len(df)} 支）", "",
          "全部從「每幀都跑偵測器」的結果與 128×128 灰階算。", ""]
    desc = df[["frames", "fps", "face_w128", "det_rate", "multi_rate", "flicker_100", "move_med", "drift_1s", "still_share",
               "burst_top10", "bg_change", "new_per_min"]].describe(percentiles=[0.1, 0.5, 0.9]).T
    desc = desc[["mean", "10%", "50%", "90%"]].round(3).reset_index().rename(columns={"index": "特徵"})
    L += [md_table(desc), ""]

    L += [f"## 3. 逐影片優勢（fps={args.fps}，目標 mean_iou ≥ {target}）", "",
          f"- census A 參數（整體挑）：`{pick.params if pick is not None else '–'}`；"
          f"census B：`{pickB.params if pickB is not None else '–'}`",
          f"- 逐影片的基準：{METHOD_LABEL[vbase]}（{BASE} 中在整體上較省的那一種；逐影片不讓基準各挑一種）",
          f"- d_iou_census = 同一 call_rate 下 census 比基準多的 mean_iou（> 0 = census 較好）",
          f"- oracle_ratio = oracle 達標所需 call_rate / 基準達標所需 call_rate（越小 = 這支影片越有空間）", ""]
    ok = df.dropna(subset=["d_iou_census"])
    L.append(f"census A 較好的影片：{int((ok.d_iou_census > 0).sum())} / {len(ok)}；"
             f"ΔIoU 中位數 {ok.d_iou_census.median():+.4f}；oracle_ratio 中位數 {df.oracle_ratio.median():.3f}")
    L.append("")
    cols = ["face_w128", "det_rate", "multi_rate", "flicker_100", "move_med", "drift_1s", "still_share", "burst_top10",
            "bg_change", "new_per_min"]
    corr = []
    for ccol in cols:
        rr = {"特徵": ccol}
        for tcol in ("d_iou_census", "d_iou_census_B", "oracle_ratio"):
            s = df[[ccol, tcol]].dropna()
            rr[f"ρ vs {tcol}"] = f"{s[ccol].rank().corr(s[tcol].rank()):+.2f}" if len(s) > 5 else "–"
        corr.append(rr)
    L += ["### 特徵和優勢的 Spearman 相關", "",
          "d_iou 的 ρ > 0：特徵越大 census 越佔優；oracle_ratio 的 ρ < 0：特徵越大省呼叫的空間越大。", "",
          md_table(pd.DataFrame(corr)), ""]
    show = ["video", "frames", "face_w128", "det_rate", "flicker_100", "move_med", "drift_1s", "still_share", "burst_top10",
            "bg_change", "new_per_min", "d_iou_census", "oracle_ratio", "census_best_ratio"]
    for title, d_ in (("census A 贏最多的 10 支", ok.sort_values("d_iou_census", ascending=False).head(10)),
                      ("census A 輸最多的 10 支", ok.sort_values("d_iou_census").head(10))):
        L += [f"### {title}", "", md_table(d_[show].round(3)), ""]
    if args.groups and Path(args.groups).exists():
        import json

        gmap = json.loads(Path(args.groups).read_text(encoding="utf-8"))
        df["group"] = df.video.map(gmap).fillna("other")
        df.to_csv(out / "video_features.csv", index=False)
        L += ["## 4. 分組比較", "", f"每組各自彙總（幀加權），在該組 {BASE} 曲線上內插。", ""]
        rows = []
        for gname, gv in df.groupby("group"):
            sub = aggregate(r[r.video.isin(gv.video)])
            fx = interp_callrate_at_iou(sub[sub.method == BASE], target)[0]
            row = {"組": gname, "影片數": len(gv), "臉寬中位數": f"{gv.face_w128.median():.1f}",
                   "still_share 中位數": f"{gv.still_share.median():.2f}", "drift_1s 中位數": f"{gv.drift_1s.median():.3f}",
                   BASE: "達不到" if fx is None else f"{fx:.4f}"}
            for m in ("oracle", "census_gate", "census_gate_B", "kalman"):
                cr, flag = interp_callrate_at_iou(sub[sub.method == m], target)
                row[METHOD_LABEL[m]] = "達不到" if cr is None else f"{flag}{cr:.4f}" + (f"（×{cr / fx:.2f}）" if fx else "")
            ok_ = gv.dropna(subset=["d_iou_census"])
            row["census 較好的影片"] = f"{int((ok_.d_iou_census > 0).sum())}/{len(ok_)}"
            rows.append(row)
        L += [md_table(pd.DataFrame(rows)), ""]
    if args.gt_target and "mean_iou_gt" in r.columns and r.mean_iou_gt.notna().any():
        L += _gt_section(r, df, args.gt_target, args.fps, cols)
    if args.extra and Path(args.extra).exists():
        L += [Path(args.extra).read_text(encoding="utf-8")]
    (out / "ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", out / "ANALYSIS.md")


if __name__ == "__main__":
    main()
