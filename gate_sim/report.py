"""從 runs.csv 產生報告用的表格（results/report_tables.md）與失敗案例截圖（results/failures/）。

REPORT.md 的結論文字是人寫的；這裡只產生數字，避免手抄出錯。
用法：python -m gate_sim.report [--targets 0.95 0.96 0.97]
"""
from __future__ import annotations

import argparse
import json
import math

import cv2
import numpy as np
import pandas as pd

from .aggregate import (METHOD_LABEL, METHOD_ORDER, add_fixed_best, aggregate, min_callrate_at_iou, pareto_mask, read_runs,
                        single_fixed_policy)
from .cache import load_cache
from .census import census_codes, gradient_mag, hamming, select_points
from .config import PROJECT_ROOT, load_config, resolve_path
from .methods.census_gate import CensusMemo, run_census_gate
from .methods.common import DiffMemo, make_seq
from .metrics import _frame_match
from .video_io import list_videos

FPS_ORDER = ["orig", "15.0", "10.0", "15", "10"]
SUBJECT_REGEX: dict = {}   # 資料集 -> 從影片名取出受試者／分組的 regex（datasets.<ds>.subject_regex）
BASE = "fixed_skip"   # 比值與配對檢定的基準方法（--baseline 可改成 fixed_skip_E）


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def frontier(s: pd.DataFrame) -> pd.DataFrame:
    pm = pareto_mask(s.call_rate.to_numpy(), s.mean_iou.to_numpy())
    return s[pm].sort_values("call_rate")


def interp_callrate_at_iou(s: pd.DataFrame, target: float):
    """沿 Pareto 前緣在 (mean_iou, log call_rate) 上線性內插，求 mean_iou = target 所需的 call_rate。
    回傳 (call_rate, flag)；flag: "" 內插、"≤" 前緣最省的點就已達標、None 達不到。"""
    f = frontier(s)
    if f.empty or f.mean_iou.max() < target:
        return None, None
    i = int(np.argmax(f.mean_iou.to_numpy() >= target))
    if i == 0:
        return float(f.call_rate.iloc[0]), "≤"
    y0, y1 = f.mean_iou.iloc[i - 1], f.mean_iou.iloc[i]
    x0, x1 = np.log(f.call_rate.iloc[i - 1]), np.log(f.call_rate.iloc[i])
    w = (target - y0) / max(y1 - y0, 1e-12)
    return float(np.exp(x0 + w * (x1 - x0))), ""


def iso_iou_tables(agg, ds, targets):
    lines = [f"每格：上 = 沿該方法 Pareto 前緣內插出的 call_rate（括號為相對 {BASE} 的比值）；",
             "下 = 實際跑過、達標且 call_rate 最低的參數組合與其 call_rate。「≤」表示該方法最省的設定就已達標（無法再往下內插）。", ""]
    for fl in [f for f in FPS_ORDER if f in set(agg["fps_label"])]:
        a = agg[(agg.dataset == ds) & (agg.fps_label == fl)]
        if a.empty:
            continue
        ref = {t: interp_callrate_at_iou(a[a.method == BASE], t)[0] for t in targets}
        rows = []
        for m in METHOD_ORDER:
            s = a[a.method == m]
            if s.empty or m == "every_frame":
                continue
            row = {"方法": METHOD_LABEL[m]}
            for t in targets:
                cr, flag = interp_callrate_at_iou(s, t)
                b = min_callrate_at_iou(s, t)
                if cr is None:
                    row[f"IoU≥{t}"] = "達不到"
                    continue
                ratio = f"（×{cr / ref[t]:.2f}）" if ref[t] else ""
                row[f"IoU≥{t}"] = f"{flag}{cr:.4f}{ratio}<br><sub>{b.call_rate:.4f} @ {b.params}</sub>"
            rows.append(row)
        lines += [f"#### {ds}，fps = {fl}", "", md_table(pd.DataFrame(rows)), ""]
    return lines


def _lat_str(sub_agg, m, params):
    if sub_agg is None:
        return "–"
    e = sub_agg[(sub_agg.method == m) & (sub_agg.params == params) & (sub_agg.fps_label == "orig")]
    if not len(e):
        return "–"
    e = e.iloc[0]
    s = f"{fmt(e.new_face_latency_mean, 1)} / {fmt(e.new_face_latency_max, 0)}"
    return s + (f"（{int(e.n_new_uncaught)} 次沒抓到）" if e.n_new_uncaught else "")


def best_table(agg, ds, fl, target, entry_agg=None, second_agg=None):
    a = agg[(agg.dataset == ds) & (agg.fps_label == fl)]
    rows, picks = [], {}
    for m in METHOD_ORDER:
        s = a[a.method == m]
        b = min_callrate_at_iou(s, target) if m != "every_frame" else (s.iloc[0] if len(s) else None)
        if b is None:
            continue
        picks[m] = b
        rows.append({
            "方法": METHOD_LABEL[m], "參數": b.params, "call_rate": fmt(b.call_rate), "mean_iou": fmt(b.mean_iou),
            "miss_rate": fmt(b.miss_rate), "false_trigger_rate": fmt(b.false_trigger_rate, 3),
            "內容觸發占比": fmt(b.content_trigger_share, 3), "verify_bytes/幀": fmt(b.verify_bytes, 0),
            "總讀取 bytes/幀": fmt(b.bytes_per_frame, 0),
            "空畫面進臉延遲 平均/最大（幀）": _lat_str(entry_agg, m, b.params),
            "第二張臉進入延遲 平均/最大（幀）": _lat_str(second_agg, m, b.params),
        })
    return md_table(pd.DataFrame(rows)), picks


def paired_vs_fixed(runs, ds, fl, method, params, base=None):
    """逐影片配對比較：某方法的一組參數 vs 同一支影片上 fixed_skip 曲線在「相同 call_rate」的 mean_iou
    （fixed_skip 的 N 很密，在 log call_rate 上線性內插）。回傳 dict。"""
    from scipy.stats import wilcoxon

    r = runs[(runs.dataset == ds) & (runs.fps_label == fl)]
    c = r[(r.method == method) & (r.params == params)].set_index("video")
    f = r[r.method == (base or BASE)]
    d = []
    for v, row in c.iterrows():
        fv = f[f.video == v].dropna(subset=["mean_iou"]).sort_values("call_rate")   # 單一固定排程，依 N 由密到疏
        x, y = np.log(fv.call_rate.to_numpy()), fv.mean_iou.to_numpy()
        xc = np.log(row.call_rate)
        if xc < x[0] or xc > x[-1]:
            continue
        d.append(row.mean_iou - float(np.interp(xc, x, y)))
    d = np.array(d)
    if len(d) == 0:
        return None
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return {"n": len(d), "better": int((d > 0).sum()), "median": float(np.median(d)), "mean": float(d.mean()),
            "min": float(d.min()), "max": float(d.max()), "p": float(p)}


def cross_validated(runs, ds, fl, target, n_folds=2):
    """依受試者（影片名稱第一段）分 n_folds 折：在其餘折上挑「mean_iou ≥ target 下 call_rate 最低」的參數，
    在留出的那折上評估；各折的留出計數加總後算 call_rate / mean_iou。避免「參數多的方法在同一批資料上挑參數」的優勢。"""
    r = runs[(runs.dataset == ds) & (runs.fps_label == fl)].copy()
    rx = SUBJECT_REGEX.get(ds)
    r["subject"] = r.video.str.extract(rx)[0] if rx else r.video.str.split("_").str[0]
    subjects = sorted(r.subject.unique())
    fold_of = {sj: i % n_folds for i, sj in enumerate(subjects)}
    r["fold"] = r.subject.map(fold_of)
    rows = []
    for m in METHOD_ORDER:
        if m == "every_frame":
            continue
        held = []
        chosen = []
        for f in range(n_folds):
            tr = aggregate(r[(r.fold != f) & (r.method == m)])
            b = min_callrate_at_iou(tr, target)
            if b is None:
                held = None
                break
            chosen.append(b.params)
            te = r[(r.fold == f) & (r.method == m) & (r.params == b.params)]
            held.append(te)
        if held is None:
            rows.append({"方法": METHOD_LABEL[m], "各折挑到的參數": "訓練折達不到目標", "留出 call_rate": "–", "留出 mean_iou": "–",
                         "留出 miss_rate": "–"})
            continue
        h = aggregate(pd.concat(held).assign(params="cv"), by=["dataset", "fps_label", "method", "params"]).iloc[0]
        rows.append({"方法": METHOD_LABEL[m], "各折挑到的參數": "<br>".join(chosen), "留出 call_rate": fmt(h.call_rate),
                     "留出 mean_iou": fmt(h.mean_iou), "留出 miss_rate": fmt(h.miss_rate)})
    return md_table(pd.DataFrame(rows)), len(subjects)


def failure_cases(cfg, video_names, ds, fl, census_row, n_cases, out_dir):
    """用指定的 census 設定重跑每支影片，找輸出與參考框對不上（每幀分數 < 0.5）最久的片段。"""
    p = cfg["methods"]["census_gate"]
    K, r, d, N, band = int(census_row.K), float(census_row.r), int(census_row.d), int(census_row.N), int(census_row.band)
    vids = {v.name: v for v in list_videos(cfg["datasets"][ds], PROJECT_ROOT)}
    segs = []
    for name in sorted(video_names):
        meta, gray, boxes = load_cache(cfg, ds, name)
        seq = make_seq(cfg, ds, name, "orig", meta["fps"], np.arange(meta["n_frames"]), gray, boxes,
                       meta["det_input_bytes"], cfg["datasets"][ds].get("diff_ignore_rects", []) or [])
        cm = CensusMemo(seq, band, float(p["min_dist"]), K, N)
        res = run_census_gate(seq, cm, DiffMemo(seq), K, r, d, N, int(p["N_empty"]), "A")
        iou_sum, _ = _frame_match(res.out_pad, res.out_n, seq.ref_pad, seq.ref_n, 0.3, 0.5)
        den = np.maximum(res.out_n, seq.ref_n)
        score = np.where(den > 0, iou_sum / np.maximum(den, 1), 1.0)
        bad = score < 0.5
        t = 0
        while t < seq.T:
            if bad[t]:
                e = t
                while e + 1 < seq.T and bad[e + 1]:
                    e += 1
                kf = int(np.flatnonzero(res.called[: t + 1])[-1])
                segs.append({"video": name, "start": t, "end": e, "len": e - t + 1, "min_score": float(score[t : e + 1].min()),
                             "keyframe": kf, "kf_faces": int(seq.ref_n[kf]), "ref_faces": int(seq.ref_n[t]),
                             "out_faces": int(res.out_n[t])})
                t = e + 1
            else:
                t += 1
    seg_df = pd.DataFrame(segs)
    if seg_df.empty:
        return seg_df, []
    seg_df["類型"] = np.where(seg_df.kf_faces == 0, "關鍵幀偵測器漏框 → 等 N_empty",
                     np.where(seg_df.ref_faces == 0, "參考答案這幾幀漏框（輸出仍沿用框）",
                     np.where(seg_df.ref_faces > seg_df.out_faces, "參考答案多一張框（沿用的框少了臉）",
                     np.where(seg_df.out_faces > seg_df.ref_faces, "沿用的框比參考多（關鍵幀偵測器多框/誤框）",
                              "框位移/尺寸變化但沒觸發重跑"))))
    # 每支影片取最長的一段，再取整體最長的 n_cases 段
    top = seg_df.sort_values(["len", "min_score"], ascending=[False, True]).groupby("video").head(1).head(n_cases)
    shots = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, s in top.iterrows():
        meta, gray, boxes = load_cache(cfg, ds, s.video)
        src = vids[s.video]
        W0, H0 = meta["orig_size"]
        cw, ch = gray.shape[2], gray.shape[1]
        t_show = int(min(s.end, s.start + 2))
        kf = int(s.keyframe)
        frames = {}
        for i, fr in enumerate(src.iter_frames()):
            if i in (kf, t_show):
                frames[i] = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
            if i >= max(kf, t_show):
                break
        seq_boxes_kf, seq_boxes_t = boxes[kf], boxes[t_show]
        tiles = []
        for which, idx in (("keyframe", kf), ("failure", t_show)):
            img = frames[idx].copy()
            sx, sy = W0 / cw, H0 / ch
            for b in seq_boxes_kf:
                cv2.rectangle(img, (int(b[0] * W0), int(b[1] * H0)), (int(b[2] * W0), int(b[3] * H0)), (214, 120, 42), 2)  # 沿用的框：藍
            if which == "failure":
                for b in seq_boxes_t:
                    cv2.rectangle(img, (int(b[0] * W0), int(b[1] * H0)), (int(b[2] * W0), int(b[3] * H0)), (26, 175, 27), 2)  # 參考：綠
            for b in seq_boxes_kf:
                ys, xs = select_points(gray[kf], b * np.array([cw, ch, cw, ch]), K, band, float(p["min_dist"]), gradient_mag(gray[kf]))
                if len(ys) == 0:
                    continue
                hm = hamming(census_codes(gray[idx], ys, xs), census_codes(gray[kf], ys, xs))
                for y, x, h in zip(ys, xs, hm):
                    col = (72, 73, 227) if h > d else (255, 255, 255)
                    cv2.circle(img, (int((x + 0.5) * sx), int((y + 0.5) * sy)), 3, col, -1)
            cv2.putText(img, f"{s.video} frame {idx} ({which})", (8, H0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(img)
        fn = out_dir / f"{s.video}_f{int(s.start)}.jpg"
        cv2.imwrite(str(fn), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
        shots.append(fn.name)
    return top, shots


def cfg_datasets_subject(args):
    c = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    return {k: v["subject_regex"] for k, v in c["datasets"].items() if v.get("subject_regex")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--targets", nargs="*", type=float, default=None)
    ap.add_argument("--primary", type=float, default=None)
    ap.add_argument("--n_fail", type=int, default=6)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--dataset", default="mcd_rppg")
    ap.add_argument("--baseline", default="fixed_skip", help="比值與配對檢定的基準（fixed_skip 或 fixed_skip_E）")
    ap.add_argument("--vs", choices=["detector", "gt"], default="detector",
                    help="detector = 和每幀都跑的偵測器比；gt = 和人工標註比（資料集要有標註）")
    args = ap.parse_args(argv)
    global BASE
    BASE = args.baseline
    for k_, v_ in cfg_datasets_subject(args).items():
        SUBJECT_REGEX[k_] = v_
    ds = args.dataset
    DS = {"mcd_rppg": "MCD-rPPG", "vw300": "300-VW", "ami": "AMI 近拍鏡頭"}.get(ds, ds)
    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    rc = cfg.get("report", {})
    targets = args.targets or rc.get("iou_targets", [0.95, 0.96, 0.97, 0.98])
    primary = args.primary or rc.get("primary_iou", targets[0])
    out_dir = resolve_path(args.outdir or cfg["paths"]["results_dir"])
    if ds != "mcd_rppg":
        out_dir = out_dir / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_gt" if args.vs == "gt" else ""

    runs = read_runs(resolve_path(args.runs))
    if args.baseline == "fixed_best":
        runs = add_fixed_best(runs)
    runs["fps_label"] = runs["fps_label"].astype(str)
    if args.vs == "gt":
        # 把「和偵測器比」的欄位換成「和人工標註比」，下游所有表格就都改用標註當參考答案
        r = runs[(runs.dataset == ds) & (runs.method != "oracle")].copy()   # oracle 是對偵測器參考的上限，換參考後沒意義
        for a_, b_ in (("iou_sum", "iou_sum_gt"), ("n_iou_frames", "n_iou_frames_gt"), ("mean_iou", "mean_iou_gt"),
                       ("n_ref_faces", "n_gt_faces"), ("n_missed", "n_missed_gt"), ("miss_rate", "miss_rate_gt")):
            r[a_] = r[b_]
        runs = pd.concat([r, runs[runs.dataset != ds]], ignore_index=True)
    agg = aggregate(runs)
    entry = runs[(runs.dataset == "synthetic") & runs.video.str.match(r"^(enter|cutin)_")].copy()
    entry_agg = aggregate(entry) if len(entry) else None
    second = runs[(runs.dataset == "synthetic") & runs.video.str.match(r"^second_")].copy()
    second_agg = aggregate(second) if len(second) else None
    agg.to_csv(out_dir / f"summary_by_config{suffix}.csv", index=False)

    ref_note = "人工標註（換算成偵測器框慣例）" if args.vs == "gt" else "每幀都跑偵測器的結果"
    L = [f"# 報告用表格（自動產生）：{DS}，參考答案 = {ref_note}", "",
         f"來源：`{args.runs}`。彙總方式：各影片的計數加總後相除（幀加權）。", ""]

    # 資料概況
    mcd = runs[(runs.dataset == ds) & (runs.method == "every_frame")]
    L += ["## 資料概況", ""]
    for fl in [f for f in FPS_ORDER if f in set(mcd.fps_label)]:
        s = mcd[mcd.fps_label == fl]
        L.append(f"- {DS} fps={fl}：{s.video.nunique()} 支影片、{int(s.n_frames.sum())} 幀、參考答案的臉×幀 {int(s.n_ref_faces.sum())}、"
                 f"參考答案中臉軌跡在 t>0 新出現 {int(s.n_new_faces.sum())} 次")
    if entry_agg is not None and ds == "mcd_rppg":
        e = runs[(runs.dataset == "synthetic") & (runs.method == "every_frame")]
        L.append(f"- 合成片段：{e.video.nunique()} 段、{int(e.n_frames.sum())} 幀")
    L.append("")

    # 相同 mean_iou 下的 call_rate
    L += ["## 相同 mean_iou 下，各方法最低的 call_rate（括號內為達成的參數）", ""]
    L += iso_iou_tables(agg, ds, targets)

    # 主要目標下的最佳參數
    picks_all = {}
    for fl in [f for f in FPS_ORDER if f in set(agg[agg.dataset == ds].fps_label)]:
        tbl, picks = best_table(agg, ds, fl, primary, entry_agg if fl == "orig" else None,
                                second_agg if fl == "orig" else None)
        picks_all[fl] = picks
        L += [f"## 最佳參數：mean_iou ≥ {primary} 下 call_rate 最低的設定（{DS}，fps={fl}）", "", tbl, ""]

    # census Pareto 前緣
    a = agg[(agg.dataset == ds) & (agg.fps_label == "orig")]
    for m in ("census_gate", "census_gate_B"):
        s = a[a.method == m]
        pm = pareto_mask(s.call_rate.to_numpy(), s.mean_iou.to_numpy())
        f = s[pm].sort_values("call_rate")[["params", "call_rate", "mean_iou", "miss_rate", "false_trigger_rate", "content_trigger_share", "verify_bytes"]]
        f = f.round(4)
        L += [f"## {METHOD_LABEL[m]} 的 Pareto 前緣（{DS} 原始幀率）", "", md_table(f), ""]

    # 參數敏感度（census A，原始幀率）
    s = a[a.method == "census_gate"]
    L += ["## census_gate (A) 參數敏感度（原始幀率；其他參數全部平均）", ""]
    for col in ("N", "d", "K", "r", "band"):
        t = s.groupby(col)[["call_rate", "mean_iou", "miss_rate"]].mean().round(4).reset_index()
        L += [f"**{col}**", "", md_table(t), ""]

    # 交叉驗證
    for fl in [f for f in FPS_ORDER if f in picks_all]:
        tbl, n_subj = cross_validated(runs, ds, fl, primary)
        L += [f"## 2 折交叉驗證（依受試者／分組分折，{n_subj} 組；fps={fl}，目標 mean_iou ≥ {primary}）", "",
              "在一半受試者上挑參數，在另一半上評估，兩折的留出結果加總。", "", tbl, ""]

    # 逐影片配對比較（相同 call_rate 下的 mean_iou 差）
    L += [f"## 逐影片配對比較：相同 call_rate 下，mean_iou 比 {BASE} 高多少", "",
          f"各方法取「mean_iou ≥ {primary} 下 call_rate 最低」的那組參數；每支影片在自己的 {BASE} 曲線上內插出同一 call_rate 的 mean_iou 相減。",
          "p 值為 Wilcoxon signed-rank 檢定（雙尾）。", ""]
    rows = []
    for fl in [f for f in FPS_ORDER if f in picks_all]:
        for m, b in picks_all[fl].items():
            if m in (BASE, "every_frame", "oracle"):
                continue
            base_fl = BASE
            if BASE == "fixed_best":
                base_fl = single_fixed_policy(agg[(agg.dataset == ds) & (agg.fps_label == fl)], primary, interp_callrate_at_iou)
            if m == base_fl or m == "fixed_best":
                continue
            st = paired_vs_fixed(runs, ds, fl, m, b.params, base_fl)
            if st is None:
                continue
            rows.append({"fps": fl, "方法": METHOD_LABEL[m], "基準": METHOD_LABEL[base_fl], "參數": b.params, "影片數": st["n"],
                         "較好的影片": st["better"], "ΔIoU 中位數": f"{st['median']:+.4f}", "ΔIoU 平均": f"{st['mean']:+.4f}",
                         "ΔIoU 範圍": f"[{st['min']:+.4f}, {st['max']:+.4f}]", "p": f"{st['p']:.2g}"})
    L += [md_table(pd.DataFrame(rows)), ""]
    fparams = rc.get("failure_params")
    fa = agg[(agg.dataset == ds) & (agg.fps_label == "orig") & (agg.method == "census_gate")]
    if fparams and (fa.params == fparams).any():
        cp = fa[fa.params == fparams].iloc[0]
    else:
        cp = picks_all.get("orig", {}).get("census_gate")
    if cp is not None:
        # 失敗案例
        top, shots = failure_cases(cfg, runs[runs.dataset == ds].video.unique(), ds, "orig", cp,
                                   args.n_fail, out_dir / "failures")
        if len(top):
            t = top[["video", "start", "end", "len", "min_score", "keyframe", "類型"]].copy()
            t["截圖"] = [f"![](failures/{fn})" for fn in shots]
            L += [f"## 失敗案例（census_gate {cp.params}，{DS} 原始幀率；"
                  f"call_rate {cp.call_rate:.4f}、mean_iou {cp.mean_iou:.4f}、內容觸發占比 {cp.content_trigger_share:.2f}）", "",
                  "每支影片取「輸出與參考框對不上（每幀分數 < 0.5）」最長的一段，再取整體最長的幾段。幀號為原始影片幀號。",
                  "截圖左：關鍵幀與模板點；右：失敗幀。藍框 = 沿用的框，綠框 = 參考答案，紅點 = 失效點（Hamming > d），白點 = 正常點。", "",
                  md_table(t), ""]

    # 合成進場延遲
    for title, sub_agg in (("空畫面中有臉進入（enter_*、cutin_*）", entry_agg), ("已有一張臉時第二張臉進入（second_*）", second_agg)):
        if sub_agg is None or ds != "mcd_rppg":
            continue
        L += [f"## 合成片段 {title}：新臉延遲 vs call_rate 的前緣（30 fps）", "",
              "每個方法列出「call_rate 更高就能換到更低延遲」的參數組合（Pareto 前緣）。call_rate 在這些短片段上計算。", ""]
        rows = []
        for m in METHOD_ORDER:
            s = sub_agg[(sub_agg.method == m) & (sub_agg.fps_label == "orig")].dropna(subset=["new_face_latency_mean"])
            if s.empty:
                continue
            pm = pareto_mask(s.call_rate.to_numpy(), -s.new_face_latency_mean.to_numpy())
            for _, r_ in s[pm].sort_values("call_rate").iterrows():
                rows.append({"方法": METHOD_LABEL[m], "參數": r_.params, "call_rate": fmt(r_.call_rate),
                             "延遲平均": fmt(r_.new_face_latency_mean, 1), "延遲最大": fmt(r_.new_face_latency_max, 0),
                             "沒抓到": int(r_.n_new_uncaught), "新臉事件數": int(r_.n_new_faces)})
        L += [md_table(pd.DataFrame(rows)), ""]

    suffix += "" if BASE == "fixed_skip" else f"_vs_{BASE}"
    (out_dir / f"report_tables{suffix}.md").write_text("\n".join(L), encoding="utf-8")
    key = {fl: {m: {"params": b.params, "call_rate": float(b.call_rate), "mean_iou": float(b.mean_iou)} for m, b in p.items()}
           for fl, p in picks_all.items()}
    (out_dir / f"report_key_numbers{suffix}.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_dir / f"report_tables{suffix}.md")


if __name__ == "__main__":
    main()
