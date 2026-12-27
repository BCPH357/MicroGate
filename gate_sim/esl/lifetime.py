"""框壽命模型（2026-12-28 使用者要求的 PC 分析；不上板，不動現有結果與論文表格）。

定義（使用者 2026-12-28 定案，照建議）：
  過期    第 t 幀沿用第 s 幀的偵測框，用主實驗的評估（gate_sim.esl.evaluate.frame_counts：IoU 0.5、最小框寬 16 px、
          不評估區域規則都相同）得到 FP + FN > 0。參考答案沒臉、輸出也沒框的幀 = 沒過期；人工標註無效的幀計數全為 0 = 沒過期。
  壽命 L(s)  從第 s 幀的偵測結果開始沿用，第一個過期的偏移 k（k = 0 是第 s 幀本身）；偏移 0–29 都沒過期 → L = 30（截斷）。
          偵測器參考時第 0 幀一定沒過期（L ≥ 1）；人工標註參考時 L 可以是 0。
  起點    分布、F1_pred 只用後面有完整 30 幀的起點（s ≤ T − 30），所有 P 用同一組起點。
  預測    F1_pred(P) = 1 − mean_s[(P − min(L(s), P)) / P]。
  實際    fixed_skip(N = P)：呼叫幀 0, P, 2P, …；F1 = 所有影片 TP/FP/FN 加總後算（和主實驗相同）；全部影片合併、不分折。
          掃描裡已有的 P（每幀都跑 = P 1；fixed_skip 2–6、8、10、12、15、20、25、30）逐影片逐計數比對，必須相同。
  a_p     F1 ≥ 目標的最大 P（1–30）。實際 = 那個 P 的實際呼叫率；預測 = 1 / P*。
  目標    偵測器參考 0.90／0.95／0.98；人工標註參考 = 每幀都跑的 F1（全部影片）減 0.01／0.02／0.05。
  事後最佳
    公式版   a_or = F* / E[min(L, 30)]。
    模擬版   框一過期就呼叫、最多隔 30 幀：在呼叫幀 s，下一次呼叫 = s + max(L(s), 1)（影片結尾截斷）。人工標註參考時用人工標註判斷過期。
    容許版   每段 1–30 幀，最小化「呼叫次數 + λ × 過期幀數」（動態規劃，整個資料集共用 λ 格點）。
             主值：實際 F1 ≥ F* 的最少呼叫；字面版：過期幀 ≤ (1 − F*) × 總幀數的最少呼叫。λ 格點上的拉格朗日解。

用法：
  python -m gate_sim.esl.lifetime $C run        # 逐影片（run_isolated），中間檔在 cache/lifetime/<results 名>/
  python -m gate_sim.esl.lifetime $C summary    # 合併 → results/esl_w16/lifetime/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, resolve_path
from .analyze import esl_out
from .folds import assign_folds

R = 30
DATASETS = ("ami", "vw300")
LAMS = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 481)])
DET_TARGETS = (0.90, 0.95, 0.98)
GT_DROPS = (0.01, 0.02, 0.05)


def out_dir(cfg) -> Path:
    return esl_out(cfg) / "lifetime"


def part_dir(cfg) -> Path:
    return resolve_path(cfg["paths"]["cache_dir"]) / "lifetime" / resolve_path(cfg["paths"]["results_dir"]).name


# ---------------- 純函式（tests/test_esl.py 驗證） ----------------
def hold_counts(dp, dn, ref, T, ev, R=R):
    """C[k, s] = 第 s+k 幀沿用第 s 幀偵測框的 (tp, fp, fn)；s+k ≥ T 的位置為 0。"""
    from .evaluate import frame_counts

    C = np.zeros((R, T, 3), np.int16)
    for k in range(min(R, T)):
        s = np.arange(T - k)
        C[k, : T - k] = frame_counts(dp[s], dn[s], ref, s + k, **ev)[:, :3]
    return C


def expired_matrix(C, T):
    """E[k, s] = 過期（FP + FN > 0）；s+k ≥ T 為 False。"""
    E = (C[..., 1] + C[..., 2]) > 0
    k = np.arange(C.shape[0])[:, None]
    s = np.arange(T)[None, :]
    return E & (s + k < T)


def lifetimes(E, T, R=R):
    """每個起點 s 的 L(s)：第一個過期的偏移；沒有 → min(R, T − s)。回傳 (L [T], full [T] = 後面有完整 R 幀)。"""
    any_ = E.any(0)
    first = np.argmax(E, 0)
    rem = np.minimum(R, T - np.arange(T))
    L = np.where(any_, first, rem)
    return L, (np.arange(T) <= T - R)


def segment_counts(CS, starts, d):
    """CS = C 沿 k 的累積和；回傳每段（起點 starts、長度 d）的計數 [n, 3]。"""
    return CS[d - 1, starts]


def periodic(CS, T, P):
    """fixed_skip(P)：回傳 (計數 [3], 呼叫次數)。"""
    c = np.arange(0, T, P)
    d = np.minimum(P, T - c)
    return segment_counts(CS, c, d).sum(0), len(c)


def expire_calls(L, T):
    """框一過期就呼叫、最多隔 R 幀：呼叫幀序列。"""
    out, s = [], 0
    while s < T:
        out.append(s)
        s += max(int(L[s]), 1)
    return np.array(out, np.int64)


def dp_frontier(X, CS, T, lams, R=R):
    """容許版：每個 λ 的最少「呼叫 + λ × 過期幀」路徑。X = 過期沿 k 的累積和 [R, T]。
    回傳 calls [nl]、expired [nl]、counts [nl, 3]。同分時選較長的段（呼叫較少）。"""
    nl = len(lams)
    best = np.zeros((T + 1, nl))
    choice = np.zeros((T, nl), np.int16)
    lam = np.asarray(lams, float)[None, :]
    ar = np.arange(nl)
    Xf = X.astype(np.float64)
    for s in range(T - 1, -1, -1):
        dm = min(R, T - s)
        cand = 1.0 + Xf[:dm, s, None] * lam + best[s + 1: s + dm + 1]
        d = dm - cand[::-1].argmin(0)
        choice[s] = d
        best[s] = cand[d - 1, ar]
    pos = np.zeros(nl, np.int64)
    calls = np.zeros(nl, np.int64)
    exp_ = np.zeros(nl, np.int64)
    cnt = np.zeros((nl, 3), np.int64)
    act = np.flatnonzero(pos < T)
    while act.size:
        p = pos[act]
        d = choice[p, act].astype(np.int64)
        calls[act] += 1
        exp_[act] += X[d - 1, p]
        cnt[act] += CS[d - 1, p]
        pos[act] = p + d
        act = act[pos[act] < T]
    return calls, exp_, cnt


def f1(c):
    tp, fp, fn = (float(x) for x in c)
    den = 2 * tp + fp + fn
    return 2 * tp / den if den > 0 else 1.0


# ---------------- 逐影片 ----------------
def job(args):
    cfg, ds, video = args
    t0 = time.time()
    from .data import load_video
    from .sweep import make_refs

    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    e = cfg["esl"]
    ev = dict(wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    T = v.T
    out = dict(T=T, refs=np.array(list(refs)), lams=LAMS)
    for name, ref in refs.items():
        C = hold_counts(v.seq.ref_pad, v.seq.ref_n, ref, T, ev)
        E = expired_matrix(C, T)
        X = np.cumsum(E, 0, dtype=np.int32)
        CS = np.cumsum(C, 0, dtype=np.int32)
        calls, ex, cnt = dp_frontier(X, CS, T, LAMS)
        w = ref.pad[..., 2] - ref.pad[..., 0]
        nface = ((np.arange(ref.pad.shape[1])[None, :] < ref.n[:, None]) & (w >= ev["wmin"])).sum(1)
        out.update({f"{name}_C": C, f"{name}_nface": nface.astype(np.int16), f"{name}_valid": ref.valid,
                    f"{name}_dp_calls": calls, f"{name}_dp_exp": ex, f"{name}_dp_cnt": cnt})
    p = part_dir(cfg) / ds / f"{video}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, p)
    return video, time.time() - t0


# ---------------- 合併 ----------------
def _sweep_check(cfg, ds, videos, per_video):
    """掃描裡已有的 P：逐影片比對 (tp, fp, fn, 呼叫次數)。回傳 [dict]。"""
    from .sweep import config_table, part_path

    tab = config_table(cfg)
    ids = {1: int(tab[tab.method == "every_frame"].cfg_id.iloc[0])}
    for _, r in tab[tab.method == "fixed_skip"].iterrows():
        if int(r.N) <= R:
            ids[int(r.N)] = int(r.cfg_id)
    out = []
    for ref in per_video[videos[0]]["refs"]:
        for P, cid in sorted(ids.items()):
            diff, n = 0.0, 0
            for vname in videos:
                pv = per_video[vname]
                if ref not in pv["refs"]:
                    continue
                with np.load(part_path(cfg, ds, vname, "main"), allow_pickle=False) as z:
                    cols = [str(c) for c in z["cols"]]
                    row = z["M"][list(z["cfg_id"]).index(cid)]
                want = np.array([row[cols.index(f"{ref}_{f}")] for f in ("tp", "fp", "fn")] + [row[cols.index("n_calls")]])
                got = np.append(pv["periodic"][ref][P][0], pv["periodic"][ref][P][1])
                diff = max(diff, float(np.abs(want - got).max()))
                n += 1
            out.append(dict(dataset=ds, ref=ref, P=P, cfg_id=cid, videos=n, max_abs_diff=diff))
    return out


def _boxcensus(cfg):
    h = pd.read_csv(esl_out(cfg) / "step2" / "heldout_all.csv")
    h = h[(h.method == "census_A") & (h.constraint == "cap30") & (h.set == "main")]
    return h


def summarize(cfg, datasets):
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    rows_sum, rows_hist, rows_per, rows_ap, rows_or, rows_front, checks = [], [], [], [], [], [], []
    bc = _boxcensus(cfg)
    for ds in datasets:
        videos = sorted(assign_folds(cfg, ds))
        per_video = {}
        acc = {}
        for vname in videos:
            with np.load(part_dir(cfg) / ds / f"{vname}.npz") as z:
                T = int(z["T"])
                refs = [str(r) for r in z["refs"]]
                pv = dict(T=T, refs=refs, periodic={})
                for ref in refs:
                    C = z[f"{ref}_C"].astype(np.int32)
                    E = expired_matrix(C, T)
                    CS = np.cumsum(C, 0)
                    X = np.cumsum(E, 0)
                    L, full = lifetimes(E, T)
                    a = acc.setdefault(ref, dict(L=[], frames=0, calls_or=0, cnt_or=np.zeros(3), exp_or=0, per={P: [np.zeros(3), 0, 0.0, 0]
                                                 for P in range(1, R + 1)}, Xfrac={P: [0.0, 0] for P in range(1, R + 1)},
                                                 nface=[], dp_calls=0, dp_exp=0, dp_cnt=0))
                    a["L"].append(L[full])
                    a["frames"] += T
                    nf = z[f"{ref}_nface"][z[f"{ref}_valid"]]
                    a["nface"].append(nf)
                    for P in range(1, R + 1):
                        c, n = periodic(CS, T, P)
                        pv["periodic"].setdefault(ref, {})[P] = (c, n)
                        st = np.arange(0, T, P)
                        exp_fixed = int(X[np.minimum(P, T - st) - 1, st].sum())
                        a["per"][P][0] += c
                        a["per"][P][1] += n
                        a["per"][P][2] += exp_fixed
                        sf = np.flatnonzero(full)
                        a["Xfrac"][P][0] += float((X[P - 1, sf] / P).sum())
                        a["Xfrac"][P][1] += len(sf)
                    oc = expire_calls(L, T)
                    d = np.append(oc[1:], T) - oc
                    a["calls_or"] += len(oc)
                    a["cnt_or"] += segment_counts(CS, oc, d).sum(0)
                    a["exp_or"] += int(X[d - 1, oc].sum())
                    a["dp_calls"] = a["dp_calls"] + z[f"{ref}_dp_calls"]
                    a["dp_exp"] = a["dp_exp"] + z[f"{ref}_dp_exp"]
                    a["dp_cnt"] = a["dp_cnt"] + z[f"{ref}_dp_cnt"]
                per_video[vname] = pv
        checks += _sweep_check(cfg, ds, videos, per_video)
        for ref, a in acc.items():
            L = np.concatenate(a["L"]).astype(float)
            nf = np.concatenate(a["nface"])
            F = a["frames"]
            mL = float(L.mean())
            q = np.percentile(L, [5, 10, 25, 50])
            rows_sum.append(dict(dataset=ds, ref=ref, videos=len(videos), frames=F, starts=len(L), EminL30=mL, median=q[3], p5=q[0], p10=q[1],
                                 p25=q[2], cv=float(L.std() / mL), frac_trunc30=float((L >= R).mean()), frac_L0=float((L == 0).mean()),
                                 eval_frames=len(nf), frac_empty=float((nf == 0).mean()), frac_single=float((nf == 1).mean()),
                                 frac_multi=float((nf >= 2).mean()), mean_faces=float(nf.mean())))
            h = np.bincount(L.astype(int), minlength=R + 1)
            for Lv, n in enumerate(h):
                rows_hist.append(dict(dataset=ds, ref=ref, L=Lv, count=int(n), frac=n / len(L), cdf=h[: Lv + 1].sum() / len(L)))
            f1_act = {}
            for P in range(1, R + 1):
                c, n, ex, _ = a["per"][P]
                pred = 1.0 - float(np.mean((P - np.minimum(L, P)) / P))
                g = 1.0 - a["Xfrac"][P][0] / a["Xfrac"][P][1]
                f1_act[P] = f1(c)
                rows_per.append(dict(dataset=ds, ref=ref, P=P, f1_pred=pred, f1_actual=f1_act[P], err=pred - f1_act[P],
                                     good_frac_allstarts=g, good_frac_fixed=1.0 - ex / F, call_rate=n / F, n_calls=n,
                                     tp=int(c[0]), fp=int(c[1]), fn=int(c[2])))
            pred_tab = {r["P"]: r["f1_pred"] for r in rows_per if r["dataset"] == ds and r["ref"] == ref}
            if ref == "det":
                tg = [("det", t, t) for t in DET_TARGETS]
            else:
                tg = [("gt_drop", dr, f1_act[1] - dr) for dr in GT_DROPS]
            dpc, dpe, dpn = a["dp_calls"], a["dp_exp"], a["dp_cnt"]
            dp_f1 = np.array([f1(x) for x in dpn])
            for i, lam in enumerate(LAMS):
                rows_front.append(dict(dataset=ds, ref=ref, lam=lam, call_rate=dpc[i] / F, expired_frac=dpe[i] / F, f1=dp_f1[i]))
            for kind, t, Fs in tg:
                Pa = max([P for P in range(1, R + 1) if f1_act[P] >= Fs], default=None)
                Pp = max([P for P in range(1, R + 1) if pred_tab[P] >= Fs], default=None)
                rows_ap.append(dict(dataset=ds, ref=ref, target_kind=kind, target=t, F_star=Fs, P_actual=Pa,
                                    a_actual=(a["per"][Pa][1] / F if Pa else np.nan), f1_at_P_actual=(f1_act[Pa] if Pa else np.nan),
                                    P_pred=Pp, a_pred=(1.0 / Pp if Pp else np.nan),
                                    f1_actual_at_P_pred=(f1_act[Pp] if Pp else np.nan)))
                ok1 = np.flatnonzero(dp_f1 >= Fs)
                i1 = ok1[np.argmin(dpc[ok1])] if ok1.size else None
                ok2 = np.flatnonzero(dpe <= (1.0 - Fs) * F)
                i2 = ok2[np.argmin(dpc[ok2])] if ok2.size else None
                b = bc[(bc.dataset == ds) & (bc.ref == ref) & (bc.target_kind == kind) & ((bc.target - t).abs() < 1e-9)]
                rows_or.append(dict(dataset=ds, ref=ref, target_kind=kind, target=t, F_star=Fs,
                                    a_formula=Fs / mL,
                                    a_sim_expire=a["calls_or"] / F, f1_sim_expire=f1(a["cnt_or"]), expfrac_sim_expire=a["exp_or"] / F,
                                    a_tol=(dpc[i1] / F if i1 is not None else np.nan), f1_tol=(dp_f1[i1] if i1 is not None else np.nan),
                                    expfrac_tol=(dpe[i1] / F if i1 is not None else np.nan), lam_tol=(LAMS[i1] if i1 is not None else np.nan),
                                    a_tol_literal=(dpc[i2] / F if i2 is not None else np.nan),
                                    f1_tol_literal=(dp_f1[i2] if i2 is not None else np.nan),
                                    expfrac_tol_literal=(dpe[i2] / F if i2 is not None else np.nan),
                                    a_fixed=(a["per"][Pa][1] / F if Pa else np.nan),
                                    a_boxcensus=(float(b.ho_call_rate.iloc[0]) if len(b) else np.nan),
                                    f1_boxcensus=(float(b.ho_f1.iloc[0]) if len(b) else np.nan)))
    S, H, Pt, AP, OR, FR, CK = (pd.DataFrame(x) for x in (rows_sum, rows_hist, rows_per, rows_ap, rows_or, rows_front, checks))
    S.to_csv(od / "lifetime_summary.csv", index=False)
    H.to_csv(od / "lifetime_hist.csv", index=False)
    Pt.to_csv(od / "periodic_pred.csv", index=False)
    AP.to_csv(od / "ap_compare.csv", index=False)
    OR.to_csv(od / "oracle.csv", index=False)
    FR.to_csv(od / "oracle_frontier.csv", index=False)
    CK.to_csv(od / "sweep_check.csv", index=False)
    (od / "checks.json").write_text(json.dumps(dict(sweep_check_max_abs_diff=float(CK.max_abs_diff.max()), rows=len(CK),
                                                    lams=len(LAMS)), indent=1), encoding="utf-8")
    write_md(od, S, Pt, AP, OR, CK)
    print(f"wrote {od}", flush=True)


def _f(x, n=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def write_md(od, S, Pt, AP, OR, CK):
    lab = {("ami", "det"): "AMI（偵測器參考）", ("vw300", "det"): "300-VW（偵測器參考）", ("vw300", "gt"): "300-VW（人工標註參考）"}
    L = ["# 框壽命模型（PC 分析，2026-12-28）", "",
         "由 `python -m gate_sim.esl.lifetime ... summary` 產生；定義見 `gate_sim/esl/lifetime.py` 開頭。全部影片合併、不分折；"
         "BoxCensus（census A）的呼叫率是主表的留出值（2 折、加限制，`step2/heldout_all.csv`）。", "",
         f"檢查：掃描裡已有的 P（每幀都跑、fixed_skip ≤ 30）逐影片比對 TP／FP／FN／呼叫次數，最大差 = {CK.max_abs_diff.max():g}（{len(CK)} 列）。", "",
         "## 1. 壽命分布", "",
         "| 資料集 | 起點數 | E[min(L,30)] | 中位數 | P5 | P10 | P25 | 變異係數 | 截斷在 30 | L = 0 | 空畫面幀 | 單臉幀 | 多臉幀 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {lab[(r.dataset, r.ref)]} | {r.starts:,} | {r.EminL30:.2f} | {r.median:g} | {r.p5:g} | {r.p10:g} | {r.p25:g} | {r.cv:.3f} | "
                 f"{r.frac_trunc30:.1%} | {r.frac_L0:.2%} | {r.frac_empty:.1%} | {r.frac_single:.1%} | {r.frac_multi:.2%} |")
    L += ["", "空畫面／單臉／多臉幀：參考答案中 ≥ 16 px 的臉數，分母是有評估的幀。直方圖：`lifetime_hist.csv`。", "",
          "## 2. 定期偵測：預測 F1 和實際 F1", "",
          "預測 = 1 − mean[(P − min(L,P))/P]（所有起點，假設第一次過期之後都過期）；"
          "「好幀比例（所有起點）」= 照實際逐幀過期算、不假設之後都過期；「好幀比例（fixed）」= fixed P 實際呼叫序列的非過期幀比例。", ""]
    for (ds, ref), g in Pt.groupby(["dataset", "ref"], sort=False):
        L += [f"### {lab[(ds, ref)]}", "", "| P | 預測 F1 | 實際 F1 | 誤差 | 好幀比例（所有起點） | 好幀比例（fixed） |", "|---|---|---|---|---|---|"]
        for r in g.itertuples():
            L.append(f"| {r.P} | {r.f1_pred:.4f} | {r.f1_actual:.4f} | {r.err:+.4f} | {r.good_frac_allstarts:.4f} | {r.good_frac_fixed:.4f} |")
        L.append("")
    L += ["## 3. a_p：預測和實際", "", "| 資料集 | 目標 | F* | 實際 P* | 實際 a_p | 預測 P* | 預測 a_p | 預測 P* 下的實際 F1 |", "|---|---|---|---|---|---|---|---|"]
    for r in AP.itertuples():
        tl = f"{r.target:.2f}" if r.target_kind == "det" else f"−{r.target:.2f}"
        L.append(f"| {lab[(r.dataset, r.ref)]} | {tl} | {r.F_star:.4f} | {r.P_actual} | {_f(r.a_actual, 4)} | {r.P_pred} | {_f(r.a_pred, 4)} | "
                 f"{_f(r.f1_actual_at_P_pred, 4)} |")
    L += ["", "## 4. 事後最佳閘門和 BoxCensus", "",
          "公式版 = F* / E[min(L,30)]；模擬版 = 框一過期就呼叫、最多隔 30 幀（和目標無關）；容許版 = 動態規劃，實際 F1 ≥ F* 的最少呼叫"
          "（字面版：過期幀 ≤ (1 − F*) × 總幀數）。", "",
          "| 資料集 | 目標 | F* | fixed a_p | 公式版 | 模擬版（F1） | 容許版（F1、過期比例） | 容許字面版（F1） | BoxCensus（留出 F1） |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in OR.itertuples():
        tl = f"{r.target:.2f}" if r.target_kind == "det" else f"−{r.target:.2f}"
        L.append(f"| {lab[(r.dataset, r.ref)]} | {tl} | {r.F_star:.4f} | {_f(r.a_fixed, 4)} | {r.a_formula:.4f} | {r.a_sim_expire:.4f}（{r.f1_sim_expire:.4f}） | "
                 f"{_f(r.a_tol, 4)}（{_f(r.f1_tol, 4)}、{_f(r.expfrac_tol, 4)}） | {_f(r.a_tol_literal, 4)}（{_f(r.f1_tol_literal, 4)}） | "
                 f"{_f(r.a_boxcensus, 4)}（{_f(r.f1_boxcensus, 4)}） |")
    L += ["", "檔案：`lifetime_summary.csv`、`lifetime_hist.csv`、`periodic_pred.csv`、`ap_compare.csv`、`oracle.csv`、`oracle_frontier.csv`（容許版的 λ 格點）、"
          "`sweep_check.csv`、`checks.json`。"]
    (od / "LIFETIME.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--videos", nargs="*", default=None, help="只跑這些影片（測試用）")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "summary":
        summarize(cfg, args.datasets)
        return 0
    jobs, names, sizes = [], [], []
    for ds in args.datasets:
        for vname in sorted(assign_folds(cfg, ds)):
            if args.videos and vname not in args.videos:
                continue
            if (part_dir(cfg) / ds / f"{vname}.npz").exists():
                continue
            m = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds / vname / "meta.json"
            jobs.append((cfg, ds, vname))
            names.append(f"{ds}/{vname}")
            sizes.append(json.loads(m.read_text(encoding="utf-8"))["n_frames"])
    order = np.argsort(sizes)[::-1] if jobs else []
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from ..run import run_isolated

    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  lifetime {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        part_dir(cfg).mkdir(parents=True, exist_ok=True)
        run_isolated(job, jobs, args.workers, done, part_dir(cfg) / "_tmp", names=names)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
