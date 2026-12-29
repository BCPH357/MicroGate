"""V1：用現有結果重算論文要用的幾個數字（2026-12-30 使用者要求；PC 分析，只用現有結果，不重跑掃描、不改已有的結果檔，
輸出新檔 results/esl_w16/v1/）。

1. H 表（偵測器為參考的 4 個目標：F1 0.95／0.98 × AMI／300-VW）：H = 實測好幀比例 ÷ 留出呼叫率。
   好幀 = 沒有 FP、也沒有 FN 的幀，好幀比例 = 好幀 ÷ 全部幀（和 V3 的 F 同一個定義）。
   BoxCensus、16×16 差分、Statues、VIGIL：取 V3 的 v3_runs.csv（參數 = 主表各折挑到的那組；VIGIL 3 個 seed 各自算 H 再平均）。
   fixed：主表 fixed 各折的設定，呼叫序列照 paper.fixed_calls；好幀由框壽命快取（cache/lifetime/<results 名>/<ds>/<video>.npz
   的 C[k, s] = 第 s+k 幀沿用第 s 幀偵測框的 TP／FP／FN）直接數。完美閘門 = E[min(X, 30)]（lifetime_summary.csv）。
   檢查：fixed 的留出呼叫率、F1 = 主表；同一套「快取數好幀」用在 V4b 已存的 m = 1 呼叫序列（= 主表 BoxCensus、差分）上，
   好幀比例、呼叫率 = V3。
2. 記帳表（F1 ≥ 0.95 的 7 個目標 × 主表每個方法，以一次偵測 D 為單位）：
   多餘呼叫 a − a_or（a_or = 框壽命分析的動態規劃「容許版」：最多隔 30 幀、實際 F1 ≥ 目標的最少呼叫，oracle.csv 的 a_tol）、
   每幀閘門價錢 γ̄ = gate_ms ÷ D、V = a_p − a_or、每幀成本 = ms ÷ D；恆等式 每幀成本 − a_p = (a − a_or) + γ̄ − V 的殘差。
3. R 的影響（每幀都看的全畫面閘門：差分、Statues、VIGIL；9 個目標）：推論 1 的排除在 R > 1/(a_p − γ̄) 時失效；
   a_p − γ̄ ≤ 0 → 任何 R 都排除。
4. 適用範圍（9 個目標）：BoxCensus 和定期偵測打平的偵測時間 D* = 每幀閘門時間 ÷ (a_p − a_BoxCensus)（ms）。

用法（$C = -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml）：
  python -m gate_sim.esl.v1_numbers $C run
"""
from __future__ import annotations

import argparse
import re
import sys

import numpy as np
import pandas as pd

from ..config import load_config
from . import n6cost
from . import v4_stride as V4
from . import v4b
from .analyze import esl_out
from .folds import assign_folds
from .lifetime import expired_matrix
from .v4c_window import calls_fixed, lifetime_dir

R = 30
DATASETS = ("ami", "vw300")
H_METHODS = ("fixed_best", "census_A", "frame_diff_T", "statues_T", "vigil_adapt")
FULLFRAME = ("frame_diff_T", "statues_T", "vigil_adapt")
TRACK_NOTE = "會更新框：基準和框不動的事後最佳 a_or 不一樣，只當記帳用（使用者 2026-12-30 決定加註）"
OPUS_H = {("ami", 0.95): dict(fixed_best=15.2, census_A=22.2, frame_diff_T=19.6, vigil_adapt=15.2, perfect=26.9)}
LABEL = {"every_frame": "每幀都跑", "fixed_best": "fixed", "frame_diff_T": "16×16 差分", "statues_T": "Statues", "kalman": "kalman",
         "orb_ncc": "ORB", "census_A": "BoxCensus", "vigil_adapt": "VIGIL", "perfect": "完美閘門"}


def parse_fixed(desc):
    m = re.match(r"(fixed_skip_E|fixed_skip)\(N=(\d+)(?:, Ne=(\d+))?\)", str(desc))
    meth, N, Ne = m.group(1), int(m.group(2)), m.group(3)
    return N, (int(Ne) if meth == "fixed_skip_E" else N)


def good_and_counts(C, X, calls, T):
    """C [R, T, 3]、X = expired 沿偏移的累積和 [R, T]；回傳 (好幀, tp, fp, fn, 呼叫次數)。"""
    d = np.diff(np.append(calls, T))
    assert d.max() <= C.shape[0]
    CS_rows = np.cumsum(C, 0)
    c = CS_rows[d - 1, calls].sum(0)
    good = int((d - X[d - 1, calls]).sum())
    return np.array([good, c[0], c[1], c[2], len(calls)], np.int64)


def load_lifetime(cfg, ds, v):
    from .data import load_video

    dn = np.asarray(load_video(cfg, ds, v, need_gt=False).seq.ref_n, np.int64)
    with np.load(lifetime_dir(cfg) / ds / f"{v}.npz") as z:
        T = int(z["T"])
        C = z["det_C"].astype(np.int64)
    X = np.cumsum(expired_matrix(C, T), 0)
    return dn, T, C, X


def run(cfg):
    od = esl_out(cfg) / "v1"
    od.mkdir(parents=True, exist_ok=True)
    PM = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    V3R = pd.read_csv(esl_out(cfg) / "v3" / "v3_runs.csv")
    OR = pd.read_csv(esl_out(cfg) / "lifetime" / "oracle.csv")
    LS = pd.read_csv(esl_out(cfg) / "lifetime" / "lifetime_summary.csv")
    checks, H_rows = [], []
    det_targets = (0.95, 0.98)
    for ds in DATASETS:
        folds = assign_folds(cfg, ds)
        videos = sorted(folds)
        fold = np.array([folds[v] for v in videos])
        LT = {v: load_lifetime(cfg, ds, v) for v in videos}
        # ---- 檢查「快取數好幀」：V4b 已存的 m = 1 呼叫序列（主表 BoxCensus、差分）
        vd = V4.VD(cfg, ds)
        assert vd.videos == videos and (vd.fold == fold).all()
        S = v4b.select_all(cfg, vd)
        for tv in det_targets:
            for meth in ("census_A", "frame_diff_T"):
                pk = v4b.pick(S, ("det", "det", tv, meth), 1)
                tot = np.zeros(5, np.int64)
                Tsum = 0
                for iv, v in enumerate(videos):
                    m_, ci = pk[int(fold[iv])]
                    with np.load(v4b.cache_v4b(cfg) / "calls" / ds / f"{v}.npz") as z:
                        T = int(z["T"])
                        calls = np.flatnonzero(np.unpackbits(z[f"{meth}_m1_c{ci}"])[:T])
                    dn, T2, C, X = LT[v]
                    assert T2 == T
                    tot += good_and_counts(C, X, calls, T)
                    Tsum += T
                v3 = V3R[(V3R.dataset == ds) & (V3R.run == f"{meth}@{tv:g}")].iloc[0]
                dF, dA = tot[0] / Tsum - v3.F_good, tot[4] / Tsum - v3.call_rate
                checks.append(dict(ds=ds, check=f"快取數好幀 = V3（{meth} @ {tv:g}，V4b 的 m = 1 呼叫序列）",
                                   value=f"好幀比例差 {dF:.2e}，呼叫率差 {dA:.2e}", ok=abs(dF) < 1e-12 and abs(dA) < 1e-12))
        # ---- fixed 的好幀比例（主表各折的設定）
        for tv in det_targets:
            fx = PM[(PM.dataset == ds) & (PM.ref == "det") & np.isclose(PM.target, tv) & (PM.method == "fixed_best")].iloc[0]
            cfgs = {0: parse_fixed(fx.desc_f0), 1: parse_fixed(fx.desc_f1)}
            tot = np.zeros(5, np.int64)
            Tsum = 0
            for iv, v in enumerate(videos):
                dn, T, C, X = LT[v]
                N, Ne = cfgs[int(fold[iv])]
                tot += good_and_counts(C, X, calls_fixed(dn, T, N, Ne), T)
                Tsum += T
            a = tot[4] / Tsum
            f1 = 2 * tot[1] / (2 * tot[1] + tot[2] + tot[3])
            checks.append(dict(ds=ds, check=f"fixed @ {tv:g} 的呼叫率、F1 = 主表", value=f"差 {a - fx.call_rate:.2e}、{f1 - fx.f1:.2e}",
                               ok=abs(a - fx.call_rate) < 1e-12 and abs(f1 - fx.f1) < 1e-12))
            H_rows.append(dict(dataset=ds, target=tv, method="fixed_best", seed="", call_rate=a, F_good=tot[0] / Tsum, f1=f1))
        for tv in det_targets:
            for meth in ("census_A", "frame_diff_T", "statues_T", "vigil_adapt"):
                for _, r in V3R[(V3R.dataset == ds) & (V3R.method == meth) & np.isclose(V3R.target, tv)].iterrows():
                    H_rows.append(dict(dataset=ds, target=tv, method=meth, seed="" if pd.isna(r.seed) else int(r.seed),
                                       call_rate=r.call_rate, F_good=r.F_good, f1=r.f1))
                    pm = PM[(PM.dataset == ds) & (PM.ref == "det") & np.isclose(PM.target, tv) & (PM.method == meth)].iloc[0]
                    if meth != "vigil_adapt":
                        checks.append(dict(ds=ds, check=f"V3 {meth} @ {tv:g} 的呼叫率、F1 = 主表",
                                           value=f"差 {r.call_rate - pm.call_rate:.2e}、{r.f1 - pm.f1:.2e}",
                                           ok=abs(r.call_rate - pm.call_rate) < 1e-12 and abs(r.f1 - pm.f1) < 1e-12))
                if meth == "vigil_adapt":
                    s3 = V3R[(V3R.dataset == ds) & (V3R.method == meth) & np.isclose(V3R.target, tv)]
                    pm = PM[(PM.dataset == ds) & (PM.ref == "det") & np.isclose(PM.target, tv) & (PM.method == meth)].iloc[0]
                    checks.append(dict(ds=ds, check=f"V3 VIGIL @ {tv:g} 的 3 個 seed 平均呼叫率、F1 = 主表",
                                       value=f"差 {s3.call_rate.mean() - pm.call_rate:.2e}、{s3.f1.mean() - pm.f1:.2e}",
                                       ok=len(s3) == 3 and abs(s3.call_rate.mean() - pm.call_rate) < 1e-9 and abs(s3.f1.mean() - pm.f1) < 1e-9))
        for tv in det_targets:
            H_rows.append(dict(dataset=ds, target=tv, method="perfect", seed="",
                               call_rate=np.nan, F_good=np.nan, f1=np.nan,
                               H_direct=float(LS[(LS.dataset == ds) & (LS.ref == "det")].EminL30.iloc[0])))
    HR = pd.DataFrame(H_rows)
    HR["H"] = np.where(HR.method == "perfect", HR.get("H_direct"), HR.F_good / HR.call_rate)
    # 表：每個方法一列（VIGIL：H 各 seed 算再平均；呼叫率、好幀比例也列平均）
    agg = HR.groupby(["dataset", "target", "method"], sort=False).agg(call_rate=("call_rate", "mean"), F_good=("F_good", "mean"),
                                                                       f1=("f1", "mean"), H=("H", "mean"), H_sd=("H", "std"),
                                                                       n_seed=("H", "size")).reset_index()
    agg["H_ratio_of_means"] = agg.F_good / agg.call_rate
    agg["H_target_over_a"] = agg.target / agg.call_rate          # Opus 反推的算法（目標 F1 ÷ 呼叫率）對照
    agg["opus"] = [OPUS_H.get((r.dataset, r.target), {}).get(r.method, np.nan) for _, r in agg.iterrows()]
    agg.to_csv(od / "v1_H.csv", index=False)
    HR.to_csv(od / "v1_H_seeds.csv", index=False)

    # ---- 記帳表、R、D*
    L_rows, R_rows, D_rows = [], [], []
    for _, fx in PM[PM.method == "fixed_best"].iterrows():
        ds, ref, kind, tv = fx.dataset, fx.ref, fx.target_kind, fx.target
        D = n6cost.unit_costs(ds)["det"] / 1e3                     # ms
        a_p = float(fx.call_rate)
        o = OR[(OR.dataset == ds) & (OR.ref == ref) & (OR.target_kind == kind) & np.isclose(OR.target, tv)].iloc[0]
        a_or = float(o.a_tol)
        ge95 = kind == "gt_drop" or tv >= 0.95 - 1e-12
        sub = PM[(PM.dataset == ds) & (PM.ref == ref) & (PM.target_kind == kind) & np.isclose(PM.target, tv)]
        for _, r in sub.iterrows():
            a, gbar, cost = float(r.call_rate), float(r.gate_ms) / D, float(r.ms) / D
            V = a_p - a_or
            lhs, rhs = cost - a_p, (a - a_or) + gbar - V
            row = dict(dataset=ds, ref=ref, target_kind=kind, target=tv, method=r.method, D_ms=D, a=a, a_p=a_p, a_or=a_or,
                       excess=a - a_or, gamma_bar=gbar, V=V, cost=cost, cost_minus_ap=lhs, rhs=rhs, identity_resid=lhs - rhs,
                       det_resid=float(r.det_ms) / D - a, ms_split_resid=float(r.ms) - float(r.gate_ms) - float(r.det_ms),
                       beats_fixed=bool(cost < a_p - 1e-12), f1=float(r.f1), f1_ge_095=ge95,
                       note=TRACK_NOTE if r.method in ("kalman", "orb_ncc") else "")
            if ge95:
                L_rows.append(row)
            if r.method in FULLFRAME:
                gap = a_p - gbar
                thr = 1.0 / gap if gap > 0 else np.inf
                R_rows.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tv, method=r.method, a_p=a_p, gamma_bar=gbar,
                                   ap_minus_gamma=gap, R_threshold=thr,
                                   first_R_fail=(int(np.floor(thr)) + 1) if np.isfinite(thr) else None,
                                   excluded_at_R30=bool(R <= thr), beats_fixed=bool(cost < a_p - 1e-12), a=a))
            if r.method == "census_A":
                gap = a_p - a
                Dstar = float(r.gate_ms) / gap if gap > 0 else np.inf
                D_rows.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tv, a_p=a_p, a_census=a, gate_ms=float(r.gate_ms),
                                   ap_minus_a=gap, Dstar_ms=Dstar, D_n6_ms=D, D_over_Dstar=D / Dstar if np.isfinite(Dstar) else 0.0,
                                   census_beats_fixed=bool(r.ms < fx.ms - 1e-12), f1_ge_095=ge95))
    LT_ = pd.DataFrame(L_rows)
    RT = pd.DataFrame(R_rows)
    DT = pd.DataFrame(D_rows)
    LT_.to_csv(od / "v1_ledger.csv", index=False)
    RT.to_csv(od / "v1_R.csv", index=False)
    DT.to_csv(od / "v1_Dstar.csv", index=False)
    checks.append(dict(ds="all", check="記帳表恆等式殘差（每幀成本 − a_p 對 (a − a_or) + γ̄ − V）",
                       value=f"最大 {LT_.identity_resid.abs().max():.2e}", ok=LT_.identity_resid.abs().max() < 1e-9))
    checks.append(dict(ds="all", check="主表 ms = det_ms + gate_ms", value=f"最大差 {LT_.ms_split_resid.abs().max():.2e} ms",
                       ok=LT_.ms_split_resid.abs().max() < 1e-9))
    checks.append(dict(ds="all", check="主表 det_ms ÷ D = 呼叫率", value=f"最大差 {LT_.det_resid.abs().max():.2e}",
                       ok=LT_.det_resid.abs().max() < 1e-9))
    checks.append(dict(ds="all", check="R = 30 時被排除的全畫面閘門沒有贏 fixed",
                       value=f"{int((RT.excluded_at_R30 & RT.beats_fixed).sum())} 格", ok=not (RT.excluded_at_R30 & RT.beats_fixed).any()))
    checks.append(dict(ds="all", check="D* < N6 的 D ⇔ BoxCensus 贏 fixed",
                       value=f"不一致 {int(((DT.D_n6_ms > DT.Dstar_ms) != DT.census_beats_fixed).sum())} 格",
                       ok=((DT.D_n6_ms > DT.Dstar_ms) == DT.census_beats_fixed).all()))
    CK = pd.DataFrame(checks)
    CK.to_csv(od / "v1_checks.csv", index=False)
    return agg, LT_, RT, DT, CK


def report(agg, LT_, RT, DT, CK):
    pd.set_option("display.width", 250)
    print("== 檢查 ==", len(CK), "項，未通過", int((~CK.ok).sum()))
    print(CK.to_string(index=False))
    print("== H ==")
    print(agg[["dataset", "target", "method", "call_rate", "F_good", "H", "H_sd", "H_ratio_of_means", "H_target_over_a", "opus"]].round(4).to_string(index=False))
    print("== 記帳 ==")
    print(LT_[["dataset", "ref", "target", "method", "a", "a_or", "excess", "gamma_bar", "V", "cost", "cost_minus_ap", "identity_resid", "beats_fixed"]].round(4).to_string(index=False))
    print("== R ==")
    print(RT.round(4).to_string(index=False))
    print("== D* ==")
    print(DT.round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["run"])
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    report(*run(cfg))


if __name__ == "__main__":
    main()
