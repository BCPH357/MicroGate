"""V4c：新版推論 6 的窗口 γ ÷ (a_p − 1/R) < m ≤ P* 核對（2026-12-30 使用者要求；PC 分析，只用現有結果，
不重跑掃描、不改任何已有的結果檔，只新增 results/esl_w16/v4/v4c_window.csv）。

P*（每一折 = 主表的折號：折 f 的設定在另一半「訓練折」挑，套到折 f 留出）：
  訓練折上 F1 ≥ 目標的最大週期。
  主值    主掃描 fixed 的網格、和主表 fixed 同一族：fixed_skip_E(N, Ne = 30)，N ∈ 網格 ∪ {1 = 每幀都跑}。
  對照    主掃描的 fixed_skip（純定期，有臉沒臉都每 N 幀）；
          1–30 每個整數：框壽命分析的快取 cache/lifetime/<results 名>/<ds>/<video>.npz（逐起點、逐偏移的
          TP／FP／FN，C[k, s]）直接加總出 fixed_skip(P) 和 fixed_skip_E(N, Ne = 30) 的計數；偵測框數 dn 取自
          偵測器快取（data.load_video）。網格上的點逐影片和主掃描比對，必須相同。
V4 的上緣：v4b.select_all（= v4_stride.cmd_summary 的挑法）每個 m、每折的設定；留出數字取 v4_by_m.csv。
三個數字：γ = 每看一次的價錢 ÷ 一次偵測 = n6cost.unit_costs 的 diff ÷ det；a_p = 主表 fixed 的呼叫率；R = 30。
  窗口用兩折中較小的 P*（主值）；「贏定期偵測」= 該 m 兩折都有達標設定，且留出每幀時間 < 主表 fixed。

用法（$C = -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml）：
  python -m gate_sim.esl.v4c_window $C run
"""
from __future__ import annotations

import argparse
import re
import sys
import time

import numpy as np
import pandas as pd

from ..config import load_config, resolve_path
from . import v4_stride as V4
from . import v4b
from .analyze import Data, esl_out, target_value, targets

R = 30
NE_MAIN = 30
F1_GE = 0.95          # 「F1 ≥ 0.95」的 7 個目標：偵測器 0.95／0.98 × 2 個資料集＋人工標註 −0.01／−0.02／−0.05


def lifetime_dir(cfg):
    return resolve_path(cfg["paths"]["cache_dir"]) / "lifetime" / resolve_path(cfg["paths"]["results_dir"]).name


def calls_fixed(dn, T, N, Ne):
    """fixed_skip_E(N, Ne) 的呼叫幀（和 engine.nxt_fixed_E、paper.fixed_calls 相同）；Ne = N 就是 fixed_skip(N)。"""
    out, k = [], 0
    while k < T:
        out.append(k)
        k += N if dn[k] > 0 else Ne
    return np.asarray(out, np.int64)


def seq_counts(CS, calls, T):
    """CS = C 沿偏移的累積和 [R, T, 3]；呼叫幀 calls → (計數 [3], 呼叫次數)。"""
    d = np.diff(np.append(calls, T))
    assert d.max() <= CS.shape[0]
    return CS[d - 1, calls].sum(0).astype(np.int64), len(calls)


def integer_counts(cfg, ds, videos):
    """{(ref, kind, P): [V, 4] = tp, fp, fn, n_calls}；kind = 'skip'（純定期）或 'E30'（有臉每 P、沒臉每 30）。"""
    from .data import load_video

    out = {}
    for iv, v in enumerate(videos):
        dn = np.asarray(load_video(cfg, ds, v, need_gt=False).seq.ref_n, np.int64)
        with np.load(lifetime_dir(cfg) / ds / f"{v}.npz") as z:
            T = int(z["T"])
            refs = [str(r) for r in z["refs"]]
            Cs = {r: np.cumsum(z[f"{r}_C"].astype(np.int64), 0) for r in refs}
        assert len(dn) == T
        for P in range(1, R + 1):
            for kind, Ne in (("skip", P), ("E30", NE_MAIN)):
                calls = calls_fixed(dn, T, P, Ne)
                for r in refs:
                    c, n = seq_counts(Cs[r], calls, T)
                    out.setdefault((r, kind, P), np.zeros((len(videos), 4), np.int64))[iv] = np.append(c, n)
    return out


def f1_of(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * tp / (2 * tp + fp + fn)


def fixed_N(desc):
    m = re.search(r"N=(\d+)", str(desc))
    return int(m.group(1)) if m else (1 if "every" in str(desc) else None)


def run(cfg):
    t0 = time.time()
    od = esl_out(cfg) / "v4"
    PM = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    BM = pd.read_csv(od / "v4_by_m.csv")
    rows, checks = [], []
    for ds in V4.DATASETS:
        d = Data(cfg, ds, with_v2=False)
        tab = d.rows()
        ci = d.cols.index
        sk = tab[(tab.method == "fixed_skip") & (tab.N <= R)]
        e30 = tab[(tab.method == "fixed_skip_E") & (tab.N <= R) & (tab.Ne == NE_MAIN)]
        ean = tab[(tab.method == "fixed_skip_E") & (tab.N <= R) & (tab.Ne <= R)]
        grid_N = sorted(int(x) for x in sk.N)
        checks.append(dict(ds=ds, check="主掃描 fixed_skip 的 N（≤ 30）", value=" ".join(map(str, grid_N)),
                           ok=grid_N != list(range(2, R + 1))))
        missing = sorted(set(range(1, R + 1)) - set(grid_N) - {1})
        checks.append(dict(ds=ds, check="1–30 缺的週期（每幀都跑 = 1）", value=" ".join(map(str, missing)), ok=True))

        # ---- 1–30 每個整數（框壽命快取）＋ 網格點逐影片比對主掃描
        IC = integer_counts(cfg, ds, d.videos)
        for ref in d.refs:
            # 每幀都跑（cfg 0）= fixed_skip(1)；fixed_skip_E(1, 30) 沒臉時每 30 幀，不是每幀都跑，不配對
            pairs = [(0, ("skip", 1))]
            pairs += [(int(r.cfg_id), ("skip", int(r.N))) for _, r in sk.iterrows()]
            pairs += [(int(r.cfg_id), ("E30", int(r.N))) for _, r in e30.iterrows()]
            ids = [p[0] for p in pairs]
            PV = d.per_video(ids)                                    # [V, n, cols]
            mx = 0
            for j, (cid, (kind, P)) in enumerate(pairs):
                sw = PV[:, j][:, [ci(f"{ref}_tp"), ci(f"{ref}_fp"), ci(f"{ref}_fn"), ci("n_calls")]]
                dj = float(np.abs(sw - IC[(ref, kind, P)]).max())
                if dj:
                    print(f"  比對不同：{ds} {ref} cfg {cid} {kind} P={P} 最大差 {dj:g}", flush=True)
                mx = max(mx, dj)
            checks.append(dict(ds=ds, check=f"整數週期計數 = 主掃描（{ref}，{len(pairs)} 個網格點 × {len(d.videos)} 支影片）",
                               value=f"最大差 {mx:g}", ok=mx == 0))

        vd = V4.VD(cfg, ds)
        assert vd.videos == d.videos and (vd.fold == d.fold).all()
        S = v4b.select_all(cfg, vd)
        for ref in d.refs:
            for kind, val in targets(cfg, ref):
                tv = {f: target_value(d, ref, kind, val, 1 - f) for f in (0, 1)}
                key = (ref, kind, val)
                for meth in V4.METHODS:
                    tv4 = S[key + (meth,)]["tv"]
                    assert all(abs(tv4[f] - tv[f]) < 1e-12 for f in (0, 1))
                ps = {}
                for f in (0, 1):
                    tr = d.fold == 1 - f
                    St = d.S[1 - f]

                    def pmax(sub, ncol="N"):
                        if len(sub) == 0:
                            return None
                        f1 = f1_of(St[d.idx(sub.cfg_id.to_numpy())][:, [ci(f"{ref}_tp"), ci(f"{ref}_fp"), ci(f"{ref}_fn")]])
                        ok = np.nan_to_num(f1, nan=-1) >= tv[f] - 1e-12
                        return int(sub[ncol].to_numpy()[ok].max()) if ok.any() else None

                    every_ok = f1_of(St[d.idx([0])[0]][[ci(f"{ref}_tp"), ci(f"{ref}_fp"), ci(f"{ref}_fn")]]) >= tv[f] - 1e-12
                    base = 1 if every_ok else 0
                    ps[("grid_E30", f)] = max(base, pmax(e30) or 0)
                    ps[("grid_skip", f)] = max(base, pmax(sk) or 0)
                    ps[("grid_Eany", f)] = max(base, pmax(ean) or 0)
                    for kk in ("skip", "E30"):
                        okP = [P for P in range(1, R + 1) if f1_of(IC[(ref, kk, P)][tr, :3].sum(0)) >= tv[f] - 1e-12]
                        ps[(f"int_{kk}", f)] = max(okP) if okP else 0
                pm = PM[(PM.dataset == ds) & (PM.ref == ref) & (PM.target_kind == kind) & np.isclose(PM.target, val)]
                fx = pm[pm.method == "fixed_best"].iloc[0]
                a_p, fixed_ms = float(fx.call_rate), float(fx.ms)
                mainN = {0: fixed_N(fx.desc_f0), 1: fixed_N(fx.desc_f1)}
                gamma = vd.U["diff"] / vd.U["det"]
                lower = gamma / (a_p - 1.0 / R) if a_p - 1.0 / R > 1e-12 else np.inf   # a_p = 1/R：窗口不存在
                pmin = min(ps[("grid_E30", 0)], ps[("grid_E30", 1)])
                for m in V4.M_LIST:
                    r = dict(dataset=ds, ref=ref, target_kind=kind, target=val, m=m,
                             fixed_main_N_f0=mainN[0], fixed_main_N_f1=mainN[1])
                    for (nm, f), v in ps.items():
                        r[f"Pstar_{nm}_f{f}"] = v
                    r.update(Pstar_min=pmin, a_p=a_p, fixed_ms=fixed_ms, gamma_diff=gamma, lower_diff=lower,
                             in_window=bool(lower < m <= pmin))
                    for meth, tag in (("frame_diff_T", "diff"), ("census_A", "census")):
                        sel = S[key + (meth,)]["per_m"][m]
                        g = vd.G[meth]
                        for f in (0, 1):
                            s = sel.get(f)
                            r[f"{tag}_feas_f{f}"] = s is not None
                            r[f"{tag}_N_f{f}"] = int(g.N.iloc[s["ci"]]) if s else None
                            r[f"{tag}_desc_f{f}"] = V4._desc(g, s["ci"], m) if s else ""
                        b = BM[(BM.dataset == ds) & (BM.ref == ref) & (BM.target_kind == kind) & np.isclose(BM.target, val)
                               & (BM.method == meth) & (BM.m == m)]
                        both = r[f"{tag}_feas_f0"] and r[f"{tag}_feas_f1"]
                        checks.append(dict(ds=ds, check=f"{ref} {kind} {val:g} {meth} m={m}：兩折都有設定 ⇔ v4_by_m 有這列",
                                           value=f"{both}/{len(b)}", ok=both == (len(b) == 1)))
                        r[f"{tag}_both"] = both
                        for c in ("call_rate", "f1", "ms", "looks_per_frame"):
                            r[f"{tag}_{c}"] = float(b[c].iloc[0]) if len(b) else np.nan
                    r["diff_nolook_f0"] = r["diff_N_f0"] is not None and r["diff_N_f0"] <= m
                    r["diff_nolook_f1"] = r["diff_N_f1"] is not None and r["diff_N_f1"] <= m
                    r["diff_beats_fixed"] = bool(r["diff_both"] and r["diff_ms"] < fixed_ms)
                    cmp_ok = r["diff_both"] and r["census_both"]
                    r["both_comparable"] = bool(cmp_ok)
                    r["census_cheaper_than_diff"] = bool(cmp_ok and r["census_ms"] < r["diff_ms"])
                    r["census_saving_vs_diff"] = (1 - r["census_ms"] / r["diff_ms"]) if cmp_ok else np.nan
                    r["f1_ge_095"] = bool(kind == "gt_drop" or val >= F1_GE - 1e-12)
                    rows.append(r)
        print(f"[{ds}] done {time.time() - t0:.0f}s", flush=True)
    W = pd.DataFrame(rows)
    W.to_csv(od / "v4c_window.csv", index=False)
    CK = pd.DataFrame(checks)
    return W, CK


def report(W, CK):
    """印出結論要用的數字（寫進 docs/acceptance/v4c_window.md）。"""
    print("== 檢查 ==")
    bad = CK[~CK.ok]
    print(f"{len(CK)} 項，未通過 {len(bad)}")
    for _, c in CK[~CK.check.str.contains("v4_by_m")].iterrows():
        print(" ", c.ds, c.check, c.value, c.ok)
    if len(bad):
        print(bad.to_string(index=False))
    T = W.drop_duplicates(["dataset", "ref", "target_kind", "target"])
    cols = ["dataset", "ref", "target", "fixed_main_N_f0", "fixed_main_N_f1", "Pstar_grid_E30_f0", "Pstar_grid_E30_f1",
            "Pstar_grid_skip_f0", "Pstar_grid_skip_f1", "Pstar_grid_Eany_f0", "Pstar_grid_Eany_f1",
            "Pstar_int_E30_f0", "Pstar_int_E30_f1", "Pstar_int_skip_f0", "Pstar_int_skip_f1", "a_p", "gamma_diff", "lower_diff"]
    print("== P* ==")
    print(T[cols].to_string(index=False))
    print("== 上緣：m > P*（各折） ==")
    for _, g in W.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        k = g.iloc[0]
        line = []
        for f in (0, 1):
            P = k[f"Pstar_grid_E30_f{f}"]
            over = g[g.m > P]
            dN = [(int(r.m), r[f"diff_N_f{f}"], bool(r[f"diff_nolook_f{f}"])) for _, r in over.iterrows()]
            cf = [int(r.m) for _, r in over.iterrows() if r[f"census_feas_f{f}"]]
            line.append(f"f{f} P*={P}: diff(m,N,nolook)={dN} census_feasible_m>P*={cf}")
        mxd = g[g.diff_both].m.max()
        mxc = g[g.census_both].m.max()
        print(k.dataset, k.ref, k.target, "| max m both: diff", mxd, "census", mxc, "| Pmin", k.Pstar_min)
        print("   ", " ; ".join(line))
    G = W[W.f1_ge_095]
    inw, out = G[G.in_window], G[~G.in_window]
    print("== 70 格 ==", len(G))
    print(f"窗口內 {len(inw)} 格：差分兩折都有設定 {int(inw.diff_both.sum())}，贏 fixed {int(inw.diff_beats_fixed.sum())}")
    print(f"窗口外 {len(out)} 格：差分兩折都有設定 {int(out.diff_both.sum())}，贏 fixed {int(out.diff_beats_fixed.sum())}")
    print("  窗口外贏的格：", out[out.diff_beats_fixed][["dataset", "ref", "target", "m", "lower_diff", "Pstar_min", "diff_ms", "fixed_ms"]].to_string(index=False))
    print("  窗口內沒贏的格：", inw[~inw.diff_beats_fixed][["dataset", "ref", "target", "m", "diff_both", "diff_ms", "fixed_ms", "diff_f1"]].to_string(index=False))
    C = G[G.both_comparable]
    print(f"== 同 m 兩種閘門都能比：{len(C)} 格；BoxCensus 較便宜 {int(C.census_cheaper_than_diff.sum())}；"
          f"便宜 {C.census_saving_vs_diff.min():.1%}–{C.census_saving_vs_diff.max():.1%}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["run"])
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    W, CK = run(cfg)
    report(W, CK)


if __name__ == "__main__":
    main()
