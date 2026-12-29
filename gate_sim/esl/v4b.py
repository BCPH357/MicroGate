"""V4b：V4 的兩個補充分析（2026-12-28；PC 分析，不上板，不動現有結果與論文表格）。
事前存檔：docs/prereg/prereg_V4b.md（跑之前提交，commit ac9177f）。

分析 1（ci）：每幀時間差的信賴區間，支撐 V4 主張 2b「隔幀差分全部比 BoxCensus 貴」。
  比較  (a) 隔幀差分（V4 挑到的 m 與設定）對主表 BoxCensus（m = 1）：兩條路各自的純粹版本，也是 V4 事前存檔的比法。
        (b) 隔幀差分對隔幀 BoxCensus（兩邊都挑 m）。
  設定  固定用 V4 已挑好的（照 v4_stride.cmd_summary 重挑，並和 v4_selected.csv、paper_main.csv 核對）；
        每支影片用它當留出時那一折的設定，重抽樣時不重挑。
  指標  比 = 隔幀差分 ÷ 對照 − 1（每幀時間；扣掉底線的每幀能量另報）。
  抽樣  同 analyze.ablation：影片為單位、有放回、1000 次、兩個方法同一組抽樣、百分位 95%、種子 0。
        敏感度：AMI 以會議為單位（影片名稱「.」之前，同一場會議的鏡頭一起抽）。
  判讀  區間含 0 → 持平；整段 > 0 → 差分較貴；整段 < 0 → 差分較便宜。

分析 2（calls → cb）：隔幀時的命題 C(b)，支撐 V4 主張 3。
  做法  V3 的逐次看分析：v3_looks.analyze_run(m = m)，只有框齡是 m 的倍數的幀算看；α_u 用 Kaplan–Meier
        （不看的框齡 α_u = 0，Z 在兩次看之間不變）。S、H、預測、實際、誤差拆三筆同 V3。
        固定 α 的對照 = (1 − α)^⌊u/m⌋。
  範圍  16×16 差分、BoxCensus；偵測器參考 F1 0.95、0.98。主值 = V4 挑到的 m（每折各自）；
        另報 M_LIST 每個 m 各自挑的設定（兩折都達標的才算）。
  序列  每支影片照 v4_stride.job 建隔幀查表，用 Engine.calls_of 產生呼叫序列（run_isolated）。
  判讀  主值 8 組，合併範圍、所有起點 S(u) 的誤差都在 ±5% 內 → C(b) 隔幀也近似成立。

一致性檢查（必須逐位相同）：
  挑到的設定 = v4_selected.csv（m、cfg）與 paper_main.csv（m = 1）；每個 m 的留出呼叫率、F1 = v4_by_m.csv；
  全樣本的每幀時間 = V4 表；呼叫序列的逐影片計數 = V4 逐影片計數；m = 1 的 BoxCensus、差分 = V3（v3_pred.csv）。

用法（$C = -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml）：
  python -m gate_sim.esl.v4b $C ci
  python -m gate_sim.esl.v4b $C calls [--workers 12]
  python -m gate_sim.esl.v4b $C cb
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, resolve_path
from . import v4_stride as V4
from .analyze import esl_out
from .folds import assign_folds

DATASETS = ("ami", "vw300")
CB_TARGETS = (0.95, 0.98)
N_BOOT = 1000
CB_TOL = 0.05
LABEL = {"frame_diff_T": "隔幀差分", "census_A": "BoxCensus"}


def out_dir(cfg) -> Path:
    return esl_out(cfg) / "v4"


def cache_v4b(cfg) -> Path:
    return resolve_path(cfg["paths"]["cache_dir"]) / "v4b" / resolve_path(cfg["paths"]["results_dir"]).name


# ---------------------------------------------------------------- 挑參數（照 v4_stride.cmd_summary）
def select_all(cfg, vd) -> dict:
    """{(ref, kind, val, meth): dict(per_m = {m: {f: dict(ci, cfg_id, train_ms) 或 None}}, ch = {f: m 或 None}, tv)}"""
    out = {}
    for ref, kind, val, tv in V4.targets(cfg, vd):
        for meth in V4.METHODS:
            cfgid = vd.G[meth].cfg_id.to_numpy()
            per_m = {}
            for mi, m in enumerate(V4.M_LIST):
                sel = {}
                for f in (0, 1):
                    tr = 1 - f
                    S = vd.fsum(vd.M[meth][:, mi], vd.fold == tr)
                    f1 = vd.f1(S, ref)
                    cr = vd.rate(S)
                    ok = np.nan_to_num(f1, nan=-1) >= tv[f] - 1e-12
                    if not ok.any():
                        sel[f] = None
                        continue
                    i = np.flatnonzero(ok)[np.lexsort((cfgid[ok], -f1[ok], cr[ok]))[0]]
                    comp, Ttr = vd.comps(meth, mi, i, vd.fold == tr)
                    sel[f] = dict(ci=int(i), cfg_id=int(cfgid[i]), train_ms=sum(comp.values()) / Ttr / 1e3)
                per_m[m] = sel
            ch = {}
            for f in (0, 1):
                cand = [(per_m[m][f]["train_ms"], m) for m in V4.M_LIST if per_m[m].get(f) is not None]
                ch[f] = min(cand)[1] if cand else None
            out[(ref, kind, val, meth)] = dict(per_m=per_m, ch=ch, tv=tv)
    return out


def pick(S, key, which):
    """which = 'chosen' 或 m → {f: (m, ci)}；沒有 = None。"""
    s = S[key]
    if which == "chosen":
        if any(s["ch"][f] is None for f in (0, 1)):
            return None
        return {f: (s["ch"][f], s["per_m"][s["ch"][f]][f]["ci"]) for f in (0, 1)}
    sel = s["per_m"][which]
    if any(sel.get(f) is None for f in (0, 1)):
        return None
    return {f: (which, sel[f]["ci"]) for f in (0, 1)}


def per_video(vd, meth, pk) -> dict:
    """每支影片用它所在折（留出）的設定：comp {分項: [V] µs}、T [V]、X [V, cols]。"""
    V = len(vd.videos)
    X = np.zeros((V, len(vd.cols)))
    comp = {}
    for f in (0, 1):
        m, ci = pk[f]
        mi = V4.M_LIST.index(m)
        mk = vd.fold == f
        X[mk] = vd.M[meth][mk, mi, ci]
        K = vd.G[meth].K.iloc[ci] if meth == "census_A" else 0
        r = dict(n_calls=X[mk, vd.cols.index("n_calls")], n_content=X[mk, vd.cols.index("n_content")],
                 looks=vd.LK[meth][mk, mi, ci].astype(float), ver_sum=vd.VS[meth][mk, mi, ci].astype(float),
                 sel_sum=vd.SS[meth][mk, mi, ci].astype(float))
        for k, x in V4.comps_of(meth, r, K, vd.U).items():
            comp.setdefault(k, np.zeros(V))[mk] = x
    return dict(comp=comp, T=X[:, vd.cols.index("T")], X=X, tot=sum(comp.values()))


def _heldout_rate_f1(vd, X, ref):
    S = X.sum(0)
    return float(vd.rate(S)), float(vd.f1(S, ref))


# ---------------------------------------------------------------- 分析 1：信賴區間
def weights(videos, unit, rng):
    V = len(videos)
    if unit == "video":
        idx = rng.integers(0, V, (N_BOOT, V))
        W = np.zeros((N_BOOT, V))
        np.add.at(W, (np.arange(N_BOOT)[:, None], idx), 1.0)
        return W
    grp = np.array([v.split(".")[0] for v in videos])
    u, inv = np.unique(grp, return_inverse=True)
    idx = rng.integers(0, len(u), (N_BOOT, len(u)))
    Wg = np.zeros((N_BOOT, len(u)))
    np.add.at(Wg, (np.arange(N_BOOT)[:, None], idx), 1.0)
    return Wg[:, inv]


def _verdict(lo, hi):
    return "持平" if lo <= 0 <= hi else ("差分較貴" if lo > 0 else "差分較便宜")


def cmd_ci(cfg):
    from . import energy

    od = out_dir(cfg)
    sel_csv = pd.read_csv(od / "v4_selected.csv")
    bym = pd.read_csv(od / "v4_by_m.csv")
    pm = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    rows, chk = [], []
    for ds in DATASETS:
        t0 = time.time()
        vd = V4.VD(cfg, ds)
        S = select_all(cfg, vd)
        units = ("video", "meeting") if ds == "ami" else ("video",)
        Wb = {u: weights(vd.videos, u, np.random.default_rng(0)) for u in units}
        nbad_sel = nbad_m = 0
        for (ref, kind, val, meth), s in S.items():
            # 挑到的設定 = V4 表
            r = sel_csv[(sel_csv.dataset == ds) & (sel_csv.ref == ref) & (sel_csv.target_kind == kind) & np.isclose(sel_csv.target, val)
                        & (sel_csv.method == meth)]
            pk = pick(S, (ref, kind, val, meth), "chosen")
            if len(r) and pk is not None:
                r = r.iloc[0]
                g = vd.G[meth].cfg_id
                ok = (int(r.m_f0), int(r.m_f1)) == (pk[0][0], pk[1][0]) and (int(r.cfg_f0), int(r.cfg_f1)) == (int(g.iloc[pk[0][1]]), int(g.iloc[pk[1][1]]))
                nbad_sel += not ok
            for m in V4.M_LIST:
                p1 = pick(S, (ref, kind, val, meth), m)
                rb = bym[(bym.dataset == ds) & (bym.ref == ref) & (bym.target_kind == kind) & np.isclose(bym.target, val)
                         & (bym.method == meth) & (bym.m == m)]
                if p1 is None:
                    nbad_m += len(rb) > 0
                    continue
                cr, f1 = _heldout_rate_f1(vd, per_video(vd, meth, p1)["X"], ref)
                nbad_m += not (len(rb) == 1 and abs(cr - rb.call_rate.iloc[0]) <= 1e-12 and abs(f1 - rb.f1.iloc[0]) <= 1e-12)
        chk.append(dict(dataset=ds, check="重挑的設定 = v4_selected.csv（m、cfg；不同的組數）", value=nbad_sel, ok=nbad_sel == 0))
        chk.append(dict(dataset=ds, check="每個 m 的留出呼叫率、F1 = v4_by_m.csv（不同的組數）", value=nbad_m, ok=nbad_m == 0))
        for ref, kind, val, _ in V4.targets(cfg, vd):
            pd_ = pick(S, (ref, kind, val, "frame_diff_T"), "chosen")
            pairs = {"a": pick(S, (ref, kind, val, "census_A"), 1), "b": pick(S, (ref, kind, val, "census_A"), "chosen")}
            if pd_ is None:
                continue
            A = per_video(vd, "frame_diff_T", pd_)
            srow = sel_csv[(sel_csv.dataset == ds) & (sel_csv.ref == ref) & (sel_csv.target_kind == kind) & np.isclose(sel_csv.target, val)]
            ms_a = A["tot"].sum() / A["T"].sum() / 1e3
            ok_a = abs(ms_a - srow[srow.method == "frame_diff_T"].ms.iloc[0]) < 1e-9
            for pair, pb in pairs.items():
                if pb is None:
                    continue
                B = per_video(vd, "census_A", pb)
                ms_b = B["tot"].sum() / B["T"].sum() / 1e3
                if pair == "a":
                    pr = pm[(pm.dataset == ds) & (pm.ref == ref) & (pm.target_kind == kind) & np.isclose(pm.target, val) & (pm.method == "census_A")].iloc[0]
                    g = vd.G["census_A"].cfg_id
                    ok_b = abs(ms_b - pr.ms) < 1e-9 and (int(pr.cfg_f0), int(pr.cfg_f1)) == (int(g.iloc[pb[0][1]]), int(g.iloc[pb[1][1]]))
                else:
                    ok_b = abs(ms_b - srow[srow.method == "census_A"].ms.iloc[0]) < 1e-9
                chk.append(dict(dataset=ds, check=f"全樣本每幀時間 = 表（{ref} {kind} {val:g}，配對 {pair}）",
                                value=f"差分 {ms_a:.9f}、對照 {ms_b:.9f}", ok=bool(ok_a and ok_b)))
                for unit, W in Wb.items():
                    rt = (W @ A["tot"]) / (W @ B["tot"]) - 1
                    WA = {k: W @ x for k, x in A["comp"].items()}
                    WB = {k: W @ x for k, x in B["comp"].items()}
                    WT = W @ A["T"]
                    ab = np.empty(N_BOOT)
                    for b in range(N_BOOT):
                        ca = {k: float(x[b]) for k, x in WA.items()}
                        cb = {k: float(x[b]) for k, x in WB.items()}
                        ab[b] = energy.frame_energy(ca, float(WT[b]), ds)["above_mJ"] / energy.frame_energy(cb, float(WT[b]), ds)["above_mJ"] - 1
                    full_t = A["tot"].sum() / B["tot"].sum() - 1
                    ea_ = energy.frame_energy({k: x.sum() for k, x in A["comp"].items()}, A["T"].sum(), ds)["above_mJ"]
                    eb_ = energy.frame_energy({k: x.sum() for k, x in B["comp"].items()}, A["T"].sum(), ds)["above_mJ"]
                    lo, hi = np.percentile(rt, [2.5, 97.5])
                    elo, ehi = np.percentile(ab, [2.5, 97.5])
                    rows.append(dict(dataset=ds, ref=ref, target_kind=kind, target=val, pair=pair, unit=unit,
                                     m_diff=f"{pd_[0][0]}/{pd_[1][0]}", m_ref=f"{pb[0][0]}/{pb[1][0]}",
                                     ms_diff=ms_a, ms_ref=ms_b, ratio=full_t, lo=float(lo), hi=float(hi), verdict=_verdict(lo, hi),
                                     e_above_diff=ea_, e_above_ref=eb_, e_ratio=ea_ / eb_ - 1, e_lo=float(elo), e_hi=float(ehi),
                                     e_verdict=_verdict(elo, ehi)))
        print(f"[{ds}] ci {time.time() - t0:.0f}s", flush=True)
    R_, CK = pd.DataFrame(rows), pd.DataFrame(chk)
    R_.to_csv(od / "v4b_ci.csv", index=False)
    _merge_checks(od, CK, "ci")
    print(CK.to_string(index=False), flush=True)
    write_md(cfg)


def _merge_checks(od, CK, part):
    p = od / "v4b_checks.csv"
    CK = CK.assign(part=part)
    if p.exists():
        old = pd.read_csv(p)
        CK = pd.concat([old[old.part != part], CK], ignore_index=True)
    CK.to_csv(p, index=False)


# ---------------------------------------------------------------- 分析 2：呼叫序列
def cb_specs(cfg, vd, S) -> list:
    """[dict(key, meth, target, which, pk {f: (m, ci)})]：偵測器參考 F1 0.95、0.98。"""
    out = []
    for val in CB_TARGETS:
        for meth in V4.METHODS:
            key = ("det", "det", val, meth)
            for which in ("chosen",) + V4.M_LIST:
                pk = pick(S, key, which)
                if pk is None:
                    continue
                tag = "chosen" if which == "chosen" else f"m{which}"
                out.append(dict(key=f"{meth}@{val:g}@{tag}", meth=meth, target=val, which=which, pk=pk))
    return out


def job_calls(args):
    cfg, ds, video, needs = args
    t0 = time.time()
    from ..methods.census_gate import CensusMemo
    from ..methods.common import DIFF, EMPTY, TIMEOUT, VERIFY
    from .data import load_video
    from .engine import Engine
    from .sweep import make_refs

    G = V4.grid(cfg)
    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    e = cfg["esl"]
    ev = dict(wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    c2 = copy.deepcopy(cfg)                                # 和 v4_stride.job 相同
    mm = c2["methods"]
    mm["census_gate"]["N"] = [x for x in mm["census_gate"]["N"] if int(x) <= 30]
    mm["census_gate"]["Ne"] = [x for x in mm["census_gate"]["Ne"] if int(x) <= 30]
    for key in ("diff_family", "fixed_skip_E"):
        mm[key]["N"] = [x for x in mm[key]["N"] if int(x) <= 30]
        if "Ne" in mm[key]:
            mm[key]["Ne"] = [x for x in mm[key]["Ne"] if int(x) <= 30]
    mm["fixed_skip"]["N"] = [x for x in mm["fixed_skip"]["N"] if int(x) <= 30]
    mm["frame_diff_T"]["N"] = [x for x in mm["frame_diff_T"]["N"] if int(x) <= 30]
    eng = Engine(v, c2, refs, **ev, gate_tables=False)
    assert eng.Lmax == 30
    T = eng.T
    gd, gc = G["frame_diff_T"], G["census_A"]
    pixes = sorted({float(x) for x in gd.pix})
    gs = sorted({float(x) for x in gd.g})
    Ks = sorted({int(x) for x in gc.K})
    rs = sorted({float(x) for x in gc.r})
    dsg = sorted({int(x) for x in gc.d})
    bands = sorted({int(x) for x in gc.band})
    ms_d = sorted({m for meth, m, ci in needs if meth == "frame_diff_T"})
    ms_c = sorted({m for meth, m, ci in needs if meth == "census_A"})
    Hd, Hc = {}, {}
    if ms_d:
        FR = V4.diff_frac(v.seq.small, v.seq.diff_valid, pixes)
        hitd = np.moveaxis(FR[:, :, :, None] > np.array(gs)[None, None, None, :], 2, 0)
        Hd = {m: np.moveaxis(V4.first_on_stride(hitd, m), 1, 0).astype(np.int16) for m in ms_d}
        del hitd
    if ms_c:
        need_b = sorted({int(gc.band.iloc[ci]) for meth, m, ci in needs if meth == "census_A"})
        Hc = {m: np.full((len(bands), T, len(Ks), len(rs), len(dsg)), V4.BIG, np.int16) for m in ms_c}
        ds_arr = np.array(dsg)
        for band in need_b:
            ib = bands.index(band)
            cm = CensusMemo(v.seq, band, eng.min_dist, max(Ks), V4.L1)
            for k in np.flatnonzero(eng.dn > 0):
                hit_any = None
                for (ys, xs), hm in zip(cm.points(k), cm.ham(k)):
                    P = len(ys)
                    if P == 0 or hm.shape[0] == 0:
                        continue
                    cs = np.cumsum(hm[:, :, None] > ds_arr[None, None, :], axis=1, dtype=np.int16)
                    hk = np.zeros((hm.shape[0], len(Ks), len(rs), len(dsg)), bool)
                    for iK, K in enumerate(Ks):
                        ke = min(K, P)
                        Mth = np.array([math.ceil(r * ke) for r in rs])
                        hk[:, iK] = cs[:, ke - 1, :][:, None, :] >= Mth[None, :, None]
                    hit_any = hk if hit_any is None else (hit_any | hk)
                if hit_any is not None:
                    for m in ms_c:
                        Hc[m][ib, k] = V4.first_on_stride(hit_any, m)
                cm._pts.pop(k, None)
                cm._ham.pop(k, None)
    with np.load(V4.cache_v4(cfg) / "per_video" / ds / f"{video}.npz") as z:
        Mv4 = {meth: z[f"M_{meth}"] for meth in V4.METHODS}
    out, bad = {}, 0
    for meth, m, ci in needs:
        row = G[meth].iloc[ci]
        N_ = int(row.N)
        if meth == "census_A":
            Ne_ = int(row.Ne)
            tab = Hc[m]
            ix = (bands.index(int(row.band)), Ks.index(int(row.K)), rs.index(float(row.r)), dsg.index(int(row.d)))

            def nxt(kk, N_=N_, Ne_=Ne_, tab=tab, ix=ix):
                if eng.dn[kk] > 0:
                    end = min(kk + N_, T)
                    h = int(tab[ix[0], kk, ix[1], ix[2], ix[3]])
                    return (kk + 1 + h, VERIFY) if h < end - (kk + 1) else (end, TIMEOUT)
                return min(kk + Ne_, T), EMPTY
        else:
            tab = Hd[m]
            ix = (pixes.index(float(row.pix)), gs.index(float(row.g)))

            def nxt(kk, N_=N_, tab=tab, ix=ix):
                end = min(kk + N_, T)
                h = int(tab[kk, ix[0], ix[1]])
                return (kk + 1 + h, DIFF) if h < end - (kk + 1) else (end, TIMEOUT)
        calls, reasons = eng.calls_of(nxt)
        a, n, mg, nc = eng.eval_calls(calls, reasons)
        vec = Mv4[meth][V4.M_LIST.index(m), ci]
        if not (np.array_equal(a, vec[:eng.F]) and n == vec[eng.F] and mg == vec[eng.F + 1] and nc == vec[eng.F + 2]):
            bad += 1
        c = np.zeros(T, bool)
        c[calls] = True
        out[f"{meth}_m{m}_c{ci}"] = np.packbits(c)
    p = cache_v4b(cfg) / "calls" / ds / f"{video}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez_compressed(tmp, T=T, n_bad=bad, n=len(needs), **out)
    os.replace(tmp, p)
    return video, time.time() - t0, bad


def _needs_by_fold(specs):
    need = {0: set(), 1: set()}
    for sp in specs:
        for f in (0, 1):
            m, ci = sp["pk"][f]
            need[f].add((sp["meth"], m, ci))
    return {f: sorted(x) for f, x in need.items()}


def cmd_calls(cfg, workers):
    from ..run import run_isolated

    jobs = []
    for ds in DATASETS:
        vd = V4.VD(cfg, ds)
        S = select_all(cfg, vd)
        need = _needs_by_fold(cb_specs(cfg, vd, S))
        for v, f in zip(vd.videos, vd.fold):
            jobs.append((cfg, ds, v, need[int(f)]))
        del vd
    names = [f"{j[1]}/{j[2]}" for j in jobs]
    print(f"{len(jobs)} video jobs", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0, cnt = time.time(), [0]
    tot_bad = [0]

    def done(i, res):
        cnt[0] += 1
        v, dt, bad = res
        tot_bad[0] += bad
        print(f"  v4b {cnt[0]}/{len(jobs)} {names[i]}: {dt:.0f}s 計數不同 {bad} (elapsed {time.time() - t0:.0f}s)", flush=True)

    run_isolated(job_calls, jobs, workers, done, cache_v4b(cfg) / "_tmp", names=names)
    tot_bad = tot_bad[0]
    print(f"done; 計數和 V4 不同的序列 {tot_bad}", flush=True)


# ---------------------------------------------------------------- 分析 2：C(b)
def cmd_cb(cfg):
    from . import n6cost
    from .lifetime import R, expired_matrix, lifetimes
    from .lifetime import part_dir as life_dir
    from .v3_looks import _H, _add, _km, _new_acc, _surv, analyze_run

    od = out_dir(cfg)
    v3p = pd.read_csv(esl_out(cfg) / "v3" / "v3_pred.csv")
    bym = pd.read_csv(od / "v4_by_m.csv")
    sel_csv = pd.read_csv(od / "v4_selected.csv")
    run_rows, pred_rows, chk = [], [], []
    for ds in DATASETS:
        t0 = time.time()
        vd = V4.VD(cfg, ds)
        S = select_all(cfg, vd)
        SP = cb_specs(cfg, vd, S)
        G = vd.G
        folds = assign_folds(cfg, ds)
        videos = sorted(folds)
        assert videos == vd.videos
        acc = {(sp["key"], f): _new_acc() for sp in SP for f in (0, 1)}
        Lall = {(f, s): np.zeros(R + 1, np.int64) for f in (0, 1) for s in ("face", "empty")}
        nbad = 0
        for v in videos:
            f = folds[v]
            with np.load(life_dir(cfg) / ds / f"{v}.npz") as z:
                C = z["det_C"]
                T = int(z["T"])
            E = expired_matrix(C, T)
            L, full = lifetimes(E, T)
            dn = n6cost.dets_count(cfg, ds, v, T)
            for s, fs in (("face", True), ("empty", False)):
                m_ = full & ((dn > 0) == fs)
                Lall[(f, s)] += np.bincount(L[m_], minlength=R + 1)
            with np.load(cache_v4b(cfg) / "calls" / ds / f"{v}.npz") as z:
                assert int(z["T"]) == T
                nbad += int(z["n_bad"])
                seq = {k: z[k] for k in z.files if k.startswith(("frame_diff_T_", "census_A_"))}
            for sp in SP:
                m, ci = sp["pk"][f]
                row = G[sp["meth"]].iloc[ci]
                called = np.unpackbits(seq[f"{sp['meth']}_m{m}_c{ci}"], count=T).astype(bool)
                cen = sp["meth"] == "census_A"
                N_ = int(row.N)
                Ne_ = int(row.Ne) if cen else N_
                lo, ca, cy, fr = analyze_run(called, dn, E, L, full, C, N_, Ne_, cen, m=m)
                a = _add(acc[(sp["key"], f)], lo, ca, cy, fr)
                for s, fs in (("face", True), ("empty", False)):
                    mk = full[cy["k"]] & (cy["face"] == fs)
                    a["st"][s]["Lcall"] += np.bincount(L[cy["k"][mk]], minlength=R + 1)
        chk.append(dict(dataset=ds, check="呼叫序列的逐影片計數 = V4 逐影片計數（不同的序列數）", value=nbad, ok=nbad == 0))
        for sp in SP:
            A = [acc[(sp["key"], f)] for f in (0, 1)]
            tot = {k: sum(a[k] for a in A) for k in ("T", "n_calls", "good", "tp", "fp", "fn")}
            a_act = tot["n_calls"] / tot["T"]
            f1 = 2 * tot["tp"] / (2 * tot["tp"] + tot["fp"] + tot["fn"])
            # 留出呼叫率、F1 = V4 表
            if sp["which"] == "chosen":
                r = sel_csv[(sel_csv.dataset == ds) & (sel_csv.ref == "det") & np.isclose(sel_csv.target, sp["target"]) & (sel_csv.method == sp["meth"])]
            else:
                r = bym[(bym.dataset == ds) & (bym.ref == "det") & (bym.target_kind == "det") & np.isclose(bym.target, sp["target"])
                        & (bym.method == sp["meth"]) & (bym.m == sp["which"])]
            ok = len(r) == 1 and abs(a_act - r.call_rate.iloc[0]) <= 1e-12 and abs(f1 - r.f1.iloc[0]) <= 1e-12
            chk.append(dict(dataset=ds, check=f"{sp['key']} 留出呼叫率、F1 = V4 表", value=f"{a_act:.10f}/{f1:.10f}", ok=bool(ok)))
            row = dict(dataset=ds, run=sp["key"], method=sp["meth"], target=sp["target"], which=str(sp["which"]),
                       m_f0=sp["pk"][0][0], m_f1=sp["pk"][1][0], call_rate=a_act, F_good=tot["good"] / tot["T"], f1=f1)
            for s in ("face", "empty", "all"):
                ss = ("face", "empty") if s == "all" else (s,)
                n = sum(a["st"][x]["n"] for a in A for x in ss)
                dd = sum(a["st"][x]["d"] for a in A for x in ss)
                row[f"alpha_{s}"] = dd.sum() / n.sum() if n.sum() else np.nan
                row[f"looks_before_{s}"] = int(n.sum())
            for s in ("face", "empty"):
                st = [a["st"][s] for a in A]
                g = lambda k: sum(x[k] for x in st)  # noqa: E731
                row[f"looks_{s}"], row[f"fp_{s}"], row[f"hit_{s}"], row[f"timeout_{s}"] = g("looks"), g("fp"), g("hit"), g("timeout")
                row[f"mean_delay_{s}"] = g("delay_sum") / g("delay_n") if g("delay_n") else np.nan
            run_rows.append(row)
            comp = {}
            for f, a in zip((0, 1), A):
                m, ci = sp["pk"][f]
                grow = G[sp["meth"]].iloc[ci]
                cen = sp["meth"] == "census_A"
                for s in ("face", "empty"):
                    st = a["st"][s]
                    Z, _ = _km(st["n"], st["d"])
                    al1 = st["d"].sum() / st["n"].sum() if st["n"].sum() else 0.0
                    Zc = (1 - al1) ** (np.arange(R) // m)
                    lim = int(grow.N) if (s == "face" or not cen) else int(grow.Ne)
                    Sa, Sc = _surv(Lall[(f, s)]), _surv(st["Lcall"])
                    comp[(f, s)] = dict(cycles=st["cycles"], frames=st["frames"], good=st["good"], G1=st["G1"], R=st["R"],
                                        H_all=_H(Sa, Z, lim), H_call=_H(Sc, Z, lim), Hc_all=_H(Sa, Zc, lim), Hc_call=_H(Sc, Zc, lim))
            for scope in ("all", "face", "empty"):
                keys = [k for k in comp if scope == "all" or k[1] == scope]
                cyc = sum(comp[k]["cycles"] for k in keys)
                if cyc == 0:
                    continue
                frames = sum(comp[k]["frames"] for k in keys)
                Fs = sum(comp[k]["good"] for k in keys) / frames
                w = {k: comp[k]["cycles"] / cyc for k in keys}
                H = {h: sum(w[k] * comp[k][h] for k in keys if comp[k]["cycles"]) for h in ("H_all", "H_call", "Hc_all", "Hc_call")}
                mG1 = sum(comp[k]["G1"] for k in keys) / cyc
                act = cyc / frames
                p_all, p_call, p_G1 = Fs / H["H_all"], Fs / H["H_call"], Fs / mG1
                pred_rows.append(dict(dataset=ds, run=sp["key"], method=sp["meth"], target=sp["target"], which=str(sp["which"]),
                                      m_f0=sp["pk"][0][0], m_f1=sp["pk"][1][0], scope=scope, cycles=cyc, frames=frames,
                                      w_face=sum(w[k] for k in keys if k[1] == "face"), F_good=Fs, mean_G1=mG1, H_all=H["H_all"],
                                      H_call=H["H_call"], actual=act, pred_all=p_all, pred_call=p_call, pred_G1=p_G1,
                                      err_all=p_all / act - 1, err_call=p_call / act - 1,
                                      err_const_all=Fs / H["Hc_all"] / act - 1, err_const_call=Fs / H["Hc_call"] / act - 1,
                                      part_S=(p_all - p_call) / act, part_other=(p_call - p_G1) / act, part_recovered=(p_G1 - act) / act))
        # m = 1 = V3
        P = pd.DataFrame([r for r in pred_rows if r["dataset"] == ds])
        for meth in V4.METHODS:
            for val in CB_TARGETS:
                mine = P[(P.run == f"{meth}@{val:g}@m1")].set_index("scope")
                ref = v3p[(v3p.dataset == ds) & (v3p.run == f"{meth}@{val:g}")].set_index("scope")
                cols = ["actual", "pred_all", "pred_call", "err_all", "err_call", "err_const_all", "err_const_call", "part_S", "part_other",
                        "part_recovered"]
                ok = len(mine) and set(mine.index) == set(ref.index) and all(
                    np.allclose(mine.loc[s, cols].astype(float), ref.loc[s, cols].astype(float), rtol=1e-12, atol=1e-15) for s in mine.index)
                chk.append(dict(dataset=ds, check=f"m = 1 = V3：{meth} {val:g}（{len(mine)} 個範圍）", value="", ok=bool(ok)))
        print(f"[{ds}] cb {time.time() - t0:.0f}s", flush=True)
    RR, PP, CK = pd.DataFrame(run_rows), pd.DataFrame(pred_rows), pd.DataFrame(chk)
    RR.to_csv(od / "v4b_cb_runs.csv", index=False)
    PP.to_csv(od / "v4b_cb_pred.csv", index=False)
    _merge_checks(od, CK, "cb")
    print(CK.to_string(index=False), flush=True)
    write_md(cfg)


# ---------------------------------------------------------------- 網格邊界（主表挑到的值）
EDGE_PARAMS = {  # 方法 → {desc 裡的參數名: (設定檔的參數, 「比較不敏感／呼叫比較少」那一側)}
    "census_A": {"K": ("K", "max"), "r": ("r", "max"), "d": ("d", "max"), "band": ("band", None)},
    "frame_diff_T": {"g": ("g", "max"), "pix": ("pix", "max")},
    "statues_T": {"pix": ("pix", "max"), "area": ("area", "max")},
    "kalman": {"thr": ("unc_thresh", "max")},
    "orb_ncc": {"thr": ("ncc_thresh", "min")},
}
EDGE_GRID = {"census_A": ("census_gate",), "frame_diff_T": ("frame_diff", "frame_diff_T"), "statues_T": ("statues", "statues_T"),
             "kalman": ("kalman",), "orb_ncc": ("orb_ncc",)}


def cmd_edges(cfg):
    """主表 18 次挑選（9 個目標 × 2 折）落在網格哪裡；N 的網格（≤ 30）。只讀 paper_main.csv 與設定檔。"""
    import re

    od = out_dir(cfg)
    pm = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    rows, nrows = [], []
    for meth, params in EDGE_PARAMS.items():
        grid = {}
        for k in EDGE_GRID[meth]:
            grid.update(cfg["methods"][k])
        sub = pm[pm.method == meth]
        picks = [dict(re.findall(r"(\w+)=([\d.]+)", str(r[f]))) for _, r in sub.iterrows() for f in ("desc_f0", "desc_f1")]
        for name, (gk, loose) in params.items():
            vals = sorted(float(x) for x in grid[gk])
            got = [float(p[name]) for p in picks if name in p]
            lo_n = sum(v == vals[0] for v in got)
            hi_n = sum(v == vals[-1] for v in got)
            rows.append(dict(method=meth, param=gk, grid=" ".join(f"{v:g}" for v in vals), loose_side=loose or "—", n_picks=len(got),
                             at_loose_edge=(hi_n if loose == "max" else lo_n if loose == "min" else np.nan),
                             at_min=lo_n, at_max=hi_n, interior=len(got) - lo_n - hi_n))
        Ns = sorted(int(x) for x in grid["N"] if int(x) <= 30)
        gotN = [int(float(p["N"])) for p in picks if "N" in p]
        nrows.append(dict(method=meth, N_grid=" ".join(map(str, Ns)), n_picks=len(gotN), picks_N_lt_30=sum(n < 30 for n in gotN),
                          picks_N_values=" ".join(f"{n}×{gotN.count(n)}" for n in sorted(set(gotN)))))
    E, NN = pd.DataFrame(rows), pd.DataFrame(nrows)
    E.to_csv(od / "grid_edges.csv", index=False)
    NN.to_csv(od / "grid_N.csv", index=False)
    print(E.to_string(index=False)); print(NN.to_string(index=False))
    write_md(cfg)


# ---------------------------------------------------------------- 報告
def _tn(r):
    return f"F1 {r.target:.2f}" if r.target_kind == "det" else f"人工標註 −{r.target:.2f}"


def _p(x, n=1):
    return "—" if pd.isna(x) else f"{x * 100:+.{n}f}%"


def write_md(cfg):
    od = out_dir(cfg)
    L = ["# V4b：V4 的兩個補充分析（PC 重播；成本 = N6 板上單價）", "",
         "事前存檔：`docs/prereg/prereg_V4b.md`（commit ac9177f，跑之前提交）。做法見 `gate_sim/esl/v4b.py` 開頭。", ""]
    if (od / "v4b_checks.csv").exists():
        CK = pd.read_csv(od / "v4b_checks.csv")
        L += ["## 一致性檢查", "", "| 分析 | 資料集 | 檢查 | 結果 |", "|---|---|---|---|"]
        for part in ("ci", "cb"):
            ck = CK[CK.part == part]
            for ds, g in ck.groupby("dataset", sort=False):
                big = g[g.check.str.contains("留出呼叫率、F1 = V4 表|全樣本每幀時間|m = 1 = V3")]
                for _, r in g[~g.index.isin(big.index)].iterrows():
                    L.append(f"| {part} | {ds} | {r.check} | {'相同' if r.ok else '**不同**'}（{r.value}） |")
                if len(big):
                    for kind in ("留出呼叫率、F1 = V4 表", "全樣本每幀時間", "m = 1 = V3"):
                        b = big[big.check.str.contains(kind)]
                        if len(b):
                            L.append(f"| {part} | {ds} | {kind}（{len(b)} 組） | {'全部相同' if b.ok.all() else f'**{(~b.ok).sum()} 組不同**'} |")
        L.append("")
    if (od / "v4b_ci.csv").exists():
        R_ = pd.read_csv(od / "v4b_ci.csv")
        L += ["## 1. 每幀時間差的信賴區間（比 = 隔幀差分 ÷ 對照 − 1；影片為單位，1000 次，百分位 95%）", "",
              "配對 (a) = 主表 BoxCensus（m = 1，兩條路的純粹版本）；(b) = 隔幀 BoxCensus（兩邊都挑 m）。", "",
              "| 資料集 | 目標 | 配對 | m（差分／對照） | 差分 ms | 對照 ms | 每幀時間比 [95% 區間] | 判讀 | 扣掉底線能量比 [95% 區間] | 判讀 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in R_[R_.unit == "video"].iterrows():
            L.append(f"| {r.dataset} | {_tn(r)} | {r.pair} | {r.m_diff}／{r.m_ref} | {r.ms_diff:.3f} | {r.ms_ref:.3f} | "
                     f"{_p(r.ratio)} [{_p(r.lo)}, {_p(r.hi)}] | {r.verdict} | {_p(r.e_ratio)} [{_p(r.e_lo)}, {_p(r.e_hi)}] | {r.e_verdict} |")
        mt = R_[R_.unit == "meeting"]
        if len(mt):
            L += ["", "敏感度：AMI 以會議為單位抽樣。", "",
                  "| 目標 | 配對 | 每幀時間比 [95% 區間] | 判讀 | 扣掉底線能量比 [95% 區間] | 判讀 |", "|---|---|---|---|---|---|"]
            for _, r in mt.iterrows():
                L.append(f"| {_tn(r)} | {r.pair} | {_p(r.ratio)} [{_p(r.lo)}, {_p(r.hi)}] | {r.verdict} | "
                         f"{_p(r.e_ratio)} [{_p(r.e_lo)}, {_p(r.e_hi)}] | {r.e_verdict} |")
        L.append("")
    if (od / "v4b_cb_pred.csv").exists():
        P = pd.read_csv(od / "v4b_cb_pred.csv")
        RR = pd.read_csv(od / "v4b_cb_runs.csv")
        L += ["## 2. 隔幀時的命題 C(b)：預測呼叫率 F ÷ Σ w·H 對實際（合併範圍）", "",
              f"主值：V4 挑到的 m（每折各自）。判讀：8 組的「所有起點」誤差都在 ±{CB_TOL:.0%} 內 → 隔幀也近似成立。", "",
              "| 資料集 | 目標 | 方法 | m（折 0／折 1） | α 有臉（%） | 實際 | 預測（所有起點） | 誤差 | 預測（呼叫當下） | 誤差 | (1−α)^⌊u/m⌋ 所有起點 | 拆：恢復 | 拆：兩條 S | 拆：其他 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        ch = P[(P.which == "chosen") & (P.scope == "all")]
        for _, r in ch.iterrows():
            a = RR[(RR.dataset == r.dataset) & (RR.run == r.run)].iloc[0]
            L.append(f"| {r.dataset} | F1 {r.target:.2f} | {LABEL[r.method]} | {r.m_f0}／{r.m_f1} | {a.alpha_face * 100:.2f} | {r.actual:.4f} | "
                     f"{r.pred_all:.4f} | {_p(r.err_all)} | {r.pred_call:.4f} | {_p(r.err_call)} | {_p(r.err_const_all)} | "
                     f"{_p(r.part_recovered)} | {_p(r.part_S)} | {_p(r.part_other)} |")
        ok = (ch.err_all.abs() <= CB_TOL).all() and len(ch) == 8
        L += ["", f"主值 {len(ch)} 組，所有起點的誤差 {_p(ch.err_all.min())} 到 {_p(ch.err_all.max())}："
                  f"{'全部在 ±5% 內' if ok else '有組超出 ±5%'}。", "",
              "### 每個 m 各自挑的設定（合併範圍，所有起點的誤差）", "",
              "| 資料集 | 目標 | 方法 | " + " | ".join(f"m = {m}" for m in V4.M_LIST) + " |", "|---|---|---|" + "---|" * len(V4.M_LIST)]
        pm_ = P[(P.which != "chosen") & (P.scope == "all")]
        for (ds, t, meth), g in pm_.groupby(["dataset", "target", "method"], sort=False):
            d = {int(r.which): r.err_all for _, r in g.iterrows()}
            L.append(f"| {ds} | F1 {t:.2f} | {LABEL[meth]} | " + " | ".join(_p(d.get(m)) for m in V4.M_LIST) + " |")
        L += ["", "「—」＝這個 m 沒有兩折都達標的設定。", "",
              "### 有臉、沒臉分開（主值；所有起點的誤差）", "", "| 資料集 | 目標 | 方法 | 有臉 | 沒臉 | 沒臉的週期數 | 沒臉的權重 w |", "|---|---|---|---|---|---|---|"]
        for _, r in ch.iterrows():
            fa = P[(P.run == r.run) & (P.dataset == r.dataset) & (P.scope == "face")]
            em = P[(P.run == r.run) & (P.dataset == r.dataset) & (P.scope == "empty")]
            L.append(f"| {r.dataset} | F1 {r.target:.2f} | {LABEL[r.method]} | {_p(fa.err_all.iloc[0]) if len(fa) else '—'} | "
                     f"{_p(em.err_all.iloc[0]) if len(em) else '—'} | {int(em.cycles.iloc[0]) if len(em) else 0} | "
                     f"{(1 - r.w_face) * 100:.2f}% |")
        L.append("")
    if (od / "grid_edges.csv").exists():
        E = pd.read_csv(od / "grid_edges.csv")
        NN = pd.read_csv(od / "grid_N.csv")
        L += ["## 3. 主表挑到的參數落在網格哪裡（9 個目標 × 2 折 = 18 次挑選；`paper_main.csv`）", "",
              "「比較不敏感的一側」＝往那邊呼叫比較少（census：r、d 越大越不容易觸發；ORB：門檻越低越不容易觸發）。", "",
              "| 方法 | 參數 | 網格 | 比較不敏感的一側 | 落在那一側邊界 | 落在另一側邊界 | 內部 |", "|---|---|---|---|---|---|---|"]
        for _, r in E.iterrows():
            other = r.at_min if r.loose_side == "max" else r.at_max if r.loose_side == "min" else np.nan
            loose = "—" if r.loose_side == "—" else f"{int(r.at_loose_edge)}/{r.n_picks}"
            oth = "—" if pd.isna(other) else f"{int(other)}/{r.n_picks}"
            L.append(f"| {r.method} | {r.param} | {r.grid} | {r.loose_side} | {loose} | {oth} | {r.interior}/{r.n_picks} |")
        L += ["", "逾時 N 的網格（≤ 30）與主表挑到的值：", "", "| 方法 | N 網格 | 挑到的 N（值×次數） | N < 30 的次數 |", "|---|---|---|---|"]
        for _, r in NN.iterrows():
            L.append(f"| {r.method} | {r.N_grid} | {r.picks_N_values} | {r.picks_N_lt_30}/{r.n_picks} |")
        L += ["", "VIGIL 的門檻是分數的分位數 q（202 個值，含「永不觸發」），不在此表。", ""]
    L += ["## 檔案", "", "- `v4b_ci.csv`：信賴區間（unit = video／meeting）", "- `grid_edges.csv`、`grid_N.csv`：主表挑到的參數在網格的位置", "- `v4b_cb_runs.csv`、`v4b_cb_pred.csv`：隔幀 C(b)",
          "- `v4b_checks.csv`：一致性檢查", "- 呼叫序列：`cache/v4b/<results 名>/calls/`（不進 git）", ""]
    (od / "V4b.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", od / "V4b.md", flush=True)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["ci", "calls", "cb", "edges", "report"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "ci":
        cmd_ci(cfg)
    elif a.cmd == "calls":
        cmd_calls(cfg, a.workers)
    elif a.cmd == "cb":
        cmd_cb(cfg)
    elif a.cmd == "edges":
        cmd_edges(cfg)
    else:
        write_md(cfg)


if __name__ == "__main__":
    main()
