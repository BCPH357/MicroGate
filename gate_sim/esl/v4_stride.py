"""V4：隔幀看（2026-12-28 使用者要求；PC 分析，不上板，不動現有結果與論文表格）。
事前存檔：docs/prereg/prereg_V4.md（跑之前提交，commit 9159bc9）。

做法（使用者 2026-12-28 定案）：
  方法      16×16 差分（frame_diff_T）與 BoxCensus（census A）。
  隔幀      閘門只在框齡（距上一次呼叫的幀數）是 m 的倍數的幀判斷，m ∈ M_LIST；逾時不變（框齡滿 N 幀強制呼叫；
            BoxCensus 沒臉時每 Ne 幀，本來就不看）。m = 1 = 主掃描。
  參考幀    16×16 差分本來就是和「上一次偵測當下那一幀」比（不是前一幀），隔幀版照舊；BoxCensus 比的也是關鍵幀的模板。
  網格      其他參數照主掃描的網格，只取結構上限 ≤ 29 的設定（挑參數時也只看這些）：差分 216 組、BoxCensus 864 組。
  挑法      每個 m：照主掃描（analyze.select）在訓練折挑——F1 ≥ 目標中呼叫率最低，同呼叫率 F1 較高，再相同 cfg_id 較小。
            再在訓練折用 N6 成本模型挑每幀時間最低的 m（同時間取較小的 m）。只看呼叫率的話幾乎一定挑 m = 1。
  成本      有看的幀才付閘門價錢（單價 = E2 實測，n6cost.unit_costs）；n6cost.trace(look_every = m) 的解析版：
            差分 = 看的次數 × diff ＋（呼叫次數 − 差分觸發次數）× diff（關鍵幀的格子）；
            BoxCensus = Σ_看 框數 × 比對單價 ＋ Σ_呼叫 框數 × 取點單價；偵測 = 呼叫次數 × det。DMA 每幀照算（底線）。
  能量      energy.frame_energy（整板、扣掉底線兩欄）。
  目標      主表 9 個：偵測器 F1 0.90／0.95／0.98（兩個資料集）、300-VW 人工標註（訓練折每幀都跑的 F1 減 0.01／0.02／0.05）。

一致性檢查：每幀都跑的逐影片計數 = 主掃描；m = 1 的每個設定逐影片計數 = 主掃描；m = 1 挑到的設定與留出數字 = 主表；
解析成本 = n6cost.trace(look_every = m) 的逐分項加總（每支影片每個 m 抽設定比對）。

用法（$C = -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml）：
  python -m gate_sim.esl.v4_stride $C run [--workers 12]   # 逐影片計數（run_isolated）→ cache/v4/<results 名>/per_video/
  python -m gate_sim.esl.v4_stride $C summary              # 挑參數、留出、成本、能量 → results/esl_w16/v4/
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, resolve_path
from .analyze import esl_out, struct_max_gap
from .folds import assign_folds

DATASETS = ("ami", "vw300")
M_LIST = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15)
METHODS = ("frame_diff_T", "census_A")
BIG = 32767
L1 = 29                     # 框齡 1..29（N ≤ 30）
N_CHECK = 3                 # 每支影片、每個方法、每個 m 用 trace 抽查的設定數
LABEL = {"frame_diff_T": "隔幀差分（16×16）", "census_A": "BoxCensus（隔幀）"}


def out_dir(cfg) -> Path:
    return esl_out(cfg) / "v4"


def cache_v4(cfg) -> Path:
    return resolve_path(cfg["paths"]["cache_dir"]) / "v4" / resolve_path(cfg["paths"]["results_dir"]).name


def grid(cfg) -> dict:
    """方法 → 設定表（cfg_id 照主掃描，只取結構上限 ≤ 29）。"""
    from .sweep import config_table

    t = config_table(cfg)
    b = struct_max_gap(t)
    lim = int(cfg["esl"].get("max_gap", 29))
    return {m: t[(t.method == m) & (b <= lim)].reset_index(drop=True) for m in METHODS}


# ---------------------------------------------------------------- 純函式（tests/test_esl.py 驗證）
def first_on_stride(hit: np.ndarray, m: int) -> np.ndarray:
    """hit [L, ...]（偏移 h = 0..L−1 對應框齡 h+1）→ 框齡是 m 倍數的位置中第一個 True 的偏移；沒有 = BIG。"""
    L = hit.shape[0]
    rows = np.arange(m - 1, L, m)
    if len(rows) == 0:
        return np.full(hit.shape[1:], BIG, np.int64)
    sub = hit[rows]
    return np.where(sub.any(0), rows[sub.argmax(0)], BIG)


def diff_frac(small: np.ndarray, valid: np.ndarray, pixes, L=L1) -> np.ndarray:
    """FR[p, k, h] = 第 k+1+h 幀相對關鍵幀 k 的 16×16 變化格子比例（和 DiffMemo.full 逐位相同）；超出影片 = −1。"""
    T = small.shape[0]
    n = int(valid.sum())
    FR = np.full((len(pixes), T, L), -1.0)
    if n == 0:
        FR[:] = 0.0
        return FR
    flat = small.reshape(T, -1)[:, valid.ravel()]
    for h in range(L):
        a = h + 1
        if a >= T:
            break
        d = np.abs(flat[a:] - flat[:-a])
        for ip, pix in enumerate(pixes):
            FR[ip, : T - a, h] = (d > pix).sum(1) / n
    return FR


def simulate(eng, H, N, Ne, census, m, nb):
    """隔幀版的同步模擬。H：census → [band, T, K, r, d]（已套用 m）、差分 → [T, pix, g]（已套用 m）。
    census = (band_i, iK, ir, idd) 陣列組或 None（差分：pix_i, g_i 陣列組放在 N 之後的 tuple 由呼叫端給）。
    回傳 dict(acc [C,F], n_calls, max_gap, n_content, looks, ver_sum, sel_sum)。"""
    T, dn = eng.T, eng.dn
    kind, idx = census
    C = len(N)
    N, Ne = np.asarray(N, np.int64), np.asarray(Ne, np.int64)
    k = np.zeros(C, np.int64)
    acc = np.zeros((C, eng.F))
    n_calls = np.ones(C, np.int64)
    n_content = np.zeros(C, np.int64)
    max_gap = np.zeros(C, np.int64)
    looks = np.zeros(C, np.int64)
    ver = np.zeros(C, np.int64)
    sel = np.full(C, int(nb[0]), np.int64)
    act = np.arange(C)
    while act.size:
        kk = k[act]
        face = dn[kk] > 0
        if kind == "census":
            end = np.minimum(np.where(face, kk + N[act], kk + Ne[act]), T)
        else:
            end = np.minimum(kk + N[act], T)
        L = end - kk - 1
        trig = np.full(act.size, BIG, np.int64)
        if kind == "census":
            c = face
            if c.any():
                a = act[c]
                h = H[idx[0][a], kk[c], idx[1][a], idx[2][a], idx[3][a]].astype(np.int64)
                trig[c] = np.where(h < L[c], h, BIG)
            look_ok = face
        else:
            h = H[kk, idx[0][act], idx[1][act]].astype(np.int64)
            trig = np.where(h < L, h, BIG)
            look_ok = np.ones(act.size, bool)
        fired = trig < BIG
        j = np.where(fired, kk + 1 + trig, end)
        seg = j - kk
        nl = np.where(look_ok, (seg - np.where(fired, 0, 1)) // m, 0)
        looks[act] += nl
        ver[act] += nl * np.where(face, nb[kk], 0)
        add = np.empty((act.size, eng.F))
        add[face] = eng.D[kk[face], seg[face]]
        add[~face] = eng.E[j[~face]] - eng.E[kk[~face]]
        acc[act] += add
        max_gap[act] = np.maximum(max_gap[act], seg - 1)
        go = j < T
        n_calls[act[go]] += 1
        n_content[act[go & fired]] += 1
        sel[act[go]] += nb[np.minimum(j[go], T - 1)]
        k[act] = j
        act = act[go]
    return dict(acc=acc, n_calls=n_calls, max_gap=max_gap, n_content=n_content, looks=looks, ver_sum=ver, sel_sum=sel)


def comps_of(method, sim_row: dict, K, U) -> dict:
    """解析版的分項總時間（µs）：和 n6cost.trace(look_every = m) 的 summarize 相同。"""
    out = {"det": sim_row["n_calls"] * U["det"]}
    if method == "census_A":
        out["census_verify"] = sim_row["ver_sum"] * U["census_ver"][int(K)]
        out["census_select"] = sim_row["sel_sum"] * U["census_sel"][int(K)]
    else:
        out["diff"] = sim_row["looks"] * U["diff"]
        out["diff_ref"] = (sim_row["n_calls"] - sim_row["n_content"]) * U["diff"]
    return out


# ---------------------------------------------------------------- 逐影片
def job(args):
    cfg, ds, video = args
    t0 = time.time()
    from ..methods.census_gate import CensusMemo
    from ..methods.common import DIFF, EMPTY, TIMEOUT, VERIFY
    from . import n6cost
    from .data import load_video
    from .engine import Engine
    from .sweep import make_refs, metric_names

    G = grid(cfg)
    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    e = cfg["esl"]
    ev = dict(wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    c2 = copy.deepcopy(cfg)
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
    nb = np.minimum(eng.dn, n6cost.MAXDET)
    U = n6cost.unit_costs(ds)
    t_tab = time.time()
    acc0 = eng.eval_calls(np.arange(T))
    out = dict(T=T, cols=np.array(metric_names(list(refs))), M_every=np.concatenate([acc0[0], [acc0[1], acc0[2], acc0[3], T]]))
    # ---- 差分表
    gd = G["frame_diff_T"]
    pixes = sorted({float(x) for x in gd.pix})
    gs = sorted({float(x) for x in gd.g})
    FR = diff_frac(v.seq.small, v.seq.diff_valid, pixes)
    garr = np.array(gs)
    hitd = FR[:, :, :, None] > garr[None, None, None, :]              # [p, T, h, g]
    hitd = np.moveaxis(hitd, 2, 0)                                   # [h, p, T, g]
    Hd = {m: np.moveaxis(first_on_stride(hitd, m), 1, 0).astype(np.int16) for m in M_LIST}   # [T, p, g]
    del hitd
    # ---- census 表
    gc = G["census_A"]
    Ks = sorted({int(x) for x in gc.K})
    rs = sorted({float(x) for x in gc.r})
    dsg = sorted({int(x) for x in gc.d})
    bands = sorted({int(x) for x in gc.band})
    Hc = {m: np.full((len(bands), T, len(Ks), len(rs), len(dsg)), BIG, np.int16) for m in M_LIST}
    ds_arr = np.array(dsg)
    face = np.flatnonzero(eng.dn > 0)
    for ib, band in enumerate(bands):
        cm = CensusMemo(v.seq, band, eng.min_dist, max(Ks), L1)
        for k in face:
            hit_any = None
            for (ys, xs), hm in zip(cm.points(k), cm.ham(k)):
                P = len(ys)
                if P == 0 or hm.shape[0] == 0:
                    continue
                cs = np.cumsum(hm[:, :, None] > ds_arr[None, None, :], axis=1, dtype=np.int16)   # [L,P,nd]
                hk = np.zeros((hm.shape[0], len(Ks), len(rs), len(dsg)), bool)
                for iK, K in enumerate(Ks):
                    ke = min(K, P)
                    fails = cs[:, ke - 1, :]
                    Mth = np.array([math.ceil(r * ke) for r in rs])
                    hk[:, iK] = fails[:, None, :] >= Mth[None, :, None]
                hit_any = hk if hit_any is None else (hit_any | hk)
            if hit_any is not None:
                for m in M_LIST:
                    Hc[m][ib, k] = first_on_stride(hit_any, m)
            cm._pts.pop(k, None)
            cm._ham.pop(k, None)
    t_tab = time.time() - t_tab
    # ---- 模擬
    import zlib
    rng = np.random.default_rng(zlib.crc32(video.encode()))
    chk = dict(n=0, bad_counts=0, bad_cost=0)
    pid = {"frame_diff_T": (np.array([pixes.index(float(x)) for x in gd.pix]), np.array([gs.index(float(x)) for x in gd.g]))}
    cid = (np.array([bands.index(int(x)) for x in gc.band]), np.array([Ks.index(int(x)) for x in gc.K]),
           np.array([rs.index(float(x)) for x in gc.r]), np.array([dsg.index(int(x)) for x in gc.d]))
    for meth, g in (("frame_diff_T", gd), ("census_A", gc)):
        Ms, LK, VS, SS = [], [], [], []
        for m in M_LIST:
            if meth == "census_A":
                r = simulate(eng, Hc[m], g.N.to_numpy(), g.Ne.to_numpy(), ("census", cid), m, nb)
            else:
                r = simulate(eng, Hd[m], g.N.to_numpy(), g.N.to_numpy(), ("diff", pid["frame_diff_T"]), m, nb)
            Ms.append(np.concatenate([r["acc"], np.stack([r["n_calls"], r["max_gap"], r["n_content"], np.full(len(g), T)], 1)], 1))
            LK.append(r["looks"])
            VS.append(r["ver_sum"])
            SS.append(r["sel_sum"])
            # 抽查：純量呼叫序列 → eval_calls 計數、n6cost.trace(look_every = m) 分項
            for ci in rng.choice(len(g), size=min(N_CHECK, len(g)), replace=False):
                row = g.iloc[ci]
                N_ = int(row.N)
                if meth == "census_A":
                    Ne_ = int(row.Ne)
                    tab = Hc[m]
                    ix = (cid[0][ci], cid[1][ci], cid[2][ci], cid[3][ci])

                    def nxt(kk, N_=N_, Ne_=Ne_, tab=tab, ix=ix):
                        if eng.dn[kk] > 0:
                            end = min(kk + N_, T)
                            h = int(tab[ix[0], kk, ix[1], ix[2], ix[3]])
                            return (kk + 1 + h, VERIFY) if h < end - (kk + 1) else (end, TIMEOUT)
                        return min(kk + Ne_, T), EMPTY
                else:
                    tab = Hd[m]
                    ix = (pid["frame_diff_T"][0][ci], pid["frame_diff_T"][1][ci])

                    def nxt(kk, N_=N_, tab=tab, ix=ix):
                        end = min(kk + N_, T)
                        h = int(tab[kk, ix[0], ix[1]])
                        return (kk + 1 + h, DIFF) if h < end - (kk + 1) else (end, TIMEOUT)
                calls, reasons = eng.calls_of(nxt)
                a, n, mg, nc = eng.eval_calls(calls, reasons)
                vec = Ms[-1][ci]
                chk["n"] += 1
                if not (np.array_equal(a, vec[:eng.F]) and n == vec[eng.F] and mg == vec[eng.F + 1] and nc == vec[eng.F + 2]):
                    chk["bad_counts"] += 1
                c = np.zeros(T, bool)
                c[calls] = True
                tr = n6cost.summarize(n6cost.trace(meth, c, eng.dn, row.to_dict(), U, look_every=m))
                mine = comps_of(meth, dict(n_calls=vec[eng.F], n_content=vec[eng.F + 2], looks=LK[-1][ci], ver_sum=VS[-1][ci],
                                           sel_sum=SS[-1][ci]), row.get("K", 0), U)
                if any(abs(tr.get(k, 0.0) - x) > 1e-6 * max(1.0, abs(x)) for k, x in mine.items()) or \
                        abs(tr["total"] - sum(mine.values())) > 1e-6 * max(1.0, tr["total"]):
                    chk["bad_cost"] += 1
        out[f"M_{meth}"] = np.stack(Ms)                   # [nm, C, F+4]
        out[f"looks_{meth}"] = np.stack(LK)
        out[f"ver_{meth}"] = np.stack(VS)
        out[f"sel_{meth}"] = np.stack(SS)
    out["chk"] = np.array([chk["n"], chk["bad_counts"], chk["bad_cost"]])
    p = cache_v4(cfg) / "per_video" / ds / f"{video}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, p)
    return video, time.time() - t0, {"tables": t_tab, "chk": chk}


def cmd_run(cfg, workers):
    from ..run import run_isolated

    jobs, names, sizes = [], [], []
    for ds in DATASETS:
        for v in sorted(assign_folds(cfg, ds)):
            if (cache_v4(cfg) / "per_video" / ds / f"{v}.npz").exists():
                continue
            m = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds / v / "meta.json"
            jobs.append((cfg, ds, v))
            names.append(f"{ds}/{v}")
            sizes.append(json.loads(m.read_text(encoding="utf-8"))["n_frames"])
    order = np.argsort(sizes)[::-1] if jobs else []
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        c = res[2]["chk"]
        print(f"  v4 {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s [tables {res[2]['tables']:.0f}s] "
              f"抽查 {c['n']} 不同 {c['bad_counts']}/{c['bad_cost']} (elapsed {time.time() - t0:.0f}s)", flush=True)

    print(f"{len(jobs)} video jobs", flush=True)
    if jobs:
        run_isolated(job, jobs, workers, done, cache_v4(cfg) / "_tmp", names=names)
    print("done", flush=True)


# ---------------------------------------------------------------- 彙總
class VD:
    """一個資料集：逐影片計數 [V, nm, C, cols]、成本分項。"""

    def __init__(self, cfg, ds):
        from . import n6cost

        self.cfg, self.ds = cfg, ds
        folds = assign_folds(cfg, ds)
        self.videos = sorted(folds)
        self.fold = np.array([folds[v] for v in self.videos])
        self.G = grid(cfg)
        self.U = n6cost.unit_costs(ds)
        self.M, self.LK, self.VS, self.SS = ({m: [] for m in METHODS} for _ in range(4))
        self.every, self.chk = [], np.zeros(3, np.int64)
        for v in self.videos:
            with np.load(cache_v4(cfg) / "per_video" / ds / f"{v}.npz") as z:
                self.cols = [str(c) for c in z["cols"]]
                self.every.append(z["M_every"])
                self.chk += z["chk"]
                for m in METHODS:
                    self.M[m].append(z[f"M_{m}"])
                    self.LK[m].append(z[f"looks_{m}"])
                    self.VS[m].append(z[f"ver_{m}"])
                    self.SS[m].append(z[f"sel_{m}"])
        for m in METHODS:
            self.M[m] = np.stack(self.M[m])          # [V, nm, C, cols]
            self.LK[m] = np.stack(self.LK[m])        # [V, nm, C]
            self.VS[m] = np.stack(self.VS[m])
            self.SS[m] = np.stack(self.SS[m])
        self.every = np.stack(self.every)
        self.refs = [r for r in ("det", "gt") if f"{r}_tp" in self.cols]
        self.ig = self.cols.index("max_gap")

    def fsum(self, X, mask):
        """X [V, ..., cols] 在 mask 的影片上加總（最長不呼叫取最大）。"""
        S = X[mask].sum(0)
        S[..., self.ig] = X[mask][..., self.ig].max(0)
        return S

    def f1(self, X, ref):
        g = lambda f: X[..., self.cols.index(f"{ref}_{f}")]  # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            return 2 * g("tp") / (2 * g("tp") + g("fp") + g("fn"))

    def rate(self, X):
        return X[..., self.cols.index("n_calls")] / X[..., self.cols.index("T")]

    def comps(self, meth, mi, ci, mask) -> dict:
        K = self.G[meth].K.iloc[ci] if meth == "census_A" else 0
        X = self.M[meth][mask, mi, ci]
        r = dict(n_calls=X[:, self.cols.index("n_calls")].sum(), n_content=X[:, self.cols.index("n_content")].sum(),
                 looks=self.LK[meth][mask, mi, ci].sum(), ver_sum=self.VS[meth][mask, mi, ci].sum(), sel_sum=self.SS[meth][mask, mi, ci].sum())
        return comps_of(meth, r, K, self.U), float(X[:, self.cols.index("T")].sum())


def targets(cfg, vd: VD):
    """(ref, kind, val) 與每折（訓練折）的目標值。"""
    out = []
    t = cfg["esl"]["targets"]
    for ref in vd.refs:
        if ref == "det":
            for x in t["det"]:
                out.append((ref, "det", float(x), {f: float(x) for f in (0, 1)}))
        else:
            for x in t["gt_drop"]:
                tv = {}
                for f in (0, 1):
                    tr = 1 - f
                    E = vd.fsum(vd.every, vd.fold == tr)
                    tv[f] = float(vd.f1(E, ref) - float(x))
                out.append((ref, "gt_drop", float(x), tv))
    return out


def cmd_summary(cfg):
    from . import energy

    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    pm = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    from .analyze import Data

    rows_m, rows_sel, chk_rows = [], [], []
    for ds in DATASETS:
        t0 = time.time()
        vd = VD(cfg, ds)
        chk_rows.append(dict(dataset=ds, check="trace 抽查（計數／成本不同的設定數）", value=f"{vd.chk[0]} 組，不同 {vd.chk[1]}／{vd.chk[2]}",
                             ok=bool(vd.chk[1] == 0 and vd.chk[2] == 0)))
        # m = 1 與每幀都跑 = 主掃描
        d = Data(cfg, ds, with_v2=False)
        ids = {m: vd.G[m].cfg_id.to_numpy() for m in METHODS}
        PV = d.per_video([0] + list(ids["frame_diff_T"]) + list(ids["census_A"]))       # [V, C, cols]
        colmap = [d.cols.index(c) for c in vd.cols]
        assert d.videos == vd.videos
        bad_every = int((~np.isclose(PV[:, 0][:, colmap], vd.every, rtol=0, atol=0, equal_nan=True)).sum())
        nd = len(ids["frame_diff_T"])
        bad_m1 = {"frame_diff_T": int((~np.isclose(PV[:, 1:1 + nd][..., colmap], vd.M["frame_diff_T"][:, 0], rtol=0, atol=0, equal_nan=True)).sum()),
                  "census_A": int((~np.isclose(PV[:, 1 + nd:][..., colmap], vd.M["census_A"][:, 0], rtol=0, atol=0, equal_nan=True)).sum())}
        del PV
        chk_rows.append(dict(dataset=ds, check="每幀都跑的逐影片計數 = 主掃描（不同的格數）", value=bad_every, ok=bad_every == 0))
        for m in METHODS:
            chk_rows.append(dict(dataset=ds, check=f"{m} m = 1 每個設定的逐影片計數 = 主掃描（不同的格數）", value=bad_m1[m], ok=bad_m1[m] == 0))
        for ref, kind, val, tv in targets(cfg, vd):
            for meth in METHODS:
                g = vd.G[meth]
                cfgid = g.cfg_id.to_numpy()
                per_m = {}
                for mi, m in enumerate(M_LIST):
                    sel = {}
                    for f in (0, 1):
                        tr = 1 - f
                        S = vd.fsum(vd.M[meth][:, mi], vd.fold == tr)          # [C, cols]
                        f1 = vd.f1(S, ref)
                        cr = vd.rate(S)
                        ok = np.nan_to_num(f1, nan=-1) >= tv[f] - 1e-12
                        if not ok.any():
                            sel[f] = None
                            continue
                        i = np.flatnonzero(ok)[np.lexsort((cfgid[ok], -f1[ok], cr[ok]))[0]]
                        comp, Ttr = vd.comps(meth, mi, i, vd.fold == tr)
                        sel[f] = dict(ci=int(i), cfg_id=int(cfgid[i]), train_rate=float(cr[i]), train_f1=float(f1[i]),
                                      train_ms=sum(comp.values()) / Ttr / 1e3)
                    per_m[m] = sel
                    if all(sel.get(f) is not None for f in (0, 1)):
                        rows_m.append(dict(dataset=ds, ref=ref, target_kind=kind, target=val, method=meth, m=m,
                                           **_heldout(vd, meth, mi, sel, ref, ds, energy)))
                # 每折挑 m：訓練折每幀時間最低
                ch = {}
                for f in (0, 1):
                    cand = [(per_m[m][f]["train_ms"], m) for m in M_LIST if per_m[m].get(f) is not None]
                    ch[f] = min(cand)[1] if cand else None
                if all(ch[f] is not None for f in (0, 1)):
                    sel = {f: per_m[ch[f]][f] for f in (0, 1)}
                    mis = {f: M_LIST.index(ch[f]) for f in (0, 1)}
                    h = _heldout(vd, meth, mis, sel, ref, ds, energy)
                    rows_sel.append(dict(dataset=ds, ref=ref, target_kind=kind, target=val, method=meth, m_f0=ch[0], m_f1=ch[1],
                                         cfg_f0=sel[0]["cfg_id"], cfg_f1=sel[1]["cfg_id"],
                                         desc_f0=_desc(g, sel[0]["ci"], ch[0]), desc_f1=_desc(g, sel[1]["ci"], ch[1]), **h))
                # m = 1 = 主表
                pr = pm[(pm.dataset == ds) & (pm.ref == ref) & (pm.target_kind == kind) & np.isclose(pm.target, val) & (pm.method == meth)]
                if len(pr) and per_m[1].get(0) is not None:
                    pr = pr.iloc[0]
                    h1 = [r for r in rows_m if r["dataset"] == ds and r["ref"] == ref and r["target"] == val and r["method"] == meth and r["m"] == 1][0]
                    same_cfg = int(pr.cfg_f0) == per_m[1][0]["cfg_id"] and int(pr.cfg_f1) == per_m[1][1]["cfg_id"]
                    same_num = abs(h1["call_rate"] - pr.call_rate) < 1e-12 and abs(h1["f1"] - pr.f1) < 1e-12 and abs(h1["ms"] - pr.ms) < 1e-9
                    chk_rows.append(dict(dataset=ds, check=f"m = 1 = 主表：{meth} {ref} {kind} {val}",
                                         value=f"cfg {per_m[1][0]['cfg_id']}/{per_m[1][1]['cfg_id']} vs {int(pr.cfg_f0)}/{int(pr.cfg_f1)}；"
                                               f"ms {h1['ms']:.9f} vs {pr.ms:.9f}", ok=bool(same_cfg and same_num)))
        print(f"[{ds}] summary {time.time() - t0:.0f}s", flush=True)
    RM, RS, CK = pd.DataFrame(rows_m), pd.DataFrame(rows_sel), pd.DataFrame(chk_rows)
    RM.to_csv(od / "v4_by_m.csv", index=False)
    RS.to_csv(od / "v4_selected.csv", index=False)
    CK.to_csv(od / "v4_checks.csv", index=False)
    print(CK.to_string(index=False), flush=True)
    write_md(cfg, RM, RS, CK, pm)
    plot(cfg, RM, RS)
    print("wrote", od, flush=True)


def _desc(g, ci, m):
    r = g.iloc[ci]
    if r.method == "census_A":
        return f"m={m}, N={int(r.N)}, Ne={int(r.Ne)}, K={int(r.K)}, r={r.r:g}, d={int(r.d)}, band={int(r.band)}"
    return f"m={m}, N={int(r.N)}, g={r.g:g}, pix={r.pix:g}"


def _heldout(vd, meth, mi, sel, ref, ds, energy):
    """兩折留出（每折用該折挑出的設定）。mi = 一個 m 的索引，或 {fold: 索引}。"""
    mis = mi if isinstance(mi, dict) else {0: mi, 1: mi}
    X = None
    comp_tot, T = {}, 0.0
    for f in (0, 1):
        mask = vd.fold == f
        S = vd.fsum(vd.M[meth][:, mis[f], sel[f]["ci"]][:, None], mask)[0]
        if X is None:
            X = S.copy()
        else:
            g = X[vd.ig]
            X += S
            X[vd.ig] = max(g, S[vd.ig])
        comp, Tf = vd.comps(meth, mis[f], sel[f]["ci"], mask)
        for k, x in comp.items():
            comp_tot[k] = comp_tot.get(k, 0.0) + x
        T += Tf
    looks = sum(float(vd.LK[meth][vd.fold == f, mis[f], sel[f]["ci"]].sum()) for f in (0, 1))
    en = energy.frame_energy(comp_tot, T, ds)
    out = dict(call_rate=float(vd.rate(X)), f1=float(vd.f1(X, ref)), ms=sum(comp_tot.values()) / T / 1e3,
               gate_ms=(sum(comp_tot.values()) - comp_tot["det"]) / T / 1e3, det_ms=comp_tot["det"] / T / 1e3,
               looks_per_frame=looks / T, max_gap=float(X[vd.ig]),
               energy_whole_mJ=en["whole_mJ"], energy_above_mJ=en["above_mJ"], energy_whole_sdA_mJ=en["whole_sdA_mJ"],
               energy_above_sdA_mJ=en["above_sdA_mJ"],
               train_rate_f0=sel[0]["train_rate"], train_rate_f1=sel[1]["train_rate"], train_ms_f0=sel[0]["train_ms"], train_ms_f1=sel[1]["train_ms"])
    return out


# ---------------------------------------------------------------- 報告
PREREG = {("ami", 0.95): dict(m="8–10", ms="1.25–1.33"), ("ami", 0.98): dict(m="4–5", ms="1.90–2.03"),
          ("vw300", 0.95): dict(m="8–10", ms="1.41–1.49"), ("vw300", 0.98): dict(m="4–5", ms="2.22–2.34")}


def _tname(r):
    return f"F1 {r.target:.2f}" if r.target_kind == "det" else f"人工標註 −{r.target:.2f}"


def write_md(cfg, RM, RS, CK, pm):
    from . import energy

    od = out_dir(cfg)
    L = ["# V4：隔幀看（PC 重播；成本 = N6 板上單價）", "",
         "事前存檔：`docs/prereg/prereg_V4.md`（commit 9159bc9，跑之前提交）。做法見 `gate_sim/esl/v4_stride.py` 開頭。",
         "每個 m 照主掃描在訓練折挑其他參數（呼叫率最低），再在訓練折挑每幀時間最低的 m；數字都是兩折留出。", ""]
    L += ["## 一致性檢查", "", "| 資料集 | 檢查 | 結果 |", "|---|---|---|"]
    for ds in DATASETS:
        c = CK[CK.dataset == ds]
        for _, r in c[~c.check.str.startswith("m = 1 = 主表")].iterrows():
            L.append(f"| {ds} | {r.check} | {'相同' if r.ok else '不同'}（{r.value}） |")
        mm = c[c.check.str.startswith("m = 1 = 主表")]
        L.append(f"| {ds} | m = 1 挑到的設定、留出呼叫率、F1、每幀時間 = 主表（{len(mm)} 組） | {'全部相同' if mm.ok.all() else '有不同'} |")
    bad = CK[~CK.ok.astype(bool)]
    if len(bad):
        L += ["", "**有檢查沒過：**", "", bad.to_markdown(index=False)]
    L.append("")
    L += ["## 1. 挑到 m 的結果（兩折留出）", "",
          "| 資料集 | 目標 | 方法 | 挑到的 m（折 0／折 1） | 呼叫率 | F1 | 每幀時間（ms） | 閘門（ms） | 每幀能量 整板（mJ） | 扣掉底線（mJ） |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in RS.iterrows():
        L.append(f"| {r.dataset} | {_tname(r)} | {LABEL[r.method]} | {r.m_f0}／{r.m_f1} | {r.call_rate:.4f} | {r.f1:.4f} | {r.ms:.3f} | "
                 f"{r.gate_ms:.3f} | {r.energy_whole_mJ:.2f} | {r.energy_above_mJ:.3f} |")
    L.append("")
    # 和主表比
    L += ["## 2. 隔幀差分和主表比（每幀時間 ms；比例 = 隔幀差分 ÷ 對照 − 1）", "",
          "| 資料集 | 目標 | 隔幀差分 | 事前存檔預測 | fixed（定期） | BoxCensus（主表） | BoxCensus（隔幀） | 差分（m = 1，主表） | 比 fixed | 比 BoxCensus 主表 | 比 BoxCensus 隔幀 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in RS[RS.method == "frame_diff_T"].iterrows():
        q = pm[(pm.dataset == r.dataset) & (pm.ref == r.ref) & (pm.target_kind == r.target_kind) & np.isclose(pm.target, r.target)]
        fx = q[q.method == "fixed_best"].ms.iloc[0]
        ca = q[q.method == "census_A"].ms.iloc[0]
        d1 = q[q.method == "frame_diff_T"].ms.iloc[0]
        cm = RS[(RS.dataset == r.dataset) & (RS.ref == r.ref) & np.isclose(RS.target, r.target) & (RS.method == "census_A")]
        cmv = cm.ms.iloc[0] if len(cm) else np.nan
        pr = PREREG.get((r.dataset, r.target)) if r.target_kind == "det" else None
        prs = f"m {pr['m']}；{pr['ms']}" if pr else "—"
        L.append(f"| {r.dataset} | {_tname(r)} | {r.ms:.3f}（m {r.m_f0}／{r.m_f1}） | {prs} | {fx:.3f} | {ca:.3f} | {cmv:.3f} | {d1:.3f} | "
                 f"{r.ms / fx - 1:+.1%} | {r.ms / ca - 1:+.1%} | {r.ms / cmv - 1:+.1%} |")
    L += ["", "事前存檔的預測只有偵測器參考的 4 個目標有數字；人工標註三個目標的預測是「比定期偵測 −13% 到 +6%，比 BoxCensus 貴 33% 以上」。", ""]
    L += ["## 3. 達標時的呼叫率對 m（每個 m 各自挑參數，兩折留出）", "", "| 資料集 | 目標 | 方法 | " + " | ".join(f"m={m}" for m in M_LIST) + " |",
          "|---|---|---|" + "---|" * len(M_LIST)]
    for (ds, ref, kind, val, meth), g in RM.groupby(["dataset", "ref", "target_kind", "target", "method"], sort=False):
        vals = {int(r.m): r for _, r in g.iterrows()}
        nm = f"F1 {val:.2f}" if kind == "det" else f"人工標註 −{val:.2f}"
        L.append(f"| {ds} | {nm} | {LABEL[meth]} | " + " | ".join(f"{vals[m].call_rate:.4f}" if m in vals else "—" for m in M_LIST) + " |")
    L += ["", "每幀時間對 m："]
    L += ["", "| 資料集 | 目標 | 方法 | " + " | ".join(f"m={m}" for m in M_LIST) + " |", "|---|---|---|" + "---|" * len(M_LIST)]
    for (ds, ref, kind, val, meth), g in RM.groupby(["dataset", "ref", "target_kind", "target", "method"], sort=False):
        vals = {int(r.m): r for _, r in g.iterrows()}
        nm = f"F1 {val:.2f}" if kind == "det" else f"人工標註 −{val:.2f}"
        L.append(f"| {ds} | {nm} | {LABEL[meth]} | " + " | ".join(f"{vals[m].ms:.3f}" if m in vals else "—" for m in M_LIST) + " |")
    L += ["", "## 檔案", "", "- `v4_selected.csv`：挑到 m 的結果（設定、呼叫率、F1、每幀時間、能量兩欄與 Type A 標準差）",
          "- `v4_by_m.csv`：每個 m 各自挑參數的留出結果", "- `v4_checks.csv`：一致性檢查", "- `v4_rate_vs_m.png`：達標時的呼叫率對 m",
          f"- 能量常數：`energy.constants`（Type B 分流電阻 ±{energy.TYPE_B_REL:.0%} 另計）", ""]
    (od / "V4.md").write_text("\n".join(L), encoding="utf-8")


def plot(cfg, RM, RS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    col = {"frame_diff_T": "#eb6834", "census_A": "#2a78d6"}
    panels = [(ds, ref, kind, val) for (ds, ref, kind, val), _ in RM.groupby(["dataset", "ref", "target_kind", "target"], sort=False)]
    nc = 3
    nr = int(np.ceil(len(panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(11, 3.1 * nr), squeeze=False)
    for ax, (ds, ref, kind, val) in zip(axes.ravel(), panels):
        for meth in METHODS:
            g = RM[(RM.dataset == ds) & (RM.ref == ref) & (RM.target_kind == kind) & np.isclose(RM.target, val) & (RM.method == meth)].sort_values("m")
            ax.plot(g.m, g.call_rate, color=col[meth], lw=2, marker="o", ms=5, mec="white", mew=1.2, label=LABEL[meth])
            s = RS[(RS.dataset == ds) & (RS.ref == ref) & (RS.target_kind == kind) & np.isclose(RS.target, val) & (RS.method == meth)]
            if len(s):
                for mm in {int(s.m_f0.iloc[0]), int(s.m_f1.iloc[0])}:
                    y = g[g.m == mm].call_rate
                    if len(y):
                        ax.scatter([mm], y, s=90, facecolor="none", edgecolor=col[meth], linewidth=1.6, zorder=4)
        nm = f"F1 {val:.2f}" if kind == "det" else f"人工標註 -{val:.2f}"          # 圖的字型沒有 ≥、−
        ax.set_title(f"{'AMI' if ds == 'ami' else '300-VW'}，{nm}", fontsize=10)
        ax.set_xticks(M_LIST)
        ax.grid(True, color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("看的間隔 m（幀）")
    for ax in axes[:, 0]:
        ax.set_ylabel("留出呼叫率")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("V4：達標時的呼叫率對 m（每個 m 在訓練折重挑參數；空心圈 = 用訓練折每幀時間挑到的 m）", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out_dir(cfg) / "v4_rate_vs_m.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    if a.cmd == "run":
        cmd_run(cfg, a.workers)
    else:
        cmd_summary(cfg)


if __name__ == "__main__":
    main()
