"""V3：每看一次的誤報率（2026-12-28 使用者要求；PC 分析，不上板，不動現有結果與論文表格）。
事前存檔：docs/prereg/prereg_V3.md（跑之前提交，commit 9159bc9）。

方法（參數 = 主表各折在訓練折挑出、用在留出折的那組；偵測器參考 F1 0.95、0.98；人工標註先不做）：
  census_A            主表的 census A（＝BoxCensus）
  census_K8…K32       BoxCensus 全域設定 r 0.7、d 8、band 10、N 30、Ne 30，只換 K（不針對目標挑，看 α 和 K 的關係）
  sad                 SAD 消融（同樣取樣點，比較方式換成 SAD；設定來自 results/esl_w16/ablation_sad）
  frame_diff_T        16×16 差分＋逾時
  statues_T           Statues＋逾時
  vigil_adapt         VIGIL-Adapted（θ 在驗證集挑），seed 42／43／44 各自算，摘要取平均
  不含 orb_ncc、kalman（它們會更新框）。

定義（使用者 2026-12-28 定案）：
  框齡 a      第 t 幀距上一次呼叫 k（k < t）的幀數 t − k。
  看          閘門在第 t 幀做判斷：框齡 1 … 逾時−1。BoxCensus／SAD 只在上一次偵測有臉（偵測器輸出 ≥ 1 個框）時看，
              沒臉時每 Ne 幀定期呼叫、不看；全畫面閘門（差分、Statues、VIGIL）有臉、沒臉都看。逾時那一幀不算看。
  過期        第 t 幀沿用第 k 幀的框，用主實驗的評估（IoU 0.5、16 px、不評估區域）有 FP 或 FN；資料 = 壽命模型的快取
              （cache/lifetime/<results>/<ds>/<video>.npz 的 det_C）。L(k) = 第一個過期的框齡（≤ 30）。
  誤報／命中  觸發時框齡 a < L(k) = 誤報；a ≥ L(k) = 命中（以第一次過期為界）。命中當下框又能用（過期後恢復）的另外數。
  延遲        過期後才呼叫（命中，或逾時且 L(k) < a）：a − L(k)；0 = 過期那一幀就呼叫。
  α_u         Kaplan–Meier：框齡 u 的觸發數 ÷ 框齡 u 還沒觸發、還沒過期（u < L(k)）、還沒逾時的看；過期、逾時、影片結尾當設限。
              Z(u) = Π_{v=1..u} (1 − α_v)，Z(0) = 1。單一值 α = 所有還沒過期的看的觸發比例；(1 − α)^u 當對照。
  S(u)        P(L > u)。兩條：所有起點（後面有完整 30 幀的起點，同壽命模型）、呼叫當下（這個方法實際呼叫的幀，同樣限完整 30 幀）。
              有臉、沒臉依起點那一幀的偵測器輸出分開。沒臉狀態的 L = 到第一次出現 FN 的框齡（沒框不會有 FP）。
  H           有臉：H = Σ_{u<N} S臉(u)·Z臉(u)。沒臉：BoxCensus／SAD 不看 → H = Σ_{u<Ne} S空(u)；全畫面閘門 → Σ_{u<N} S空(u)·Z空(u)。
  預測        a_pred = F ÷ Σ w·H，F = 實測好幀比例（沒有 FP、也沒有 FN 的幀 ÷ 全部幀），w = 實測的週期起點比例
              （每折、每個狀態一格；兩折的設定不同，H 逐折算）。有臉、沒臉各自也報：a_pred,s = F_s ÷ H_s。
  實際        呼叫次數 ÷ 幀數（含第 0 幀，和主表相同）＝ F ÷ mean(G1 + R)：每個週期 G1 = min(L(k), 週期長度)、
              R = 第一次過期之後、下一次呼叫之前又變回能用的好幀。
  誤差拆解    (a_所有起點 − a_實際) ÷ a_實際 = [S 的差 (a_所有起點 − a_呼叫當下) + 其他 (a_呼叫當下 − F/mean G1)
              + 過期後恢復的好幀 (F/mean G1 − a_實際)] ÷ a_實際，三筆相加剛好等於總誤差。

一致性檢查（必須逐位相同）：每個方法的留出呼叫率、F1 = 主表／SAD 表／VIGIL 表；K 掃描的逐影片計數 = 主掃描；
好幀數 ΣG1 + ΣR = 逐幀直接數的好幀。

用法（$C = -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml）：
  python -m gate_sim.esl.v3_looks $C kcalls      # K 掃描的呼叫序列（逐影片 run_isolated）→ cache/v3/<results 名>/kcalls/
  python -m gate_sim.esl.v3_looks $C run         # 逐次看、逐次呼叫的紀錄與彙總 → results/esl_w16/v3/
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, resolve_path
from .analyze import Data, esl_out
from .folds import assign_folds
from .lifetime import R, expired_matrix, lifetimes
from .lifetime import part_dir as life_dir

DATASETS = ("ami", "vw300")
TARGETS = (0.95, 0.98)
KS = (8, 12, 20, 32)
GLOBAL = dict(N=30, Ne=30, r=0.7, d=8, band=10)
SEEDS = (42, 43, 44)
CENSUS_KIND = {"census_A", "sad"} | {f"census_K{k}" for k in KS}
TIMEOUT, FP, HIT = 0, 1, 2

# 事前存檔（docs/prereg/prereg_V3.md）的反推每看一次誤報率（%）
PREREG = {("ami", 0.95): dict(census_A=1.4, frame_diff_T=2.4, statues_T=5.1, vigil_adapt=4.5, spec=4.6, census_face=1.6),
          ("ami", 0.98): dict(census_A=4.3, frame_diff_T=4.7, statues_T=10.2, vigil_adapt=15.9, spec=12.6, census_face=4.8),
          ("vw300", 0.95): dict(census_A=1.6, frame_diff_T=3.3, statues_T=5.0, vigil_adapt=8.8, spec=5.1),
          ("vw300", 0.98): dict(census_A=4.4, frame_diff_T=6.4, statues_T=10.3, vigil_adapt=27.1, spec=10.4)}
LABEL = {"census_A": "BoxCensus", "sad": "SAD（同樣取樣點）", "frame_diff_T": "16×16 差分", "statues_T": "Statues",
         "vigil_adapt": "VIGIL-Adapted", **{f"census_K{k}": f"BoxCensus K={k}（全域設定）" for k in KS}}


def out_dir(cfg) -> Path:
    return esl_out(cfg) / "v3"


def cache_v3(cfg) -> Path:
    return resolve_path(cfg["paths"]["cache_dir"]) / "v3" / resolve_path(cfg["paths"]["results_dir"]).name


def k_ids(cfg) -> dict:
    """全域設定的 K → 主掃描 cfg_id。"""
    from .sweep import config_table

    t = config_table(cfg)
    m = (t.method == "census_A")
    for k, v in GLOBAL.items():
        m &= np.isclose(t[k].astype(float), float(v))
    return {int(r.K): int(r.cfg_id) for r in t[m].itertuples()}


# ---------------------------------------------------------------- K 掃描的呼叫序列（Engine 重新模擬）
def job_kcalls(args):
    cfg, ds, video, ids = args
    t0 = time.time()
    from .data import load_video
    from .engine import Engine
    from .sweep import make_refs

    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    e = cfg["esl"]
    ev = dict(wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    c2 = copy.deepcopy(cfg)
    m = c2["methods"]
    m["census_gate"].update(K=list(KS), r=[GLOBAL["r"]], d=[GLOBAL["d"]], band=[GLOBAL["band"]], N=[GLOBAL["N"]],
                            Ne=[GLOBAL["Ne"]], g=[0.1], pix=[15])
    m["diff_family"].update(N=[GLOBAL["N"]], Ne=[GLOBAL["Ne"]], g=[0.1], pix=[15])
    m["fixed_skip"]["N"] = [GLOBAL["N"]]
    m["fixed_skip_E"].update(N=[GLOBAL["N"]], Ne=[GLOBAL["Ne"]])
    eng = Engine(v, c2, refs, **ev)
    out = {}
    for iK, K in enumerate(KS):
        calls, reasons = eng.calls_of(eng.nxt_gate(GLOBAL["N"], GLOBAL["Ne"], census=(0, iK, 0, 0)))
        acc, n_calls, max_gap, n_content = eng.eval_calls(calls, reasons)
        c = np.zeros(v.T, bool)
        c[calls] = True
        out[f"calls_K{K}"] = np.packbits(c)
        out[f"M_K{K}"] = np.concatenate([acc, [n_calls, max_gap, n_content, v.T]])
    from .sweep import metric_names
    p = cache_v3(cfg) / "kcalls" / ds / f"{video}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez_compressed(tmp, cols=np.array(metric_names(list(refs))), T=v.T, **out)
    os.replace(tmp, p)
    return video, time.time() - t0


def cmd_kcalls(cfg, workers):
    from ..run import run_isolated

    jobs, names = [], []
    ids = k_ids(cfg)
    for ds in DATASETS:
        for v in sorted(assign_folds(cfg, ds)):
            if (cache_v3(cfg) / "kcalls" / ds / f"{v}.npz").exists():
                continue
            jobs.append((cfg, ds, v, ids))
            names.append(f"{ds}/{v}")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  kcalls {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    print(f"{len(jobs)} video jobs", flush=True)
    if jobs:
        run_isolated(job_kcalls, jobs, workers, done, cache_v3(cfg) / "_tmp", names=names)
    print("done", flush=True)


# ---------------------------------------------------------------- 要跑的設定
_SAD_RX = re.compile(r"K=(\d+), N=(\d+), Ne=(\d+), band=(\d+), r=([\d.]+), tau=([\d.]+)")


def specs(cfg, ds) -> list:
    """每個要分析的設定：dict(key, method, target, seed, kind, per_fold={0: dict(src, N, Ne), 1: …}, ref 數字)。"""
    from .sweep import config_table

    ct = config_table(cfg).set_index("cfg_id")
    out = []
    pm = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    for meth in ("census_A", "frame_diff_T", "statues_T"):
        for tg in TARGETS:
            r = pm[(pm.dataset == ds) & (pm.ref == "det") & (pm.target_kind == "det") & np.isclose(pm.target, tg) & (pm.method == meth)].iloc[0]
            pf = {}
            for f in (0, 1):
                cid = int(r[f"cfg_f{f}"])
                c = ct.loc[cid]
                pf[f] = dict(src=("paper", cid), N=int(c.N), Ne=int(c.Ne) if meth == "census_A" else None, desc=r[f"desc_f{f}"])
            out.append(dict(key=f"{meth}@{tg}", method=meth, target=tg, seed=None, per_fold=pf,
                            ref_call_rate=float(r.call_rate), ref_f1=float(r.f1)))
    kid = k_ids(cfg)
    for K in KS:
        pf = {f: dict(src=("kcalls", K), N=GLOBAL["N"], Ne=GLOBAL["Ne"], desc=f"cfg {kid[K]}") for f in (0, 1)}
        out.append(dict(key=f"census_K{K}", method=f"census_K{K}", target=None, seed=None, per_fold=pf, cfg_id=kid[K]))
    sad = pd.read_csv(esl_out(cfg) / "ablation_sad" / "ablation_sad.csv")
    plan = json.loads((esl_out(cfg) / "ablation_sad" / "plan.json").read_text(encoding="utf-8"))
    bases, taus = plan["plans"][ds]["bases"], plan["taus"]
    rs = [float(x) for x in cfg["methods"]["census_gate"]["r"]]
    for tg in TARGETS:
        r = sad[(sad.dataset == ds) & (sad.ref == "det") & np.isclose(sad.target, tg)].iloc[0]
        pf = {}
        for f in (0, 1):
            K, N, Ne, band, rr, tau = _SAD_RX.search(r[f"sad_desc_f{f}"]).groups()
            bi = bases.index([int(K), int(N), int(Ne), int(band)])
            key = (bi, rs.index(float(rr)), [float(x) for x in taus].index(float(tau)))
            pf[f] = dict(src=("sad", key), N=int(N), Ne=int(Ne), desc=r[f"sad_desc_f{f}"])
        out.append(dict(key=f"sad@{tg}", method="sad", target=tg, seed=None, per_fold=pf,
                        ref_call_rate=float(r.sad_call_rate), ref_f1=float(r.sad_f1)))
    vh = pd.read_csv(esl_out(cfg) / "vigil" / "vigil_heldout.csv")
    vt = pd.read_csv(esl_out(cfg) / "vigil" / "configs.csv")
    for tg in TARGETS:
        for sd in SEEDS:
            r = vh[(vh.dataset == ds) & (vh.ref == "det") & (vh.set == "main") & (vh.target_kind == "det") & np.isclose(vh.target, tg)
                   & (vh.version == "adapt") & (vh.rule == "val") & (vh.seed == sd)].iloc[0]
            pf = {}
            for f in (0, 1):
                cid = int(r[f"cfg_f{f}"])
                pf[f] = dict(src=("vigil", cid), N=int(vt.loc[cid, "Amax"]), Ne=None, desc=f"θ cfg {cid}（{vt.loc[cid, 'model']}）")
            out.append(dict(key=f"vigil_adapt@{tg}@s{sd}", method="vigil_adapt", target=tg, seed=sd, per_fold=pf,
                            ref_call_rate=float(r.call_rate), ref_f1=float(r.f1)))
    return out


# ---------------------------------------------------------------- 呼叫序列來源
class Sources:
    def __init__(self, cfg, ds):
        self.cfg, self.ds = cfg, ds
        self.vt = pd.read_csv(esl_out(cfg) / "vigil" / "configs.csv")
        self.vpos = {}
        for mid, g in self.vt.groupby("model", sort=False):
            for j, cid in enumerate(g.cfg_id):
                self.vpos[int(cid)] = (mid, j)

    def load(self, video):
        cfg, ds = self.cfg, self.ds
        self.video = video
        with np.load(esl_out(cfg) / "paper" / "calls" / ds / f"{video}.npz") as z:
            self.T = int(z["T"])
            self.paper = dict(zip((int(x) for x in z["cfg_id"]), z["calls"]))
        with np.load(esl_out(cfg) / "ablation_sad" / "per_video" / ds / f"{video}.npz") as z:
            self.sad = {tuple(int(y) for y in k): c for k, c in zip(z["sad_keys"], z["C_sad"])}
        with np.load(cache_v3(cfg) / "kcalls" / ds / f"{video}.npz") as z:
            self.kc = {K: z[f"calls_K{K}"] for K in KS}
            self.kM = {K: z[f"M_K{K}"] for K in KS}
            self.kcols = [str(c) for c in z["cols"]]
        self._vz = None

    def calls(self, src) -> np.ndarray:
        kind, key = src
        T = self.T
        if kind == "paper":
            pk = self.paper[int(key)]
        elif kind == "sad":
            pk = self.sad[tuple(key)]
        elif kind == "kcalls":
            pk = self.kc[int(key)]
        elif kind == "vigil":
            if self._vz is None:
                from .vigil import sweep_path
                with np.load(sweep_path(self.cfg, self.ds, self.video)) as z:
                    self._vz = {k: z[k] for k in z.files if k.startswith("calls__")}
            mid, j = self.vpos[int(key)]
            pk = self._vz[f"calls__{mid}"][j]
        else:
            raise ValueError(kind)
        return np.unpackbits(pk, count=T).astype(bool)


# ---------------------------------------------------------------- 一支影片、一個設定
def analyze_run(called, dn, E, L, full, C, N, Ne, census_kind, m=1):
    """回傳 (looks dict, calls dict, cycles dict, frame 統計 dict)。E [R, T]、L [T]、full [T]、C [R, T, 3]。
    m = 隔幀（V4b）：只有框齡是 m 的倍數的幀算看；m = 1 = V3。"""
    T = len(called)
    idx = np.flatnonzero(called)
    assert idx[0] == 0
    t = np.arange(T)
    # 非嚴格：最後一次呼叫 ≤ t（評估用）；嚴格：最後一次呼叫 < t（看、呼叫歸屬用）
    kp = idx[np.searchsorted(idx, t, side="right") - 1]
    a0 = t - kp
    assert a0.max() < R, "最長不呼叫超過 29"
    good = ~E[a0, kp]
    cnt = C[a0, kp].astype(np.int64)                              # (tp, fp, fn)
    ks = idx[np.maximum(np.searchsorted(idx, t, side="left") - 1, 0)]
    valid = t >= 1
    age = np.where(valid, t - ks, 0)
    face = dn[ks] > 0
    lim = np.where(face | (not census_kind), N, Ne)
    assert (age[valid & ~called] < lim[valid & ~called]).all()
    to = called & valid & (age >= lim)
    assert (age[to] == lim[to]).all()
    looked = valid & ~to & (face if census_kind else True) & (age % m == 0)
    assert not (called & valid & ~to & ~looked).any(), "沒看卻在逾時前呼叫"
    trig = called & looked
    ac = np.minimum(age, R - 1)
    usable = ~E[ac, ks]
    before = age < L[ks]
    lk = np.flatnonzero(looked)
    looks = dict(t=lk.astype(np.int32), face=face[lk], age=age[lk].astype(np.int8), trig=trig[lk], usable=usable[lk], before=before[lk])
    cj = idx[1:]
    k_ = ks[cj]
    a_ = age[cj]
    reason = np.where(to[cj], TIMEOUT, np.where(a_ < L[k_], FP, HIT))
    exp_before = np.where(to[cj], L[k_] < a_, reason == HIT)
    delay = np.where(exp_before, a_ - L[k_], -1)
    calls = dict(t=cj.astype(np.int32), face=face[cj], age=a_.astype(np.int8), reason=reason.astype(np.int8),
                 recovered=(reason == HIT) & usable[cj], delay=delay.astype(np.int16), newL=L[cj].astype(np.int8),
                 newL_cens=~full[cj], keyL=L[k_].astype(np.int8))
    # 週期（起點 = 每次呼叫，含第 0 幀）
    nxt = np.append(idx[1:], T)
    ln = nxt - idx
    after = a0 >= L[kp]
    cyc_id = np.searchsorted(idx, t, side="right") - 1
    G1 = np.bincount(cyc_id, weights=(good & ~after), minlength=len(idx))
    Rr = np.bincount(cyc_id, weights=(good & after), minlength=len(idx))
    assert np.array_equal(G1, np.minimum(L[idx], ln)), "G1 ≠ min(L, 週期長度)"
    cycles = dict(k=idx, face=dn[idx] > 0, len=ln, G1=G1.astype(np.int64), R=Rr.astype(np.int64))
    fr = dict(T=T, n_calls=len(idx), good=int(good.sum()), tp=int(cnt[:, 0].sum()), fp=int(cnt[:, 1].sum()), fn=int(cnt[:, 2].sum()))
    assert fr["good"] == int(G1.sum() + Rr.sum())
    return looks, calls, cycles, fr


# ---------------------------------------------------------------- 彙總用的累加器
def _new_acc():
    return dict(T=0, n_calls=0, good=0, tp=0, fp=0, fn=0,
                st={s: dict(cycles=0, frames=0, good=0, G1=0, R=0, n=np.zeros(R, np.int64), d=np.zeros(R, np.int64),
                            looks=0, looks_before=0, trig=0, fp=0, hit=0, recovered=0, timeout=0, timeout_exp=0,
                            delay_sum=0, delay_n=0, hit_delay_sum=0, hit_n=0, Lcall=np.zeros(R + 1, np.int64))
                    for s in ("face", "empty")})


def _add(acc, looks, calls, cyc, fr):
    for k in ("T", "n_calls", "good", "tp", "fp", "fn"):
        acc[k] += fr[k]
    for s, fs in (("face", True), ("empty", False)):
        a = acc["st"][s]
        m = cyc["face"] == fs
        a["cycles"] += int(m.sum())
        a["frames"] += int(cyc["len"][m].sum())
        a["G1"] += int(cyc["G1"][m].sum())
        a["R"] += int(cyc["R"][m].sum())
        a["good"] += int(cyc["G1"][m].sum() + cyc["R"][m].sum())
        lm = looks["face"] == fs
        b = lm & looks["before"]
        a["looks"] += int(lm.sum())
        a["looks_before"] += int(b.sum())
        a["n"] += np.bincount(looks["age"][b].astype(np.int64), minlength=R)[:R]
        a["d"] += np.bincount(looks["age"][b & looks["trig"]].astype(np.int64), minlength=R)[:R]
        cm = calls["face"] == fs
        a["trig"] += int((cm & (calls["reason"] != TIMEOUT)).sum())
        a["fp"] += int((cm & (calls["reason"] == FP)).sum())
        a["hit"] += int((cm & (calls["reason"] == HIT)).sum())
        a["recovered"] += int((cm & calls["recovered"]).sum())
        a["timeout"] += int((cm & (calls["reason"] == TIMEOUT)).sum())
        a["timeout_exp"] += int((cm & (calls["reason"] == TIMEOUT) & (calls["delay"] >= 0)).sum())
        dm = cm & (calls["delay"] >= 0)
        a["delay_sum"] += int(calls["delay"][dm].sum())
        a["delay_n"] += int(dm.sum())
        hm = cm & (calls["reason"] == HIT)
        a["hit_delay_sum"] += int(calls["delay"][hm].sum())
        a["hit_n"] += int(hm.sum())
    return acc


def _surv(hist):
    """L 的直方圖 [0..R] → S(u) = P(L > u)，u = 0..R−1。"""
    n = hist.sum()
    if n == 0:
        return np.full(R, np.nan)
    return 1.0 - np.cumsum(hist)[:R] / n


def _km(n, d):
    al = np.where(n > 0, d / np.maximum(n, 1), 0.0)
    al[0] = 0.0
    return np.cumprod(1.0 - al), al


def _H(S, Z, lim):
    return float(np.sum(S[:lim] * Z[:lim]))


# ---------------------------------------------------------------- 主流程
def cmd_run(cfg):
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    lc = cache_v3(cfg) / "looks"
    from . import n6cost

    all_rows, pred_rows, km_rows, s_rows, chk_rows, call_frames = [], [], [], [], [], []
    for ds in DATASETS:
        t0 = time.time()
        folds = assign_folds(cfg, ds)
        videos = sorted(folds)
        SP = specs(cfg, ds)
        src = Sources(cfg, ds)
        acc = {(sp["key"], f): _new_acc() for sp in SP for f in (0, 1)}
        Lall = {(f, s): np.zeros(R + 1, np.int64) for f in (0, 1) for s in ("face", "empty")}
        logs = {sp["key"]: dict(looks=[], calls=[]) for sp in SP}
        d = Data(cfg, ds, with_v2=False)
        kid = k_ids(cfg)
        PV = d.per_video([kid[K] for K in KS])                         # [V, 4, cols]
        kmis = 0
        for vi, v in enumerate(videos):
            f = folds[v]
            with np.load(life_dir(cfg) / ds / f"{v}.npz") as z:
                C = z["det_C"]
                T = int(z["T"])
            E = expired_matrix(C, T)
            L, full = lifetimes(E, T)
            dn = n6cost.dets_count(cfg, ds, v, T)
            src.load(v)
            assert src.T == T
            for s, fs in (("face", True), ("empty", False)):
                m = full & ((dn > 0) == fs)
                Lall[(f, s)] += np.bincount(L[m], minlength=R + 1)
            # K 掃描的逐影片計數 = 主掃描
            for iK, K in enumerate(KS):
                mine = dict(zip(src.kcols + ["n_calls", "max_gap", "n_content", "T"], src.kM[K]))
                ref = PV[d.videos.index(v), iK]
                for c, x in mine.items():
                    y = ref[d.cols.index(c)]
                    if not (x == y or (np.isnan(x) and np.isnan(y))):
                        kmis += 1
            for sp in SP:
                pf = sp["per_fold"][f]
                called = src.calls(pf["src"])
                lo, ca, cy, fr = analyze_run(called, dn, E, L, full, C, pf["N"], pf["Ne"], sp["method"] in CENSUS_KIND)
                _add(acc[(sp["key"], f)], lo, ca, cy, fr)
                a = acc[(sp["key"], f)]
                for s, fs in (("face", True), ("empty", False)):
                    m = full[cy["k"]] & (cy["face"] == fs)
                    a["st"][s]["Lcall"] += np.bincount(L[cy["k"][m]], minlength=R + 1)
                lo["vid"] = np.full(len(lo["t"]), vi, np.int16)
                ca["vid"] = np.full(len(ca["t"]), vi, np.int16)
                logs[sp["key"]]["looks"].append(lo)
                logs[sp["key"]]["calls"].append(ca)
        print(f"[{ds}] replay {time.time() - t0:.0f}s, K 掃描計數不同 {kmis}", flush=True)
        chk_rows.append(dict(dataset=ds, check="K 掃描逐影片計數 = 主掃描（不同的格數）", value=kmis, ok=kmis == 0))
        # 存逐次看、逐次呼叫的紀錄
        (lc / ds).mkdir(parents=True, exist_ok=True)
        for sp in SP:
            for kind in ("looks", "calls"):
                parts = logs[sp["key"]][kind]
                arr = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                np.savez_compressed(lc / ds / f"{kind}_{sp['key'].replace('@', '_')}.npz", videos=np.array(videos), **arr)
            ca = {k: np.concatenate([p[k] for p in logs[sp["key"]]["calls"]]) for k in logs[sp["key"]]["calls"][0]}
            call_frames.append(pd.DataFrame(dict(dataset=ds, run=sp["key"], video=np.array(videos)[ca["vid"]], frame=ca["t"],
                                                 face=ca["face"].astype(int), age=ca["age"],
                                                 reason=np.array(["timeout", "fp", "hit"])[ca["reason"]],
                                                 recovered=ca["recovered"].astype(int), delay=ca["delay"], keyL=ca["keyL"],
                                                 newL=ca["newL"], newL_censored=ca["newL_cens"].astype(int))))
        logs.clear()
        # 彙總
        for sp in SP:
            A = [acc[(sp["key"], f)] for f in (0, 1)]
            tot = {k: sum(a[k] for a in A) for k in ("T", "n_calls", "good", "tp", "fp", "fn")}
            a_act = tot["n_calls"] / tot["T"]
            F = tot["good"] / tot["T"]
            f1 = 2 * tot["tp"] / (2 * tot["tp"] + tot["fp"] + tot["fn"])
            row = dict(dataset=ds, run=sp["key"], method=sp["method"], target=sp["target"], seed=sp["seed"],
                       desc_f0=sp["per_fold"][0]["desc"], desc_f1=sp["per_fold"][1]["desc"], call_rate=a_act, F_good=F, f1=f1)
            if "ref_call_rate" in sp:
                row.update(ref_call_rate=sp["ref_call_rate"], ref_f1=sp["ref_f1"])
                ok = abs(a_act - sp["ref_call_rate"]) <= 1e-12 * max(1, a_act) and abs(f1 - sp["ref_f1"]) <= 1e-12
                chk_rows.append(dict(dataset=ds, check=f"{sp['key']} 留出呼叫率與 F1 = 來源表",
                                     value=f"{a_act:.10f}/{f1:.10f} vs {sp['ref_call_rate']:.10f}/{sp['ref_f1']:.10f}", ok=bool(ok)))
            # α（兩折合併）
            for s in ("face", "empty", "all"):
                ss = ("face", "empty") if s == "all" else (s,)
                n = sum(a["st"][x]["n"] for a in A for x in ss)
                dd = sum(a["st"][x]["d"] for a in A for x in ss)
                row[f"alpha_{s}"] = dd.sum() / n.sum() if n.sum() else np.nan
                row[f"looks_before_{s}"] = int(n.sum())
                Z, al = _km(n, dd)
                for u in range(1, R):
                    km_rows.append(dict(dataset=ds, run=sp["key"], state=s, u=u, n=int(n[u]), d=int(dd[u]), alpha_u=al[u] if n[u] else np.nan, Z=Z[u]))
            for s in ("face", "empty"):
                st = [a["st"][s] for a in A]
                g = lambda k: sum(x[k] for x in st)  # noqa: E731
                row[f"looks_{s}"] = g("looks")
                row[f"fp_{s}"], row[f"hit_{s}"], row[f"recovered_{s}"] = g("fp"), g("hit"), g("recovered")
                row[f"timeout_{s}"], row[f"timeout_exp_{s}"] = g("timeout"), g("timeout_exp")
                row[f"mean_delay_{s}"] = g("delay_sum") / g("delay_n") if g("delay_n") else np.nan
                row[f"mean_hit_delay_{s}"] = g("hit_delay_sum") / g("hit_n") if g("hit_n") else np.nan
                row[f"cycles_{s}"], row[f"frames_{s}"] = g("cycles"), g("frames")
            # 預測（逐折、逐狀態）
            comp = {}
            for f, a in zip((0, 1), A):
                pf = sp["per_fold"][f]
                for s in ("face", "empty"):
                    st = a["st"][s]
                    Z, _ = _km(st["n"], st["d"])
                    al1 = st["d"].sum() / st["n"].sum() if st["n"].sum() else 0.0
                    Zc = (1 - al1) ** np.arange(R)
                    lim = pf["N"] if (s == "face" or sp["method"] not in CENSUS_KIND) else pf["Ne"]
                    Sa, Sc = _surv(Lall[(f, s)]), _surv(st["Lcall"])
                    comp[(f, s)] = dict(cycles=st["cycles"], frames=st["frames"], good=st["good"], G1=st["G1"], R=st["R"],
                                        H_all=_H(Sa, Z, lim), H_call=_H(Sc, Z, lim), Hc_all=_H(Sa, Zc, lim), Hc_call=_H(Sc, Zc, lim))
                    for u in range(R):
                        s_rows.append(dict(dataset=ds, run=sp["key"], fold=f, state=s, u=u, S_all=Sa[u], S_call=Sc[u], Z=Z[u], Z_const=Zc[u]))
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
                mR = sum(comp[k]["R"] for k in keys) / cyc
                act = cyc / frames
                p_all, p_call, p_G1 = Fs / H["H_all"], Fs / H["H_call"], Fs / mG1
                pred_rows.append(dict(dataset=ds, run=sp["key"], method=sp["method"], target=sp["target"], seed=sp["seed"], scope=scope,
                                      cycles=cyc, frames=frames, w_face=sum(w[k] for k in keys if k[1] == "face"), F_good=Fs,
                                      mean_G1=mG1, mean_R=mR, H_all=H["H_all"], H_call=H["H_call"],
                                      actual=act, pred_all=p_all, pred_call=p_call, pred_G1=p_G1,
                                      pred_const_all=Fs / H["Hc_all"], pred_const_call=Fs / H["Hc_call"],
                                      err_all=p_all / act - 1, err_call=p_call / act - 1,
                                      err_const_all=Fs / H["Hc_all"] / act - 1, err_const_call=Fs / H["Hc_call"] / act - 1,
                                      part_S=(p_all - p_call) / act, part_other=(p_call - p_G1) / act, part_recovered=(p_G1 - act) / act))
            all_rows.append(row)
    S = pd.DataFrame(all_rows)
    P = pd.DataFrame(pred_rows)
    K = pd.DataFrame(km_rows)
    SU = pd.DataFrame(s_rows)
    CK = pd.DataFrame(chk_rows)
    CF = pd.concat(call_frames, ignore_index=True)
    S.to_csv(od / "v3_runs.csv", index=False)
    P.to_csv(od / "v3_pred.csv", index=False)
    K.to_csv(od / "v3_km.csv", index=False)
    SU.to_csv(od / "v3_survival.csv", index=False)
    CK.to_csv(od / "v3_checks.csv", index=False)
    CF.to_csv(od / "v3_calls.csv.gz", index=False, compression="gzip")
    print(CK.to_string(index=False), flush=True)
    write_md(cfg, S, P, CK)
    plot(cfg, P)
    print("wrote", od, flush=True)


# ---------------------------------------------------------------- 報告
def _seedmean(df, cols):
    """VIGIL 三個 seed 取平均；其他方法原樣。"""
    keyc = ["dataset", "method", "target"] + (["scope"] if "scope" in df.columns else [])
    v = df[df.method == "vigil_adapt"]
    if len(v):
        g = v.groupby(keyc, dropna=False)[cols].mean().reset_index()
        g["run"] = g.apply(lambda r: f"vigil_adapt@{r.target}", axis=1)
        df = pd.concat([df[df.method != "vigil_adapt"], g], ignore_index=True)
    return df


def _p(x, n=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{n}f}"


def _pe(x, n=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.{n}f}%"


ORDER = ["census_A", "sad", "frame_diff_T", "statues_T", "vigil_adapt"]


def write_md(cfg, S, P, CK):
    od = out_dir(cfg)
    cols = [c for c in S.select_dtypes(include="number").columns if c not in ("target", "seed")]
    Sm = _seedmean(S, cols)
    pcols = [c for c in P.select_dtypes(include="number").columns if c not in ("target", "seed")]
    Pm = _seedmean(P, pcols)
    L = ["# V3：每看一次的誤報率（PC 重播，偵測器參考）", "",
         "事前存檔：`docs/prereg/prereg_V3.md`（commit 9159bc9，跑之前提交）。定義見 `gate_sim/esl/v3_looks.py` 開頭。",
         "設定 = 主表各折挑出、用在留出折的那組；VIGIL 為 seed 42／43／44 的平均。α 以「第一次過期」為界；% 為百分比。", ""]
    L += ["## 一致性檢查", "", "| 資料集 | 檢查 | 結果 |", "|---|---|---|"]
    bad = CK[~CK.ok.astype(bool)]
    for ds in DATASETS:
        c = CK[CK.dataset == ds]
        L.append(f"| {ds} | 留出呼叫率、F1 = 主表／SAD 表／VIGIL 表（{int(c.check.str.contains('留出').sum())} 組） | "
                 f"{'全部相同' if c[c.check.str.contains('留出')].ok.all() else '有不同'} |")
        kk = c[c.check.str.contains("K 掃描")]
        L.append(f"| {ds} | K 掃描逐影片計數 = 主掃描 | {'相同' if kk.ok.all() else '不同 ' + str(kk.value.iloc[0]) + ' 格'} |")
    L += ["| 兩個 | 好幀數 ΣG1 + ΣR = 逐幀直接數 | 相同（程式內 assert） |", ""]
    if len(bad):
        L += ["**有檢查沒過：**", "", bad.to_markdown(index=False), ""]
    # 表 1：α 對事前存檔
    L += ["## 1. 每看一次的誤報率 α（%）對事前存檔的反推值", "",
          "| 資料集 | 目標 | 方法 | α 全部 | α 有臉 | α 沒臉 | 反推（事前存檔） | 呼叫率 | F1 | 好幀比例 F |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for tg in TARGETS:
            pr = PREREG[(ds, tg)]
            for m in ORDER:
                r = Sm[(Sm.dataset == ds) & (Sm.method == m) & np.isclose(Sm.target.astype(float), tg)]
                if not len(r):
                    continue
                r = r.iloc[0]
                pv = pr.get(m)
                pvs = "—" if pv is None else f"{pv:.1f}"
                if m == "census_A" and "census_face" in pr:
                    pvs += f"（只算有臉 {pr['census_face']:.1f}）"
                L.append(f"| {ds} | {tg:.2f} | {LABEL[m]} | {_p(r.alpha_all, 2)} | {_p(r.alpha_face, 2)} | {_p(r.alpha_empty, 2)} | {pvs} | "
                         f"{r.call_rate:.4f} | {r.f1:.4f} | {r.F_good:.4f} |")
            L.append(f"| {ds} | {tg:.2f} | 規格：免費閘門最多 | | | | {pr['spec']:.1f} | | | |")
    L += ["", "沒臉幀的 α：BoxCensus／SAD 沒臉時不看（—）。", ""]
    # 表 2：K
    L += ["## 2. BoxCensus 全域設定（r 0.7、d 8、band 10、N 30、Ne 30）只換 K", "",
          "| 資料集 | K | α 有臉（%） | 呼叫率 | F1 | 平均延遲（幀，有臉） |", "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for k in KS:
            r = S[(S.dataset == ds) & (S.method == f"census_K{k}")].iloc[0]
            L.append(f"| {ds} | {k} | {_p(r.alpha_face, 2)} | {r.call_rate:.4f} | {r.f1:.4f} | {r.mean_delay_face:.2f} |")
    L.append("")
    # 表 3：呼叫原因與延遲
    L += ["## 3. 呼叫原因與延遲（兩折合併）", "",
          "| 資料集 | 目標 | 方法 | 狀態 | 誤報 | 命中 | 其中恢復 | 逾時 | 逾時且已過期 | 平均延遲（幀） | 命中平均延遲 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for tg in TARGETS:
            for m in ORDER:
                r = Sm[(Sm.dataset == ds) & (Sm.method == m) & np.isclose(Sm.target.astype(float), tg)]
                if not len(r):
                    continue
                r = r.iloc[0]
                for s, sn in (("face", "有臉"), ("empty", "沒臉")):
                    L.append(f"| {ds} | {tg:.2f} | {LABEL[m]} | {sn} | {r[f'fp_{s}']:.0f} | {r[f'hit_{s}']:.0f} | {r[f'recovered_{s}']:.0f} | "
                             f"{r[f'timeout_{s}']:.0f} | {r[f'timeout_exp_{s}']:.0f} | {r[f'mean_delay_{s}']:.2f} | {r[f'mean_hit_delay_{s}']:.2f} |")
    L += ["", "VIGIL 的次數是三個 seed 的平均。", ""]
    # 表 4：預測
    L += ["## 4. 預測呼叫率 F ÷ Σ w·H 對實際", "",
          "| 資料集 | 目標 | 方法 | 範圍 | 實際 | 預測（所有起點） | 誤差 | 預測（呼叫當下） | 誤差 | (1−α)^u 所有起點 | (1−α)^u 呼叫當下 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for tg in TARGETS:
            for m in ORDER:
                for sc, sn in (("all", "合併"), ("face", "有臉"), ("empty", "沒臉")):
                    r = Pm[(Pm.dataset == ds) & (Pm.method == m) & np.isclose(Pm.target.astype(float), tg) & (Pm.scope == sc)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    L.append(f"| {ds} | {tg:.2f} | {LABEL[m]} | {sn} | {r.actual:.4f} | {r.pred_all:.4f} | {_pe(r.err_all)} | "
                             f"{r.pred_call:.4f} | {_pe(r.err_call)} | {_pe(r.err_const_all)} | {_pe(r.err_const_call)} |")
    L.append("")
    # 表 5：誤差拆解
    L += ["## 5. 預測誤差拆三筆（所有起點，合併；三筆相加 = 總誤差）", "",
          "| 資料集 | 目標 | 方法 | 總誤差 | 過期後恢復的好幀 | 兩條 S(u) 的差 | 其他 |", "|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for tg in TARGETS:
            for m in ORDER:
                r = Pm[(Pm.dataset == ds) & (Pm.method == m) & np.isclose(Pm.target.astype(float), tg) & (Pm.scope == "all")]
                if not len(r):
                    continue
                r = r.iloc[0]
                L.append(f"| {ds} | {tg:.2f} | {LABEL[m]} | {_pe(r.err_all)} | {_pe(r.part_recovered)} | {_pe(r.part_S)} | {_pe(r.part_other)} |")
    L += ["", "K 掃描的預測在 `v3_pred.csv`（run = census_K*）。", ""]
    L += _age_section(od)
    L += ["## 檔案", "", "- `v3_runs.csv`：每個設定的 α、呼叫原因、延遲、呼叫率、F1、好幀比例",
          "- `v3_pred.csv`：預測對實際與誤差拆解（合併、有臉、沒臉）", "- `v3_km.csv`：各框齡的 Kaplan–Meier 觸發率與 Z(u)",
          "- `v3_survival.csv`：逐折、逐狀態的兩條 S(u)、Z(u)、(1−α)^u", "- `v3_calls.csv.gz`：逐次呼叫的紀錄",
          "- `v3_scatter.png`：預測對實際的散布圖", "- 逐次看的紀錄（不進 git）：`cache/v3/esl_w16/looks/<ds>/looks_<run>.npz`", ""]
    (od / "V3.md").write_text("\n".join(L), encoding="utf-8")


COLOR = {"census_A": "#2a78d6", "sad": "#6250d6", "frame_diff_T": "#eb6834", "statues_T": "#1baf7a", "vigil_adapt": "#c03b6e"}


AGE_BINS = ((1, 1), (2, 5), (6, 10), (11, 20), (21, 29))


def _age_section(od) -> list:
    """α 隨框齡（有臉；KM 的分子分母在框齡區間內加總；VIGIL 三個 seed 合併）。資料 = v3_km.csv。"""
    p = od / "v3_km.csv"
    if not p.exists():
        return []
    k = pd.read_csv(p)
    k = k[k.state == "face"].copy()
    k["run2"] = k.run.str.replace(r"@s\d+$", "", regex=True)
    L = ["## 6. 每看一次的誤報率隨框齡（有臉，%；區間內 Σ觸發 ÷ Σ還沒觸發、還沒過期、還沒逾時的看）", "",
         "| 資料集 | 設定 | " + " | ".join(f"框齡 {a}" if a == b else f"框齡 {a}–{b}" for a, b in AGE_BINS) + " | 框齡 21–29 的看 |",
         "|---|---|" + "---|" * (len(AGE_BINS) + 1)]
    for (ds, run), g in k.groupby(["dataset", "run2"], sort=False):
        cells = []
        for a, b in AGE_BINS:
            s = g[(g.u >= a) & (g.u <= b)]
            cells.append(f"{100 * s.d.sum() / s.n.sum():.2f}" if s.n.sum() else "—")
        L.append(f"| {ds} | {run} | " + " | ".join(cells) + f" | {int(g[g.u >= 21].n.sum())} |")
    L += ["", "VIGIL 三個 seed 的分子分母合併。「—」＝這個框齡區間沒有看（逾時比較短）。", ""]
    return L


def plot(cfg, P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    pcols = [c for c in P.select_dtypes(include="number").columns if c not in ("target", "seed")]
    Pm = _seedmean(P[P.scope == "all"], pcols)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharex=True, sharey=True)
    lo = min(Pm.actual.min(), Pm.pred_all.min(), Pm.pred_call.min()) * 0.9
    hi = max(Pm.actual.max(), Pm.pred_all.max(), Pm.pred_call.max()) * 1.05
    for ax, col, title in ((axes[0], "pred_all", "S(u)：所有起點"), (axes[1], "pred_call", "S(u)：呼叫當下")):
        ax.plot([lo, hi], [lo, hi], color="#8a8984", lw=1, zorder=1)
        for m in ORDER:
            for ds, mk in (("ami", "o"), ("vw300", "s")):
                r = Pm[(Pm.method == m) & (Pm.dataset == ds)]
                if len(r):
                    ax.scatter(r.actual, r[col], s=46, marker=mk, color=COLOR[m], edgecolor="white", linewidth=1.5, zorder=3,
                               label=f"{LABEL[m]}（{'AMI' if ds == 'ami' else '300-VW'}）")
        r = Pm[Pm.method.str.startswith("census_K")]
        ax.scatter(r.actual, r[col], s=46, marker="^", color="#52514e", edgecolor="white", linewidth=1.5, zorder=2,
                   label="BoxCensus K 掃描（兩個資料集）")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("實際呼叫率（對數座標）")
        ax.grid(True, color="#e6e5e0", lw=0.8)
        ax.set_axisbelow(True)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        tk = [x for x in (0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3) if lo <= x <= hi]
        ax.set_xticks(tk)
        ax.set_yticks(tk)
        ax.set_xticklabels([f"{x:g}" for x in tk])
        ax.set_yticklabels([f"{x:g}" for x in tk])
        ax.minorticks_off()
    axes[0].set_ylabel("預測呼叫率 F ÷ Σ w·H（對數座標）")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("V3：預測呼叫率對實際（偵測器參考 F1 0.95、0.98；對角線 = 預測正確）", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(out_dir(cfg) / "v3_scatter.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["kcalls", "run", "report"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    if a.cmd == "kcalls":
        cmd_kcalls(cfg, a.workers)
    elif a.cmd == "run":
        cmd_run(cfg)
    else:
        od = out_dir(cfg)
        S, P, CK = pd.read_csv(od / "v3_runs.csv"), pd.read_csv(od / "v3_pred.csv"), pd.read_csv(od / "v3_checks.csv")
        write_md(cfg, S, P, CK)
        plot(cfg, P)


if __name__ == "__main__":
    main()
