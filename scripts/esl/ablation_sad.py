"""SAD 消融（2026-12-22 使用者要求；只跑 PC，不上板、不量功率）：同樣的取樣點，把 census 比對換成 SAD，看比較方式本身的影響。

做法（使用者 2026-12-22 確認）：
  - 取樣點、K、逾時 N、沒臉輪詢 Ne、band 固定用 census A 在該訓練折挑出的設定（gate_sim/esl/analyze.select_method，加限制 cap30）。
  - 比較方式：census A = 每點 5×5 census 碼（24 位元）的漢明距離 > d 算失效；SAD 版 = 每點 5×5 區塊（25 個灰階值）和關鍵幀的
    SAD > 25·τ 算失效（τ = 每像素平均差的門檻）。觸發：失效點數 ≥ ceil(r·K_eff)，和 census A 相同。
  - r 和 τ 一起在訓練折上掃（r 用 census A 的網格，τ ∈ TAU_BASE），挑法和 analyze.select 相同：訓練折 F1 ≥ 目標中呼叫率最低，
    同呼叫率 F1 較高，再相同取組合序號較小（r 先、τ 後，都由小到大）。挑到的 τ 在網格邊界（1 或 32）時，往那一側延伸再挑。
  - 目標：AMI、300-VW 偵測器 F1 0.90／0.95／0.98；300-VW 人工標註（每幀都跑的訓練折 F1 減 0.01／0.02／0.05）。
  - 每幀時間是估計值：N6 成本模型（gate_sim/esl/n6cost.py）裡 SAD 每張臉每幀的成本用 census 比對的單位成本代替。
  - 一致性檢查：同一套程式把比較方式換回 census（漢明距離），census A 選到的設定要和主掃描的逐影片計數相同。

用法：.venv/Scripts/python.exe scripts/esl/ablation_sad.py run [--workers 12] [--videos ...]；之後 report。
結果：results/esl_w16/ablation_sad/（逐影片 npz 在 per_video/，不進 git 的只有 _tmp）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gate_sim.census import DX, DY, census_codes, hamming  # noqa: E402
from gate_sim.config import load_config  # noqa: E402
from gate_sim.esl import analyze as A  # noqa: E402
from gate_sim.esl import n6cost  # noqa: E402
from gate_sim.esl.data import load_video  # noqa: E402
from gate_sim.esl.engine import BIG, Engine  # noqa: E402
from gate_sim.esl.sweep import EXTRA, make_refs, metric_names  # noqa: E402
from gate_sim.methods.census_gate import CensusMemo  # noqa: E402

CFGS = ["configs/base.yaml", "configs/esl.yaml", "configs/esl_w16.yaml"]
DATASETS = ("ami", "vw300")
TAU_BASE = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32]
TAU_LO = [0.5]                                   # 挑到 1 時往下延伸
TAU_HI = [40, 48, 64, 96, 128, 192, 255]         # 挑到 32 時往上延伸（255 = 永遠不失效，只剩逾時）
TAUS = TAU_LO + TAU_BASE + TAU_HI
OY = np.concatenate([[0], DY])                   # 5×5 區塊 = 中心 + census 的 24 個鄰點（同一個窗）
OX = np.concatenate([[0], DX])


def out_dir(cfg) -> Path:
    return A.esl_out(cfg) / "ablation_sad"


# ---------------------------------------------------------------- 要跑哪些設定
def plan(cfg) -> dict:
    """每個資料集：census A 在每個目標、每一折挑出的設定 → 基準組合（K、N、Ne、band）。"""
    out = {}
    for ds in DATASETS:
        d = A.Data(cfg, ds, with_v2=False)
        rows, bases = [], []
        for ref in d.refs:
            for kind, val in A.targets(cfg, ref):
                sel, tv = A.select_method(d, "census_A", ref, kind, val, True)
                for f in (0, 1):
                    r = None if sel[f] is None else d.configs.loc[sel[f]]
                    row = dict(ref=ref, kind=kind, val=val, test_fold=f, target=tv[f], cfg_id=sel[f])
                    if r is not None:
                        b = [int(r.K), int(r.N), int(r.Ne), int(r.band)]
                        if b not in bases:
                            bases.append(b)
                        row.update(K=int(r.K), N=int(r.N), Ne=int(r.Ne), band=int(r.band), r=float(r.r), d=int(r.d), base=bases.index(b))
                    rows.append(row)
        cen = sorted({int(x["cfg_id"]) for x in rows if x["cfg_id"] is not None})
        out[ds] = dict(rows=rows, bases=bases, census_cfg_ids=cen,
                       census_cfgs=[dict(cfg_id=c, **{k: (int(d.configs.loc[c, k]) if k != "r" else float(d.configs.loc[c, k]))
                                                     for k in ("K", "r", "d", "N", "Ne", "band")}) for c in cen])
    return out


# ---------------------------------------------------------------- 逐影片
def first_trigger_tables(seq, dn, bands, Ks, rs, thr_d, thr_sad, L1, min_dist):
    """Hc[band, k, K, r, d]（census，和 Engine._build 同一套）與 Hs[band, k, K, r, τ]（SAD）：有臉關鍵幀 k 之後第一次觸發的偏移。"""
    T = len(dn)
    face = np.flatnonzero(dn > 0)
    Hc = np.full((len(bands), T, len(Ks), len(rs), len(thr_d)), BIG, np.int16)
    Hs = np.full((len(bands), T, len(Ks), len(rs), len(thr_sad)), BIG, np.int16)
    dc, ds_ = np.asarray(thr_d), np.asarray(thr_sad, np.float64)
    gray = seq.gray
    for ib, band in enumerate(bands):
        cm = CensusMemo(seq, band, min_dist, max(Ks), L1)
        for k in face:
            L = max(0, min(L1, T - 1 - k))
            if L == 0:
                continue
            for ys, xs in cm.points(k):
                P = len(ys)
                if P == 0:
                    continue
                hm = hamming(census_codes(gray[k + 1: k + 1 + L], ys, xs), census_codes(gray[k], ys, xs)[None])     # [L,P]
                yy, xx = ys[:, None] + OY[None, :], xs[:, None] + OX[None, :]
                key = gray[k][yy, xx].astype(np.int16)                                                            # [P,25]
                sad = np.abs(gray[k + 1: k + 1 + L][:, yy, xx].astype(np.int16) - key[None]).sum(-1, dtype=np.int32)  # [L,P]
                for H, val, thr in ((Hc[ib, k], hm, dc), (Hs[ib, k], sad, 25.0 * ds_)):
                    cs = np.cumsum(val[:, :, None] > thr[None, None, :], axis=1, dtype=np.int16)                   # [L,P,nthr]
                    for iK, K in enumerate(Ks):
                        ke = min(K, P)
                        fails = cs[:, ke - 1, :]
                        M = np.array([math.ceil(r * ke) for r in rs])
                        hit = fails[:, None, :] >= M[None, :, None]                                               # [L,nr,nthr]
                        first = np.where(hit.any(0), hit.argmax(0), BIG)
                        np.minimum(H[iK], first, out=H[iK])
            cm._pts.pop(k, None)
    return Hc, Hs


def job(args):
    cfg, ds, video, pl = args
    t0 = time.time()
    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    e = cfg["esl"]
    ev = dict(wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    eng = Engine(v, cfg, refs, **ev, gate_tables=False)
    bases, cen = pl["bases"], pl["census_cfgs"]
    bands = sorted({b[3] for b in bases} | {c["band"] for c in cen})
    Ks = sorted({b[0] for b in bases} | {c["K"] for c in cen})
    rs = [float(x) for x in cfg["methods"]["census_gate"]["r"]]
    dgrid = [int(x) for x in cfg["methods"]["census_gate"]["d"]]
    L1 = max([b[1] for b in bases] + [c["N"] for c in cen]) - 1
    t1 = time.time()
    Hc, Hs = first_trigger_tables(v.seq, eng.dn, bands, Ks, rs, dgrid, TAUS, L1, eng.min_dist)
    t_tab = time.time() - t1

    def run(H, N, Ne, ib, iK, ir, it):
        eng.Hc = H
        calls, reasons = eng.calls_of(eng.nxt_gate(N, Ne, census=(ib, iK, ir, it)))
        acc, n_calls, max_gap, n_content = eng.eval_calls(calls, reasons)
        return np.concatenate([acc, [n_calls, max_gap, n_content, v.T]]), calls

    T = v.T
    Mc, Cc = [], []
    for c in cen:
        m, calls = run(Hc, c["N"], c["Ne"], bands.index(c["band"]), Ks.index(c["K"]), rs.index(c["r"]), dgrid.index(c["d"]))
        Mc.append(m)
        Cc.append(np.packbits(np.isin(np.arange(T), calls)))
    Ms, Cs, keys = [], [], []
    for bi, (K, N, Ne, band) in enumerate(bases):
        for ir in range(len(rs)):
            for it in range(len(TAUS)):
                m, calls = run(Hs, N, Ne, bands.index(band), Ks.index(K), ir, it)
                Ms.append(m)
                Cs.append(np.packbits(np.isin(np.arange(T), calls)))
                keys.append((bi, ir, it))
    od = out_dir(cfg) / "per_video" / ds
    od.mkdir(parents=True, exist_ok=True)
    tmp = od / f"{video}.tmp.npz"
    np.savez_compressed(tmp, cols=np.array(metric_names(list(refs))), cen_ids=np.array([c["cfg_id"] for c in cen]), M_cen=np.array(Mc),
                        C_cen=np.array(Cc), sad_keys=np.array(keys), M_sad=np.array(Ms), C_sad=np.array(Cs), T=T)
    os.replace(tmp, od / f"{video}.npz")
    return video, time.time() - t0, {"tables": t_tab}


def cmd_run(cfg, workers, videos=None, datasets=DATASETS):
    from gate_sim.run import run_isolated
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    P = plan(cfg)
    (od / "plan.json").write_text(json.dumps(dict(taus=TAUS, tau_base=TAU_BASE, plans=P), indent=1, ensure_ascii=False), encoding="utf-8")
    jobs, names, sizes = [], [], []
    for ds in datasets:
        d = A.Data(cfg, ds, with_v2=False)
        for v in d.videos:
            if videos and v not in videos:
                continue
            if (od / "per_video" / ds / f"{v}.npz").exists():
                continue
            jobs.append((cfg, ds, v, P[ds]))
            names.append(f"{ds}/{v}")
            sizes.append(float(d.per_video([0])[d.videos.index(v), 0, d.cols.index("T")]))
    order = np.argsort(sizes)[::-1]
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    print(f"{len(jobs)} video jobs", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s [tables {res[2]['tables']:.0f}s] (elapsed {time.time() - t0:.0f}s)", flush=True)
    if jobs:
        run_isolated(job, jobs, workers, done, od / "_tmp", names=names)
    print("done", flush=True)


# ---------------------------------------------------------------- 彙總
def _fold_sum(Ms: list, fold: np.ndarray, ig: int) -> np.ndarray:
    S = np.zeros((2,) + Ms[0].shape)
    for M, f in zip(Ms, fold):
        g = S[f, ..., ig].copy()
        S[f] += M
        S[f, ..., ig] = np.maximum(g, M[..., ig])
    return S


def _select(S_tr, cols, ref, target, cand):
    m = A.metrics(S_tr[cand], cols, ref)
    ok = np.nan_to_num(m["f1"], nan=-1) >= target - 1e-12
    if not ok.any():
        return None
    i = np.lexsort((cand[ok], -m["f1"][ok], m["call_rate"][ok]))[0]
    return int(cand[ok][i])


def _ms_per_frame(cfg, ds, videos, fold, calls_by_fold: dict, row_by_fold: dict, U) -> float:
    tot, T = 0.0, 0
    for v, f in zip(videos, fold):
        called = calls_by_fold[f][v]
        dn = n6cost.dets_count(cfg, ds, v, len(called))
        tot += float(n6cost.trace("census_A", called, dn, row_by_fold[f], U)["total"].sum())
        T += len(called)
    return tot / T / 1000.0


def cmd_report(cfg):
    od = out_dir(cfg)
    pj = json.loads((od / "plan.json").read_text(encoding="utf-8"))
    taus = pj["taus"]
    rs = [float(x) for x in cfg["methods"]["census_gate"]["r"]]
    out_rows, checks = [], {}
    for ds in DATASETS:
        P = pj["plans"][ds]
        d = A.Data(cfg, ds, with_v2=False)
        U = n6cost.unit_costs(ds)
        Mc, Ms, Cc, Cs, Ts = [], [], {}, {}, {}
        for v in d.videos:
            with np.load(od / "per_video" / ds / f"{v}.npz") as z:
                cols = [str(c) for c in z["cols"]]
                assert cols == d.cols, (ds, v)
                Mc.append(z["M_cen"])
                Ms.append(z["M_sad"])
                T = int(z["T"])
                Ts[v] = T
                Cc[v] = np.unpackbits(z["C_cen"], axis=1, count=T).astype(bool)
                Cs[v] = np.unpackbits(z["C_sad"], axis=1, count=T).astype(bool)
                keys = [tuple(int(x) for x in k) for k in z["sad_keys"]]
                cen_ids = [int(x) for x in z["cen_ids"]]
        # 一致性檢查：census 版逐影片計數 = 主掃描
        ref_pv = d.per_video(cen_ids)                                              # [V, n, cols]
        got = np.stack(Mc)
        diff = np.abs(got - ref_pv)
        checks[ds] = dict(census_cfgs=len(cen_ids), videos=len(d.videos), max_abs_diff=float(np.nanmax(diff)),
                          max_rel_diff=float(np.nanmax(diff / np.maximum(np.abs(ref_pv), 1e-12))))
        key_idx = {k: i for i, k in enumerate(keys)}
        # 第二個一致性檢查：τ = 255（SAD 不可能超過 25·255）只剩逾時；N = Ne = 30 時要等於 fixed 1/30
        fx = d.configs[(d.configs.method == "fixed_skip") & (d.configs.N == 30)].cfg_id.tolist()
        it255 = taus.index(255)
        fixed_chk = []
        for bi, (K, N, Ne, band) in enumerate(P["bases"]):
            if N == 30 and Ne == 30 and len(fx) == 1:
                ref_fx = d.per_video(fx)[:, 0]                                     # [V, cols]
                for ir in range(len(rs)):
                    gs = np.stack([M[key_idx[(bi, ir, it255)]] for M in Ms])
                    fixed_chk.append(float(np.nanmax(np.abs(gs - ref_fx))))
        checks[ds]["fixed30_vs_sad_tau255"] = dict(n_compared=len(fixed_chk),
                                                   max_abs_diff=max(fixed_chk) if fixed_chk else None)
        S = _fold_sum(Ms, d.fold, d.ig)                                            # [2, combos, cols]
        # 每個目標：兩折各自挑
        by_target = {}
        for row in P["rows"]:
            by_target.setdefault((row["ref"], row["kind"], row["val"]), []).append(row)
        for (ref, kind, val), rr in by_target.items():
            rr = sorted(rr, key=lambda x: x["test_fold"])
            sel_c = {x["test_fold"]: x["cfg_id"] for x in rr}
            Xc = A.heldout(d, sel_c)
            res = dict(dataset=ds, ref=ref, target_kind=kind, target=val, census_desc_f0=A.describe(d, sel_c[0]),
                       census_desc_f1=A.describe(d, sel_c[1]))
            if Xc is not None:
                mc = A.metrics(Xc, d.cols, ref)
                res.update(census_call_rate=float(mc["call_rate"]), census_f1=float(mc["f1"]))
                calls_c = {f: {v: Cc[v][cen_ids.index(sel_c[f])] for v in d.videos} for f in (0, 1)}
                rows_c = {f: d.configs.loc[sel_c[f]] for f in (0, 1)}
                res["census_ms"] = _ms_per_frame(cfg, ds, d.videos, d.fold, calls_c, rows_c, U)
            sel_s, ext = {}, {}
            for x in rr:
                f = x["test_fold"]
                if x["cfg_id"] is None:
                    sel_s[f] = None
                    continue
                grid = list(TAU_BASE)
                while True:
                    cand = np.array([key_idx[(x["base"], ir, taus.index(t))] for ir in range(len(rs)) for t in sorted(grid)])
                    s = _select(S[1 - f], d.cols, ref, x["target"], cand)
                    if s is None:
                        break
                    t_sel = taus[keys[s][2]]
                    if t_sel == min(grid) and t_sel in (TAU_BASE[0],) and TAU_LO[0] not in grid:
                        grid = TAU_LO + grid
                        ext[f] = "lo"
                        continue
                    if t_sel == max(grid) and t_sel == TAU_BASE[-1] and TAU_HI[0] not in grid:
                        grid = grid + TAU_HI
                        ext[f] = "hi"
                        continue
                    break
                sel_s[f] = s
                if s is not None:
                    bi, ir, it = keys[s]
                    K, N, Ne, band = P["bases"][bi]
                    res[f"sad_desc_f{f}"] = f"K={K}, N={N}, Ne={Ne}, band={band}, r={rs[ir]:g}, tau={taus[it]:g}"
                    tm = A.metrics(S[1 - f, s], d.cols, ref)
                    res[f"sad_train{1 - f}_call_rate"], res[f"sad_train{1 - f}_f1"] = float(tm["call_rate"]), float(tm["f1"])
                    res[f"tau_f{f}"], res[f"r_f{f}"] = taus[it], rs[ir]
                    res[f"tau_extended_f{f}"] = ext.get(f, "")
                    res[f"tau_at_edge_f{f}"] = taus[it] in (min(TAUS), max(TAUS))
            res["sad_reached"] = all(sel_s.get(f) is not None for f in (0, 1))
            # 偵測器 F1 0.90：挑到的設定 vs 同 base、同 r 的 τ = 255（只剩逾時），在留出影片上逐幀比
            if kind == "det" and abs(val - 0.90) < 1e-9 and res["sad_reached"]:
                for f in (0, 1):
                    bi, ir, it = keys[sel_s[f]]
                    s255 = key_idx[(bi, ir, it255)]
                    vids = [v for v, g in zip(d.videos, d.fold) if g == f]
                    checks[ds].setdefault("f090_vs_timeout", []).append(dict(
                        test_fold=f, r=rs[ir], tau=taus[it], videos=len(vids),
                        frames_differ=int(sum((Cs[v][sel_s[f]] != Cs[v][s255]).sum() for v in vids)),
                        calls_selected=int(sum(Cs[v][sel_s[f]].sum() for v in vids)),
                        calls_timeout_only=int(sum(Cs[v][s255].sum() for v in vids))))
            if res["sad_reached"]:
                X = S[0, sel_s[0]] + S[1, sel_s[1]]
                X[d.ig] = max(S[0, sel_s[0], d.ig], S[1, sel_s[1], d.ig])
                ms = A.metrics(X, d.cols, ref)
                res.update(sad_call_rate=float(ms["call_rate"]), sad_f1=float(ms["f1"]))
                for r2 in d.refs:
                    if r2 != ref:
                        res[f"sad_{r2}_f1"] = float(A.metrics(X, d.cols, r2)["f1"])
                        if Xc is not None:
                            res[f"census_{r2}_f1"] = float(A.metrics(Xc, d.cols, r2)["f1"])
                calls_s = {f: {v: Cs[v][sel_s[f]] for v in d.videos} for f in (0, 1)}
                rows_s = {f: pd.Series(dict(K=P["bases"][keys[sel_s[f]][0]][0], N=P["bases"][keys[sel_s[f]][0]][1],
                                            Ne=P["bases"][keys[sel_s[f]][0]][2])) for f in (0, 1)}
                res["sad_ms_est"] = _ms_per_frame(cfg, ds, d.videos, d.fold, calls_s, rows_s, U)
            out_rows.append(res)
    df = pd.DataFrame(out_rows)
    df.to_csv(od / "ablation_sad.csv", index=False)
    (od / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    print(json.dumps(checks, indent=1))
    show = ["dataset", "ref", "target", "census_call_rate", "census_f1", "census_ms", "sad_call_rate", "sad_f1", "sad_ms_est",
            "tau_f0", "r_f0", "tau_f1", "r_f1", "tau_extended_f0", "tau_extended_f1"]
    print(df[[c for c in show if c in df]].to_string(index=False))
    write_md(df, checks, od / "ablation_sad.md")
    return df


def write_md(df: pd.DataFrame, checks: dict, path: Path):
    name = {"ami": "AMI", "vw300": "300-VW"}
    L = ["# SAD 消融：同樣的取樣點，census 比對換成 SAD（`scripts/esl/ablation_sad.py report` 產生）", "",
         "K、N、Ne、band 固定用 census A 在該訓練折挑出的值；SAD 的 r、τ 在訓練折上掃；兩折留出加總。"
         "每幀時間是 N6 成本模型的估計值：SAD 用 census 比對的單位成本代替（census A 那欄是實際的模型值，和 PAPER_TABLES 相同）。", "",
         "| 資料集 | 目標 | census A 呼叫率 | SAD 呼叫率 | SAD / census | census A 留出 F1 | SAD 留出 F1 | census A ms/幀 | SAD ms/幀（估計） | SAD 挑到的 (r, τ)：測試折 0／1 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        tgt = f"偵測器 F1 ≥ {r.target:g}" if r.ref == "det" else f"人工標註（每幀都跑 − {r.target:g}）"
        if not r.sad_reached:
            L.append(f"| {name[r.dataset]} | {tgt} | {r.census_call_rate:.2%} | 未達標 | – | {r.census_f1:.3f} | – | {r.census_ms:.3f} | – | – |")
            continue
        ext = lambda f: ("，延伸" if r[f"tau_extended_f{f}"] == r[f"tau_extended_f{f}"] and r[f"tau_extended_f{f}"] else "")
        picks = f"({r.r_f0:g}, {r.tau_f0:g}{ext(0)})／({r.r_f1:g}, {r.tau_f1:g}{ext(1)})"
        L.append(f"| {name[r.dataset]} | {tgt} | {r.census_call_rate:.2%} | {r.sad_call_rate:.2%} | {r.sad_call_rate / r.census_call_rate:.2f} | "
                 f"{r.census_f1:.3f} | {r.sad_f1:.3f} | {r.census_ms:.3f} | {r.sad_ms_est:.3f} | {picks} |")
    L += ["", "一致性檢查（`checks.json`）：", ""]
    for ds, c in checks.items():
        f = c.get("fixed30_vs_sad_tau255", {})
        L.append(f"- {name[ds]}：census 版 {c['census_cfgs']} 組設定 × {c['videos']} 支影片，和主掃描逐影片計數最大差 {c['max_abs_diff']:g}；"
                 f"SAD τ = 255（只剩逾時）和 fixed 1/30 比 {f.get('n_compared')} 組，最大差 {f.get('max_abs_diff')}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "report"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    a = ap.parse_args(argv)
    cfg = load_config([str(ROOT / c) for c in CFGS])
    if a.cmd == "plan":
        print(json.dumps(plan(cfg), indent=1, ensure_ascii=False)[:4000])
    elif a.cmd == "run":
        cmd_run(cfg, a.workers, a.videos, a.datasets)
    else:
        cmd_report(cfg)


if __name__ == "__main__":
    main()
