"""MP2 最小版第 1 步（使用者 2026-12-30）：MP2 單價 → 主表各目標的預測、記帳表、D*、翻轉比例、重播段。不重播、不量功率。

單價（results/mp2/board/raw/，scripts/mp2/mp2_board.py 在 STM32MP257F-DK 上量）：
  偵測器 D   d_bench：ONNX Runtime＋VSINPU（NPU），模型 = 逐張量 QDQ 的計算等價改寫版 v_roi_nodil；
             D = 設定輸入（HWC uint8 → NCHW float ÷ 255）＋推論＋讀輸出＋C 後處理（N6 post.c 少掉已在圖裡做的反量化）
  閘門       gate_bench：PC 版 pc_bench.c 的 Linux 移植（同一份閘門 C、同一批輸入），A35 純量（+nosimd、關自動向量化）
  VIGIL      縮圖／組輸入／線性層在 gate_bench（C）；80×80 模型（逐張量 int8）在 vigil_bench（ONNX Runtime＋VSINPU）
  量測環境   核心 1、SCHED_FIFO 90、調速器 performance（1.5 GHz）；冷快取（每個量測前寫 8 MB）；每幀 3 次取中位數，成本模型用平均
預測：n6cost.trace 不改，呼叫序列用 N6 版（paper calls，和主表相同），只把單位成本換成 MP2 的（使用者要求「只換價錢欄」）。
  記帳表沿用 V1（results/esl_w16/v1/v1_ledger.csv）的 a、a_or、多餘呼叫、V，只換 γ̄。
重播段：選法同 N6 P5（scripts/n6/p5_clips.py），每個資料集 1 段；呼叫序列用逐張量版（cache/mp2_pt/calls 與逐張量框從頭模擬）。
敏感度：目標層級的預測改用逐張量版的呼叫序列。

  python -m gate_sim.esl.mp2cost $C all     → results/mp2/MP2_STEP1.md 與 csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from . import n6cost
from .analyze import esl_out

ROOT = PROJECT_ROOT
RAW = ROOT / "results" / "mp2" / "board" / "raw"
OUT = ROOT / "results" / "mp2"
DATASETS = ("ami", "vw300")
NCLIP = 3
KS = (8, 12, 20, 32)
R_STRUCT = 30
PAPER = ["fixed_best", "frame_diff_T", "statues_T", "kalman", "orb_ncc", "census_A"]
GATES = ["frame_diff_T", "statues_T", "kalman", "orb_ncc", "census_A", "vigil_adapt"]
FULLFRAME = ("frame_diff_T", "statues_T", "vigil_adapt")
REPLAY_GATED = ["fixed_best", "frame_diff_T", "orb_ncc", "census_A"]     # N6 E4／P5 重播的有閘門方法（C+D* 換成主方法 census A）
PLATS = ("n6", "mp2", "mp2nc")      # mp2nc = D 不含「設定輸入」（只當敏感度）
MNAME = {"every_frame": "每幀都跑", "fixed_best": "fixed", "frame_diff_T": "16×16 差分", "statues_T": "Statues", "kalman": "kalman",
         "orb_ncc": "ORB＋LK＋NCC", "census_A": "BoxCensus", "vigil_adapt": "VIGIL"}
DSN = {"ami": "AMI", "vw300": "300-VW"}


# ---------------------------------------------------------------- 單價
def mp2_items(ds) -> dict:
    """MP2 每項的逐單位時間（µs）陣列：每幀先取 3 次重複的中位數（和 pccost.pc_items 相同）。"""
    e2, e4, vg, dd = [], [], [], []
    for c in range(NCLIP):
        for lst, f in ((e2, f"gates_{ds}_c{c}_cold_e2.csv"), (e4, f"gates_{ds}_c{c}_cold_e4.csv")):
            g = pd.read_csv(RAW / f).groupby("frame").median(numeric_only=True).reset_index()
            g["clip"] = c
            lst.append(g)
        v = pd.read_csv(RAW / f"vigil_{ds}_c{c}_cold.csv")
        v["t"] = v.pre_us + v.run_us + v.out_us
        g = v.groupby("frame")[["t", "pre_us", "run_us", "out_us"]].median().reset_index()
        g["clip"] = c
        vg.append(g)
        x = pd.read_csv(RAW / f"d_{ds}_c{c}_cold.csv")
        g = x.groupby("frame")[["total_us", "in_us", "run_us", "out_us", "post_us"]].median().reset_index()
        g["clip"] = c
        dd.append(g)
    e2, e4, vg, dd = (pd.concat(x, ignore_index=True) for x in (e2, e4, vg, dd))
    it = {}
    for K in KS:
        m = e2.nprev > 0
        it[f"census_ver_{K}"] = (e2[f"ver_K{K}"][m] / e2.nprev[m]).to_numpy()
        m = e2.nface > 0
        it[f"census_sel_{K}"] = (e2[f"sel_K{K}"][m] / e2.nface[m]).to_numpy()
    it["diff"] = e2.d16.to_numpy()
    it["statues"] = e2.st.to_numpy()
    it["kalman"] = e2.kf.to_numpy()
    it["orb_track"] = e4[(e4.kind == 1) & (e4.sn > 0)].us.to_numpy()
    it["orb_key"] = e4[(e4.kind == 2) & (e4.n > 0)].us.to_numpy()
    it["vigil_down"] = e2.vigil_down.to_numpy()
    j = e2.merge(vg, on=["clip", "frame"], how="inner")
    assert len(j) == len(e2), (ds, len(j), len(e2))
    it["vigil_pack"] = j.vigil_pack.to_numpy()
    it["vigil_model"] = j.t.to_numpy()
    it["vigil_model_pre"] = j.pre_us.to_numpy()
    it["vigil_model_run"] = j.run_us.to_numpy()
    it["vigil_head"] = j.vigil_head.to_numpy()
    it["vigil_gate"] = (j.vigil_pack + j.t + j.vigil_head).to_numpy()
    it["det"] = dd.total_us.to_numpy()
    for s in ("in", "run", "out", "post"):
        it[f"det_{s}"] = dd[f"{s}_us"].to_numpy()
    it["det_noconv"] = (dd.total_us - dd.in_us).to_numpy()
    return it


def unit_model(it: dict, det_key: str) -> dict:
    U = {"census_ver": {K: float(np.mean(it[f"census_ver_{K}"])) for K in KS},
         "census_sel": {K: float(np.mean(it[f"census_sel_{K}"])) for K in KS}}
    for k in ("diff", "statues", "kalman", "orb_track", "orb_key", "vigil_down", "vigil_gate"):
        U[k] = float(np.mean(it[k]))
    U["det"] = float(np.mean(it[det_key]))
    return U


def stats(x) -> dict:
    x = np.asarray(x, float)
    q1, md, q3 = np.percentile(x, [25, 50, 75])
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(md), q1=float(q1), q3=float(q3))


def pc_units(ds) -> dict:
    """PC 的單價（results/esl_w16/pc_cost/unit_costs_pc.json，冷快取；PC-GPU 主值 = 快狀態）。"""
    d = json.loads((esl_out_static() / "pc_cost" / "unit_costs_pc.json").read_text(encoding="utf-8"))[ds]["cold"]
    out = {}
    for p in ("pc_cpu", "pc_gpu"):
        u = dict(d[p])
        u["census_ver"] = {int(k): v for k, v in u["census_ver"].items()}
        u["census_sel"] = {int(k): v for k, v in u["census_sel"].items()}
        out[p] = u
    return out


def esl_out_static() -> Path:
    return ROOT / "results" / "esl_w16"


ITEMS = ([("det", "偵測器 D", "每次")]
         + [(f"census_ver_{K}", f"BoxCensus 比對 K={K}", "每張臉") for K in KS]
         + [(f"census_sel_{K}", f"BoxCensus 取點 K={K}", "每張臉（呼叫後）") for K in KS]
         + [("diff", "16×16 差分", "每幀"), ("statues", "Statues 式差分", "每幀"),
            ("orb_track", "ORB＋LK＋NCC 追蹤幀", "每幀"), ("orb_key", "ORB＋LK＋NCC 關鍵幀", "每次呼叫"),
            ("kalman", "Kalman", "每張臉每幀"), ("vigil_down", "VIGIL 縮圖 320→80", "每幀"),
            ("vigil_gate", "VIGIL 閘門（組輸入＋80×80 模型＋線性層）", "每幀")])


def uget(U, key):
    if key.startswith("census_ver_"):
        return U["census_ver"][int(key.split("_")[-1])]
    if key.startswith("census_sel_"):
        return U["census_sel"][int(key.split("_")[-1])]
    return U.get(key, np.nan)


def unit_table(Um, IT) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        Un6 = n6cost.unit_costs(ds)
        Upc = pc_units(ds)
        for key, name, unit in ITEMS + [("det_in", "　D：設定輸入（HWC uint8 → NCHW float ÷ 255）", "每次"),
                                        ("det_run", "　D：推論（OrtRun，NPU）", "每次"), ("det_out", "　D：讀輸出", "每次"),
                                        ("det_post", "　D：後處理（C）", "每次"), ("vigil_pack", "　VIGIL 組輸入", "每幀"),
                                        ("vigil_model", "　VIGIL 80×80 模型（轉 float＋OrtRun，NPU）", "每幀"),
                                        ("vigil_head", "　VIGIL 線性層", "每幀")]:
            s = stats(IT[ds][key])
            r = dict(dataset=ds, item=key, name=name, unit=unit, mp2_mean=s["mean"], mp2_median=s["median"], mp2_q1=s["q1"],
                     mp2_q3=s["q3"], mp2_n=s["n"])
            if key in dict((k, 1) for k, _, _ in ITEMS):
                r["n6"] = uget(Un6, key)
                r["pc_cpu"] = uget(Upc["pc_cpu"], key)
                r["pc_gpu"] = uget(Upc["pc_gpu"], key) if not key.startswith("vigil") else np.nan
                r["r_mp2"] = s["mean"] / Um[ds]["mp2"]["det"]
                r["r_n6"] = r["n6"] / Un6["det"]
                r["r_pc_cpu"] = r["pc_cpu"] / Upc["pc_cpu"]["det"]
                r["r_pc_gpu"] = r["pc_gpu"] / Upc["pc_gpu"]["det"] if np.isfinite(r["pc_gpu"]) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 預測（主表各操作點）
def predict(cfg, Um: dict, seq: str = "n6") -> pd.DataFrame:
    """主表各目標 × 方法：每幀閘門時間、閘門 ÷ D、每幀總時間 ÷ D、每幀時間（ms）。seq = n6（主表的呼叫序列）或 pt（逐張量版）。"""
    from . import paper

    T = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    rows = []
    for ds in DATASETS:
        d = paper.DS(cfg, ds)
        if seq == "pt":
            use_pertensor_calls(cfg, d)
        Un6 = n6cost.unit_costs(ds)
        res = {}
        for plat in PLATS:
            U = Un6 if plat == "n6" else Um[ds][plat]
            d.U, d._cost = U, {}
            for r in T[T.dataset == ds].itertuples():
                if not r.reached:
                    continue
                key = (r.ref, r.target_kind, r.target, r.method)
                if r.method == "every_frame" or r.method in PAPER:
                    ids = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
                    tot, det = d.per_video(ids).sum(), d.per_video(ids, "det").sum()
                    F = d.frames().sum()
                    gate_us, calls = (tot - det) / F, det / F / U["det"]
                elif r.method == "vigil_adapt":
                    gn6 = (r.ms - r.det_ms) * 1e3
                    frac = (gn6 - Un6["vigil_down"]) / Un6["vigil_gate"]
                    gate_us, calls = U["vigil_down"] + frac * U["vigil_gate"], r.det_ms * 1e3 / Un6["det"]
                else:
                    continue
                res.setdefault(key, dict(dataset=ds, ref=r.ref, target_kind=r.target_kind, target=r.target, method=r.method,
                                         call_rate_paper=r.call_rate, f1=r.f1, paper_ms_n6=r.ms, paper_gate_ms_n6=r.gate_ms))
                res[key][f"D_us_{plat}"] = U["det"]
                res[key][f"calls_{plat}"] = calls
                res[key][f"gate_us_{plat}"] = gate_us
                res[key][f"gate_over_D_{plat}"] = gate_us / U["det"]
                res[key][f"total_over_D_{plat}"] = calls + gate_us / U["det"]
                res[key][f"ms_{plat}"] = (calls * U["det"] + gate_us) / 1e3
        rows += list(res.values())
    G = pd.DataFrame(rows)
    G["check_n6_ms_vs_paper"] = G.ms_n6 - G.paper_ms_n6
    return G


def use_pertensor_calls(cfg, d):
    """paper.DS 的呼叫序列與框數換成逐張量版（mp2_pt calls 存的 cfg_id 和 paper calls 相同）。"""
    from .mp2_pt import load_box_list, pt_dir

    for v in d.videos:
        T = d.T[v]
        with np.load(pt_dir(cfg, d.ds).parent / "calls" / d.ds / f"{v}.npz") as z:
            assert int(z["T"]) == T
            cl = np.unpackbits(z["calls"], axis=1, count=T).astype(bool)
            d.calls[v] = dict(zip((int(x) for x in z["cfg_id"]), cl))
        with np.load(pt_dir(cfg, d.ds, v) / "dets.npz") as z:
            d.dn[v] = np.bincount(np.asarray(z["frame"], np.int64), minlength=T)[:T]
    d._cost = {}


def target_tables(G: pd.DataFrame, plat: str) -> pd.DataFrame:
    """每個目標：排名、贏家、BoxCensus 對 fixed、推論 1 的排除（閘門 ÷ D > fixed 呼叫率 − 1/30）。"""
    out = []
    for (ds, ref, kind, tgt), g in G.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        fx = g[g.method == "fixed_best"].iloc[0]
        a_p = float(fx[f"calls_{plat}"])
        cap = a_p - 1.0 / R_STRUCT
        tot_fx = float(fx[f"total_over_D_{plat}"])
        gg = g.sort_values(f"total_over_D_{plat}").reset_index(drop=True)
        for i, r in gg.iterrows():
            gd = float(r[f"gate_over_D_{plat}"])
            out.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, method=r.method, platform=plat,
                            rank=i + 1, winner=i == 0, ms=float(r[f"ms_{plat}"]), total_over_D=float(r[f"total_over_D_{plat}"]),
                            gate_over_D=gd, calls_per_frame=float(r[f"calls_{plat}"]), fixed_calls_per_frame=a_p, cap_over_D=cap,
                            excluded=bool(r.method in GATES and gd > cap), beats_fixed=bool(r[f"total_over_D_{plat}"] < tot_fx),
                            vs_fixed=float(r[f"total_over_D_{plat}"]) / tot_fx, f1=float(r.f1),
                            f1_ge_095=bool((ref == "det" and tgt >= 0.95 - 1e-9) or ref == "gt")))
    return pd.DataFrame(out)


def ledger(G: pd.DataFrame) -> pd.DataFrame:
    """V1 的記帳表（a、a_or、多餘呼叫、V 不變），γ̄ 換成 MP2 的。"""
    L = pd.read_csv(ROOT / "results" / "esl_w16" / "v1" / "v1_ledger.csv")
    k = ["dataset", "ref", "target_kind", "target", "method"]
    m = L.merge(G[k + ["gate_over_D_mp2", "total_over_D_mp2", "calls_mp2", "ms_mp2"]], on=k, how="left", validate="one_to_one")
    m = m.rename(columns={"gamma_bar": "gamma_bar_n6", "cost": "cost_n6", "cost_minus_ap": "cost_minus_ap_n6"})
    m["gamma_bar_mp2"] = m.gate_over_D_mp2
    m["cost_mp2"] = m.a + m.gamma_bar_mp2
    m["cost_minus_ap_mp2"] = m.cost_mp2 - m.a_p
    m["identity_resid_mp2"] = m.cost_minus_ap_mp2 - (m.excess + m.gamma_bar_mp2 - m.V)
    m["calls_vs_ledger_a"] = m.calls_mp2 - m.a              # 預測用的呼叫率 = V1 的 a（同一組 N6 版序列）
    m["rank_mp2"] = m.groupby(["dataset", "ref", "target"]).cost_mp2.rank(method="min").astype(int)
    m["rank_n6"] = m.groupby(["dataset", "ref", "target"]).cost_n6.rank(method="min").astype(int)
    fx = m[m.method == "fixed_best"].set_index(["dataset", "ref", "target"]).cost_mp2
    m["beats_fixed_mp2"] = m.apply(lambda r: r.cost_mp2 < fx.loc[(r.dataset, r.ref, r.target)], axis=1)
    return m


def dstar(G: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, ref, kind, tgt), g in G.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        fx, cn = g[g.method == "fixed_best"].iloc[0], g[g.method == "census_A"].iloc[0]
        for plat in ("n6", "mp2", "mp2nc"):
            a_p, a_c = float(fx[f"calls_{plat}"]), float(cn[f"calls_{plat}"])
            gate_ms = float(cn[f"gate_us_{plat}"]) / 1e3
            D = float(cn[f"D_us_{plat}"]) / 1e3
            ds_ms = gate_ms / (a_p - a_c) if a_p - a_c > 1e-12 else np.inf
            rows.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, platform=plat, a_p=a_p, a_census=a_c, gate_ms=gate_ms,
                             Dstar_ms=ds_ms, D_ms=D, D_over_Dstar=D / ds_ms if np.isfinite(ds_ms) else 0.0,
                             census_beats_fixed=bool(D > ds_ms),
                             consistent_with_total=bool((D > ds_ms) == (float(cn[f"total_over_D_{plat}"]) < float(fx[f"total_over_D_{plat}"]))),
                             f1_ge_095=bool((ref == "det" and tgt >= 0.95 - 1e-9) or ref == "gt")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 重播段（選法同 N6 P5，每個資料集 1 段）
def pt_video(cfg, ds, vname):
    from ..boxes import pad_boxes
    from .data import load_video
    from .mp2_pt import load_box_list, pt_dir

    v = load_video(cfg, ds, vname, need_gt=False)
    dets, _ = load_box_list(pt_dir(cfg, ds, vname) / "dets.npz", v.T)
    v.seq.ref_list = dets
    v.seq.ref_pad, v.seq.ref_n = pad_boxes(dets)
    return v


def fresh(cfg, vs, rows: dict) -> dict:
    """片段從頭模擬（第一幀強制呼叫，和板上一樣）：{method: called}。"""
    from .stage_c import _engine, outputs_for
    from .sweep import make_refs

    eng = _engine(cfg, vs, make_refs(vs))
    out = {}
    for m, r in rows.items():
        called = np.zeros(vs.T, bool)
        called[outputs_for(eng, vs, SimpleNamespace(**r.to_dict()))[2]] = True
        out[m] = called
    return out


def select_segments(cfg, log=print):
    sys.path.insert(0, str(ROOT / "scripts" / "n6"))
    import p5_clips as P5

    from .events import all_rows
    from .folds import assign_folds
    from .mp2_pt import pt_dir

    out, cand_rows = {}, []
    prim = float(cfg["esl"]["targets"]["primary_det"])
    sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
    h = pd.read_csv(esl_out(cfg) / "step2" / "heldout_all.csv")
    for ds in DATASETS:
        folds = assign_folds(cfg, ds)
        tab = all_rows(cfg, ds)
        s = sel[(sel.dataset == ds) & (sel.ref == "det") & (sel.constraint == "cap30") & ((sel.target - prim).abs() < 1e-9)]
        sid = {m: {0: int(s[s.method == m].iloc[0].cfg_f0), 1: int(s[s.method == m].iloc[0].cfg_f1)} for m in PAPER}
        hh = h[(h.set == "main") & (h.dataset == ds) & (h.ref == "det") & (h.constraint == "cap30") & ((h.target - prim).abs() < 1e-9)]
        tgt = {m: float(hh[hh.method == m].ho_call_rate.iloc[0]) for m in REPLAY_GATED}
        score = lambda rates: float(np.mean([abs(rates[m] - tgt[m]) / tgt[m] for m in REPLAY_GATED]))
        cache = ROOT / cfg["paths"]["cache_dir"] / cfg["detector"]["name"] / ds
        cands = []
        for vname in sorted(folds):
            meta = json.loads((cache / vname / "meta.json").read_text(encoding="utf-8"))
            fps = float(meta["fps"])
            if fps > P5.MAX_FPS:
                continue
            f, L, T = folds[vname], int(round(P5.SECONDS * fps)), int(meta["n_frames"])
            with np.load(pt_dir(cfg, ds).parent / "calls" / ds / f"{vname}.npz") as z:
                ids = [int(x) for x in z["cfg_id"]]
                cl = np.unpackbits(z["calls"], axis=1, count=T).astype(bool)
            cs = {m: np.concatenate([[0], np.cumsum(cl[ids.index(sid[m][f])])]) for m in REPLAY_GATED}
            vc = []
            for a in range(0, T - L + 1, max(1, int(round(fps)))):
                rates = {m: (cs[m][a + L] - cs[m][a]) / L for m in REPLAY_GATED}
                vc.append(dict(dataset=ds, video=vname, fold=f, fps=fps, start=a, L=L, score_ctx=score(rates),
                               **{f"ctx_{m}": rates[m] for m in REPLAY_GATED}))
            vc.sort(key=lambda x: x["score_ctx"])
            cands += vc[:P5.PER_VIDEO]
        cands.sort(key=lambda x: x["score_ctx"])
        short = cands[:P5.SHORTLIST]
        log(f"[{ds}] {len(cands)} candidates → fresh-start {len(short)}")
        vids = {}
        for c in short:
            v = vids.get(c["video"]) or vids.setdefault(c["video"], pt_video(cfg, ds, c["video"]))
            vs = P5.slice_video(v, c["start"], c["start"] + c["L"])
            fs = fresh(cfg, vs, {m: tab.loc[sid[m][c["fold"]]] for m in REPLAY_GATED})
            for m in REPLAY_GATED:
                c[f"fresh_{m}"] = float(fs[m].mean())
            c["score_fresh"] = score({m: c[f"fresh_{m}"] for m in REPLAY_GATED})
            c["maxrel_fresh"] = max(abs(c[f"fresh_{m}"] - tgt[m]) / tgt[m] for m in REPLAY_GATED)
        best = min(short, key=lambda c: (c["score_fresh"], c["maxrel_fresh"]))
        for c in short:
            cand_rows.append(dict(c, chosen=c is best, **{f"target_{m}": tgt[m] for m in REPLAY_GATED}))
        out[ds] = dict(best=best, sid=sid, tab=tab, vids=vids, tgt=tgt)
        log(f"[{ds}] chosen {best['video']}@{best['start']} L={best['L']} score {best['score_fresh']:.4f}")
    return out, pd.DataFrame(cand_rows)


def segment_predictions(cfg, S: dict, Um: dict) -> pd.DataFrame:
    """選好的片段：逐張量框從頭模擬主表各方法（F1 ≥ 0.95 的偵測器主要目標的設定），用 MP2 單價算每幀時間。"""
    sys.path.insert(0, str(ROOT / "scripts" / "n6"))
    import p5_clips as P5

    rows = []
    for ds in DATASETS:
        b, sid, tab = S[ds]["best"], S[ds]["sid"], S[ds]["tab"]
        v = S[ds]["vids"][b["video"]]
        vs = P5.slice_video(v, b["start"], b["start"] + b["L"])
        rr = {"every_frame": tab.loc[0], **{m: tab.loc[sid[m][b["fold"]]] for m in PAPER}}
        fs = fresh(cfg, vs, rr)
        dn = np.asarray(vs.seq.ref_n, np.int64)
        for plat in ("mp2", "mp2nc"):
            U = Um[ds][plat]
            for m, r in rr.items():
                tr = n6cost.trace(r.method, fs[m], dn, r, U)
                sm = n6cost.summarize(tr)
                rows.append(dict(dataset=ds, video=b["video"], start=b["start"], L=b["L"], platform=plat, method=m, cfg_id=int(r.name),
                                 calls=int(fs[m].sum()), call_rate=float(fs[m].mean()), target_call_rate=S[ds]["tgt"].get(m, np.nan),
                                 ms=sm["total"] / b["L"] / 1e3, gate_ms=(sm["total"] - sm["det"]) / b["L"] / 1e3,
                                 total_over_D=sm["total"] / b["L"] / U["det"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 主程式
def cmd_all(cfg):
    OUT.mkdir(parents=True, exist_ok=True)
    IT = {ds: mp2_items(ds) for ds in DATASETS}
    Um = {ds: {"mp2": unit_model(IT[ds], "det"), "mp2nc": unit_model(IT[ds], "det_noconv")} for ds in DATASETS}
    (OUT / "mp2_unit_costs.json").write_text(json.dumps(Um, indent=1), encoding="utf-8")
    UT = unit_table(Um, IT)
    UT.to_csv(OUT / "mp2_unit_costs.csv", index=False, encoding="utf-8")
    G = predict(cfg, Um, "n6")
    G.to_csv(OUT / "mp2_predictions_raw.csv", index=False, encoding="utf-8")
    TT = pd.concat([target_tables(G, p) for p in PLATS], ignore_index=True)
    TT.to_csv(OUT / "mp2_predictions.csv", index=False, encoding="utf-8")
    LG = ledger(G)
    LG.to_csv(OUT / "mp2_ledger.csv", index=False, encoding="utf-8")
    DS_ = dstar(G)
    DS_.to_csv(OUT / "mp2_Dstar.csv", index=False, encoding="utf-8")
    Gp = predict(cfg, Um, "pt")
    Gp.to_csv(OUT / "mp2_predictions_pertensor_raw.csv", index=False, encoding="utf-8")
    TTp = target_tables(Gp, "mp2")
    TTp.to_csv(OUT / "mp2_predictions_pertensor.csv", index=False, encoding="utf-8")
    S, C = select_segments(cfg)
    C.to_csv(OUT / "mp2_segment_candidates.csv", index=False, encoding="utf-8")
    SP = segment_predictions(cfg, S, Um)
    SP.to_csv(OUT / "mp2_segment_predictions.csv", index=False, encoding="utf-8")
    write_md(cfg, UT, Um, G, TT, LG, DS_, TTp, C, SP)
    print("done")


def write_md(cfg, UT, Um, G, TT, LG, DS_, TTp, C, SP):
    f = lambda x, n=2: "—" if not np.isfinite(x) else f"{x:,.{n}f}"
    L = ["# MP2 最小版第 1 步：單價與預測", "", "由 `python -m gate_sim.esl.mp2cost $C all` 產生；數字都來自 `results/mp2/` 的 csv／json。", ""]
    L += ["## 1. 單價（µs，平均；括號 = 中位數 [IQR]）與「÷ D」", "",
          "| 資料集 | 項目 | 單位 | MP2 | N6 | PC-CPU | PC-GPU | MP2 ÷ D | N6 ÷ D | PC-CPU ÷ D | PC-GPU ÷ D |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in UT.itertuples():
        mp2 = f"{f(r.mp2_mean)}（{f(r.mp2_median)} [{f(r.mp2_q1)}–{f(r.mp2_q3)}]）"
        if r.name.startswith("　"):
            L.append(f"| {DSN[r.dataset]} | {r.name} | {r.unit} | {mp2} | | | | | | | |")
        else:
            L.append(f"| {DSN[r.dataset]} | {r.name} | {r.unit} | {mp2} | {f(r.n6)} | {f(r.pc_cpu)} | {f(r.pc_gpu)} | {f(r.r_mp2, 5)} | "
                     f"{f(r.r_n6, 5)} | {f(r.r_pc_cpu, 5)} | {f(r.r_pc_gpu, 5)} |")
    L += ["", "## 2. 主表各目標的預測（MP2，N6 版呼叫序列）", "",
          "每幀時間 ms（排名）；* = 該目標預測最快；† = 推論 1 排除（閘門 ÷ D > fixed 呼叫率 − 1/30）。", ""]
    meths = ["every_frame", "fixed_best", "frame_diff_T", "statues_T", "kalman", "orb_ncc", "census_A", "vigil_adapt"]
    L += ["| 資料集 | 參考 | 目標 | " + " | ".join(MNAME[m] for m in meths) + " | BoxCensus 對 fixed |",
          "|---|---|---|" + "---|" * len(meths) + "---|"]
    T2 = TT[TT.platform == "mp2"]
    for (ds, ref, tgt), g in T2.groupby(["dataset", "ref", "target"], sort=False):
        g = g.set_index("method")
        cells = []
        for m in meths:
            if m not in g.index:
                cells.append("—")
                continue
            r = g.loc[m]
            cells.append(f"{r.ms:.2f}（{int(r['rank'])}）{'*' if r.winner else ''}{'†' if r.excluded else ''}")
        c = g.loc["census_A"]
        L.append(f"| {DSN[ds]} | {ref} | {tgt:g} | " + " | ".join(cells) + f" | {'贏' if c.beats_fixed else '輸'}（{c.vs_fixed:.3f}×） |")
    sel = T2[T2.f1_ge_095 & (T2.method == "census_A")]
    L += ["", f"- **BoxCensus 在 F1 ≥ 0.95 的 {len(sel)} 個目標中預測贏 fixed：{int(sel.beats_fixed.sum())} 個**；"
          f"是預測最快的目標：{int(sel.winner.sum())} 個。"]
    for plat, name in (("n6", "N6（同一套計算，對照）"), ("mp2nc", "MP2，D 不含設定輸入（敏感度）")):
        s2 = TT[(TT.platform == plat) & TT.f1_ge_095 & (TT.method == "census_A")]
        L.append(f"- {name}：贏 fixed {int(s2.beats_fixed.sum())}/{len(s2)}、最快 {int(s2.winner.sum())}/{len(s2)}。")
    ex = T2[T2.f1_ge_095 & T2.method.isin(FULLFRAME)]
    L += [f"- 推論 1（每幀都看的閘門：16×16 差分、Statues、VIGIL；F1 ≥ 0.95 的 7 個目標）：被排除 {int(ex.excluded.sum())}/{len(ex)}；"
          f"被排除又贏 fixed：{int((ex.excluded & ex.beats_fixed).sum())}。"]
    allx = T2[T2.f1_ge_095 & T2.method.isin(GATES)]
    L += [f"- 所有閘門（F1 ≥ 0.95）：被排除 {int(allx.excluded.sum())}/{len(allx)}，被排除又贏 fixed {int((allx.excluded & allx.beats_fixed).sum())}；"
          f"贏 fixed 的方法：{', '.join(sorted(set(MNAME[m] for m in allx[allx.beats_fixed].method)))}。", ""]
    L += ["## 3. 記帳表（V1 的多餘呼叫和 V 不變，γ̄ 換成 MP2）", "",
          "以一次偵測為單位：每幀成本 − a_p = (a − a_or) + γ̄ − V。", "",
          "| 資料集 | 參考 | 目標 | 方法 | a − a_or | V | γ̄（N6） | γ̄（MP2） | 成本 − a_p（MP2） | 排名 MP2（N6） |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in LG[LG.f1_ge_095].itertuples():
        L.append(f"| {DSN[r.dataset]} | {r.ref} | {r.target:g} | {MNAME.get(r.method, r.method)} | {r.excess:.4f} | {r.V:.4f} | {r.gamma_bar_n6:.4f} | "
                 f"{r.gamma_bar_mp2:.4f} | {r.cost_minus_ap_mp2:+.4f} | {r.rank_mp2}（{r.rank_n6}） |")
    L += ["", f"- 恆等式殘差最大 {LG.identity_resid_mp2.abs().max():.1e}；預測用的呼叫率和 V1 的 a 最大差 {LG.calls_vs_ledger_a.abs().max():.1e}。", ""]
    L += ["## 4. D*（BoxCensus 和 fixed 打平的偵測時間）", "", "| 資料集 | 參考 | 目標 | D*（MP2） | D（MP2） | D ÷ D* | BoxCensus 預測 | D*（N6） | D（N6） |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (ds, ref, tgt), g in DS_.groupby(["dataset", "ref", "target"], sort=False):
        a, b = g[g.platform == "mp2"].iloc[0], g[g.platform == "n6"].iloc[0]
        L.append(f"| {DSN[ds]} | {ref} | {tgt:g} | {f(a.Dstar_ms)} | {f(a.D_ms)} | {f(a.D_over_Dstar)} | {'贏' if a.census_beats_fixed else '輸'} fixed | "
                 f"{f(b.Dstar_ms)} | {f(b.D_ms)} |")
    L += ["", f"- D* 判斷和每幀總時間比較一致：{int(DS_.consistent_with_total.sum())}/{len(DS_)}。", ""]
    L += ["## 5. 重播段（選法同 N6 P5，每個資料集 1 段；逐張量版序列）", ""]
    for ds in DATASETS:
        b = C[(C.dataset == ds) & C.chosen].iloc[0]
        L.append(f"- {DSN[ds]}：`{b.video}` 第 {int(b.start)} 幀起 {int(b.L)} 幀（折 {int(b.fold)}）；從頭模擬的呼叫率對留出目標的相對誤差平均 {b.score_fresh:.4f}、"
                 f"最大 {b.maxrel_fresh:.4f}（候選 {int((C.dataset == ds).sum())} 段）。")
    L += ["", "| 資料集 | 方法 | 呼叫次數 | 呼叫率（目標） | 預測每幀時間 ms（MP2） | 每幀閘門 ms | 不含設定輸入的 D |", "|---|---|---|---|---|---|---|"]
    for (ds, m), g in SP.groupby(["dataset", "method"], sort=False):
        a, b = g[g.platform == "mp2"].iloc[0], g[g.platform == "mp2nc"].iloc[0]
        L.append(f"| {DSN[ds]} | {MNAME.get(m, m)} | {a.calls} | {a.call_rate:.4f}（{f(a.target_call_rate, 4)}） | {a.ms:.2f} | {a.gate_ms:.3f} | {b.ms:.2f} |")
    L += ["", "## 6. 敏感度：目標層級改用逐張量版的呼叫序列", ""]
    A = TT[TT.platform == "mp2"].set_index(["dataset", "ref", "target", "method"])
    B = TTp.set_index(["dataset", "ref", "target", "method"])
    j = A.join(B, rsuffix="_pt", how="inner")
    rel = (j.ms_pt / j.ms - 1).abs()
    ch = dict(winner=int((j.winner != j.winner_pt).sum()), rank=int((j["rank"] != j["rank_pt"]).sum()),
              beats=int((j.beats_fixed != j.beats_fixed_pt).sum()), excl=int((j.excluded != j.excluded_pt).sum()))
    L += [f"- 每幀時間的相對變化最大 {rel.max():.3%}（{j.index[rel.argmax()]}）；贏家改變 {ch['winner']} 格、排名改變 {ch['rank']} 格、"
          f"「贏 fixed」改變 {ch['beats']} 格、推論 1 的排除改變 {ch['excl']} 格（共 {len(j)} 格）。", ""]
    (OUT / "MP2_STEP1.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["all"])
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cmd_all(cfg)


if __name__ == "__main__":
    main()
