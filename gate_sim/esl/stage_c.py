"""階段 C：census v2 的 k/W/N_f 掃描（基底 = 訓練折挑出的 C+D*），以及挑出設定的新臉延遲。

v2       python -m gate_sim.esl.stage_c -c configs/base.yaml -c configs/esl.yaml v2
         → results/esl/v2/<ds>_configs.csv、results/esl/v2/<ds>/<video>.npz（欄位同主掃描）
latency  python -m gate_sim.esl.stage_c -c configs/base.yaml -c configs/esl.yaml latency
         → results/esl/step4/<ds>/<video>.npz：每個挑出的設定 × 每個進場事件的延遲

進場事件（event_gap = 30）：參考臉（框寬 ≥ 門檻）在第 t 幀出現，而且 t 之前連續 ≥ 30 幀都有評估、都沒有參考臉。
  det   參考臉 = YOLO 每幀的結果（三個資料集）
  gt    參考臉 = 換算後人工標註 ∪ 0d 不評估區域（ChokePoint、300-VW）
延遲 = 從 t 起，到方法的輸出框和該幀某張參考臉 IoU ≥ 0.5 的第一幀為止的幀數；
       參考臉在那之前就消失（連續出現的區段結束）= 漏掉（latency = -1）。
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..boxes import iou_matrix
from ..config import PROJECT_ROOT, load_config, resolve_path
from ..methods.kalman import run_kalman
from ..methods.orb_ncc import run_orb_ncc
from ..video_io import list_videos
from .analyze import V2_OFFSET, esl_out, v2_dir
from .data import load_video
from .engine import Engine
from .sweep import EXTRA, NF, config_table, make_refs, metric_names


def _engine(cfg, v, refs):
    e = cfg["esl"]
    return Engine(v, cfg, refs, wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]),
                  ign_iou=float(e["ignore_overlap_iou"]))


def v2_table(cfg, ds, base_ids) -> pd.DataFrame:
    base = config_table(cfg).set_index("cfg_id")
    g = cfg["methods"]["census_v2"]
    rows = []
    for b in base_ids:
        r = base.loc[b]
        for kc, W, Nf in itertools.product(g["k"], g["W"], g["N_f"]):
            rows.append(dict(method="census_v2", base_id=int(b), N=r.N, Ne=r.Ne, K=r.K, r=r.r, d=r.d, band=r.band,
                             g=r.g, pix=r.pix, kc=int(kc), W=int(W), Nf=int(Nf)))
    df = pd.DataFrame(rows)
    df.insert(0, "cfg_id", V2_OFFSET + np.arange(len(df)))
    return df


def census_tuple(eng, r):
    return (eng.bands.index(int(r.band)), eng.Ks.index(int(r.K)), eng.rs.index(float(r.r)), eng.ds.index(int(r.d)))


def dg_tuple(eng, r):
    return (eng.pixes.index(float(r.pix)), eng.gs.index(float(r.g)))


def job_v2(args):
    cfg, ds, video = args
    t0 = time.time()
    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    eng = _engine(cfg, v, refs)
    tab = pd.read_csv(v2_dir(cfg) / f"{ds}_configs.csv")
    nf = NF * len(refs)
    M = np.full((len(tab), nf + len(EXTRA)), np.nan)
    for i, r in enumerate(tab.itertuples(index=False)):
        calls, reasons = eng.v2_calls(int(r.N), int(r.Ne), census_tuple(eng, r), dg_tuple(eng, r), int(r.kc), int(r.W), int(r.Nf))
        tot, n_calls, max_gap, n_content = eng.eval_calls(calls, reasons)
        M[i, :nf] = tot
        M[i, nf:] = (n_calls, max_gap, n_content, v.T)
    out = v2_dir(cfg) / ds / f"{video}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, cfg_id=tab.cfg_id.to_numpy(), M=M, cols=np.array(metric_names(list(refs))), refs=np.array(list(refs)))
    os.replace(tmp, out)
    return video, time.time() - t0


# ---------- 延遲 ----------
def calls_for(eng, v, r):
    m = r.method
    if m == "every_frame":
        return np.arange(v.T)
    if m == "fixed_skip":
        return eng.calls_of(eng.nxt_fixed(int(r.N)))[0]
    if m == "fixed_skip_E":
        return eng.calls_of(eng.nxt_fixed_E(int(r.N), int(r.Ne)))[0]
    if m == "frame_diff":
        return eng.frame_diff_calls(float(r.g), float(r.pix))[0]
    if m == "statues":
        return eng.statues_calls(v.statues_pix.index(int(r.pix)), int(r.area))[0]
    if m == "frame_diff_T":
        return eng.frame_diff_calls(float(r.g), float(r.pix), N=int(r.N))[0]
    if m == "statues_T":
        return eng.statues_calls(v.statues_pix.index(int(r.pix)), int(r.area), N=int(r.N))[0]
    if m in ("D*", "O+D*"):
        dg = dg_tuple(eng, r)
        return eng.calls_of(eng.nxt_gate(int(r.N), int(r.Ne), None, dg if m == "O+D*" else None, dg))[0]
    if m in ("census_A", "C+D*", "census_B"):
        c = census_tuple(eng, r)
        if m == "census_A":
            return eng.calls_of(eng.nxt_gate(int(r.N), int(r.Ne), census=c))[0]
        dg = dg_tuple(eng, r)
        return eng.calls_of(eng.nxt_gate(int(r.N), int(r.Ne), census=c, outside=dg if m == "census_B" else None, empty_diff=dg))[0]
    if m == "census_v2":
        return eng.v2_calls(int(r.N), int(r.Ne), census_tuple(eng, r), dg_tuple(eng, r), int(r.kc), int(r.W), int(r.Nf))[0]
    raise ValueError(m)


def outputs_for(eng, v, r):
    """每幀輸出框：回傳 (pad [T,M,4], n [T], calls)。"""
    if r.method in ("orb_ncc", "kalman"):
        p = dict(v.seq.cfg["methods"][r.method])
        p["N_empty"] = int(r.Ne)
        res = (run_orb_ncc if r.method == "orb_ncc" else run_kalman)(v.seq, p, float(r.thr), int(r.N))
        return res.out_pad, res.out_n, np.flatnonzero(res.called)
    calls = calls_for(eng, v, r)
    called = np.zeros(v.T, bool)
    called[calls] = True
    src = np.maximum.accumulate(np.where(called, np.arange(v.T), 0))
    return v.seq.ref_pad[src], v.seq.ref_n[src], calls


def ref_faces(pad, n, valid, wmin):
    """每幀 ≥ 門檻的參考框清單、是否有臉、是否有評估。"""
    T = len(n)
    out = []
    for t in range(T):
        b = pad[t, : n[t]] if valid[t] else np.zeros((0, 4))
        out.append(b[(b[:, 2] - b[:, 0]) >= wmin] if len(b) else b)
    present = np.array([len(b) > 0 for b in out])
    return out, present, np.asarray(valid, bool)


def find_events(present, valid, gap):
    T = len(present)
    ev = []
    for t in range(gap, T):
        if present[t] and valid[t] and not present[t - gap: t].any() and valid[t - gap: t].all():
            e = t
            while e < T and present[e] and valid[e]:
                e += 1
            ev.append((t, e))
    return ev


def latencies(out_pad, out_n, faces, events, hit):
    res = []
    for t, e in events:
        lat = -1
        for u in range(t, e):
            o = out_pad[u, : out_n[u]]
            if len(o) and iou_matrix(np.asarray(o, np.float64), np.asarray(faces[u], np.float64)).max() >= hit:
                lat = u - t
                break
        res.append(lat)
    return res


def job_latency(args):
    cfg, ds, video, cfg_ids = args
    t0 = time.time()
    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    eng = _engine(cfg, v, refs)
    e = cfg["esl"]
    gap, hit = int(e["event_gap"]), float(e["hit_iou"])
    kinds = {}
    s = v.seq
    kinds["det"] = ref_faces(s.ref_pad, s.ref_n, np.ones(v.T, bool), v.wmin)
    if v.gt_pad is not None:
        G, I = v.gt_pad, v.ign_pad
        In = v.ign_n if v.ign_n is not None else np.zeros(v.T, np.int64)
        pad = np.zeros((v.T, G.shape[1] + (I.shape[1] if I is not None else 0), 4), np.float32)
        n = np.zeros(v.T, np.int64)
        for t in range(v.T):
            parts = [G[t, : v.gt_n[t]]] + ([I[t, : In[t]]] if I is not None else [])
            b = np.concatenate(parts) if parts else np.zeros((0, 4))
            pad[t, : len(b)] = b
            n[t] = len(b)
        kinds["gt"] = ref_faces(pad, n, v.gt_valid, v.wmin)
    evs = {k: find_events(f[1], f[2], gap) for k, f in kinds.items()}
    allrows = pd.concat([config_table(cfg)] + ([pd.read_csv(v2_dir(cfg) / f"{ds}_configs.csv")]
                                                 if (v2_dir(cfg) / f"{ds}_configs.csv").exists() else []), ignore_index=True)
    allrows = allrows.set_index("cfg_id")
    rec = {"cfg": [], "kind": [], "t": [], "run": [], "lat": []}
    gaps = {}
    for cid in cfg_ids:
        rr = SimpleNamespace(**allrows.loc[cid].to_dict())
        op, on, calls = outputs_for(eng, v, rr)
        c = list(calls) + [v.T]
        gaps[int(cid)] = int((np.diff(c) - 1).max())
        for k, (faces, _, _) in kinds.items():
            lat = latencies(op, on, faces, evs[k], hit)
            for (t, en), l in zip(evs[k], lat):
                rec["cfg"].append(int(cid))
                rec["kind"].append(k)
                rec["t"].append(t)
                rec["run"].append(en - t)
                rec["lat"].append(l)
    out = esl_out(cfg) / "step4" / ds / f"{video}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, **{k: np.array(x) for k, x in rec.items()},
                        n_events=np.array([len(evs.get("det", [])), len(evs.get("gt", []))]),
                        gap_cfg=np.array(list(gaps.keys())), gap_val=np.array(list(gaps.values())))
    os.replace(tmp, out)
    return video, time.time() - t0


# ---------- 延遲彙總 ----------
def bound_of(r) -> int | None:
    """沒臉狀態下延遲的理論上限（幀）：最長間隔 − 1；frame_diff、Statues 沒有上限（None），逾時版 = N − 1。"""
    m = r["method"]
    if m == "every_frame":
        return 0
    if m in ("fixed_skip", "frame_diff_T", "statues_T"):
        return int(r["N"]) - 1
    if m in ("frame_diff", "statues"):
        return None
    return int(r["Ne"]) - 1


def summarize_latency(cfg):
    from .folds import assign_folds

    out = esl_out(cfg) / "step4"
    sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
    ev_rows, summ, events = [], [], {}
    for ds in cfg["esl"]["datasets"]:
        folds = assign_folds(cfg, ds)
        rows = pd.concat([config_table(cfg)] + ([pd.read_csv(v2_dir(cfg) / f"{ds}_configs.csv")]
                                               if (v2_dir(cfg) / f"{ds}_configs.csv").exists() else []), ignore_index=True)
        rows = rows.set_index("cfg_id")
        per = {}
        n_ev = {"det": 0, "gt": 0}
        for v in sorted(folds):
            z = np.load(out / ds / f"{v}.npz")
            n_ev["det"] += int(z["n_events"][0])
            n_ev["gt"] += int(z["n_events"][1])
            per[v] = (pd.DataFrame({k: z[k] for k in ("cfg", "kind", "t", "run", "lat")}),
                      dict(zip(z["gap_cfg"].tolist(), z["gap_val"].tolist())))
        events[ds] = n_ev
        s = sel[sel.dataset == ds]
        combos = [("every_frame", "-", "-", None, {0: 0, 1: 0})]
        for r in s.itertuples():
            if pd.isna(r.cfg_f0) or pd.isna(r.cfg_f1):
                continue
            combos.append((r.method, r.ref, r.constraint, r.target, {0: int(r.cfg_f0), 1: int(r.cfg_f1)}))
        for mth, sref, con, tgt, ids in combos:
            for kind in ("det", "gt"):
                lats, gaps = [], []
                for v, f in folds.items():
                    df, gp = per[v]
                    cid = ids[f]
                    x = df[(df.cfg == cid) & (df.kind == kind)]
                    lats += x.lat.tolist()
                    gaps.append(gp.get(cid, np.nan))
                    for e in x.itertuples():
                        ev_rows.append({"dataset": ds, "video": v, "fold": f, "kind": kind, "sel_ref": sref, "constraint": con,
                                        "target": tgt, "method": mth, "cfg": cid, "t": e.t, "run": e.run, "lat": e.lat})
                if not lats:
                    continue
                lat = np.array(lats)
                ok = lat[lat >= 0]
                bds = sorted({bound_of({"method": mth, **rows.loc[ids[f]].to_dict()}) if mth != "every_frame" else 0
                              for f in (0, 1)}, key=lambda b: -1 if b is None else b)
                bmax = None if None in bds else max(bds)
                cons = [("-" if con == "-" else con)] if mth == "every_frame" else [con]
                for c in cons:
                    summ.append({"dataset": ds, "kind": kind, "sel_ref": sref, "constraint": c, "target": tgt, "method": mth,
                                 "cfg_f0": ids[0], "cfg_f1": ids[1], "n_events": len(lat), "n_missed": int((lat < 0).sum()),
                                 "median": float(np.median(ok)) if len(ok) else np.nan,
                                 "p95": float(np.percentile(ok, 95)) if len(ok) else np.nan,
                                 "max": float(ok.max()) if len(ok) else np.nan,
                                 "bound": "∞" if bmax is None else "/".join(str(b) for b in bds),
                                 "n_over_bound": int((ok > bmax).sum()) if bmax is not None else np.nan,
                                 "max_gap": float(np.nanmax(gaps))})
    pd.DataFrame(ev_rows).to_csv(out / "latency_events.csv", index=False)
    sm = pd.DataFrame(summ)
    # every_frame 那一列複製到每個 (constraint, sel_ref) 方便表格；主要目標以外的保留在 CSV
    prim = {"det": float(cfg["esl"]["targets"]["primary_det"]), "gt": float(cfg["esl"]["targets"]["primary_gt_drop"])}
    main = sm[(sm.method != "every_frame") & sm.apply(lambda r: r.sel_ref in prim and abs(r.target - prim[r.sel_ref]) < 1e-9, axis=1)]
    ef = sm[sm.method == "every_frame"]
    lines = []
    for (ds, kind, sref, con), g in main.groupby(["dataset", "kind", "sel_ref", "constraint"], sort=False):
        e = ef[(ef.dataset == ds) & (ef.kind == kind)].copy()
        e["sel_ref"], e["constraint"], e["target"] = sref, con, prim[sref]
        lines += [e, g]
    tab = pd.concat(lines, ignore_index=True) if lines else sm.iloc[:0]
    tab.to_csv(out / "latency_summary.csv", index=False)
    sm.to_csv(out / "latency_summary_all_targets.csv", index=False)
    (out / "events.json").write_text(json.dumps(events, indent=1), encoding="utf-8")
    print(json.dumps(events))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["v2", "latency", "latency_summary"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "latency_summary":
        summarize_latency(cfg)
        return 0
    jobs, names = [], []
    for ds in args.datasets or cfg["esl"]["datasets"]:
        vids = [s.name for s in list_videos(cfg["datasets"][ds], PROJECT_ROOT)]
        if args.cmd == "v2":
            bases = json.loads((v2_dir(cfg) / "bases.json").read_text(encoding="utf-8"))[ds]
            tab = v2_table(cfg, ds, bases)
            p = v2_dir(cfg) / f"{ds}_configs.csv"
            if p.exists():
                old = pd.read_csv(p)
                if not (len(old) == len(tab) and (old.base_id.to_numpy() == tab.base_id.to_numpy()).all()):
                    raise RuntimeError(f"{p} exists with different bases; delete results/esl/v2/{ds}* to rerun")
            tab.to_csv(p, index=False)
            print(f"[{ds}] {len(bases)} bases → {len(tab)} v2 configs", flush=True)
            for vname in vids:
                if (v2_dir(cfg) / ds / f"{vname}.npz").exists():
                    continue
                jobs.append((cfg, ds, vname))
                names.append(f"{ds}/{vname}")
        else:
            sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
            sel = sel[sel.dataset == ds]
            ids = sorted({0} | {int(x) for x in pd.concat([sel.cfg_f0, sel.cfg_f1]).dropna()})
            print(f"[{ds}] {len(ids)} selected configs", flush=True)
            for vname in vids:
                if (esl_out(cfg) / "step4" / ds / f"{vname}.npz").exists():
                    continue
                jobs.append((cfg, ds, vname, ids))
                names.append(f"{ds}/{vname}")

    def n_frames(job):                                 # 長影片先跑
        m = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / job[1] / job[2] / "meta.json"
        return json.loads(m.read_text(encoding="utf-8"))["n_frames"]
    order = np.argsort([n_frames(j) for j in jobs])[::-1] if jobs else []
    jobs = [jobs[i] for i in order]
    names = [names[i] for i in order]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from ..run import run_isolated

    t0 = time.time()
    cnt = [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  {args.cmd} {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        run_isolated(job_v2 if args.cmd == "v2" else job_latency, jobs, args.workers, done,
                     esl_out(cfg) / f"_tmp_{args.cmd}", names=names)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
