"""MP2 最小版第 2 步（使用者 2026-12-30）：在 STM32MP257F-DK 上端到端重播，停在停損點 2。

  python -m gate_sim.esl.mp2_replay $C select    # 每個資料集 3 段（選法同第 1 步，取 3 段同 N6 P5）＋重播前的預測（先記下 sha256）
  python -m gate_sim.esl.mp2_replay $C prep      # 板上輸入檔 cache/mp2_step2/seg_<ds>_<i>.bin（影格含人臉，只在本機與板上）
  （板上：scripts/mp2/mp2_board.py push2 / build2 / replay / pull2）
  python -m gate_sim.esl.mp2_replay $C analyze   # 檢查＋(a)–(d) → results/mp2/step2/MP2_STEP2.md 與 csv

選段：第 1 步的做法不變（mp2cost.select_segments：影片 ≤ 30 fps、每段 6.5 秒、每秒一個候選起點；fixed、16×16 差分、orb_ncc、
  census A 的片段呼叫率對留出呼叫率的相對誤差平均；逐張量序列篩出每支影片 4 段、全部前 60 段，逐張量框從頭模擬）。
  只把「挑 1 段」改成 N6 P5 的「挑 3 段」：3 支不同影片，3 段合併的分數最小（同分看最大相對誤差）。不設總大小上限（MP2 4 GB RAM）。
方法：第 1 步重播段表格的 7 個（每幀都跑、fixed、16×16 差分、Statues、kalman、orb_ncc、census A）；設定 = 偵測器 F1 0.95、
  片段所在影片當留出時挑出的那組。orb_ncc 的呼叫時機照 PC（逐張量）序列，和 N6 E4 相同。
預測：MP2 單價（第 1 步 results/mp2/board/raw → mp2cost.unit_model，冷快取）× n6cost.trace。
  主值 D 含設定輸入（mp2）；不含的（mp2nc）當敏感度。
回報：(a) PC 逐張量序列的預測 vs 實測；(b) 板上實際呼叫序列（和板上框數）代入成本模型 vs 實測；
  (c) 板上呼叫序列和 PC 逐張量序列差幾幀／幾次呼叫；(d) 贏家、排名有沒有變。
實測每幀時間 = 閘門 + D（呼叫幀）+ 關鍵幀處理，和 paper.e4_check 的定義相同（搬影格與時間槽等待不算）。
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from . import mp2cost as M
from . import n6cost

ROOT = PROJECT_ROOT
OUT = ROOT / "results" / "mp2" / "step2"
CACHE = ROOT / "cache" / "mp2_step2"
DATASETS = M.DATASETS
NSEG, REPS, PACE = 3, 3, 1
METHODS = ["every_frame"] + M.PAPER
MCODE = {"every_frame": 0, "fixed_skip": 1, "fixed_skip_E": 2, "frame_diff_T": 3, "census_A": 5, "statues_T": 7, "kalman": 8, "orb_ncc": 9}
JOB = struct.Struct("<10i3d10d")
DSN, MNAME = M.DSN, M.MNAME


def log_to(name):
    OUT.mkdir(parents=True, exist_ok=True)
    f = open(OUT / name, "a", encoding="utf-8")

    def log(s):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def unit_costs():
    IT = {ds: M.mp2_items(ds) for ds in DATASETS}
    Um = {ds: {"mp2": M.unit_model(IT[ds], "det"), "mp2nc": M.unit_model(IT[ds], "det_noconv")} for ds in DATASETS}
    ref = json.loads((M.OUT / "mp2_unit_costs.json").read_text(encoding="utf-8"))      # 第 1 步的單價：必須相同
    for ds in DATASETS:
        for p in ("mp2", "mp2nc"):
            assert abs(Um[ds][p]["det"] - ref[ds][p]["det"]) < 1e-9 and abs(Um[ds][p]["diff"] - ref[ds][p]["diff"]) < 1e-9
    return Um


def rows_for(S, ds, fold):
    tab, sid = S[ds]["tab"], S[ds]["sid"]
    return {"every_frame": tab.loc[0], **{m: tab.loc[sid[m][fold]] for m in M.PAPER}}


# ---------------------------------------------------------------- 選段與重播前的預測
def choose3(C: pd.DataFrame, ds: str) -> pd.DataFrame:
    c = C[C.dataset == ds].reset_index(drop=True)
    tgt = {m: float(c[f"target_{m}"].iloc[0]) for m in M.REPLAY_GATED}
    calls = {m: np.rint(c[f"fresh_{m}"].to_numpy() * c.L.to_numpy()).astype(int) for m in M.REPLAY_GATED}
    for m in M.REPLAY_GATED:
        assert np.allclose(calls[m] / c.L.to_numpy(), c[f"fresh_{m}"].to_numpy())
    best, best_key = None, None
    for tri in itertools.combinations(range(len(c)), NSEG):
        if len({c.video[i] for i in tri}) < NSEG:
            continue
        Lt = sum(int(c.L[i]) for i in tri)
        rates = {m: sum(calls[m][i] for i in tri) / Lt for m in M.REPLAY_GATED}
        rel = [abs(rates[m] - tgt[m]) / tgt[m] for m in M.REPLAY_GATED]
        key = (float(np.mean(rel)), float(max(rel)))
        if best_key is None or key < best_key:
            best, best_key = tri, key
    ch = c.loc[list(best)].copy()
    ch["pooled_score"], ch["pooled_maxrel"] = best_key
    ch["seg"] = range(NSEG)
    return ch


def cmd_select(cfg):
    log = log_to("mp2_step2_select.log")
    Um = unit_costs()
    S, C = M.select_segments(cfg, log=log)
    C.to_csv(OUT / "segment_candidates.csv", index=False, encoding="utf-8")
    segs, rows, calls_npz = [], [], {}
    for ds in DATASETS:
        ch = choose3(C, ds)
        log(f"[{ds}] chosen 3: {[(r.video, int(r.start), int(r.L)) for r in ch.itertuples()]} pooled score {ch.pooled_score.iloc[0]:.4f} "
            f"max {ch.pooled_maxrel.iloc[0]:.4f}")
        for r in ch.itertuples():
            segs.append(dict(dataset=ds, seg=int(r.seg), video=r.video, fold=int(r.fold), fps=float(r.fps), start=int(r.start), L=int(r.L),
                             score_fresh=float(r.score_fresh), maxrel_fresh=float(r.maxrel_fresh), pooled_score=float(r.pooled_score),
                             pooled_maxrel=float(r.pooled_maxrel), **{f"fresh_{m}": float(getattr(r, f"fresh_{m}")) for m in M.REPLAY_GATED},
                             **{f"target_{m}": float(getattr(r, f"target_{m}")) for m in M.REPLAY_GATED}))
            v = S[ds]["vids"][r.video]
            sys.path.insert(0, str(ROOT / "scripts" / "n6"))
            import p5_clips as P5
            vs = P5.slice_video(v, int(r.start), int(r.start) + int(r.L))
            rr = rows_for(S, ds, int(r.fold))
            fs = M.fresh(cfg, vs, rr)
            dn = np.asarray(vs.seq.ref_n, np.int64)
            calls_npz[f"{ds}_s{r.seg}_dn"] = dn
            for m, row in rr.items():
                calls_npz[f"{ds}_s{r.seg}_{m}"] = fs[m]
                for plat in ("mp2", "mp2nc"):
                    U = Um[ds][plat]
                    tr = n6cost.trace(row.method, fs[m], dn, row, U)
                    sm = n6cost.summarize(tr)
                    rows.append(dict(dataset=ds, seg=int(r.seg), video=r.video, start=int(r.start), L=int(r.L), platform=plat, method=m,
                                     cfg_id=int(row.name), calls=int(fs[m].sum()), call_rate=float(fs[m].mean()), ms=sm["total"] / r.L / 1e3,
                                     gate_ms=(sm["total"] - sm["det"]) / r.L / 1e3, det_ms=sm["det"] / r.L / 1e3))
    SG = pd.DataFrame(segs)
    SG.to_csv(OUT / "segments.csv", index=False, encoding="utf-8")
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "predictions_pre.csv", index=False, encoding="utf-8")
    np.savez_compressed(OUT / "pc_calls_pertensor.npz", **calls_npz)
    shas = {n: hashlib.sha256((OUT / n).read_bytes()).hexdigest() for n in ("segments.csv", "predictions_pre.csv", "pc_calls_pertensor.npz")}
    (OUT / "predictions_pre.sha256.json").write_text(json.dumps(dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), sha256=shas,
                                                                     note="重播前寫下；重播後不改"), indent=1), encoding="utf-8")
    log(f"predictions recorded before replay: {shas}")


# ---------------------------------------------------------------- 板上輸入檔
def job_bytes(cfg, row, m, T, pc_called):
    sys.path.insert(0, str(ROOT / "scripts" / "n6"))
    from p4_gate_check import policy_cfg

    meth = row.method
    code = MCODE[meth]
    iv = dict(N=0, Ne=0, K=0, band=0, d=0, pix=0, area=0)
    dv = dict(r=0.0, g=0.0, min_dist=0.0)
    kp = [0.0] * 10
    called = np.zeros(T, np.uint8)
    if code <= 5:
        pc = policy_cfg(row, cfg)
        iv.update(N=pc.N, Ne=pc.Ne, K=pc.K, band=pc.band, d=pc.d, pix=pc.pix)
        dv.update(r=pc.r, g=pc.g, min_dist=float(pc.min_dist))
    elif meth == "statues_T":
        assert float(row.pix).is_integer() and float(row.area).is_integer()
        iv.update(N=int(row.N), pix=int(row.pix), area=int(row.area))
    elif meth == "kalman":
        p = dict(cfg["methods"]["kalman"], N_empty=int(row.Ne))
        kp = [p["meas_std_pos"], p["meas_std_size"], p["proc_std_pos"], p["proc_std_size"], p["proc_std_vel"], p["init_std_vel"],
              p["assoc_iou"], float(row.thr), int(row.N), int(row.Ne)]
        iv.update(N=int(row.N), Ne=int(row.Ne))
    elif meth == "orb_ncc":
        called = np.asarray(pc_called, np.uint8)
        iv.update(N=int(row.N), Ne=int(row.Ne))
    hdr = JOB.pack(code, int(row.name), iv["N"], iv["Ne"], iv["K"], iv["band"], iv["d"], iv["pix"], iv["area"], 0,
                   dv["r"], dv["g"], dv["min_dist"], *kp)
    reason = called.copy()
    return hdr, called.tobytes() + reason.tobytes()


def cmd_prep(cfg):
    import cv2
    sys.path.insert(0, str(ROOT / "scripts" / "n6"))
    import p5_clips as P5

    from .data import load_video
    from .events import all_rows

    log = log_to("mp2_step2_prep.log")
    SG = pd.read_csv(OUT / "segments.csv")
    sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
    prim = float(cfg["esl"]["targets"]["primary_det"])
    CACHE.mkdir(parents=True, exist_ok=True)
    info = []
    with np.load(OUT / "pc_calls_pertensor.npz") as z:
        Z = {k: z[k] for k in z.files}
    for ds in DATASETS:
        tab = all_rows(cfg, ds)
        s = sel[(sel.dataset == ds) & (sel.ref == "det") & (sel.constraint == "cap30") & ((sel.target - prim).abs() < 1e-9)]
        for g in SG[SG.dataset == ds].itertuples():
            rr = {"every_frame": tab.loc[0], **{m: tab.loc[int(s[s.method == m].iloc[0][f"cfg_f{g.fold}"])] for m in M.PAPER}}
            frames, geo = P5.decode_clip(cfg, ds, g.video, int(g.start), int(g.L))
            v = load_video(cfg, ds, g.video, need_gt=False)
            y = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
            mism = int((y != np.asarray(v.seq.gray[g.start: g.start + g.L])).sum())
            T = len(frames)
            assert T == g.L and frames.shape[1:] == (320, 320, 3)
            hdrs, seqs = [], []
            for m in METHODS:
                h, sq = job_bytes(cfg, rr[m], m, T, Z[f"{ds}_s{g.seg}_{m}"])
                hdrs.append(h)
                seqs.append(sq)
            blob = b"MPR2" + struct.pack("<5i", T, int(round(g.fps * 1000)), len(METHODS), REPS, PACE) + b"".join(hdrs) + b"".join(seqs) \
                + np.ascontiguousarray(frames, np.uint8).tobytes()
            p = CACHE / f"seg_{ds}_{g.seg}.bin"
            p.write_bytes(blob)
            info.append(dict(dataset=ds, seg=g.seg, video=g.video, start=g.start, L=T, file=p.name, bytes=len(blob),
                             sha256=hashlib.sha256(blob).hexdigest(), luma_mismatch_vs_y320=mism,
                             **{f"cfg_{m}": int(rr[m].name) for m in METHODS}))
            log(f"[{ds}] seg {g.seg} {g.video}@{g.start} L={T}: {len(blob) / 1e6:.1f} MB, luma mismatch vs cache y320 = {mism}")
    pd.DataFrame(info).to_csv(OUT / "board_inputs.csv", index=False, encoding="utf-8")


# ---------------------------------------------------------------- 分析
def load_frames(ds, seg) -> pd.DataFrame:
    return pd.read_csv(OUT / "raw" / f"replay_{ds}_{seg}_frames.csv")


def boxes_of(g: pd.DataFrame) -> list:
    out = []
    for r in g.itertuples():
        n = int(r.n)
        out.append(np.array([[getattr(r, f"b{i}x1"), getattr(r, f"b{i}y1"), getattr(r, f"b{i}x2"), getattr(r, f"b{i}y2")] for i in range(n)],
                            np.float32).reshape(n, 4))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def box_compare(board: list, pc: list) -> dict:
    same, ious, dmax = 0, [], 0.0
    for b, p in zip(board, pc):
        p = np.asarray(p, np.float32).reshape(-1, 4)
        if len(b) == len(p):
            same += 1
            used = set()
            for bb in b:
                if not len(p):
                    break
                j = max((k for k in range(len(p)) if k not in used), key=lambda k: iou(bb, p[k]), default=None)
                if j is None:
                    continue
                used.add(j)
                ious.append(iou(bb, p[j]))
                dmax = max(dmax, float(np.abs(bb - p[j]).max()) * 320)
    return dict(frames=len(board), same_count=same, iou_min=float(min(ious)) if ious else np.nan, max_px=dmax)


def meas_per_rep(g: pd.DataFrame, nc=False) -> pd.DataFrame:
    called = g.reason.to_numpy() != 0
    det = g.in_us + g.run_us + g.out_us + g.post_us
    if nc:
        det = det - g.in_us
    t = g.gate_us + g.key_us + np.where(called, det, 0)
    return pd.DataFrame(dict(rep=g.rep, t=t, gate=g.gate_us + g.key_us, det=np.where(called, det, 0)))


def rank_of(x: pd.Series) -> pd.Series:
    return x.rank(method="min").astype(int)


def cmd_analyze(cfg):
    import p5_clips as P5  # noqa: F401  (sys.path 在下面設)

    log = log_to("mp2_step2_analyze.log")
    Um = unit_costs()
    SG = pd.read_csv(OUT / "segments.csv")
    PRE = pd.read_csv(OUT / "predictions_pre.csv")
    shas = json.loads((OUT / "predictions_pre.sha256.json").read_text(encoding="utf-8"))["sha256"]
    for n, h in shas.items():
        assert hashlib.sha256((OUT / n).read_bytes()).hexdigest() == h, f"{n} 在重播後被改過"
    with np.load(OUT / "pc_calls_pertensor.npz") as z:
        Z = {k: z[k] for k in z.files}
    from .events import all_rows
    res, checks, boxc, calls_all = [], [], [], []
    S_tab = {ds: all_rows(cfg, ds) for ds in DATASETS}
    for g in SG.itertuples():
        ds, sg = g.dataset, int(g.seg)
        F = load_frames(ds, sg)
        jobs = pd.read_csv(OUT / "raw" / f"replay_{ds}_{sg}_jobs.csv")
        tab = S_tab[ds]
        ev = F[(F.method == 0) & (F.rep == 0)].sort_values("frame")
        ev_boxes = boxes_of(ev)
        ev_raw = ev[[c for c in F.columns if c[:1] in "bs" and c[1:2].isdigit()]].to_numpy()
        # 偵測器：板上每幀都跑 vs PC 逐張量框
        v = M.pt_video(cfg, ds, g.video)
        pc_boxes = v.seq.ref_list[g.start: g.start + g.L]
        bc = box_compare(ev_boxes, pc_boxes)
        boxc.append(dict(dataset=ds, seg=sg, video=g.video, **bc))
        # 用板上框在 PC 重模擬（同一套 engine）
        sys.path.insert(0, str(ROOT / "scripts" / "n6"))
        import p5_clips as P5
        from ..boxes import pad_boxes
        vs = P5.slice_video(v, int(g.start), int(g.start) + int(g.L))
        vs.seq.ref_list = ev_boxes
        vs.seq.ref_pad, vs.seq.ref_n = pad_boxes(ev_boxes)
        pre = PRE[(PRE.dataset == ds) & (PRE.seg == sg)]
        rr = {m: tab.loc[int(pre[(pre.method == m) & (pre.platform == "mp2")].cfg_id.iloc[0])] for m in METHODS}
        resim = M.fresh(cfg, vs, {m: rr[m] for m in METHODS if m != "orb_ncc"})
        for (j, r), G in F[F.reason != 0].groupby(["job", "rep"]):      # 呼叫幀的 D，依距上一次呼叫幾幀分組（NPU 閒置的影響）
            G = G.sort_values("frame")
            gap = np.diff(np.concatenate([[-1], G.frame.to_numpy()]))
            for k, x in enumerate(G.itertuples()):
                calls_all.append(dict(dataset=ds, seg=sg, method=METHODS[j], rep=int(r), frame=int(x.frame), gap=int(gap[k]) if k else 0,
                                      in_us=x.in_us, run_us=x.run_us, post_us=x.post_us, D_us=x.in_us + x.run_us + x.out_us + x.post_us))
        for j, m in enumerate(METHODS):
            G = F[F.job == j]
            assert int(G.cfg_id.iloc[0]) == int(rr[m].name)
            reps = sorted(G.rep.unique())
            cl = {r: (G[G.rep == r].sort_values("frame").reason.to_numpy() != 0) for r in reps}
            det_same = all((cl[r] == cl[reps[0]]).all() for r in reps)
            c0 = cl[reps[0]]
            # 呼叫幀的框和每幀都跑同一幀的框逐位相同
            g0 = G[G.rep == reps[0]].sort_values("frame")
            braw = g0[[c for c in F.columns if c[:1] in "bs" and c[1:2].isdigit()]].to_numpy()
            nb = g0.n.to_numpy()
            box_same = all(nb[k] == ev.n.iloc[k] and np.array_equal(np.nan_to_num(braw[k], nan=-9), np.nan_to_num(ev_raw[k], nan=-9))
                           for k in np.flatnonzero(c0))
            idx = np.flatnonzero(c0)
            maxgap = int(np.diff(np.concatenate([idx, [len(c0)]])).max() - 1) if len(idx) else len(c0)
            pc_seq = Z[f"{ds}_s{sg}_{m}"].astype(bool)
            resim_mis = int((resim[m] != c0).sum()) if m in resim else np.nan
            row = rr[m]
            # (b) 板上呼叫序列＋板上框數 → 成本模型
            dn_b = np.where(c0, nb, 0)
            pb = {}
            for plat in ("mp2", "mp2nc"):
                tr = n6cost.trace(row.method, c0, dn_b, row, Um[ds][plat])
                pb[plat] = (tr["total"].mean() / 1e3, (tr["total"] - tr["comp"]["det"]).mean() / 1e3)
            per = []
            for r in reps:
                gr = G[G.rep == r].sort_values("frame")
                mm, mn = meas_per_rep(gr), meas_per_rep(gr, nc=True)
                per.append(dict(t=mm.t.mean() / 1e3, gate=mm.gate.mean() / 1e3, t_nc=mn.t.mean() / 1e3,
                                det_call=float(mm.det[c0].mean() / 1e3) if c0.any() else np.nan))
            per = pd.DataFrame(per)
            pa = {plat: pre[(pre.method == m) & (pre.platform == plat)].iloc[0] for plat in ("mp2", "mp2nc")}
            J = jobs[jobs.job == j]
            res.append(dict(dataset=ds, seg=sg, video=g.video, L=int(g.L), method=m, cfg_id=int(row.name),
                            calls_board=int(c0.sum()), calls_pc=int(pc_seq.sum()), diff_frames=int((c0 != pc_seq).sum()),
                            meas_ms=float(per.t.mean()), meas_ms_rep_min=float(per.t.min()), meas_ms_rep_max=float(per.t.max()),
                            meas_gate_ms=float(per.gate.mean()), meas_det_call_ms=float(per.det_call.mean()), meas_ms_nc=float(per.t_nc.mean()),
                            pred_a_ms=float(pa["mp2"].ms), pred_a_gate_ms=float(pa["mp2"].gate_ms), pred_a_ms_nc=float(pa["mp2nc"].ms),
                            pred_b_ms=pb["mp2"][0], pred_b_gate_ms=pb["mp2"][1], pred_b_ms_nc=pb["mp2nc"][0],
                            pred_b_det_ms=pb["mp2"][0] - pb["mp2"][1], meas_det_ms=float(per.t.mean() - per.gate.mean()),
                            late_max_us=float(J.late_max_us.max()), late_frames=int(J.late_frames.sum()), err=int(J.err.sum()),
                            khz_min=int(min(J.khz_start.min(), J.khz_end.min())), khz_max=int(max(J.khz_start.max(), J.khz_end.max())),
                            temp_max_mC=int(max(J.temp0_start.max(), J.temp0_end.max(), J.temp1_start.max(), J.temp1_end.max()))))
            checks.append(dict(dataset=ds, seg=sg, method=m, reps=len(reps), deterministic=det_same, callframe_boxes_equal_every=box_same,
                               max_no_call=maxgap, resim_mismatch_frames=resim_mis))
    R = pd.DataFrame(res)
    R["err_a"] = R.pred_a_ms / R.meas_ms - 1
    R["err_b"] = R.pred_b_ms / R.meas_ms - 1
    R["err_a_nc"] = R.pred_a_ms_nc / R.meas_ms_nc - 1
    R["err_b_nc"] = R.pred_b_ms_nc / R.meas_ms_nc - 1
    for col, src in (("rank_meas", "meas_ms"), ("rank_pred_a", "pred_a_ms"), ("rank_pred_b", "pred_b_ms"), ("rank_meas_nc", "meas_ms_nc"),
                     ("rank_pred_a_nc", "pred_a_ms_nc")):
        R[col] = R.groupby(["dataset", "seg"])[src].transform(rank_of)
    R.to_csv(OUT / "replay_results.csv", index=False, encoding="utf-8")
    CK = pd.DataFrame(checks)
    CK.to_csv(OUT / "replay_checks.csv", index=False, encoding="utf-8")
    BC = pd.DataFrame(boxc)
    BC.to_csv(OUT / "replay_box_compare.csv", index=False, encoding="utf-8")
    # 每個資料集 3 段合併（依幀數加權）
    pool = []
    for (ds, m), g in R.groupby(["dataset", "method"], sort=False):
        w = g.L / g.L.sum()
        pool.append(dict(dataset=ds, method=m, L=int(g.L.sum()), calls_board=int(g.calls_board.sum()), calls_pc=int(g.calls_pc.sum()),
                         diff_frames=int(g.diff_frames.sum()), **{c: float((g[c] * w).sum()) for c in
                                                                   ("meas_ms", "pred_a_ms", "pred_b_ms", "meas_ms_nc", "pred_a_ms_nc", "pred_b_ms_nc")}))
    PL = pd.DataFrame(pool)
    PL["err_a"] = PL.pred_a_ms / PL.meas_ms - 1
    PL["err_b"] = PL.pred_b_ms / PL.meas_ms - 1
    PL["err_a_nc"] = PL.pred_a_ms_nc / PL.meas_ms_nc - 1
    for col, src in (("rank_meas", "meas_ms"), ("rank_pred_a", "pred_a_ms"), ("rank_pred_b", "pred_b_ms"), ("rank_meas_nc", "meas_ms_nc"),
                     ("rank_pred_a_nc", "pred_a_ms_nc")):
        PL[col] = PL.groupby("dataset")[src].transform(rank_of)
    PL.to_csv(OUT / "replay_pooled.csv", index=False, encoding="utf-8")
    CA = pd.DataFrame(calls_all)
    CA["gap_cat"] = np.select([CA.gap == 0, CA.gap == 1, CA.gap <= 5], ["第 0 幀", "1（連續）", "2–5"], "≥ 6")
    ID = CA.groupby(["dataset", "gap_cat"]).agg(n=("D_us", "size"), in_us=("in_us", "mean"), run_us=("run_us", "mean"),
                                                run_med=("run_us", "median"), D_us=("D_us", "mean")).reset_index()
    ID["unit_D_us"] = [Um[d]["mp2"]["det"] for d in ID.dataset]
    ID.to_csv(OUT / "replay_npu_idle.csv", index=False, encoding="utf-8")
    # 片段代表性：3 段合併的呼叫率 vs 該資料集留出呼叫率（選段只用 fixed、差分、orb_ncc、census A；Statues、kalman 沒有控制）
    h = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "heldout_all.csv")
    prim = float(cfg["esl"]["targets"]["primary_det"])
    h = h[(h.set == "main") & (h.ref == "det") & (h.constraint == "cap30") & ((h.target - prim).abs() < 1e-9)]
    RP = PL[PL.method != "every_frame"][["dataset", "method", "L", "calls_pc", "calls_board"]].copy()
    RP["rate_pc"], RP["rate_board"] = RP.calls_pc / RP.L, RP.calls_board / RP.L
    RP["heldout_rate"] = [float(h[(h.dataset == d) & (h.method == m)].ho_call_rate.iloc[0]) for d, m in zip(RP.dataset, RP.method)]
    RP["rel_pc"] = RP.rate_pc / RP.heldout_rate - 1
    RP["in_selection"] = RP.method.isin(M.REPLAY_GATED)
    RP.to_csv(OUT / "replay_representativeness.csv", index=False, encoding="utf-8")
    LT = R.groupby(["dataset", "method"], sort=False).agg(late_frames=("late_frames", "sum"), late_max_ms=("late_max_us", lambda x: x.max() / 1e3),
                                                          frames=("L", lambda x: int(x.sum()) * REPS)).reset_index()
    write_md(SG, R, PL, CK, BC, ID, RP, LT)
    log(f"analyze done: {len(R)} rows; |err_a| max {R.err_a.abs().max():.4f}; |err_b| max {R.err_b.abs().max():.4f}")


def write_md(SG, R, PL, CK, BC, ID, RP, LT):
    f2 = lambda x: f"{x:.2f}"
    pc = lambda x: f"{x * 100:+.1f}%"
    L = ["# MP2 第 2 步：端到端重播（停損點 2）", "", "由 `python -m gate_sim.esl.mp2_replay $C analyze` 產生；數字都來自 `results/mp2/step2/` 的 csv。", ""]
    L += ["## 1. 片段（每個資料集 3 段，選法同第 1 步；重播前的預測見 predictions_pre.csv 與 sha256）", "",
          "| 資料集 | 段 | 影片 | 起點 | 幀數 | fps | 單段分數 | 3 段合併分數（最大） |", "|---|---|---|---|---|---|---|---|"]
    for r in SG.itertuples():
        L.append(f"| {DSN[r.dataset]} | {r.seg} | `{r.video}` | {r.start} | {r.L} | {r.fps:g} | {r.score_fresh:.3f} | "
                 f"{r.pooled_score:.3f}（{r.pooled_maxrel:.3f}） |")
    L += ["", "## 2. 檢查", ""]
    L += ["| 資料集 | 段 | 板上每幀都跑 vs PC 逐張量框：框數相同 | IoU 最小 | 座標最大差（px） |", "|---|---|---|---|---|"]
    for r in BC.itertuples():
        L.append(f"| {DSN[r.dataset]} | {r.seg} | {r.same_count}/{r.frames} | {r.iou_min:.3f} | {r.max_px:.2f} |")
    L += ["", f"- 3 次重播呼叫序列相同：{int(CK.deterministic.sum())}/{len(CK)}；呼叫幀的框和每幀都跑同一幀逐位相同："
          f"{int(CK.callframe_boxes_equal_every.sum())}/{len(CK)}。",
          f"- 用板上框在 PC 重模擬（同一套 engine），和板上呼叫序列不同的幀：最多 {int(CK.resim_mismatch_frames.max())}（orb_ncc 照 PC 序列，不列）。",
          f"- 最長不呼叫（不含每幀都跑）：最多 {int(CK[CK.method != 'every_frame'].max_no_call.max())} 幀（上限 29）。", ""]
    L += ["## 3. 每段每個方法：預測 vs 實測（ms／幀；D 含設定輸入）", "",
          "(a) = PC 逐張量序列的預測（重播前記下）；(b) = 板上實際呼叫序列代入成本模型；(c) = 板上 vs PC 逐張量序列不同的幀（呼叫次數 板上／PC）；"
          "排名 = 實測（(a) 預測）。", "",
          "| 資料集 | 段 | 方法 | 實測 | (a) 預測 | (a) 誤差 | (b) 預測 | (b) 誤差 | (c) 不同幀（板上／PC 呼叫） | 排名 實測（(a)） |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        L.append(f"| {DSN[r.dataset]} | {r.seg} | {MNAME[r.method]} | {f2(r.meas_ms)} | {f2(r.pred_a_ms)} | {pc(r.err_a)} | {f2(r.pred_b_ms)} | "
                 f"{pc(r.err_b)} | {r.diff_frames}（{r.calls_board}／{r.calls_pc}） | {r.rank_meas}（{r.rank_pred_a}） |")
    L += ["", "## 4. 每個資料集 3 段合併（依幀數加權）", "",
          "| 資料集 | 方法 | 實測 | (a) 預測 | (a) 誤差 | (b) 誤差 | (c) 不同幀（板上／PC 呼叫） | 排名 實測（(a)） | D 不含設定輸入：實測 | (a) 誤差 | 排名 實測（(a)） |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in PL.itertuples():
        L.append(f"| {DSN[r.dataset]} | {MNAME[r.method]} | {f2(r.meas_ms)} | {f2(r.pred_a_ms)} | {pc(r.err_a)} | {pc(r.err_b)} | "
                 f"{r.diff_frames}（{r.calls_board}／{r.calls_pc}） | {r.rank_meas}（{r.rank_pred_a}） | {f2(r.meas_ms_nc)} | {pc(r.err_a_nc)} | "
                 f"{r.rank_meas_nc}（{r.rank_pred_a_nc}） |")
    L += ["", "## 5. (d) 贏家、排名", ""]
    for lvl, D_, keys in (("每段", R, ["dataset", "seg"]), ("3 段合併", PL, ["dataset"])):
        for nc in ("", "_nc"):
            ch_w, ch_r, n = 0, 0, 0
            for _, g in D_.groupby(keys):
                n += 1
                wm = set(g[g[f"rank_meas{nc}"] == 1].method)
                wp = set(g[g[f"rank_pred_a{nc}"] == 1].method)
                ch_w += wm != wp
                ch_r += int((g[f"rank_meas{nc}"] != g[f"rank_pred_a{nc}"]).any())
            L.append(f"- {lvl}（{'D 含設定輸入' if not nc else 'D 不含設定輸入'}）：贏家改變 {ch_w}/{n}；排名有任何改變 {ch_r}/{n}。")
    L += ["", f"- 誤差範圍：(a) {R.err_a.min() * 100:+.1f}% ～ {R.err_a.max() * 100:+.1f}%；(b) {R.err_b.min() * 100:+.1f}% ～ {R.err_b.max() * 100:+.1f}%。",
          f"- 量測環境：CPU 頻率 {R.khz_min.min() / 1e3:.0f}–{R.khz_max.max() / 1e3:.0f} MHz；最高溫 {R.temp_max_mC.max() / 1e3:.1f} °C；"
          f"時間槽延遲 > 1 ms 的幀 {int(R.late_frames.sum())}（最大 {R.late_max_us.max() / 1e3:.2f} ms）。", ""]
    L += ["## 6. 誤差來源：閘門與 D 分開（(b)，ms／幀）", "",
          "| 資料集 | 段 | 方法 | 閘門＋關鍵幀 實測 | 模型 | D 部分 實測 | 模型 |", "|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        L.append(f"| {DSN[r.dataset]} | {r.seg} | {MNAME[r.method]} | {r.meas_gate_ms:.3f} | {r.pred_b_gate_ms:.3f} | {r.meas_det_ms:.3f} | "
                 f"{r.pred_b_det_ms:.3f} |")
    L += ["", "## 7. 呼叫幀的 D，依距上一次呼叫幾幀分組（µs，平均；單價 = 第 1 步冷快取 D）", "",
          "| 資料集 | 距上次呼叫 | 次數 | 設定輸入 | 推論（中位數） | D | 單價 D |", "|---|---|---|---|---|---|---|"]
    for r in ID.itertuples():
        L.append(f"| {DSN[r.dataset]} | {r.gap_cat} | {r.n} | {r.in_us:,.0f} | {r.run_us:,.0f}（{r.run_med:,.0f}） | {r.D_us:,.0f} | {r.unit_D_us:,.0f} |")
    L += ["", "## 8. 片段代表性：3 段合併的呼叫率 vs 留出呼叫率（偵測器 F1 0.95）", "",
          "選段分數只用 fixed、16×16 差分、orb_ncc、census A（第 1 步、N6 P5 的做法）；Statues、kalman 沒有控制。", "",
          "| 資料集 | 方法 | 在選段分數裡 | 片段（PC 逐張量） | 片段（板上） | 留出 | PC ÷ 留出 − 1 |", "|---|---|---|---|---|---|---|"]
    for r in RP.itertuples():
        L.append(f"| {DSN[r.dataset]} | {MNAME[r.method]} | {'是' if r.in_selection else '否'} | {r.rate_pc:.4f} | {r.rate_board:.4f} | "
                 f"{r.heldout_rate:.4f} | {r.rel_pc * 100:+.1f}% |")
    L += ["", "## 9. 時間槽延遲（> 1 ms 的幀，3 次重播合計）", "", "| 資料集 | 方法 | 延遲幀／總幀 | 最大延遲（ms） |", "|---|---|---|---|"]
    for r in LT.itertuples():
        L.append(f"| {DSN[r.dataset]} | {MNAME[r.method]} | {r.late_frames}／{r.frames} | {r.late_max_ms:.2f} |")
    L.append("")
    (OUT / "MP2_STEP2.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["select", "prep", "analyze"])
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(ROOT / "scripts" / "n6"))
    cfg = load_config(a.config)
    {"select": cmd_select, "prep": cmd_prep, "analyze": cmd_analyze}[a.cmd](cfg)


if __name__ == "__main__":
    main()
