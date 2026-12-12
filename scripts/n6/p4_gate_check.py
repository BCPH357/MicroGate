"""P4：閘門 C 程式在 PC 上和 Python 版對照（n6/gates/，用 n6/host/build.sh 編成 DLL）。

  .venv/Scripts/python.exe scripts/n6/p4_gate_check.py -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml
  → results/n6/P4_gates_host.md、results/n6/P4_policy_check.csv、results/n6/P4_lk_check.csv

檢查項目：
  luma       C 的 RGB → 亮度（板上同款 DLL）和 cv2.COLOR_RGB2GRAY，全部 2^24 種顏色
  census     C 的挑點＋census 碼和 Python（select_points、census_codes）逐點相同（Y8 與 RGB 兩種輸入）
  small16    C 的 16×16 區塊平均和快取 small16.npy 逐幀相同
  statues    C 的 Statues 最大區域和快取 statues.npz 逐幀、逐 pix 相同
  policy     C 的呼叫策略（fixed_skip、fixed_skip_E、frame_diff_T、C+D*）和 P2 存下的呼叫序列（= 主掃描引擎）逐幀相同；
             AMI、300-VW 全部影片，每支影片用它當留出時挑出的設定
  kalman     C 的 kalman 和 gate_sim.methods.kalman.run_kalman 的呼叫序列相同（抽樣影片）
  lk         C 的 LK 和 cv2.calcOpticalFlowPyrLK：狀態、座標差、每點迭代次數（和 orb_ops 的估計法比）
  fast       C 的 FAST-9 和 cv2.FAST 的角點位置相同（額外檢查）
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gate_sim.census import census_codes, gradient_mag, select_points  # noqa: E402
from gate_sim.config import load_config  # noqa: E402
from gate_sim.esl.data import load_video  # noqa: E402
from gate_sim.esl.events import PAPER_DATASETS, all_rows, load_calls  # noqa: E402
from gate_sim.esl.folds import assign_folds  # noqa: E402

BUILD = ROOT / "n6" / "host" / "build"
OUT = ROOT / "results" / "n6"
U8P, F32P, I32P = C.POINTER(C.c_uint8), C.POINTER(C.c_float), C.POINTER(C.c_int32)


class PolicyCfg(C.Structure):
    _fields_ = [("kind", C.c_int), ("N", C.c_int), ("Ne", C.c_int), ("K", C.c_int), ("band", C.c_int), ("d", C.c_int),
                ("r", C.c_double), ("min_dist", C.c_float), ("pix", C.c_int), ("g", C.c_double)]


KIND = {"every_frame": 0, "fixed_skip": 1, "fixed_skip_E": 2, "frame_diff_T": 3, "C+D*": 4, "census_A": 5}


def load_lib(mode):
    lib = C.CDLL(str(BUILD / f"gates_{mode}.dll"))
    assert lib.host_policy_cfg_size() == C.sizeof(PolicyCfg), "policy_cfg_t 大小和 ctypes 定義不同"
    lib.host_lk.argtypes = [U8P, U8P, C.c_int, C.c_int, C.c_int, F32P, F32P, U8P, U8P, C.c_int, C.c_int, C.c_int, C.c_double]
    lib.host_census_select.argtypes = [U8P, F32P, C.c_int, C.c_int, C.c_float, C.POINTER(C.c_int16), C.POINTER(C.c_int16),
                                       C.POINTER(C.c_uint32)]
    return lib


def ptr(a, t=U8P):
    return a.ctypes.data_as(t)


def policy_cfg(r, cfg) -> PolicyCfg:
    m = r.method
    p = PolicyCfg(kind=KIND[m], N=int(r.N) if r.N == r.N else 0, Ne=int(r.Ne) if r.Ne == r.Ne else 0)
    if m in ("C+D*", "census_A"):
        p.K, p.band, p.d, p.r = int(r.K), int(r.band), int(r.d), float(r.r)
        p.min_dist = float(cfg["methods"]["census_gate"]["min_dist"])
    if m in ("C+D*", "frame_diff_T"):
        p.pix, p.g = int(r.pix), float(r.g)
        assert float(r.pix).is_integer()
    return p


def run_policy(lib, pc, frames, ref_pad, ref_n):
    T = len(ref_n)
    rp = np.ascontiguousarray(ref_pad, np.float32)
    rn = np.ascontiguousarray(ref_n, np.int32)
    called, reason, stats = np.zeros(T, np.uint8), np.zeros(T, np.uint8), np.zeros(2, np.uint32)
    err = lib.host_run_policy(C.byref(pc), ptr(frames), T, ptr(rp, F32P), rp.shape[1], ptr(rn, I32P), ptr(called), ptr(reason),
                              ptr(stats, C.POINTER(C.c_uint32)))
    return called.astype(bool), reason, stats, err


# ---------------------------------------------------------------- 各項檢查
def check_luma(lib_rgb):
    g, b = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8), indexing="ij")
    bad = 0
    frame = np.zeros((320, 320, 3), np.uint8)
    yc = np.zeros((320, 320), np.uint8)
    for r0 in range(0, 256, 1):
        img = np.stack([np.full_like(g, r0), g, b], -1).reshape(-1, 3)        # 65536 種顏色
        flat = frame.reshape(-1, 3)
        flat[: len(img)] = img
        lib_rgb.host_luma(ptr(frame), ptr(yc))
        ref = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        bad += int((yc.reshape(-1)[: len(img)] != ref.reshape(-1)[: len(img)]).sum())
    return {"colors": 256 ** 3, "mismatch": bad}


def check_census(lib_y8, lib_rgb, cfg, n_trials=3000, seed=0):
    rng = np.random.default_rng(seed)
    cg = cfg["methods"]["census_gate"]
    md = float(cg["min_dist"])
    res = {"trials": 0, "mismatch_y8": 0, "mismatch_rgb": 0, "max_band": 0}
    vids = {}
    for ds in PAPER_DATASETS:
        folds = assign_folds(cfg, ds)
        for v in sorted(folds)[:3]:
            vids[(ds, v)] = load_video(cfg, ds, v, need_gt=False)
    keys = list(vids)
    ys16, xs16, codes = np.zeros(32, np.int16), np.zeros(32, np.int16), np.zeros(32, np.uint32)
    for i in range(n_trials):
        v = vids[keys[i % len(keys)]]
        s = v.seq
        faces = np.flatnonzero(s.ref_n > 0)
        t = int(rng.choice(faces)) if len(faces) and rng.random() < 0.8 else int(rng.integers(v.T))
        if s.ref_n[t] and rng.random() < 0.8:
            box = s.ref_pad[t, int(rng.integers(s.ref_n[t]))].astype(np.float32)
        else:                                  # 隨機框（含出界、很小、很大）
            c = rng.uniform(-0.1, 1.1, 2)
            wh = rng.uniform(0.005, 1.2, 2)
            box = np.array([c[0] - wh[0] / 2, c[1] - wh[1] / 2, c[0] + wh[0] / 2, c[1] + wh[1] / 2], np.float32)
        band = int(rng.choice(cg["band"]))
        K = int(rng.choice(cg["K"]))
        y = np.ascontiguousarray(s.gray[t])
        py, px = select_points(y, box.astype(np.float64) * 320, K, band, md, gradient_mag(y))
        pc = census_codes(y, py, px) if len(py) else np.zeros(0, np.uint32)
        res["max_band"] = max(res["max_band"], lib_y8.host_band_count(ptr(box, F32P), band))
        for lib, img, key in ((lib_y8, y, "mismatch_y8"), (lib_rgb, None, "mismatch_rgb")):
            if img is None:                    # RGB：用亮度相同的隨機 RGB（每個亮度值找一組 RGB）
                img = LUT_RGB[y]
            n = lib.host_census_select(ptr(np.ascontiguousarray(img)), ptr(box, F32P), K, band, md, ptr(ys16, C.POINTER(C.c_int16)),
                                       ptr(xs16, C.POINTER(C.c_int16)), ptr(codes, C.POINTER(C.c_uint32)))
            ok = n == len(py) and (ys16[:n] == py).all() and (xs16[:n] == px).all() and (codes[:n] == pc).all()
            res[key] += int(not ok)
        res["trials"] += 1
    return res


def make_lut_rgb():
    """每個亮度值 0..255 找一組 RGB，使 cv2 換算後剛好是這個亮度（RGB 版測試用）。"""
    rng = np.random.default_rng(1)
    lut = np.zeros((256, 3), np.uint8)
    found = np.zeros(256, bool)
    while not found.all():
        c = rng.integers(0, 256, (65536, 3), dtype=np.uint8)
        yv = cv2.cvtColor(c[None], cv2.COLOR_RGB2GRAY)[0]
        for yy, cc in zip(yv, c):
            if not found[yy]:
                lut[yy], found[yy] = cc, True
    return lut


LUT_RGB = None


def check_small_statues(lib_y8, lib_rgb, cfg, n_videos=3):
    rows = []
    for ds in PAPER_DATASETS:
        folds = assign_folds(cfg, ds)
        for vname in sorted(folds)[:n_videos]:
            v = load_video(cfg, ds, vname, need_gt=False)
            y = v.seq.gray
            T = v.T
            sm = np.zeros((T, 256), np.uint8)
            lib_y8.host_small16(ptr(y), T, ptr(sm))
            cache_small = np.asarray(v.seq.small, np.uint8).reshape(T, 256)
            pix = np.array(v.statues_pix, np.int32)
            ma = np.zeros((T, len(pix)), np.int32)
            lib_y8.host_statues(ptr(y), T, ptr(pix, I32P), len(pix), ptr(ma, I32P))
            # RGB 版：前 300 幀轉成「亮度相同」的 RGB 再算
            L = min(T, 300)
            rgb = np.ascontiguousarray(LUT_RGB[np.asarray(y[:L])])
            sm2 = np.zeros((L, 256), np.uint8)
            lib_rgb.host_small16(ptr(rgb), L, ptr(sm2))
            ma2 = np.zeros((L, len(pix)), np.int32)
            lib_rgb.host_statues(ptr(rgb), L, ptr(pix, I32P), len(pix), ptr(ma2, I32P))
            rows.append({"dataset": ds, "video": vname, "frames": T,
                         "small16_mismatch_frames": int((sm != cache_small).any(1).sum()),
                         "statues_mismatch": int((ma != v.maxarea).sum()), "statues_cells": int(ma.size),
                         "rgb_frames": L, "rgb_small16_mismatch": int((sm2 != cache_small[:L]).any(1).sum()),
                         "rgb_statues_mismatch": int((ma2 != v.maxarea[:L]).sum())})
            print(f"  small16/statues {ds}/{vname}: {rows[-1]}", flush=True)
    return pd.DataFrame(rows)


POLICY_METHODS = ["fixed_best", "frame_diff_T", "C+D*"]


def check_policy(lib_y8, cfg, log, methods=POLICY_METHODS, with_every=True):
    rows = []
    for ds in PAPER_DATASETS:
        folds = assign_folds(cfg, ds)
        tab = all_rows(cfg, ds)
        sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
        sel = sel[(sel.dataset == ds) & sel.method.isin(methods)]
        for vname in sorted(folds):
            f = folds[vname]
            ids = sorted({int(x) for x in sel[f"cfg_f{f}"].dropna()} | ({0} if with_every else set()))
            cid, called_ref, _ = load_calls(cfg, ds, vname)
            v = load_video(cfg, ds, vname, need_gt=False)
            t0 = time.time()
            for c in ids:
                r = tab.loc[c]
                pc = policy_cfg(r.rename(None) if hasattr(r, "rename") else r, cfg)
                called, reason, stats, err = run_policy(lib_y8, pc, v.seq.gray, v.seq.ref_pad, v.seq.ref_n)
                ref = called_ref[int(np.flatnonzero(cid == c)[0])]
                rows.append({"dataset": ds, "video": vname, "fold": f, "cfg_id": c, "method": r.method, "frames": v.T,
                             "calls_c": int(called.sum()), "calls_ref": int(ref.sum()),
                             "mismatch_frames": int((called != ref).sum()), "scratch_overflow": int(err),
                             "census_pts": int(stats[0]), "diff16_frames": int(stats[1])})
            log(f"  policy {ds}/{vname}: {len(ids)} configs, mismatch {sum(x['mismatch_frames'] for x in rows[-len(ids):])}, "
                f"{time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


def check_kalman(lib_y8, cfg, n_videos=4):
    from gate_sim.methods.kalman import run_kalman
    rows = []
    for ds in PAPER_DATASETS:
        folds = assign_folds(cfg, ds)
        tab = all_rows(cfg, ds)
        sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
        sel = sel[(sel.dataset == ds) & (sel.method == "kalman")]
        for vname in sorted(folds)[:n_videos]:
            f = folds[vname]
            v = load_video(cfg, ds, vname, need_gt=False)
            for c in sorted({int(x) for x in sel[f"cfg_f{f}"].dropna()}):
                r = tab.loc[c]
                p = dict(cfg["methods"]["kalman"], N_empty=int(r.Ne))
                ref = run_kalman(v.seq, p, float(r.thr), int(r.N))
                prm = np.array([p["meas_std_pos"], p["meas_std_size"], p["proc_std_pos"], p["proc_std_size"], p["proc_std_vel"],
                                p["init_std_vel"], p["assoc_iou"], float(r.thr), int(r.N), int(r.Ne)], np.float64)
                rp = np.ascontiguousarray(v.seq.ref_pad, np.float32)
                rn = np.ascontiguousarray(v.seq.ref_n, np.int32)
                called, reason = np.zeros(v.T, np.uint8), np.zeros(v.T, np.uint8)
                lib_y8.host_run_kalman(ptr(prm, C.POINTER(C.c_double)), v.T, ptr(rp, F32P), rp.shape[1], ptr(rn, I32P), ptr(called),
                                       ptr(reason))
                rows.append({"dataset": ds, "video": vname, "cfg_id": c, "frames": v.T, "calls_c": int(called.sum()),
                             "calls_py": int(ref.called.sum()), "mismatch_frames": int((called.astype(bool) != ref.called).sum()),
                             "reason_mismatch": int((reason != ref.reason).sum())})
                print(f"  kalman {ds}/{vname} cfg {c}: {rows[-1]}", flush=True)
    return pd.DataFrame(rows)


def check_lk(lib_y8, cfg, max_inst=400, n_iter_check=150, frames_per_video=400):
    """從 orb_ncc 的實際追蹤擷取 LK 呼叫（前一幀、這一幀、點），C 版和 OpenCV 比。"""
    import gate_sim.methods.orb_ncc as on
    from gate_sim.esl.orb_ops import _lk_iters

    p = dict(cfg["methods"]["orb_ncc"])
    win, lv = int(p["lk_win"]), int(p["lk_levels"])
    inst = []
    real = cv2.calcOpticalFlowPyrLK

    def spy(prev, cur, p0, nxt, **kw):
        out = real(prev, cur, p0, nxt, **kw)
        if len(inst) < max_inst:
            inst.append((np.ascontiguousarray(prev), np.ascontiguousarray(cur), p0.copy(), out[0].copy(), out[1].copy()))
        return out

    tab = {ds: all_rows(cfg, ds) for ds in PAPER_DATASETS}
    sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
    on.cv2.calcOpticalFlowPyrLK = spy
    try:
        for ds in PAPER_DATASETS:
            folds = assign_folds(cfg, ds)
            s = sel[(sel.dataset == ds) & (sel.method == "orb_ncc")]
            for vname in sorted(folds)[:3]:
                if len(inst) >= max_inst:
                    break
                c = int(s[f"cfg_f{folds[vname]}"].dropna().iloc[0])
                r = tab[ds].loc[c]
                v = load_video(cfg, ds, vname, need_gt=False)
                from gate_sim.methods.common import SeqData
                L = min(v.T, frames_per_video)
                sq = v.seq
                sub = SeqData(dataset=ds, video=vname, fps_label="orig", fps=sq.fps, frame_ids=np.arange(L), gray=sq.gray[:L],
                              ref_list=sq.ref_list[:L], ref_pad=sq.ref_pad[:L], ref_n=sq.ref_n[:L], small=sq.small[:L],
                              diff_valid=sq.diff_valid, det_input_bytes=sq.det_input_bytes, cfg=cfg)
                on.run_orb_ncc(sub, dict(p, N_empty=int(r.Ne)), float(r.thr), int(r.N))
    finally:
        on.cv2.calcOpticalFlowPyrLK = real
    rows = []
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
    for i, (prev, cur, p0, p1cv, stcv) in enumerate(inst):
        n = len(p0)
        pts = np.ascontiguousarray(p0.reshape(-1, 2), np.float32)
        p1 = np.zeros_like(pts)
        st = np.zeros(n, np.uint8)
        it = np.zeros((n, lv + 1), np.uint8)
        lib_y8.host_lk(ptr(prev), ptr(cur), 320, 320, n, ptr(pts, F32P), ptr(p1, F32P), ptr(st), ptr(it), win, lv + 1, 20, 0.03)
        stc = stcv.ravel().astype(np.uint8)
        both = (st == 1) & (stc == 1)
        dmax = float(np.abs(p1[both] - p1cv.reshape(-1, 2)[both]).max()) if both.any() else 0.0
        row = {"inst": i, "points": n, "status_mismatch": int((st != stc).sum()), "max_abs_diff_px": dmax,
               "n_diff_gt_0p01": int((np.abs(p1[both] - p1cv.reshape(-1, 2)[both]).max(1) > 0.01).sum()) if both.any() else 0,
               "c_iters_max_level_sum": int(it.max(1).sum()), "c_iters_total": int(it.sum())}
        if i < n_iter_check:
            m_cv = _lk_iters(prev, cur, p0, (p1cv, stcv), win, lv)
            row["cv_m_sum"] = int(m_cv.sum())
            row["iter_exact_points"] = int((m_cv == it.max(1)).sum())
            row["iter_absdiff_sum"] = int(np.abs(m_cv.astype(int) - it.max(1).astype(int)).sum())
        rows.append(row)
    _ = crit
    return pd.DataFrame(rows)


def check_fast(lib_y8, cfg, n_frames=60):
    rows = []
    fd = cv2.FastFeatureDetector_create(threshold=int(cfg["methods"]["orb_ncc"]["orb_fast"]), nonmaxSuppression=True,
                                        type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    for ds in PAPER_DATASETS:
        folds = assign_folds(cfg, ds)
        v = load_video(cfg, ds, sorted(folds)[0], need_gt=False)
        for t in np.linspace(0, v.T - 1, n_frames // 2).astype(int):
            y = np.ascontiguousarray(v.seq.gray[t])
            kp = fd.detect(y)
            ref = {(int(k.pt[0]), int(k.pt[1])) for k in kp}
            buf = np.zeros((20000, 3), np.int16)
            n = lib_y8.host_fast(ptr(y), 320, 320, int(cfg["methods"]["orb_ncc"]["orb_fast"]), ptr(buf, C.POINTER(C.c_int16)), 20000)
            got = {(int(a), int(b)) for a, b, _ in buf[:n]}
            rows.append({"dataset": ds, "frame": int(t), "cv": len(ref), "c": len(got), "sym_diff": len(ref ^ got)})
    return pd.DataFrame(rows)


def main(argv=None):
    global LUT_RGB
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("--skip-policy", action="store_true")
    ap.add_argument("--policy-only", nargs="+", metavar="METHOD",
                    help="只跑呼叫策略比對、只比這些方法（例：census_A），結果寫到 P4_policy_check_<方法>.csv")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "P4_gate_check.log", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    y8, rgb = load_lib("y8"), load_lib("rgb")
    if args.policy_only:
        tag = "_".join(m.replace("+", "p").replace("*", "s") for m in args.policy_only)
        log(f"policy-only {args.policy_only}")
        po = check_policy(y8, cfg, log, methods=args.policy_only, with_every=False)
        po.to_csv(OUT / f"P4_policy_check_{tag}.csv", index=False)
        log(f"policy-only {args.policy_only}: {len(po)} (video, config) pairs, mismatch frames {int(po.mismatch_frames.sum())}, "
            f"scratch overflow {int(po.scratch_overflow.sum())} ({time.time() - t0:.0f}s)")
        return
    LUT_RGB = make_lut_rgb()
    R = {}
    R["luma"] = check_luma(rgb)
    log(f"luma {R['luma']} ({time.time() - t0:.0f}s)")
    R["census"] = check_census(y8, rgb, cfg)
    log(f"census {R['census']} ({time.time() - t0:.0f}s)")
    ss = check_small_statues(y8, rgb, cfg)
    ss.to_csv(OUT / "P4_small16_statues_check.csv", index=False)
    log(f"small16/statues done ({time.time() - t0:.0f}s)")
    fa = check_fast(y8, cfg)
    fa.to_csv(OUT / "P4_fast_check.csv", index=False)
    log(f"fast sym_diff total {int(fa.sym_diff.sum())} over {len(fa)} frames ({time.time() - t0:.0f}s)")
    lk = check_lk(y8, cfg)
    lk.to_csv(OUT / "P4_lk_check.csv", index=False)
    log(f"lk {len(lk)} instances, status mismatch {int(lk.status_mismatch.sum())}, max diff {lk.max_abs_diff_px.max():.2e} "
        f"({time.time() - t0:.0f}s)")
    km = check_kalman(y8, cfg)
    km.to_csv(OUT / "P4_kalman_check.csv", index=False)
    log(f"kalman mismatch frames {int(km.mismatch_frames.sum())} ({time.time() - t0:.0f}s)")
    if not args.skip_policy:
        po = check_policy(y8, cfg, log)
        po.to_csv(OUT / "P4_policy_check.csv", index=False)
        log(f"policy mismatch frames {int(po.mismatch_frames.sum())} ({time.time() - t0:.0f}s)")
    (OUT / "P4_gate_check.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
