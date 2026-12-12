"""P4：閘門 C 程式（n6/gates/）和 Python 版逐位元對照的快速版（完整版：scripts/n6/p4_gate_check.py）。

需要先編 DLL：bash n6/host/build.sh；以及 ESL 快取 cache/yolov8n_face_320/chokepoint/P1E_S1_C1。
  .venv/Scripts/python.exe -m pytest tests/test_n6_gates.py -q
"""
from __future__ import annotations

import ctypes as C
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gate_sim.boxes import pad_boxes
from gate_sim.census import census_codes, gradient_mag, select_points
from gate_sim.config import PROJECT_ROOT, load_config
from gate_sim.esl.cache import cache_dir
from gate_sim.esl.engine import Engine
from gate_sim.esl.evaluate import RefSpec
from gate_sim.methods.common import SeqData

sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "n6"))
BUILD = PROJECT_ROOT / "n6" / "host" / "build"
CFG = load_config([PROJECT_ROOT / "configs" / "base.yaml", PROJECT_ROOT / "configs" / "esl.yaml"])
DS, VID, TT = "chokepoint", "P1E_S1_C1", 900


@pytest.fixture(scope="module")
def env():
    if not (BUILD / "gates_y8.dll").exists():
        pytest.skip("先跑 bash n6/host/build.sh")
    d = cache_dir(CFG, DS, VID)
    if not (d / "meta.json").exists():
        pytest.skip("ESL cache missing")
    import p4_gate_check as P
    P.LUT_RGB = P.make_lut_rgb()
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    y = np.load(d / "y320.npy", mmap_mode="r")[:TT].copy()
    small = np.load(d / "small16.npy")[:TT].astype(np.float32)
    z = np.load(d / "dets.npz")
    dets = [z["boxes"][z["frame"] == t] for t in range(TT)]
    rp, rn = pad_boxes(dets)
    seq = SeqData(dataset=DS, video=VID, fps_label="orig", fps=meta["fps"], frame_ids=np.arange(TT), gray=y, ref_list=dets,
                  ref_pad=rp, ref_n=rn, small=small, diff_valid=np.ones(small.shape[1:], bool),
                  det_input_bytes=meta["det_input_bytes"], cfg=CFG)
    st = np.load(d / "statues.npz")
    v = SimpleNamespace(seq=seq, T=TT, maxarea=st["maxarea"][:TT], statues_pix=list(st["pix"]))
    refs = {"det": RefSpec(seq.ref_pad, seq.ref_n, np.ones(TT, bool))}
    return P, P.load_lib("y8"), P.load_lib("rgb"), v, Engine(v, CFG, refs, 0.05)


def test_luma_rgb(env):
    P, _, rgb, _, _ = env
    img = np.random.default_rng(0).integers(0, 256, (320, 320, 3), dtype=np.uint8)
    y = np.zeros((320, 320), np.uint8)
    rgb.host_luma(P.ptr(img), P.ptr(y))
    assert (y == cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)).all()


def test_census_select_matches_python(env):
    P, y8, rgb, v, _ = env
    s = v.seq
    rng = np.random.default_rng(3)
    ys, xs, cs = np.zeros(32, np.int16), np.zeros(32, np.int16), np.zeros(32, np.uint32)
    for _ in range(150):
        t = int(rng.integers(TT))
        if s.ref_n[t] and rng.random() < 0.7:
            box = s.ref_pad[t, 0].astype(np.float32)
        else:
            c, wh = rng.uniform(-0.1, 1.1, 2), rng.uniform(0.01, 1.2, 2)
            box = np.array([c[0] - wh[0] / 2, c[1] - wh[1] / 2, c[0] + wh[0] / 2, c[1] + wh[1] / 2], np.float32)
        K, band = int(rng.choice([8, 12, 20, 32])), int(rng.choice([5, 10]))
        g = np.ascontiguousarray(s.gray[t])
        py, px = select_points(g, box.astype(np.float64) * 320, K, band, 10.0, gradient_mag(g))
        pc = census_codes(g, py, px) if len(py) else np.zeros(0, np.uint32)
        for lib, img in ((y8, g), (rgb, np.ascontiguousarray(P.LUT_RGB[g]))):
            n = lib.host_census_select(P.ptr(img), P.ptr(box, P.F32P), K, band, 10.0, P.ptr(ys, C.POINTER(C.c_int16)),
                                       P.ptr(xs, C.POINTER(C.c_int16)), P.ptr(cs, C.POINTER(C.c_uint32)))
            assert n == len(py) and (ys[:n] == py).all() and (xs[:n] == px).all() and (cs[:n] == pc).all()


def test_small16_statues_match_cache(env):
    P, y8, _, v, _ = env
    y = v.seq.gray
    sm = np.zeros((TT, 256), np.uint8)
    y8.host_small16(P.ptr(y), TT, P.ptr(sm))
    assert (sm == np.asarray(v.seq.small, np.uint8).reshape(TT, 256)).all()
    pix = np.array(v.statues_pix, np.int32)
    ma = np.zeros((TT, len(pix)), np.int32)
    y8.host_statues(P.ptr(y), TT, P.ptr(pix, P.I32P), len(pix), P.ptr(ma, P.I32P))
    assert (ma == v.maxarea).all()


@pytest.mark.parametrize("spec", [
    dict(method="fixed_skip", N=7, Ne=np.nan),
    dict(method="fixed_skip_E", N=10, Ne=30),
    dict(method="frame_diff_T", N=30, Ne=np.nan, g=0.02, pix=15),
    dict(method="C+D*", N=30, Ne=30, K=12, r=0.5, d=4, band=5, g=0.05, pix=30),
    dict(method="C+D*", N=20, Ne=10, K=32, r=0.3, d=2, band=10, g=0.01, pix=15),
    dict(method="census_A", N=30, Ne=30, K=32, r=0.7, d=8, band=10),
    dict(method="census_A", N=20, Ne=10, K=12, r=0.5, d=4, band=5),
])
def test_policy_matches_engine(env, spec):
    P, y8, _, v, eng = env
    r = SimpleNamespace(**{"K": np.nan, "r": np.nan, "d": np.nan, "band": np.nan, "g": np.nan, "pix": np.nan, **spec})
    m = r.method
    if m == "fixed_skip":
        ref = eng.calls_of(eng.nxt_fixed(r.N))[0]
    elif m == "fixed_skip_E":
        ref = eng.calls_of(eng.nxt_fixed_E(r.N, r.Ne))[0]
    elif m == "frame_diff_T":
        ref = eng.frame_diff_calls(r.g, float(r.pix), N=r.N)[0]
    elif m == "census_A":
        c = (eng.bands.index(r.band), eng.Ks.index(r.K), eng.rs.index(r.r), eng.ds.index(r.d))
        ref = eng.calls_of(eng.nxt_gate(r.N, r.Ne, census=c))[0]
    else:
        c = (eng.bands.index(r.band), eng.Ks.index(r.K), eng.rs.index(r.r), eng.ds.index(r.d))
        dg = (eng.pixes.index(float(r.pix)), eng.gs.index(r.g))
        ref = eng.calls_of(eng.nxt_gate(r.N, r.Ne, census=c, empty_diff=dg))[0]
    called, _, _, err = P.run_policy(y8, P.policy_cfg(r, CFG), v.seq.gray, v.seq.ref_pad, v.seq.ref_n)
    exp = np.zeros(TT, bool)
    exp[ref] = True
    assert err == 0 and (called == exp).all()


def test_kalman_matches_python(env):
    from gate_sim.methods.kalman import run_kalman

    P, y8, _, v, _ = env
    for thr, N, Ne in [(0.12, 30, 5), (0.3, 60, 30)]:
        p = dict(CFG["methods"]["kalman"], N_empty=Ne)
        ref = run_kalman(v.seq, p, thr, N)
        prm = np.array([p["meas_std_pos"], p["meas_std_size"], p["proc_std_pos"], p["proc_std_size"], p["proc_std_vel"],
                        p["init_std_vel"], p["assoc_iou"], thr, N, Ne], np.float64)
        rp = np.ascontiguousarray(v.seq.ref_pad, np.float32)
        rn = np.ascontiguousarray(v.seq.ref_n, np.int32)
        called, reason = np.zeros(TT, np.uint8), np.zeros(TT, np.uint8)
        y8.host_run_kalman(P.ptr(prm, C.POINTER(C.c_double)), TT, P.ptr(rp, P.F32P), rp.shape[1], P.ptr(rn, P.I32P), P.ptr(called),
                           P.ptr(reason))
        assert (called.astype(bool) == ref.called).all() and (reason == ref.reason).all()


def test_pyrdown_scharr_and_lk(env):
    P, y8, _, v, _ = env
    a, b = np.ascontiguousarray(v.seq.gray[100]), np.ascontiguousarray(v.seq.gray[101])
    d = np.zeros((160, 160), np.uint8)
    y8.host_pyrdown(P.ptr(a), 320, 320, P.ptr(d), 160, 160)
    assert (d == cv2.pyrDown(a)).all()
    s = np.zeros((320, 320, 2), np.int16)
    y8.host_scharr(P.ptr(a), 320, 320, P.ptr(s, C.POINTER(C.c_int16)))
    assert (s[..., 0] == cv2.Scharr(a, cv2.CV_16S, 1, 0)).all() and (s[..., 1] == cv2.Scharr(a, cv2.CV_16S, 0, 1)).all()
    pts = cv2.goodFeaturesToTrack(a, 60, 0.01, 5).astype(np.float32)
    p1cv, stcv, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(23, 23), maxLevel=2,
                                             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    n = len(pts)
    p0 = np.ascontiguousarray(pts.reshape(-1, 2))
    p1, st, it = np.zeros_like(p0), np.zeros(n, np.uint8), np.zeros((n, 3), np.uint8)
    y8.host_lk(P.ptr(a), P.ptr(b), 320, 320, n, P.ptr(p0, P.F32P), P.ptr(p1, P.F32P), P.ptr(st), P.ptr(it), 23, 3, 20, 0.03)
    assert (st == stcv.ravel()).all()
    ok = st == 1
    assert np.abs(p1[ok] - p1cv.reshape(-1, 2)[ok]).max() < 0.01


def test_fast_matches_opencv(env):
    P, y8, _, v, _ = env
    fd = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True, type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
    buf = np.zeros((20000, 3), np.int16)
    for t in (0, 300, 600):
        g = np.ascontiguousarray(v.seq.gray[t])
        ref = {(int(k.pt[0]), int(k.pt[1])) for k in fd.detect(g)}
        n = y8.host_fast(P.ptr(g), 320, 320, 10, P.ptr(buf, C.POINTER(C.c_int16)), 20000)
        assert {(int(x), int(y)) for x, y, _ in buf[:n]} == ref
