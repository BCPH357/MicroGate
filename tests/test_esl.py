"""ESL 快速模擬 / 評估和原本逐幀實作一致。需要 cache/yolov8n_face_320/chokepoint/P1E_S1_C1（步驟 0a 的快取）。

  .venv/Scripts/python.exe -m pytest tests/test_esl.py -q
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from gate_sim.boxes import iou_matrix, pad_boxes
from gate_sim.config import PROJECT_ROOT, load_config
from gate_sim.esl.cache import block_mean, cache_dir
from gate_sim.esl.engine import Engine
from gate_sim.esl.evaluate import NF, RefSpec, eval_outputs, frame_counts
from gate_sim.methods.census_gate import CensusMemo, run_census_gate
from gate_sim.methods.common import DiffMemo, SeqData, hold_result
from gate_sim.methods.simple import run_every_frame, run_fixed_skip, run_fixed_skip_empty, run_frame_diff

CFG = load_config([PROJECT_ROOT / "configs" / "base.yaml", PROJECT_ROOT / "configs" / "esl.yaml"])
DS, VID, TT, WMIN = "chokepoint", "P1E_S1_C1", 900, 0.04


def _load():
    d = cache_dir(CFG, DS, VID)
    if not (d / "meta.json").exists():
        pytest.skip("ESL cache missing")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    y = np.load(d / "y320.npy", mmap_mode="r")[:TT].copy()
    small = np.load(d / "small16.npy")[:TT].astype(np.float32)
    z = np.load(d / "dets.npz")
    dets = [z["boxes"][z["frame"] == t] for t in range(TT)]
    rp, rn = pad_boxes(dets)
    seq = SeqData(dataset=DS, video=VID, fps_label="orig", fps=meta["fps"], frame_ids=np.arange(TT), gray=y,
                  ref_list=dets, ref_pad=rp, ref_n=rn, small=small, diff_valid=np.ones(small.shape[1:], bool),
                  det_input_bytes=meta["det_input_bytes"], cfg=CFG)
    st = np.load(d / "statues.npz")
    v = SimpleNamespace(seq=seq, T=TT, maxarea=st["maxarea"][:TT], statues_pix=list(st["pix"]))
    return v, y


@pytest.fixture(scope="module")
def setup():
    v, y = _load()
    s = v.seq
    # 第二種參考答案：把偵測框平移一點、拿掉一部分，並加不評估區域，讓 TP/FP/FN/忽略都出現
    rng = np.random.default_rng(1)
    gpad = s.ref_pad + rng.normal(0, 0.01, s.ref_pad.shape).astype(np.float32)
    gn = np.where(rng.random(TT) < 0.2, 0, s.ref_n)
    ign_pad = s.ref_pad[:, :1].copy()
    ign_n = np.where(rng.random(TT) < 0.1, np.minimum(s.ref_n, 1), 0)
    valid = rng.random(TT) > 0.05
    refs = {"det": RefSpec(s.ref_pad, s.ref_n, np.ones(TT, bool)),
            "gt": RefSpec(gpad, gn, valid, ign_pad, ign_n)}
    return v, y, refs, Engine(v, CFG, refs, WMIN)


def _brute(eng, refs, orig):
    tot = eval_outputs(orig.out_pad, orig.out_n, refs, WMIN)
    c = np.flatnonzero(orig.called).tolist() + [eng.T]
    return tot, int(orig.called.sum()), int((np.diff(c) - 1).max())


def _check_calls(eng, refs, calls, reasons, orig):
    np.testing.assert_array_equal(calls, np.flatnonzero(orig.called))
    tot, n_calls, max_gap, _ = eng.eval_calls(calls, reasons)
    bt, bn, bg = _brute(eng, refs, orig)
    assert (n_calls, max_gap) == (bn, bg)
    np.testing.assert_allclose(tot, bt, rtol=1e-6, atol=1e-4)


def _spec(eng, rows):
    """rows: dict(N, Ne, census=(band_i,iK,ir,id)|None, outside=(pix_i,g_i)|None, empty=(pix_i,g_i)|None)"""
    out = {k: [] for k in ("N", "Ne", "cen", "band_i", "iK", "ir", "idd", "outside", "emp_diff", "pix_i", "g_i")}
    for r in rows:
        c = r.get("census")
        dg = r.get("outside") or r.get("empty") or (0, 0)
        out["N"].append(r["N"])
        out["Ne"].append(r["Ne"])
        out["cen"].append(c is not None)
        for key, i in zip(("band_i", "iK", "ir", "idd"), c or (0, 0, 0, 0)):
            out[key].append(i)
        out["outside"].append(r.get("outside") is not None)
        out["emp_diff"].append(r.get("empty") is not None)
        out["pix_i"].append(dg[0])
        out["g_i"].append(dg[1])
    return {k: np.array(v) for k, v in out.items()}


def test_fixed_frame_diff_every_frame(setup):
    v, _, refs, eng = setup
    s = v.seq
    _check_calls(eng, refs, np.arange(TT), None, run_every_frame(s))
    rows, origs = [], []
    for N, Ne in [(7, 5), (30, 60), (2, 600), (120, 120)]:
        calls, reasons = eng.calls_of(eng.nxt_fixed_E(N, Ne))
        orig = run_fixed_skip_empty(s, N, Ne)
        _check_calls(eng, refs, calls, reasons, orig)
        rows.append(dict(N=N, Ne=Ne))
        origs.append(orig)
    for N in (3, 120):
        rows.append(dict(N=N, Ne=N))
        origs.append(run_fixed_skip(s, N))
    acc, nc, mg, _ = eng.simulate(**_spec(eng, rows))
    for i, orig in enumerate(origs):
        bt, bn, bg = _brute(eng, refs, orig)
        assert (nc[i], mg[i]) == (bn, bg)
        np.testing.assert_allclose(acc[i], bt, rtol=1e-6, atol=1e-4)
    dm = DiffMemo(s)
    for g, pix in [(0.02, 15.0), (0.1, 30.0), (0.005, 45.0), (0.2, 45.0)]:
        calls, reasons = eng.frame_diff_calls(g, pix)
        _check_calls(eng, refs, calls, reasons, run_frame_diff(s, dm, g, pix))


@pytest.mark.parametrize("band", [5, 10])
def test_census_variants(setup, band):
    v, _, refs, eng = setup
    s = v.seq
    cm = CensusMemo(s, band, 10.0, 32, 119)
    dm = DiffMemo(s)
    ib = eng.bands.index(band)
    rows, origs = [], []
    for K, r, d, N, Ne, g, pix in [(20, 0.5, 4, 30, 10, 0.02, 15.0), (8, 0.3, 2, 120, 600, 0.1, 30.0),
                                   (32, 0.7, 8, 10, 5, 0.005, 45.0), (12, 0.5, 6, 60, 120, 0.05, 15.0),
                                   (20, 0.3, 2, 120, 30, 0.01, 15.0)]:
        c = (ib, eng.Ks.index(K), eng.rs.index(r), eng.ds.index(d))
        dg = (eng.pixes.index(pix), eng.gs.index(g))
        cases = [
            (dict(N=N, Ne=Ne, census=c), run_census_gate(s, cm, dm, K, r, d, N, Ne, "A")),
            (dict(N=N, Ne=Ne, census=c, empty=dg),
             run_census_gate(s, cm, dm, K, r, d, N, Ne, "A", g, pix, outside=False, empty="diff", empty_timeout=Ne)),
            (dict(N=N, Ne=Ne, census=c, outside=dg, empty=dg),
             run_census_gate(s, cm, dm, K, r, d, N, Ne, "B", g, pix, empty_timeout=Ne)),
            (dict(N=N, Ne=Ne, empty=dg),
             run_census_gate(s, None, dm, K, r, d, N, Ne, "B", g, pix, use_census=False, outside=False, empty_timeout=Ne)),
            (dict(N=N, Ne=Ne, outside=dg, empty=dg),
             run_census_gate(s, None, dm, K, r, d, N, Ne, "B", g, pix, use_census=False, empty_timeout=Ne)),
        ]
        for row, orig in cases:
            calls, reasons = eng.calls_of(eng.nxt_gate(N, Ne, row.get("census"), row.get("outside"), row.get("empty")))
            _check_calls(eng, refs, calls, reasons, orig)
            rows.append(row)
            origs.append(orig)
    acc, nc, mg, ncont = eng.simulate(**_spec(eng, rows))
    for i, orig in enumerate(origs):
        bt, bn, bg = _brute(eng, refs, orig)
        assert (nc[i], mg[i]) == (bn, bg), i
        assert ncont[i] == int(np.isin(orig.reason, (2, 5)).sum()), i
        np.testing.assert_allclose(acc[i], bt, rtol=1e-6, atol=1e-4)


def test_statues_against_bruteforce(setup):
    v, y, refs, eng = setup
    for ip, pix in enumerate(v.statues_pix):
        for area in (1, 16, 256):
            calls = [0]
            prev = block_mean(y[0], 2)
            for t in range(1, TT):
                cur = block_mean(y[t], 2)
                m = (np.abs(cur.astype(int) - prev.astype(int)) > pix).astype(np.uint8)
                prev = cur
                n, lab = cv2.connectedComponents(m, connectivity=4)
                big = np.bincount(lab.ravel())[1:].max() if n > 1 else 0
                if big > area:
                    calls.append(t)
            c, _ = eng.statues_calls(ip, area)
            np.testing.assert_array_equal(c, calls)


def test_timeout_variants_against_per_frame(setup):
    """frame_diff_T / statues_T：逐幀寫法（每幀檢查「觸發或距上次呼叫滿 N 幀」）和引擎一致，評估也一致。"""
    v, _, refs, eng = setup
    s = v.seq
    dm = DiffMemo(s)
    zeros = np.zeros(TT)

    def per_frame(trig):
        called, reason, k = np.zeros(TT, bool), np.zeros(TT, np.int8), 0
        called[0] = True
        for t in range(1, TT):
            if t - k >= N or trig(k, t):
                called[t], k = True, t
        return SimpleNamespace(called=called, reason=reason)

    for N in (2, 5, 30):
        for g, pix in [(0.02, 15.0), (0.2, 45.0)]:
            o = per_frame(lambda k, t: dm.full(k, t, t + 1, pix)[0] > g)
            calls, reasons = eng.frame_diff_calls(g, pix, N=N)
            _check_calls(eng, refs, calls, reasons, hold_result(s, o.called, o.reason, zeros))
            assert (np.diff(calls) <= N).all()
        for ip in (0, len(v.statues_pix) - 1):
            for area in (1, 256):
                o = per_frame(lambda k, t: v.maxarea[t, ip] > area)
                calls, reasons = eng.statues_calls(ip, area, N=N)
                _check_calls(eng, refs, calls, reasons, hold_result(s, o.called, o.reason, zeros))
                assert (np.diff(calls) <= N).all()


def test_v2_reduces_to_cd_when_never_triggered(setup):
    v, _, refs, eng = setup
    c = (eng.bands.index(10), eng.Ks.index(20), eng.rs.index(0.5), eng.ds.index(4))
    dg = (eng.pixes.index(15.0), eng.gs.index(0.02))
    base = eng.calls_of(eng.nxt_gate(30, 10, census=c, empty_diff=dg))[0]
    big = eng.v2_calls(30, 10, c, dg, kc=10 ** 6, W=60, Nf=2)[0]
    np.testing.assert_array_equal(base, big)


def test_v2_fallback_rule(setup):
    """逐幀重寫一次 v2 規則，和引擎的呼叫序列比。"""
    v, _, refs, eng = setup
    s = v.seq
    cm, dm = CensusMemo(s, 10, 10.0, 32, 119), DiffMemo(s)
    for (K, r, d, N, Ne, g, pix, kc, W, Nf) in [(20, 0.5, 2, 60, 10, 0.02, 15.0, 2, 60, 5),
                                                 (8, 0.3, 2, 120, 30, 0.05, 30.0, 3, 120, 2),
                                                 (12, 0.3, 2, 30, 5, 0.01, 15.0, 2, 30, 10)]:
        c = (eng.bands.index(10), eng.Ks.index(K), eng.rs.index(r), eng.ds.index(d))
        calls, _ = eng.v2_calls(N, Ne, c, (eng.pixes.index(pix), eng.gs.index(g)), kc, W, Nf)
        exp, k, mode, hist, fb_end = [0], 0, 0, [], 0
        while True:
            if s.ref_n[k] == 0:
                mode, hist = 0, []
                end = k + Ne
                fr = dm.full(k, k + 1, min(end, TT), pix)
                hit = np.flatnonzero(fr > g)
                j, census_trig = (k + 1 + int(hit[0]), False) if len(hit) else (end, False)
            elif mode == 1 and k + Nf < fb_end:
                j, census_trig = k + Nf, False
            else:
                if mode == 1:                        # 退回期滿，回到 census
                    mode, hist = 0, []
                end = min(k + N, TT)
                L = end - (k + 1)
                j, census_trig = end, False
                for (ys, xs), hm in zip(cm.points(k), cm.ham(k)):
                    ke = min(K, len(ys))
                    if ke == 0:
                        continue
                    idx = np.flatnonzero((hm[:L, :ke] > d).sum(1) >= math.ceil(r * ke))
                    if len(idx) and k + 1 + idx[0] < j:
                        j, census_trig = k + 1 + int(idx[0]), True
            if j >= TT:
                break
            exp.append(j)
            if census_trig:
                hist = [x for x in hist if x > j - W] + [j]
                if len(hist) >= kc:
                    mode, hist, fb_end = 1, [], j + W
            k = j
        np.testing.assert_array_equal(calls, exp)
        assert np.any(np.diff(calls) == Nf)          # 真的有進入退回模式


def _naive_counts(O, On, R, Rn, I, In, wmin, hit=0.5, keep=0.3):
    tp = fp = fn = 0
    o = [b for b in O[:On] if b[2] - b[0] >= wmin]
    rr = [b for b in R[:Rn] if b[2] - b[0] >= wmin]
    small = [b for b in R[:Rn] if b[2] - b[0] < wmin]
    ign = list(I[:In]) + small
    matched = set()
    score = 0.0
    if o and rr:
        m = iou_matrix(np.array(o), np.array(rr))
        ra, ca = linear_sum_assignment(-m)
        for i, j in zip(ra, ca):
            if m[i, j] >= hit:
                tp += 1
                matched.add(i)
    ignored = set()
    for i, b in enumerate(o):
        if i in matched:
            continue
        if ign and iou_matrix(b[None], np.array(ign)).max() >= 0.5:
            ignored.add(i)
        else:
            fp += 1
    if o and rr:
        for i, j in zip(ra, ca):
            if m[i, j] >= keep and i not in ignored:
                score += m[i, j]
    fn = len(rr) - tp
    den = max(len(o) - len(ignored), len(rr))
    return tp, fp, fn, (score / den if den else 0.0), float(den > 0)


def test_frame_counts_random():
    rng = np.random.default_rng(0)
    L, Om, G, Im = 400, 4, 3, 2

    def boxes(n):
        c = rng.uniform(0.2, 0.8, (L, n, 2))
        w = rng.uniform(0.01, 0.3, (L, n, 1))
        return np.concatenate([c - w / 2, c + w / 2], 2)
    R = boxes(G)
    O = R[:, [0, 1, 2, 0]] + rng.normal(0, 0.03, (L, Om, 4))      # 多個輸出接近同一個參考框 → 需要匈牙利
    I = boxes(Im)
    O[:, 3] = I[:, 0] + rng.normal(0, 0.01, (L, 4))
    On, Rn, In = rng.integers(0, Om + 1, L), rng.integers(0, G + 1, L), rng.integers(0, Im + 1, L)
    ref = RefSpec(R, Rn, np.ones(L, bool), I, In)
    got = frame_counts(O, On, ref, 0, L, 0.05)
    for t in range(L):
        exp = _naive_counts(O[t], On[t], R[t], Rn[t], I[t], In[t], 0.05)
        np.testing.assert_allclose(got[t, :5], exp, atol=1e-9, err_msg=f"frame {t}")
    assert got.shape[1] == NF


def test_orb_ops_matches_orb_ncc(setup):
    """加了運算量紀錄的 orb_ncc 和原版決策、輸出逐幀相同；迭代估計落在 1…20。"""
    from gate_sim.esl.orb_ops import frame_bytes, run_orb_ncc_ops
    from gate_sim.methods.orb_ncc import run_orb_ncc

    v, _, _, _ = setup
    s = v.seq
    for thr, N, Ne in [(0.8, 30, 5), (0.5, 120, 30)]:
        p = dict(CFG["methods"]["orb_ncc"], N_empty=Ne)
        a = run_orb_ncc(s, p, thr, N)
        b, ops = run_orb_ncc_ops(s, p, thr, N, sample_every=5)
        for f in ("called", "reason", "out_pad", "out_n", "verify_bytes"):
            np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
        trk = ops["lk_pts"] > 0
        assert trk.any() and (ops["orb_kps"][a.called] >= 0).all()
        smp = ops["lk_it_fwd"] >= 0
        assert smp.any() and (ops["lk_it_fwd"][smp] >= ops["lk_pts"][smp]).all()
        assert (ops["lk_it_fwd"][smp] <= 20 * ops["lk_pts"][smp]).all()
        # 追蹤幀的讀取量和原本的 verify_bytes 只差 RGB（×3）與 LK 公式的係數（原本 2×2，這裡 4，相同）
        fb = frame_bytes(ops, p, a.called)
        nc = ~a.called & trk
        np.testing.assert_allclose(fb[nc], a.verify_bytes[nc] * 3, rtol=1e-9)


def test_joint_thresholds_equal_separate(setup):
    """一次模擬算兩種最小框寬（RefSpec 自帶 wmin）= 分開用各自門檻建引擎算的計數。"""
    v, _, refs, eng = setup
    W2 = 0.1
    alt = {k + "@x": RefSpec(r.pad, r.n, r.valid, r.ign_pad, r.ign_n, wmin=W2) for k, r in refs.items()}
    joint = Engine(v, CFG, {**refs, **alt}, WMIN)
    sep = Engine(v, CFG, {k: RefSpec(r.pad, r.n, r.valid, r.ign_pad, r.ign_n) for k, r in refs.items()}, W2)
    F = NF * len(refs)
    rows = [dict(N=7, Ne=5), dict(N=30, Ne=60, census=(0, 1, 1, 1), empty=(0, 2)), dict(N=120, Ne=30, census=(1, 3, 2, 3))]
    aj, ncj, mgj, _ = joint.simulate(**_spec(joint, rows))
    a1, nc1, mg1, _ = eng.simulate(**_spec(eng, rows))
    a2, nc2, mg2, _ = sep.simulate(**_spec(sep, rows))
    np.testing.assert_allclose(aj[:, :F], a1, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(aj[:, F:], a2, rtol=1e-6, atol=1e-4)
    assert (ncj == nc1).all() and (mgj == mg2).all()
    calls, reasons = eng.frame_diff_calls(0.02, 15.0, N=10)
    tj = joint.eval_calls(calls, reasons)[0]
    np.testing.assert_allclose(tj[F:], sep.eval_calls(calls, reasons)[0], rtol=1e-6, atol=1e-4)
    o = run_every_frame(v.seq)
    tot = eval_outputs(o.out_pad, o.out_n, {**refs, **alt}, WMIN)
    np.testing.assert_allclose(tot[F:], eval_outputs(o.out_pad, o.out_n, sep.refs, W2), rtol=1e-9)


# ---------- P1：結構上限（R = 30） ----------
def _max_gap(calls, T):
    c = np.asarray(sorted(int(x) for x in calls)) if not isinstance(calls, np.ndarray) else calls
    return int((np.diff(np.concatenate([c, [T]])) - 1).max())


def test_struct_max_gap_formula():
    import pandas as pd

    from gate_sim.esl.analyze import struct_max_gap
    from gate_sim.esl.sweep import config_table
    rows = pd.DataFrame([dict(method="every_frame"), dict(method="fixed_skip", N=30), dict(method="fixed_skip_E", N=30, Ne=10),
                         dict(method="D*", N=10, Ne=30), dict(method="C+D*", N=30, Ne=60), dict(method="frame_diff"),
                         dict(method="statues"), dict(method="frame_diff_T", N=30), dict(method="statues_T", N=31),
                         dict(method="kalman", N=20, Ne=600), dict(method="orb_ncc", N=30, Ne=30), dict(method="census_v2", N=20, Ne=30)])
    np.testing.assert_array_equal(struct_max_gap(rows), [0, 29, 29, 29, 59, np.inf, np.inf, 29, 30, 599, 29, 29])
    t = config_table(CFG)
    b = struct_max_gap(t)                         # 每個方法都要有定義（不會丟例外、不是 NaN）
    lim = np.fmax(t.N.to_numpy(float), t.Ne.to_numpy(float))
    bounded = ~t.method.isin(["frame_diff", "statues", "every_frame"]).to_numpy()
    np.testing.assert_array_equal(b[bounded] <= 29, lim[bounded] <= 30)


def test_struct_bound_holds_at_N30(setup):
    """N = Ne = 30 的邊界：不會觸發的閘門最長不呼叫恰為 29（不是 30，對應 Dat 2026 的少 1 錯誤）；會觸發的 ≤ 29。"""
    from gate_sim.methods.kalman import run_kalman
    from gate_sim.methods.orb_ncc import run_orb_ncc
    v, _, refs, eng = setup
    s = v.seq
    # 永遠不觸發：只剩強制呼叫 → 恰為 29
    _, _, mg, _ = eng.simulate(**_spec(eng, [dict(N=30, Ne=30)]))
    assert mg[0] == 29
    assert _max_gap(eng.frame_diff_calls(1.0, 15.0, N=30)[0], TT) == 29
    assert _max_gap(eng.statues_calls(0, 10 ** 9, N=30)[0], TT) == 29
    # 會觸發的閘門 → ≤ 29
    c = (eng.bands.index(10), eng.Ks.index(20), eng.rs.index(0.5), eng.ds.index(4))
    dg = (eng.pixes.index(15.0), eng.gs.index(0.02))
    rows = [dict(N=30, Ne=30, empty=dg), dict(N=30, Ne=30, outside=dg, empty=dg), dict(N=30, Ne=30, census=c),
            dict(N=30, Ne=30, census=c, empty=dg), dict(N=30, Ne=30, census=c, outside=dg, empty=dg)]
    _, _, mg, _ = eng.simulate(**_spec(eng, rows))
    assert (mg <= 29).all(), mg
    assert _max_gap(eng.v2_calls(30, 30, c, dg, kc=2, W=30, Nf=10)[0], TT) <= 29
    for fn, thr in ((run_kalman, 1e9), (run_kalman, 0.08), (run_orb_ncc, -1.0), (run_orb_ncc, 0.9)):
        p = dict(CFG["methods"]["kalman" if fn is run_kalman else "orb_ncc"])
        p["N_empty"] = 30
        res = fn(s, p, thr, 30)
        assert _max_gap(np.flatnonzero(res.called), TT) <= 29


def test_orb_ops_pyramid_counts(setup):
    """P3：建金字塔與梯度的紀錄。LK 呼叫 = 2 × 有追蹤的臉；框附近的像素數不超過整張畫面；常數和層大小一致。"""
    from gate_sim.esl.orb_ops import full_frame_px, lk_level_sizes, lk_roi_areas, orb_level_sizes, run_orb_ncc_ops

    v, _, _, _ = setup
    p = dict(CFG["methods"]["orb_ncc"], N_empty=5)
    res, ops = run_orb_ncc_ops(v.seq, p, 0.8, 30, sample_every=5)
    trk = ops["lk_pts"] > 0
    assert (ops["lk_calls"][trk] >= 2).all() and (ops["lk_calls"][trk] % 2 == 0).all() and (ops["lk_calls"][~trk] == 0).all()
    C = full_frame_px(p)
    assert lk_level_sizes(320, 320, 2) == [(320, 320), (160, 160), (80, 80)]
    assert orb_level_sizes(320, 320, 3, 1.2) == [(320, 320), (267, 267), (222, 222)]
    assert C["lk_pyr_per_call"] == 2 * (160 * 160 + 80 * 80) and C["lk_grad_per_call"] == 320 * 320 + 160 * 160 + 80 * 80
    assert (ops["lk_roi_pyr_px"][trk] <= ops["lk_calls"][trk] * C["lk_pyr_per_call"]).all()
    assert (ops["lk_roi_grad_px"][trk] <= ops["lk_calls"][trk] * C["lk_grad_per_call"]).all()
    assert (ops["lk_roi0_px"][trk] > 0).all()
    orb = ops["orb_runs"] > 0
    assert (ops["orb_fast_px_roi"][orb] <= ops["orb_runs"][orb] * C["orb_fast_per_run"]).all()
    assert (ops["orb_fast_px_roi"][orb] >= ops["orb_mask_px"][orb] * 0.99).all()     # 第 0 層 = 遮罩面積，加上其他層
    # R_l：一個點在 (100.4, 50.6)、視窗 23 → 第 0 層外擴 11+2 = 13：x [floor 100 − 13, ceil 101 + 13] = [87, 114]、y [37, 64]
    assert lk_roi_areas(np.array([[100.4, 50.6]]), [(320, 320)], 23) == [(114 - 87 + 1) * (64 - 37 + 1)]


def test_event_helpers():
    """P2：事件 = 最長連續有臉區段；延遲 = 事件內第一次呼叫 − 開始；沒呼叫 = −1。"""
    from gate_sim.esl.events import event_latencies, find_runs

    present = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 1], bool)
    ev = find_runs(present)
    assert ev == [(1, 4), (6, 8), (9, 10)]
    called = np.zeros(10, bool)
    called[[0, 3, 9]] = True
    np.testing.assert_array_equal(event_latencies(called, ev), [2, -1, 0])
    assert find_runs(np.zeros(5, bool)) == [] and find_runs(np.ones(3, bool)) == [(0, 3)]


def test_theorem1_on_random_calls():
    """R = 30：最長不呼叫 ≤ 29 的呼叫序列，任何持續 ≥ 30 幀的事件延遲 ≤ 29（Dat 2026 Theorem 1 的有限版本）。"""
    from gate_sim.esl.events import event_latencies, find_runs

    rng = np.random.default_rng(0)
    for _ in range(200):
        T = 600
        gaps = rng.integers(1, 31, T)                       # 相鄰呼叫間隔 1..30 → 最長不呼叫 ≤ 29
        calls = np.cumsum(np.concatenate([[0], gaps]))
        called = np.zeros(T, bool)
        called[calls[calls < T]] = True
        present = rng.random(T) < 0.9
        present = np.repeat(present[::10], 10)[:T]
        ev = find_runs(present)
        lat = event_latencies(called, ev)
        long_ = np.array([e - s >= 30 for s, e in ev])
        if long_.any():
            assert (lat[long_] >= 0).all() and (lat[long_] <= 29).all()


def test_lifetime_helpers():
    """框壽命模型（gate_sim.esl.lifetime）：L(s)、定期計數、過期就呼叫、動態規劃和逐幀暴力解一致。"""
    import itertools

    from gate_sim.esl.lifetime import dp_frontier, expire_calls, expired_matrix, lifetimes, periodic

    rng = np.random.default_rng(1)
    R, T = 5, 23
    C = rng.integers(0, 2, (R, T, 3)).astype(np.int32)
    C[0, :, 1:] = 0                                           # 第 0 幀沿用自己 = 沒過期（偵測器參考的情形）
    E = expired_matrix(C, T)
    assert not E[:, T - 2:][2:].any()                         # s + k ≥ T 的位置不算過期
    L, full = lifetimes(E, T, R=R)
    for s in range(T):
        ks = [k for k in range(min(R, T - s)) if E[k, s]]
        assert L[s] == (ks[0] if ks else min(R, T - s))
        assert full[s] == (s <= T - R)
    CS = np.cumsum(C, 0)
    for P in range(1, R + 1):
        c, n = periodic(CS, T, P)
        want = sum(C[t - s, s] for s in range(0, T, P) for t in range(s, min(s + P, T)))
        assert n == len(range(0, T, P)) and (c == want).all()
    oc = expire_calls(L, T)
    assert oc[0] == 0 and (np.diff(oc) >= 1).all() and (np.diff(oc) <= R).all()
    X = np.cumsum(E, 0)
    lams = np.array([0.0, 0.3, 2.0, 100.0])
    calls, ex, _ = dp_frontier(X, CS, T, lams, R=R)
    assert calls[0] == math.ceil(T / R)                       # λ = 0：每段都取最長
    best = {}                                                 # 暴力解：所有切法中「呼叫 + λ × 過期」最小
    for m in range(math.ceil(T / R), T + 1):
        for ds_ in itertools.product(range(1, R + 1), repeat=m) if m <= 6 else []:
            if sum(ds_) != T:
                continue
            s, e_ = 0, 0
            for d in ds_:
                e_ += int(X[d - 1, s])
                s += d
            for i, lam in enumerate(lams):
                v = m + lam * e_
                best[i] = min(best.get(i, np.inf), v)
    for i, lam in enumerate(lams):
        if i in best:
            assert calls[i] + lam * ex[i] <= best[i] + 1e-9


def test_pccost_helpers():
    """PC 成本對照（pccost.py）：輸入檔頭和 C 的 hdr_t 一樣大；N6 欄用逐幀原始紀錄重算的平均和 n6cost 相同
    （census 比對也相同：p9_report.py 的上一幀臉數改成在片段內位移，2026-12-28 修）。"""
    import struct

    from gate_sim.esl import n6cost, pccost
    assert struct.calcsize("<4s7i10d") == 112          # hdr_t：magic + 7 個 int32 + 10 個 double
    s = pccost.stats([1.0, 2.0, 3.0, 4.0, np.nan])
    assert s["n"] == 4 and s["median"] == 2.5 and s["mean"] == 2.5 and s["q1"] == 1.75
    for ds in ("ami", "vw300"):
        N, U = pccost.n6_items(ds), n6cost.unit_costs(ds)
        for k in ("det", "diff", "statues", "kalman", "orb_track", "orb_key", "vigil_down", "vigil_gate"):
            assert np.mean(N[k]) == pytest.approx(U[k], rel=1e-12)
        for K in (8, 12, 20, 32):
            assert np.mean(N[f"census_sel_{K}"]) == pytest.approx(U["census_sel"][K], rel=1e-12)
            assert np.mean(N[f"census_ver_{K}"]) == pytest.approx(U["census_ver"][K], rel=1e-12)


def test_v3_analyze_run():
    """V3（gate_sim.esl.v3_looks.analyze_run）：看、觸發、呼叫原因、延遲、G1／R 和逐幀暴力解一致；實際呼叫率 = F ÷ mean(G1 + R)。"""
    from gate_sim.esl.lifetime import R, expired_matrix, lifetimes
    from gate_sim.esl.v3_looks import FP, HIT, TIMEOUT, analyze_run

    rng = np.random.default_rng(3)
    T, N, Ne = 400, 12, 9
    for census, m in ((True, 1), (False, 1), (True, 3), (False, 4)):     # m > 1 = V4b 隔幀
        dn = rng.integers(0, 3, T) * (rng.random(T) < 0.7)
        C = np.zeros((R, T, 3), np.int16)
        C[..., 0] = 1
        C[1:, :, 1] = rng.random((R - 1, T)) < 0.08
        E = expired_matrix(C, T)
        L, full = lifetimes(E, T)
        calls, k = [0], 0
        while True:
            if census and dn[k] == 0:
                j = k + Ne
            else:
                hit = [a for a in range(1, N) if a % m == 0 and rng.random() < 0.12]
                j = k + (hit[0] if hit else N)
            if j >= T:
                break
            calls.append(j)
            k = j
        called = np.zeros(T, bool)
        called[calls] = True
        lo, ca, cy, fr = analyze_run(called, dn, E, L, full, C, N, Ne, census, m=m)
        idx = np.array(calls)
        want_looks = []
        for t in range(1, T):
            ks = idx[idx < t].max()
            a = t - ks
            face = dn[ks] > 0
            lim = N if (face or not census) else Ne
            if (face or not census) and not (called[t] and a == lim) and a % m == 0:
                want_looks.append((t, face, a, bool(called[t]), not E[a, ks], a < L[ks]))
        got = list(zip(lo["t"], lo["face"], lo["age"], lo["trig"], lo["usable"], lo["before"]))
        assert [tuple(int(x) for x in g) for g in got] == [tuple(int(x) for x in w) for w in want_looks]
        for i, j in enumerate(idx[1:]):
            ks = idx[i]
            a = j - ks
            lim = N if (dn[ks] > 0 or not census) else Ne
            want = TIMEOUT if a == lim else (FP if a < L[ks] else HIT)
            assert ca["reason"][i] == want
            exp = (L[ks] < a) if want == TIMEOUT else (want == HIT)
            assert ca["delay"][i] == (a - L[ks] if exp else -1)
        nxt = np.append(idx[1:], T)
        good = np.array([not E[t - idx[idx <= t].max(), idx[idx <= t].max()] for t in range(T)])
        for i, (k_, j_) in enumerate(zip(idx, nxt)):
            ages = np.arange(j_ - k_)
            g = good[k_:j_]
            assert cy["G1"][i] == (g & (ages < L[k_])).sum() and cy["R"][i] == (g & (ages >= L[k_])).sum()
        assert fr["good"] == good.sum()
        F = fr["good"] / T
        assert len(idx) / T == pytest.approx(F / ((cy["G1"] + cy["R"]).sum() / len(idx)), rel=1e-12)


def test_v4_helpers():
    """V4（gate_sim.esl.v4_stride）：隔 m 幀的第一次觸發、16×16 差分比例（= DiffMemo.full）、trace(look_every) 的看的幀。"""
    from gate_sim.esl import n6cost
    from gate_sim.esl.v4_stride import BIG, comps_of, diff_frac, first_on_stride
    from gate_sim.methods.common import DiffMemo

    rng = np.random.default_rng(4)
    hit = rng.random((29, 3, 4)) < 0.15
    for m in (1, 2, 3, 5, 15, 30):
        f = first_on_stride(hit, m)
        for i in range(3):
            for j in range(4):
                hs = [h for h in range(29) if (h + 1) % m == 0 and hit[h, i, j]]
                assert f[i, j] == (hs[0] if hs else BIG)
    T = 60
    small = rng.integers(0, 255, (T, 16, 16)).astype(np.float32)
    valid = rng.random((16, 16)) < 0.9
    seq = SimpleNamespace(small=small, diff_valid=valid, cfg={"preprocess": {"diff_box_expand": 0.25}}, T=T)
    dm = DiffMemo(seq)
    FR = diff_frac(small, valid, [15.0, 45.0])
    for ip, pix in enumerate((15.0, 45.0)):
        for k in range(T):
            ref = dm.full(k, k + 1, min(T, k + 30), pix)
            assert np.array_equal(FR[ip, k, : len(ref)], ref) and (FR[ip, k, len(ref):] == -1).all()
    U = n6cost.unit_costs("ami")
    T = 500
    dn = rng.integers(0, 3, T) * (rng.random(T) < 0.8)
    for meth, row in (("census_A", {"N": 20, "Ne": 10, "K": 12}), ("frame_diff_T", {"N": 20})):
        for m in (1, 3, 4):
            calls, k = [0], 0
            while True:
                lim = row["N"] if (meth == "frame_diff_T" or dn[k] > 0) else row["Ne"]
                looks_ok = meth == "frame_diff_T" or dn[k] > 0
                hs = [a for a in range(m, lim, m) if looks_ok and rng.random() < 0.15]
                j = k + (hs[0] if hs else lim)
                if j >= T:
                    break
                calls.append(j)
                k = j
            c = np.zeros(T, bool)
            c[calls] = True
            tr = n6cost.summarize(n6cost.trace(meth, c, dn, row, U, look_every=m))
            if m == 1:
                assert tr == n6cost.summarize(n6cost.trace(meth, c, dn, row, U))
            idx = np.array(calls)
            nb = np.minimum(dn, n6cost.MAXDET)
            looks = ver = n_content = 0
            for t in range(1, T):
                ks = idx[idx < t].max()
                a = t - ks
                lim = row["N"] if (meth == "frame_diff_T" or dn[ks] > 0) else row["Ne"]
                if (meth == "frame_diff_T" or dn[ks] > 0) and a % m == 0 and not (c[t] and a == lim):
                    looks += 1
                    ver += nb[ks]
                    n_content += int(c[t])
            sim = dict(n_calls=len(idx), n_content=n_content, looks=looks, ver_sum=ver, sel_sum=int(nb[idx].sum()))
            mine = comps_of(meth, sim, row.get("K", 0), U)
            for kk, x in mine.items():
                assert tr[kk] == pytest.approx(x, rel=1e-12, abs=1e-9)
