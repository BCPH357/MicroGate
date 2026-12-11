import math

import numpy as np
import pytest

from gate_sim.boxes import iou_matrix, nms, pad_boxes
from gate_sim.census import band_mask, census_codes, hamming, select_points
from gate_sim.methods.common import SeqData, hold_result, INIT, TIMEOUT
from gate_sim.metrics import compute_metrics, ref_new_face_events
from gate_sim.methods.simple import run_every_frame, run_fixed_skip
from gate_sim.video_io import read_raw_frame, subsample_indices

MCFG = {"match_iou": 0.3, "hit_iou": 0.5, "false_trigger_iou": 0.9}


def test_census_code_bits():
    g = np.zeros((5, 5), np.uint8)
    g[0, 0] = 10          # 第一個鄰點 (dy=-2,dx=-2) 比中心亮 -> bit0
    g[4, 4] = 10          # 最後一個鄰點 (2,2) -> bit23
    g[2, 3] = 0           # 等於中心 -> 0
    c = census_codes(g, np.array([2]), np.array([2]))
    assert c[0] == (1 << 0) | (1 << 23)


def test_census_stack_matches_single_and_hamming():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 255, (3, 20, 20), dtype=np.uint8)
    ys, xs = np.array([5, 10]), np.array([7, 12])
    stack = census_codes(g, ys, xs)
    for i in range(3):
        assert np.array_equal(stack[i], census_codes(g[i], ys, xs))
    assert hamming(stack[0], stack[0]).max() == 0
    inv = census_codes(255 - g[0], ys, xs)
    # 反相後 >、< 對調（相等的鄰點兩邊都是 0），距離應很大
    assert hamming(stack[0], inv).min() >= 20


def test_band_mask_and_points_min_dist():
    m = band_mask(64, 64, (20, 20, 40, 40), band=2)
    assert m[20, 30] and m[18, 30] and m[22, 30]
    assert not m[17, 30] and not m[23, 30] and not m[30, 30]
    rng = np.random.default_rng(1)
    g = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    ys, xs = select_points(g, (20, 20, 40, 40), 32, 2, 4)
    assert len(ys) > 0 and m[ys, xs].all()
    d = np.sqrt((ys[:, None] - ys[None]) ** 2 + (xs[:, None] - xs[None]) ** 2)
    assert (d[~np.eye(len(ys), dtype=bool)] >= 4).all()
    ys8, xs8 = select_points(g, (20, 20, 40, 40), 8, 2, 4)
    assert np.array_equal(ys8, ys[:8]) and np.array_equal(xs8, xs[:8])   # 前綴一致


def test_iou_and_nms():
    a = np.array([[0, 0, 2, 2]], float)
    b = np.array([[1, 1, 3, 3], [0, 0, 2, 2]], float)
    assert np.allclose(iou_matrix(a, b), [[1 / 7, 1.0]])
    keep = nms(np.array([[0, 0, 2, 2], [0, 0, 2, 2.1], [5, 5, 6, 6]], float), np.array([0.9, 0.8, 0.7]), 0.5, 10)
    assert list(keep) == [0, 2]


def _toy_seq(ref_list):
    T = len(ref_list)
    pad, n = pad_boxes([np.asarray(b, np.float32).reshape(-1, 4) for b in ref_list])
    return SeqData("toy", "v", "orig", 30, np.arange(T), np.zeros((T, 16, 16), np.uint8),
                   [np.asarray(b, np.float32).reshape(-1, 4) for b in ref_list], pad, n,
                   np.zeros((T, 2, 2), np.float32), np.ones((2, 2), bool), 49152, {})


def test_every_frame_metrics_perfect():
    rng = np.random.default_rng(2)
    refs = []
    for t in range(50):
        if t in (10, 11):
            refs.append(np.zeros((0, 4)))
        elif t > 30:
            refs.append(np.array([[0.1, 0.1, 0.3, 0.3], [0.6 + 0.001 * t, 0.5, 0.8, 0.7]]))
        else:
            refs.append(np.array([[0.1, 0.1, 0.3, 0.3]]) + rng.normal(0, 0.002, (1, 4)))
    seq = _toy_seq(refs)
    ev = ref_new_face_events(seq, 0.5)
    m = compute_metrics(seq, run_every_frame(seq), ev, MCFG)
    assert m["call_rate"] == 1 and math.isclose(m["mean_iou"], 1.0) and m["miss_rate"] == 0
    assert m["n_new_faces"] == 2 and m["new_face_latency_max"] == 0   # t=12 重新出現、t=31 第二張臉


def test_fixed_skip_hold_and_latency():
    refs = [np.zeros((0, 4))] * 5 + [np.array([[0.1, 0.1, 0.3, 0.3]])] * 25
    seq = _toy_seq(refs)
    ev = ref_new_face_events(seq, 0.5)
    m = compute_metrics(seq, run_fixed_skip(seq, 10), ev, MCFG)
    # 第 5 幀出現，第 10 幀才偵測到 -> 延遲 5；第 5~9 幀漏掉 5 張臉
    assert m["new_face_latency_mean"] == 5 and m["n_missed"] == 5
    assert math.isclose(m["call_rate"], 3 / 30)
    # 第 10 幀是必要的重跑（沿用 0 張 vs 1 張），第 20 幀是沒必要的
    assert m["n_retriggers"] == 2 and m["n_false_triggers"] == 1


def test_subsample_and_raw(tmp_path):
    idx, fps = subsample_indices(300, 30.0, 10)
    assert fps == 10 and len(idx) == 100 and idx[1] == 3
    idx, fps = subsample_indices(240, 24.0, 15)
    assert fps == 15 and len(idx) == 150 and np.all(np.diff(idx) >= 1)
    idx, fps = subsample_indices(100, 10.0, 15)
    assert fps == 10 and len(idx) == 100
    img = np.array([[0xF800, 0x07E0, 0x001F]], "<u2")
    f = tmp_path / "a.raw"
    img.tofile(f)
    rgb = read_raw_frame(f, {"width": 3, "height": 1, "format": "rgb565"})
    assert rgb[0, 0].tolist() == [255, 0, 0] and rgb[0, 1].tolist() == [0, 255, 0] and rgb[0, 2].tolist() == [0, 0, 255]


def test_oracle_dp_optimal_keyframes():
    from gate_sim.methods.simple import OracleMemo, run_oracle

    # 0~9 不動；10 起框右移（和原框 IoU ≈ 0.33）；20~24 沒臉；25 起回到原位
    a = np.array([[0.1, 0.1, 0.3, 0.3]])
    b = a + np.array([[0.1, 0, 0.1, 0]])
    refs = [a] * 10 + [b] * 10 + [np.zeros((0, 4))] * 5 + [a] * 5
    seq = _toy_seq(refs)
    memo = OracleMemo(seq, 0.3, 0.5, 600)
    # 呼叫很便宜：每次內容改變都重跑，mean_iou = 1
    res = run_oracle(seq, memo, 0.1)
    assert np.flatnonzero(res.called).tolist() == [0, 10, 20, 25]
    m = compute_metrics(seq, res, ref_new_face_events(seq, 0.5), MCFG)
    assert math.isclose(m["mean_iou"], 1.0)
    # 呼叫很貴：只跑第 0 幀
    assert np.flatnonzero(run_oracle(seq, memo, 1000).called).tolist() == [0]
    # 和窮舉比（最多再加 3 個關鍵幀）：DP 的總成本要等於窮舉的最小值
    import itertools

    C = memo.C

    def cost(keys, lam):
        ks = list(keys) + [30]
        return sum(C[ks[i], ks[i + 1] - ks[i]] for i in range(len(ks) - 1)) + lam * len(keys)

    for lam in (0.5, 1.5, 3.0, 5.0, 8.0):
        k = np.flatnonzero(run_oracle(seq, memo, lam).called).tolist()
        brute = min(cost((0,) + c, lam) for r in range(4) for c in itertools.combinations(range(1, 30), r))
        assert len(k) <= 4 and math.isclose(cost(k, lam), brute, abs_tol=1e-9), (lam, k)


def test_first_run_persist():
    from gate_sim.methods.census_gate import _first_run

    h = np.array([0, 1, 0, 1, 1, 0, 1, 1, 1], bool)
    assert _first_run(h, 1) == 1 and _first_run(h, 2) == 4 and _first_run(h, 3) == 8 and _first_run(h, 4) is None


def test_fixed_skip_empty_retry():
    from gate_sim.methods.simple import run_fixed_skip_empty

    refs = [np.zeros((0, 4))] * 7 + [np.array([[0.1, 0.1, 0.3, 0.3]])] * 30
    seq = _toy_seq(refs)
    c = np.flatnonzero(run_fixed_skip_empty(seq, 10, 5).called).tolist()
    assert c == [0, 5, 10, 20, 30]     # 0、5 沒臉 → 每 5 幀重試；10 有臉 → 之後每 10 幀


def test_census_gate_component_switches():
    """拆解實驗的開關：census 關 + 框外差分關 + 沒臉輪詢 = fixed_skip_E；預設值 = 原本的變體 A / B。"""
    from gate_sim.methods.census_gate import CensusMemo, run_census_gate
    from gate_sim.methods.common import DiffMemo
    from gate_sim.methods.simple import run_fixed_skip_empty

    rng = np.random.default_rng(5)
    T = 120
    refs = ([np.zeros((0, 4))] * 13 + [np.array([[0.3, 0.3, 0.6, 0.6]])] * 50 + [np.zeros((0, 4))] * 20
            + [np.array([[0.2, 0.2, 0.5, 0.5]])] * 37)
    seq = _toy_seq(refs)
    seq.gray = rng.integers(0, 255, (T, 32, 32), dtype=np.uint8)
    seq.gray[40:] = seq.gray[40]                     # 後段畫面靜止，讓差分有觸發也有不觸發
    seq.small = rng.normal(100, 40, (T, 4, 4)).astype(np.float32)
    seq.small[40:] = seq.small[40]
    seq.diff_valid = np.ones((4, 4), bool)
    seq.cfg = {"preprocess": {"diff_box_expand": 0.25}}
    cm, dm = CensusMemo(seq, 2, 2.0, 8, 59), DiffMemo(seq)
    for N in (4, 10, 30):
        ko = run_census_gate(seq, None, dm, 8, 0.5, 4, N, 5, "A", use_census=False, outside=False, empty="poll")
        assert np.array_equal(ko.called, run_fixed_skip_empty(seq, N, 5).called)
    a0 = run_census_gate(seq, cm, dm, 8, 0.5, 4, 30, 5, "A")
    a1 = run_census_gate(seq, cm, dm, 8, 0.5, 4, 30, 5, "A", 0.05, 15.0, outside=False, empty="poll")
    b0 = run_census_gate(seq, cm, dm, 8, 0.5, 4, 30, 5, "B", 0.05, 15.0)
    b1 = run_census_gate(seq, cm, dm, 8, 0.5, 4, 30, 5, "A", 0.05, 15.0, outside=True, empty="diff")
    assert np.array_equal(a0.called, a1.called) and np.array_equal(b0.called, b1.called)
    assert not np.array_equal(a0.called, b0.called)
    # census 關、只留沒臉時的全畫面差分：有臉的段落只會在 N 逾時重跑
    d = run_census_gate(seq, None, dm, 8, 0.5, 4, 10, 5, "B", 0.05, 15.0, use_census=False, outside=False)
    c = np.flatnonzero(d.called)
    after_face = [(k, j) for k, j in zip(c[:-1], c[1:]) if seq.ref_n[k] > 0]
    assert after_face and all(j - k == 10 and d.reason[j] == TIMEOUT for k, j in after_face)
    assert any(d.reason[j] != TIMEOUT for k, j in zip(c[:-1], c[1:]) if seq.ref_n[k] == 0)


def test_census_gate_empty_timeout():
    """沒臉時的獨立逾時：差分不觸發時，沒臉狀態每 empty_timeout 幀重跑一次；None = 共用 N。"""
    from gate_sim.methods.common import DiffMemo
    from gate_sim.methods.census_gate import run_census_gate

    seq = _toy_seq([np.zeros((0, 4))] * 100)
    seq.cfg = {"preprocess": {"diff_box_expand": 0.25}}
    dm = DiffMemo(seq)
    kw = dict(use_census=False, outside=False, empty="diff")
    c = np.flatnonzero(run_census_gate(seq, None, dm, 0, 0.5, 0, 10, 5, "A", 1.0, 15.0, empty_timeout=40, **kw).called)
    assert c.tolist() == [0, 40, 80]
    c = np.flatnonzero(run_census_gate(seq, None, dm, 0, 0.5, 0, 10, 5, "A", 1.0, 15.0, **kw).called)
    assert c.tolist() == list(range(0, 100, 10))
