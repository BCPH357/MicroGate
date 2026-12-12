"""n6cost（N6 每幀成本模型）與 paper.fixed_calls 的單元測試：用合成的呼叫序列，不需要資料集。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gate_sim.esl import n6cost
from gate_sim.esl.paper import fixed_calls

U = {"census_ver": {8: 10.0, 12: 15.0, 20: 24.0, 32: 34.0}, "census_sel": {8: 650.0, 12: 700.0, 20: 1000.0, 32: 2000.0},
     "diff": 2000.0, "statues": 2600.0, "kalman": 50.0, "det": 20000.0, "orb_track": 26000.0, "orb_key": 12000.0}


def row(method, **kw):
    base = dict(method=method, N=np.nan, Ne=np.nan, K=np.nan, r=np.nan, d=np.nan, band=np.nan, g=np.nan, pix=np.nan)
    base.update(kw)
    return pd.Series(base)


def test_census_A_costs_by_state():
    # 幀 0 呼叫（1 張臉）→ 幀 1–3 有臉、比對 → 幀 4 census 觸發呼叫（沒臉）→ 幀 5–6 沒臉 → 幀 7 逾時（Ne = 3）
    T = 8
    called = np.zeros(T, bool)
    called[[0, 4, 7]] = True
    dn = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    tr = n6cost.trace("census_A", called, dn, row("census_A", N=30, Ne=3, K=8), U)
    c = tr["comp"]
    assert list(tr["reason"][[0, 4, 7]]) == ["init", "verify", "timeout"]
    assert c["census_verify"].tolist() == [0, 10, 10, 10, 10, 0, 0, 0]       # 幀 4 觸發前也比對了
    assert c["census_select"].tolist() == [650, 0, 0, 0, 0, 0, 0, 0]
    assert c["diff"].sum() == 0 and c["diff_ref"].sum() == 0
    assert c["det"].sum() == 3 * 20000
    assert tr["empty"].tolist() == [False, False, False, False, False, True, True, True]


def test_cdstar_adds_diff_only_in_empty_state():
    T = 8
    called = np.zeros(T, bool)
    called[[0, 4, 7]] = True
    dn = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    a = n6cost.trace("census_A", called, dn, row("census_A", N=30, Ne=3, K=8), U)
    b = n6cost.trace("C+D*", called, dn, row("C+D*", N=30, Ne=3, K=8, g=0.2, pix=45), U)
    extra = b["total"] - a["total"]
    # 幀 4 結果沒臉 → 算差分參考；幀 5、6 沒臉狀態跑差分；幀 7 是逾時（gap = 3 = Ne）→ 不跑差分，結果沒臉 → 算參考
    assert extra.tolist() == [0, 0, 0, 0, 2000, 2000, 2000, 2000]
    assert b["reason"][7] == "timeout"
    # 同一組呼叫序列，C+D* 的成本一定 ≥ census A
    assert (extra >= 0).all()


def test_cdstar_diff_trigger_reuses_thumbnail():
    T = 5
    called = np.array([True, False, True, False, False])
    dn = np.array([0, 0, 0, 0, 0])
    b = n6cost.trace("C+D*", called, dn, row("C+D*", N=30, Ne=30, K=8, g=0.2, pix=45), U)
    assert b["reason"][2] == "diff"
    assert b["comp"]["diff"].tolist() == [0, 2000, 2000, 2000, 2000]
    assert b["comp"]["diff_ref"].tolist() == [2000, 0, 0, 0, 0]               # 幀 2 是差分觸發，沿用縮圖


def test_frame_diff_T_skips_diff_on_timeout():
    T = 7
    called = np.array([True, False, False, True, False, True, False])
    dn = np.ones(T, int)
    tr = n6cost.trace("frame_diff_T", called, dn, row("frame_diff_T", N=3, g=0.1, pix=30), U)
    assert list(tr["reason"][[3, 5]]) == ["timeout", "diff"]
    assert tr["comp"]["diff"].tolist() == [0, 2000, 2000, 0, 2000, 2000, 2000]
    assert tr["comp"]["diff_ref"].tolist() == [2000, 0, 0, 2000, 0, 0, 0]


def test_orb_and_fixed():
    called = np.array([True, False, False, True, False])
    dn = np.array([1, 1, 0, 0, 0])
    o = n6cost.trace("orb_ncc", called, dn, row("orb_ncc", N=30, Ne=30), U)
    assert o["comp"]["orb_track"].tolist() == [0, 26000, 26000, 0, 0]
    assert o["comp"]["orb_key"].tolist() == [12000, 0, 0, 0, 0]
    f = n6cost.trace("fixed_skip_E", called, dn, row("fixed_skip_E", N=3, Ne=30), U)
    assert f["total"].tolist() == [20000, 0, 0, 20000, 0]


def test_fixed_calls():
    dn = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    r = SimpleNamespace(method="fixed_skip_E", N=3, Ne=4)
    assert np.flatnonzero(fixed_calls(r, dn, 10)).tolist() == [0, 3, 6]
    r = SimpleNamespace(method="fixed_skip_E", N=2, Ne=4)
    assert np.flatnonzero(fixed_calls(r, dn, 10)).tolist() == [0, 2, 6]
    r = SimpleNamespace(method="fixed_skip", N=4, Ne=np.nan)
    assert np.flatnonzero(fixed_calls(r, dn, 10)).tolist() == [0, 4, 8]
