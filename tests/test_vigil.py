"""VIGIL 對照方法（gate_sim/esl/vigil.py、n6/gates/vigil_gate.c、n6cost 的 vigil 成本）。

  .venv/Scripts/python.exe -m pytest tests/test_vigil.py -q
C 對照需要先編 DLL：bash n6/host/build.sh。
"""
from __future__ import annotations

import ctypes as C

import numpy as np
import pytest

from gate_sim.config import PROJECT_ROOT
from gate_sim.esl import n6cost
from gate_sim.esl.vigil import block4, gate_inputs, sim_calls

DLL = PROJECT_ROOT / "n6" / "host" / "build" / "gates_rgb.dll"


def ref_calls(z, w_age, L, K, Amax):
    """原文 Algorithm 2（λ = 1）的逐幀寫法。"""
    T = len(z)
    c = np.zeros(T, bool)
    c[0] = True
    t0 = 0
    for t in range(1, T):
        a = min((t - t0) / K, 1.0)
        if t - t0 >= Amax or z[t] + w_age * a >= L:
            c[t] = True
            t0 = t
    return c


@pytest.mark.parametrize("K,Amax", [(10, 4), (30, 30)])
def test_sim_calls_matches_algorithm2(K, Amax):
    rng = np.random.default_rng(K)
    z = rng.normal(0, 1, 3000)
    Ls = np.array([-np.inf, -1.0, 0.0, 0.7, 1.5, 3.0, np.inf])
    got = sim_calls(z, 0.8, Ls, K, Amax)
    for i, L in enumerate(Ls):
        exp = ref_calls(z, 0.8, L, K, Amax)
        assert (got[i] == exp).all(), L
        gaps = np.diff(np.flatnonzero(got[i])) - 1
        assert gaps.max() <= Amax - 1


def test_block4_and_inputs():
    rng = np.random.default_rng(1)
    lb = rng.integers(0, 256, (320, 320, 3), dtype=np.uint8)
    s = block4(lb)
    exp = (lb.reshape(80, 4, 80, 4, 3).astype(np.int64).sum((1, 3)) + 8) // 16
    assert (s == exp).all()
    a = rng.integers(0, 256, (5, 80, 80, 3), dtype=np.uint8)
    x = gate_inputs(a, 0, 5)
    assert x.shape == (5, 6, 80, 80)
    assert (x[0, 3:] == 0).all()                                  # 第 0 幀沒有前一幀，差 = 0
    assert (x[3, :3] == a[3].transpose(2, 0, 1)).all()
    assert (x[3, 3:] == np.abs(a[3].astype(int) - a[2].astype(int)).transpose(2, 0, 1)).all()
    y = gate_inputs(a, 2, 5)
    assert (y == x[2:]).all()


def test_c_down80_pack_match_python():
    if not DLL.exists():
        pytest.skip("先跑 bash n6/host/build.sh")
    lib = C.CDLL(str(DLL))
    rng = np.random.default_rng(2)
    for _ in range(5):
        lb = rng.integers(0, 256, (320, 320, 3), dtype=np.uint8)
        out = np.zeros((80, 80, 3), np.uint8)
        lib.host_vigil_down80(lb.ctypes.data_as(C.c_void_p), out.ctypes.data_as(C.c_void_p))
        assert (out == block4(lb)).all()
        prev = rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)
        pk = np.zeros((80, 80, 6), np.uint8)
        lib.host_vigil_pack(out.ctypes.data_as(C.c_void_p), prev.ctypes.data_as(C.c_void_p), pk.ctypes.data_as(C.c_void_p))
        x = gate_inputs(np.stack([prev, out]), 0, 2)[1]
        assert (pk.transpose(2, 0, 1) == x).all()


def test_n6cost_vigil_trace():
    U = {"det": 100.0, "vigil_down": 10.0, "vigil_gate": 3.0, "census_ver": {}, "census_sel": {}, "diff": 0, "statues": 0, "kalman": 0,
         "orb_track": 0, "orb_key": 0}
    T, Amax = 20, 4
    called = np.zeros(T, bool)
    called[[0, 4, 5, 9, 13, 17]] = True               # 4、9、13、17 = A_max 強制；5 = 閘門觸發
    tr = n6cost.trace("vigil", called, np.ones(T, int), {"N": Amax}, U)
    assert (tr["comp"]["vigil_down"] == 10.0).all()
    gate = tr["comp"]["vigil_gate"] > 0
    forced = np.zeros(T, bool)
    forced[[4, 9, 13, 17]] = True
    assert not gate[0] and not gate[forced].any() and gate[~forced & (np.arange(T) > 0)].all()
    assert list(tr["reason"][[4, 5, 9]]) == ["timeout", "vigil", "timeout"]
    assert tr["total"].sum() == 6 * 100 + T * 10 + int(gate.sum()) * 3
