"""對照組：every_frame、fixed_skip、frame_diff。"""
from __future__ import annotations

import numpy as np

from .common import DIFF, EMPTY, INIT, TIMEOUT, DiffMemo, SeqData, SimResult, hold_result


def run_every_frame(seq: SeqData) -> SimResult:
    T = seq.T
    called = np.ones(T, bool)
    reason = np.full(T, TIMEOUT, np.int8)
    reason[0] = INIT
    return hold_result(seq, called, reason, np.zeros(T))


def run_fixed_skip(seq: SeqData, N: int) -> SimResult:
    T = seq.T
    called = np.zeros(T, bool)
    called[::N] = True
    reason = np.where(called, TIMEOUT, 0).astype(np.int8)
    reason[0] = INIT
    return hold_result(seq, called, reason, np.zeros(T))


def run_fixed_skip_empty(seq: SeqData, N: int, N_empty: int) -> SimResult:
    """fixed_skip 加上「關鍵幀沒偵測到臉就 N_empty 幀後重跑」（census_gate、kalman、orb_ncc 都有這條規則）。

    用來把「空畫面重試」的效果和 census 比對本身的效果分開。
    """
    T = seq.T
    called = np.zeros(T, bool)
    reason = np.zeros(T, np.int8)
    called[0], reason[0] = True, INIT
    k = 0
    while True:
        step = N_empty if seq.ref_n[k] == 0 else N
        j = k + step
        if j >= T:
            break
        called[j], reason[j] = True, (EMPTY if seq.ref_n[k] == 0 else TIMEOUT)
        k = j
    return hold_result(seq, called, reason, np.zeros(T))


class OracleMemo:
    """oracle 用：S[i, k] = 第 i 幀的參考框沿用到第 i+k 幀的分數（該幀 mean_iou 的定義；兩邊都沒臉算 1）。"""

    def __init__(self, seq: SeqData, keep_iou: float, hit_iou: float, max_hold: int):
        from ..metrics import _frame_match

        T = seq.T
        L = int(min(max_hold, T))
        S = np.ones((T, L), np.float32)
        for k in range(1, L):
            a_pad, a_n = seq.ref_pad[: T - k], seq.ref_n[: T - k]
            b_pad, b_n = seq.ref_pad[k:], seq.ref_n[k:]
            s_, _ = _frame_match(a_pad, a_n, b_pad, b_n, keep_iou, hit_iou)
            den = np.maximum(a_n, b_n)
            S[: T - k, k] = np.where(den > 0, s_ / np.maximum(den, 1), 1.0)
        self.T, self.L = T, L
        # C[i, m] = 沿用第 i 幀的框、涵蓋 i..i+m-1 共 m 幀的損失總和（1 - 分數）
        self.C = np.concatenate([np.zeros((T, 1), np.float64), np.cumsum(1.0 - S.astype(np.float64), 1)], 1)


def run_oracle(seq: SeqData, memo: OracleMemo, lam: float) -> SimResult:
    """上限參考（不是可實作的方法）：偷看參考答案，用動態規劃挑關鍵幀，
    最小化「沿用框的逐幀損失總和（1 - 該幀分數）+ lam × 呼叫次數」。

    對「非關鍵幀沿用上一次偵測框」的所有方法（fixed_skip、frame_diff、census_gate…）來說，
    在同樣呼叫次數下，沒有任何觸發規則的總損失能低於它（每次最長沿用 memo.L 幀）。
    """
    T, L, C = memo.T, memo.L, memo.C
    INF = np.inf
    f = np.full(T + 1, INF)
    arg = np.full(T + 1, -1, np.int64)
    f[0] = lam
    for j in range(1, T + 1):
        lo = max(0, j - L)
        i = np.arange(lo, j)
        cost = f[lo:j] + C[i, j - i] + (lam if j < T else 0.0)
        b = int(np.argmin(cost))
        f[j], arg[j] = cost[b], lo + b
    called = np.zeros(T, bool)
    j = T
    while j > 0:
        i = int(arg[j])
        called[i] = True
        j = i
    reason = np.where(called, TIMEOUT, 0).astype(np.int8)
    reason[0] = INIT
    return hold_result(seq, called, reason, np.zeros(T))


def run_frame_diff(seq: SeqData, memo: DiffMemo, g: float, pix: float, chunk: int = 256) -> SimResult:
    """整張畫面降採樣後，和上一次偵測當下比，變化比例 > g 才跑（沒有最長間隔）。"""
    T = seq.T
    called = np.zeros(T, bool)
    reason = np.zeros(T, np.int8)
    vb = np.zeros(T)
    called[0], reason[0] = True, INIT
    k = 0
    while True:
        j = None
        a = k + 1
        while a < T:
            b = min(a + chunk, T)
            fr = memo.full(k, a, b, pix)
            hit = np.flatnonzero(fr > g)
            if len(hit):
                j = a + int(hit[0])
                break
            a = b
        last = j if j is not None else T - 1
        vb[k + 1 : last + 1] = seq.small_bytes
        if j is None:
            break
        called[j], reason[j] = True, DIFF
        k = j
    return hold_result(seq, called, reason, vb)
