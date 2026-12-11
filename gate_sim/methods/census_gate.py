"""本方法：框邊緣少數點的 census 比對，決定要不要重跑偵測。

流程（每支影片、每個 fps）：
  關鍵幀 k：用 k 的偵測框建模板（帶狀區域挑梯度最大的點，算 5x5 census）。
  之後每幀：同座標重算 census，與「關鍵幀當下」的模板比 Hamming 距離，> d 的點算失效。
  重跑條件：任一張臉失效點數 >= M=ceil(r*K_eff)；或已過 N 幀；
            變體 B 另加：框外粗略差分比例 > g。
  沒有臉時：變體 A 每 N_empty 幀跑一次；變體 B 改用全畫面粗略差分（> g）觸發，並保留 N 的上限。
  粗略差分：降採樣格子灰階差 > pix 算有變化，變化格子比例 > g 觸發。

為了讓參數掃描快：模板點與 Hamming 距離只跟（關鍵幀, band）有關，
用 CensusMemo 依關鍵幀快取，一次算 k_max 個點、往後 lookahead 幀；不同 K 取前綴。
"""
from __future__ import annotations

import math

import numpy as np

from ..census import BYTES_PER_POINT, census_codes, gradient_mag, hamming, select_points
from .common import DIFF, EMPTY, INIT, TIMEOUT, VERIFY, DiffMemo, SeqData, SimResult, hold_result


class CensusMemo:
    def __init__(self, seq: SeqData, band: int, min_dist: float, k_max: int, lookahead: int):
        self.seq = seq
        self.band = band
        self.min_dist = min_dist
        self.k_max = k_max
        self.lookahead = lookahead
        self._pts: dict = {}
        self._ham: dict = {}

    def points(self, k: int):
        p = self._pts.get(k)
        if p is None:
            g = self.seq.gray[k]
            grad = gradient_mag(g)
            p = [select_points(g, self.seq.to_px(b), self.k_max, self.band, self.min_dist, grad) for b in self.seq.ref_list[k]]
            self._pts[k] = p
        return p

    def ham(self, k: int):
        """每張臉一個 [L, K_f] uint8：幀 k+1..k+L 相對關鍵幀 k 的 Hamming 距離。"""
        h = self._ham.get(k)
        if h is None:
            L = max(0, min(self.lookahead, self.seq.T - 1 - k))
            h = []
            for ys, xs in self.points(k):
                if len(ys) == 0 or L == 0:
                    h.append(np.zeros((L, len(ys)), np.uint8))
                    continue
                tmpl = census_codes(self.seq.gray[k], ys, xs)
                cur = census_codes(self.seq.gray[k + 1 : k + 1 + L], ys, xs)
                h.append(hamming(cur, tmpl[None]))
            self._ham[k] = h
        return h


def _first_run(hit: np.ndarray, c: int) -> int | None:
    """hit 中第一次「連續 c 個 True」結束的位置；沒有回傳 None。"""
    if c <= 1:
        idx = np.flatnonzero(hit)
        return int(idx[0]) if len(idx) else None
    if len(hit) < c:
        return None
    cs = np.concatenate([[0], np.cumsum(hit.astype(np.int64))])
    win = cs[c:] - cs[:-c]                 # win[i] = hit[i..i+c-1] 的 True 數
    idx = np.flatnonzero(win == c)
    return int(idx[0]) + c - 1 if len(idx) else None


def run_census_gate(seq: SeqData, cmemo: CensusMemo | None, dmemo: DiffMemo, K: int, r: float, d: int, N: int,
                    N_empty: int, variant: str = "A", g: float | None = None, pix: float | None = None,
                    trace: bool = False, persist: int = 1, use_census: bool = True, outside: bool | None = None,
                    empty: str | None = None, empty_timeout: int | None = None) -> SimResult:
    """persist：失效點數 >= M 要連續 persist 幀才觸發（1 = 原本的規格；>1 是消融實驗用的去抖動）。

    元件開關（拆解實驗用；預設值 = 原本的變體 A / B，行為不變）：
      use_census  框邊 census 比對（False = 有臉時只靠框外差分與 N 逾時）
      outside     框外粗略差分；None = 依 variant（B 開、A 關）
      empty       沒臉時的規則："poll" = 每 N_empty 幀重跑、"diff" = 全畫面粗略差分 + N 上限；None = 依 variant
      empty_timeout  "diff" 時沒臉狀態的逾時上限；None = 和有臉時共用 N（原本的規格）
    """
    outside = (variant == "B") if outside is None else bool(outside)
    empty = ("poll" if variant == "A" else "diff") if empty is None else empty
    T = seq.T
    called = np.zeros(T, bool)
    reason = np.zeros(T, np.int8)
    vb = np.zeros(T)
    called[0], reason[0] = True, INIT
    tr_fails = [] if trace else None
    k = 0
    while True:
        nf = int(seq.ref_n[k])
        trig, trig_reason = T, 0
        per_frame_bytes = 0.0
        if nf == 0:
            if empty == "poll":
                end, end_reason = min(k + N_empty, T), EMPTY
            else:
                end, end_reason = min(k + (N if empty_timeout is None else int(empty_timeout)), T), TIMEOUT
                a = k + 1
                while a < end:                     # 分段算，觸發就停（逾時很長時省計算；結果與一次算完相同）
                    b = min(a + 64, end)
                    hit = np.flatnonzero(dmemo.full(k, a, b, pix) > g)
                    if len(hit):
                        trig, trig_reason = a + int(hit[0]), DIFF
                        break
                    a = b
                per_frame_bytes += seq.small_bytes
        else:
            end, end_reason = min(k + N, T), TIMEOUT
            L = end - (k + 1)
            pts = cmemo.points(k) if use_census else []
            hams = cmemo.ham(k) if use_census else []
            for (ys, xs), hm in zip(pts, hams):
                ke = min(K, len(ys))
                if ke == 0:
                    continue  # 框太小/貼邊挑不到點：只能靠 N 逾時
                M = math.ceil(r * ke)
                fails = (hm[:L, :ke] > d).sum(1)
                if trace:
                    tr_fails.append((k, fails.copy(), M))
                h0 = _first_run(fails >= M, int(persist))
                if h0 is not None and k + 1 + h0 < trig:
                    trig, trig_reason = k + 1 + h0, VERIFY
                per_frame_bytes += ke * BYTES_PER_POINT
            if outside:
                fr = dmemo.outside(k, L, pix)
                hit = np.flatnonzero(fr > g)
                if len(hit) and k + 1 + int(hit[0]) < trig:
                    trig, trig_reason = k + 1 + int(hit[0]), DIFF
                per_frame_bytes += seq.small_bytes
        if trig < end:
            j, jr, last_verified = trig, trig_reason, trig
        else:
            j, jr, last_verified = end, end_reason, end - 1
        if per_frame_bytes:
            vb[k + 1 : min(last_verified, T - 1) + 1] += per_frame_bytes
        if j >= T:
            break
        called[j], reason[j] = True, jr
        k = j
    res = hold_result(seq, called, reason, vb)
    if trace:
        res.extra["fails"] = tr_fails
    return res
