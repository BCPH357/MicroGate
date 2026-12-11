"""ESL 的快速模擬：先把每個可能的關鍵幀 k 會用到的東西查表，再讓所有設定同步沿著呼叫幀跳。

查表（只跟影片有關，和設定無關）：
  Hc[band, k, K, r, d]  有臉關鍵幀 k 之後第一次 census 觸發的偏移 h（觸發幀 = k+1+h），看 Lmax-1 幀內；沒有 = BIG
  Ho[k, pix, g]          有臉關鍵幀 k 之後框外差分比例第一次 > g 的偏移
  He[k, pix, g]          沒臉關鍵幀 k 之後全畫面差分比例第一次 > g 的偏移，看 max(Ne)-1 幀內
  D[k, m]                有臉關鍵幀 k 的框沿用到 k..k+m-1 的計數總和（m ≤ Lmax = 最大 N）
  E[t]                   輸出為空的逐幀計數累積和（沒臉關鍵幀沿用的就是「沒有框」，和 k 無關）

方法（和 gate_sim.methods 的原始實作逐幀相同，tests/test_esl.py 驗證）：
  fixed_skip(N)               每 N 幀
  fixed_skip_E(N, Ne)         有臉每 N 幀、沒臉每 Ne 幀
  frame_diff(g, pix)          和上一次偵測當下比，16×16 變化格子比例 > g（沒有逾時）
  statues(pix, area)          160×160 前後幀差 > pix 的 4 連通最大區域 > area（每幀更新前一幀，沒有逾時）
  frame_diff_T / statues_T    同上，加逾時：距上一次呼叫滿 N 幀還沒觸發就強制呼叫
  D*(N, Ne, g, pix)           有臉每 N 幀；沒臉時全畫面差分 > g 或滿 Ne 幀
  O+D*(N, Ne, g, pix)         D* 再加有臉時框外差分 > g
  census A(K,r,d,band,N,Ne)   有臉：census 失效點 ≥ ceil(r·K_eff) 或滿 N；沒臉：每 Ne 幀
  C+D*(…, Ne, g, pix)         有臉 census；沒臉全畫面差分或滿 Ne
  B = C+O+D*(…)               C+D* 再加有臉時框外差分（g、pix 和沒臉差分共用，和原本的變體 B 相同）
  census v2                   C+D* + 退回機制（見 v2_calls）
"""
from __future__ import annotations

import math

import numpy as np

from ..methods.census_gate import CensusMemo
from ..methods.common import DIFF, EMPTY, TIMEOUT, VERIFY, DiffMemo
from .evaluate import NF, frame_counts

STATUES, FALLBACK = 6, 7
CONTENT = (VERIFY, DIFF, STATUES)
BIG = 32767


class Engine:
    def __init__(self, video, cfg, refs: dict, wmin: float, hit=0.5, keep=0.3, ign_iou=0.5, gate_tables=True):
        self.v = video
        self.seq = video.seq
        self.T = video.T
        self.dn = np.asarray(self.seq.ref_n, np.int64)
        self.dp = self.seq.ref_pad
        self.refs = refs
        self.F = NF * len(refs)
        self.ev = dict(wmin=wmin, hit=hit, keep=keep, ign_iou=ign_iou)
        m = cfg["methods"]
        cg, dfm = m["census_gate"], m["diff_family"]
        self.Ks = [int(x) for x in cg["K"]]
        self.rs = [float(x) for x in cg["r"]]
        self.ds = [int(x) for x in cg["d"]]
        self.bands = [int(x) for x in cg["band"]]
        self.pixes = sorted({float(x) for x in cg["pix"]} | {float(x) for x in dfm["pix"]})
        self.gs = sorted({float(x) for x in cg["g"]} | {float(x) for x in dfm["g"]})
        Ns = [int(x) for x in cg["N"]] + [int(x) for x in dfm["N"]] + [int(x) for x in m["fixed_skip"]["N"]] \
            + [int(x) for x in m["fixed_skip_E"]["N"]]
        self.Lmax = max(Ns)
        self.NeMax = max(max(int(x) for x in cg["Ne"]), max(int(x) for x in dfm["Ne"]),
                         max(int(x) for x in m["fixed_skip_E"]["Ne"]))
        self.min_dist = float(cg["min_dist"])
        self.dm = DiffMemo(self.seq)
        self.gate_tables = gate_tables          # False：只建計數表（D、E），給 frame_diff / statues 類用
        self._build()

    # ---------- 查表 ----------
    def _build(self):
        T, L1 = self.T, self.Lmax - 1
        face = np.flatnonzero(self.dn > 0)
        empty = np.flatnonzero(self.dn == 0)
        nK, nr, nd = len(self.Ks), len(self.rs), len(self.ds)
        self.Hc = np.full((len(self.bands), T if self.gate_tables else 0, nK, nr, nd), BIG, np.int16)
        ds_arr = np.array(self.ds)
        for ib, band in enumerate(self.bands if self.gate_tables else []):
            cm = CensusMemo(self.seq, band, self.min_dist, max(self.Ks), L1)
            for k in face:
                H = self.Hc[ib, k]
                for (ys, xs), hm in zip(cm.points(k), cm.ham(k)):
                    P = len(ys)
                    if P == 0 or hm.shape[0] == 0:
                        continue
                    cs = np.cumsum(hm[:, :, None] > ds_arr[None, None, :], axis=1, dtype=np.int16)   # [L,P,nd]
                    for iK, K in enumerate(self.Ks):
                        ke = min(K, P)
                        fails = cs[:, ke - 1, :]                                                     # [L,nd]
                        M = np.array([math.ceil(r * ke) for r in self.rs])
                        hit = fails[:, None, :] >= M[None, :, None]                                 # [L,nr,nd]
                        first = np.where(hit.any(0), hit.argmax(0), BIG)
                        np.minimum(H[iK], first, out=H[iK])
                cm._pts.pop(k, None)
                cm._ham.pop(k, None)
        npix, ng = len(self.pixes), len(self.gs)
        garr = np.array(self.gs)
        self.Ho = np.full((T, npix, ng), BIG, np.int16)
        self.He = np.full((T, npix, ng), BIG, np.int16)
        for k in (face if self.gate_tables else []):
            L = min(L1, T - 1 - k)
            if L <= 0:
                continue
            mask = self.dm.outside_mask(k)
            for ip, pix in enumerate(self.pixes):
                self.Ho[k, ip] = _first_gt(self.dm._frac(k, k + 1, k + 1 + L, mask, pix), garr)
        for k in (empty if self.gate_tables else []):
            L = min(self.NeMax - 1, T - 1 - k)
            if L <= 0:
                continue
            for ip, pix in enumerate(self.pixes):
                self.He[k, ip] = _first_gt(self.dm.full(k, k + 1, k + 1 + L, pix), garr)
        # 計數表
        F = self.F
        self.D = np.zeros((T, self.Lmax + 1, F), np.float32)
        B = max(1, 4096 // self.Lmax)
        ar = np.arange(self.Lmax)
        for i in range(0, len(face), B):
            ks = face[i: i + B]
            idx = (ks[:, None] + ar[None, :]).ravel()
            ok = idx < T
            fl_k = np.repeat(ks, self.Lmax)[ok]
            cnt = self._counts(self.dp[fl_k], self.dn[fl_k], idx[ok])
            full = np.zeros((len(ks) * self.Lmax, F))
            full[ok] = cnt
            self.D[ks, 1:] = np.cumsum(full.reshape(len(ks), self.Lmax, F), axis=1)
        e = self._counts(np.zeros((T, 1, 4)), np.zeros(T, np.int64), np.arange(T))
        self.E = np.concatenate([np.zeros((1, F)), np.cumsum(e, 0)])

    def _counts(self, O, On, idx):
        return np.concatenate([frame_counts(O, On, r, idx, **self.ev) for r in self.refs.values()], 1)

    # ---------- 給定呼叫幀 → 計數 ----------
    def eval_calls(self, calls, reasons=None):
        """回傳 (計數 [F], n_calls, max_gap, n_content)。"""
        T = self.T
        ks = np.asarray(calls, np.int64)
        js = np.append(ks[1:], T)
        seg = js - ks
        face = self.dn[ks] > 0
        short = face & (seg <= self.Lmax)
        acc = self.D[ks[short], seg[short]].sum(0, dtype=np.float64)
        emp = ~face
        acc += (self.E[js[emp]] - self.E[ks[emp]]).sum(0)
        for k, j in zip(ks[face & ~short], js[face & ~short]):
            for a in range(k, j, 4096):
                b = min(j, a + 4096)
                acc += self._counts(np.broadcast_to(self.dp[k], (b - a,) + self.dp.shape[1:]),
                                    np.full(b - a, self.dn[k]), np.arange(a, b)).sum(0)
        n_content = 0 if reasons is None else int(np.isin(np.asarray(reasons)[1:], CONTENT).sum())
        return acc, len(ks), int((seg - 1).max()), n_content

    # ---------- 同步模擬（fixed / fixed_E / D* / O+D* / census A / C+D* / B） ----------
    def simulate(self, N, Ne, cen, band_i, iK, ir, idd, outside, emp_diff, pix_i, g_i):
        """所有輸入是長度 C 的陣列（cen / outside / emp_diff 為 bool）。回傳 (acc [C,F], n_calls, max_gap, n_content)。"""
        T, dn = self.T, self.dn
        C = len(N)
        N, Ne = np.asarray(N, np.int64), np.asarray(Ne, np.int64)
        k = np.zeros(C, np.int64)
        acc = np.zeros((C, self.F))
        n_calls = np.ones(C, np.int64)
        n_content = np.zeros(C, np.int64)
        max_gap = np.zeros(C, np.int64)
        act = np.arange(C)
        while act.size:
            kk = k[act]
            face = dn[kk] > 0
            end = np.minimum(np.where(face, kk + N[act], kk + Ne[act]), T)
            L = end - kk - 1
            trig = np.full(act.size, BIG, np.int64)
            c = face & cen[act]
            if c.any():
                a = act[c]
                h = self.Hc[band_i[a], kk[c], iK[a], ir[a], idd[a]].astype(np.int64)
                trig[c] = np.where(h < L[c], h, BIG)
            o = face & outside[act]
            if o.any():
                a = act[o]
                h = self.Ho[kk[o], pix_i[a], g_i[a]].astype(np.int64)
                trig[o] = np.minimum(trig[o], np.where(h < L[o], h, BIG))
            e = ~face & emp_diff[act]
            if e.any():
                a = act[e]
                h = self.He[kk[e], pix_i[a], g_i[a]].astype(np.int64)
                trig[e] = np.where(h < L[e], h, BIG)
            fired = trig < BIG
            j = np.where(fired, kk + 1 + trig, end)
            seg = j - kk
            add = np.empty((act.size, self.F))
            add[face] = self.D[kk[face], seg[face]]
            add[~face] = self.E[j[~face]] - self.E[kk[~face]]
            acc[act] += add
            max_gap[act] = np.maximum(max_gap[act], seg - 1)
            go = j < T
            n_calls[act[go]] += 1
            n_content[act[go & fired]] += 1
            k[act] = j
            act = act[go]
        return acc, n_calls, max_gap, n_content

    # ---------- 純量版（測試、census v2、延遲分析用） ----------
    def face_next(self, k, N, census=None, outside=None):
        """census = (band_i, iK, ir, id) 或 None；outside = (pix_i, g_i) 或 None。"""
        end = min(k + N, self.T)
        L = end - (k + 1)
        trig, why = BIG, 0
        if census is not None:
            h = int(self.Hc[census[0], k, census[1], census[2], census[3]])
            if h < L:
                trig, why = h, VERIFY
        if outside is not None:
            h = int(self.Ho[k, outside[0], outside[1]])
            if h < L and h < trig:
                trig, why = h, DIFF
        if trig < BIG:
            return k + 1 + trig, why
        return end, TIMEOUT

    def empty_next(self, k, Ne, diff=None):
        end = min(k + Ne, self.T)
        if diff is None:
            return end, EMPTY
        h = int(self.He[k, diff[0], diff[1]])
        if h < end - (k + 1):
            return k + 1 + h, DIFF
        return end, TIMEOUT

    def calls_of(self, nxt):
        T = self.T
        k, calls, reasons = 0, [0], [1]
        while True:
            j, why = nxt(k)
            if j >= T:
                break
            calls.append(j)
            reasons.append(why)
            k = j
        return np.array(calls), np.array(reasons)

    def nxt_gate(self, N, Ne, census=None, outside=None, empty_diff=None):
        dn = self.dn

        def f(k):
            if dn[k] > 0:
                return self.face_next(k, N, census, outside)
            return self.empty_next(k, Ne, empty_diff)
        return f

    def nxt_fixed(self, N):
        return lambda k: (k + N, TIMEOUT)

    def nxt_fixed_E(self, N, Ne):
        dn = self.dn
        return lambda k: (k + N, TIMEOUT) if dn[k] > 0 else (k + Ne, EMPTY)

    def frame_diff_next(self, k, g, pix):
        fr = np.zeros(0)
        while True:
            idx = np.flatnonzero(fr > g)
            if len(idx):
                return k + 1 + int(idx[0])
            done = k + 1 + len(fr)
            if done >= self.T:
                return self.T
            b = min(self.T, done + max(256, len(fr)))
            fr = np.concatenate([fr, self.dm.full(k, done, b, pix)])

    def frame_diff_calls(self, g, pix, N=None):
        if N is None:
            return self.calls_of(lambda k: (self.frame_diff_next(k, g, pix), DIFF))

        def nxt(k):                                   # 逾時版：只看 k+1 … k+N-1；滿 N 幀（含剛好在 k+N 觸發）算逾時
            end = min(k + N, self.T)
            if end - (k + 1) > 0:
                idx = np.flatnonzero(self.dm.full(k, k + 1, end, pix) > g)
                if len(idx):
                    return k + 1 + int(idx[0]), DIFF
            return end, TIMEOUT
        return self.calls_of(nxt)

    def statues_calls(self, ip, area, N=None):
        t = np.flatnonzero(self.v.maxarea[:, ip] > area)
        t = t[t > 0]
        if N is None:
            return np.concatenate([[0], t]), np.concatenate([[1], np.full(len(t), STATUES)])
        calls, reasons, last, i = [0], [1], 0, 0     # 前一幀緩衝每幀更新 → 觸發幀和呼叫無關，只要併入逾時
        while True:
            while i < len(t) and t[i] <= last:
                i += 1
            if i < len(t) and t[i] < last + N:
                j, why = int(t[i]), STATUES
            else:
                j, why = last + N, TIMEOUT
            if j >= self.T:
                break
            calls.append(j)
            reasons.append(why)
            last = j
        return np.array(calls), np.array(reasons)

    def v2_calls(self, N, Ne, census, empty_diff, kc, W, Nf):
        """census v2 = C+D* + 退回：最近 W 幀內（含觸發幀）census 觸發 ≥ kc 次 → 從那一幀起固定每 Nf 幀跑，
        持續 W 幀；下一個排定的固定呼叫會落在 W 幀之外時，改從最後一次固定呼叫的那一幀重新用 census。
        只有 census 觸發計入（逾時、沒臉差分不算）；退回期間臉消失就照沒臉規則並清空紀錄；回到 census 時紀錄清空。"""
        T, dn = self.T, self.dn
        k, mode, hist, fb_end = 0, 0, [], 0
        calls, reasons = [0], [1]
        while True:
            if dn[k] == 0:
                mode, hist = 0, []
                j, why = self.empty_next(k, Ne, empty_diff)
            elif mode == 1:
                if k + Nf < fb_end:
                    j, why = k + Nf, FALLBACK
                else:
                    mode, hist = 0, []
                    j, why = self.face_next(k, N, census, None)
            else:
                j, why = self.face_next(k, N, census, None)
            if j >= T:
                break
            calls.append(j)
            reasons.append(why)
            if mode == 0 and why == VERIFY:
                hist = [x for x in hist if x > j - W] + [j]
                if len(hist) >= kc:
                    mode, hist, fb_end = 1, [], j + W
            k = j
        return np.array(calls), np.array(reasons)


def _first_gt(fr: np.ndarray, garr: np.ndarray) -> np.ndarray:
    """fr [L]、garr [ng] → 每個 g 第一個 fr > g 的位置（沒有 = BIG）。"""
    hit = fr[None, :] > garr[:, None]
    return np.where(hit.any(1), hit.argmax(1), BIG)
