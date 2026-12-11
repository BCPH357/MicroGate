"""ESL 評估：逐幀計數（F1@0.5、保留的 mean_iou、沒臉幀與殘留框）。

定義（ESL_RESULTS.md 也會寫）：
  門檻    框寬 < wmin 的參考框與輸出框都不評估（不算 TP/FP/FN）；太小的參考框視同不評估區域。
  匹配    逐幀用匈牙利法（最大化總 IoU）一對一匹配「≥ 門檻的輸出框」與「≥ 門檻的參考框」，IoU ≥ 0.5 的配對 = TP。
  FP      沒配上的輸出框，若和某個不評估區域（0d 沒標到的臉、太小的參考框）IoU ≥ 0.5 就忽略，否則算 FP。
  FN      沒配上的 ≥ 門檻參考框。
  F1      2TP / (2TP + FP + FN)，所有影片的計數加總後再算。以偵測器為參考時，
          一致性 = TP/(TP+FP)、反向一致性 = TP/(TP+FN)，F1 是兩者的調和平均。
  mean_iou（保留的舊指標）：同一組框，匈牙利匹配保留 IoU ≥ 0.3 的配對，該幀分數 = 配對 IoU 總和 / max(計入的輸出框數, 參考框數)，
          對「至少一邊有框」的幀平均。
  沒臉幀  有評估、沒有 ≥ 門檻的參考臉、也沒有 0d 不評估區域的幀。
  殘留框  沒臉幀中仍輸出了計為 FP 的框（「人離開後還留著框」）。
"""
from __future__ import annotations

import numpy as np

from ..boxes import hungarian

FIELDS = ("tp", "fp", "fn", "iou_score", "iou_cnt", "nf", "stale", "n_eval")
NF = len(FIELDS)


def _iou3(a, b):
    """a [L,n,4], b [L,m,4] → [L,n,m]"""
    x1 = np.maximum(a[:, :, None, 0], b[:, None, :, 0])
    y1 = np.maximum(a[:, :, None, 1], b[:, None, :, 1])
    x2 = np.minimum(a[:, :, None, 2], b[:, None, :, 2])
    y2 = np.minimum(a[:, :, None, 3], b[:, None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    ab = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = aa[:, :, None] + ab[:, None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


class RefSpec:
    """一種參考答案：參考框 + 不評估區域 + 有效幀。"""

    def __init__(self, pad, n, valid, ign_pad=None, ign_n=None, wmin=None):
        self.wmin = wmin                     # 這種參考答案專用的最小評估框寬（None = 用呼叫端給的 wmin）
        self.pad = pad.astype(np.float64)
        self.n = n.astype(np.int64)
        self.valid = valid.astype(bool)
        self.ign_pad = None if ign_pad is None else ign_pad.astype(np.float64)
        self.ign_n = None if ign_n is None else ign_n.astype(np.int64)


def frame_counts(O_pad, O_n, ref: RefSpec, a, b=None, wmin: float = 0.0, hit=0.5, keep=0.3, ign_iou=0.5) -> np.ndarray:
    """逐幀計數 [L, NF]。a, b = 幀 a..b-1；或 a = 幀索引陣列 [L]（b=None）。O_pad [L,Om,4]、O_n [L]（輸出框）。"""
    if ref.wmin is not None:
        wmin = ref.wmin
    idx = np.arange(a, b) if b is not None else np.asarray(a, np.int64)
    L = len(idx)
    out = np.zeros((L, NF))
    if L <= 0:
        return out
    O = np.asarray(O_pad, np.float64)
    On = np.asarray(O_n, np.int64)
    R, Rn, valid = ref.pad[idx], ref.n[idx], ref.valid[idx]
    Om, G = O.shape[1], R.shape[1]
    o_slot = np.arange(Om)[None, :] < On[:, None]
    r_slot = np.arange(G)[None, :] < Rn[:, None]
    o_eval = o_slot & ((O[..., 2] - O[..., 0]) >= wmin)
    r_eval = r_slot & ((R[..., 2] - R[..., 0]) >= wmin)
    r_small = r_slot & ~r_eval
    iou = _iou3(O, R)                                            # [L,Om,G]
    pair = o_eval[:, :, None] & r_eval[:, None, :]
    edge = (iou >= hit) & pair
    pos = pair & (iou > 0)
    n_oe, n_re = o_eval.sum(1), r_eval.sum(1)
    # IoU > 0 的配對彼此不共用框時，匈牙利法一定全選（總 IoU 最大），可直接算；否則逐幀跑匈牙利法
    simple = (pos.sum(2) <= 1).all(1) & (pos.sum(1) <= 1).all(1)
    matched_o = edge.any(2)
    tp = edge.sum((1, 2)).astype(np.float64)
    pairs = {}                                                   # 複雜幀的匈牙利配對：t -> (輸出 idx, IoU)
    for t in np.flatnonzero(~simple & valid):
        oi, ri = np.flatnonzero(o_eval[t]), np.flatnonzero(r_eval[t])
        if len(oi) == 0 or len(ri) == 0:
            continue
        m = iou[t][np.ix_(oi, ri)]
        rr, cc = hungarian(m)
        v = m[rr, cc]
        good = v >= hit
        tp[t] = float(good.sum())
        mo = np.zeros(Om, bool)
        mo[oi[rr[good]]] = True
        matched_o[t] = mo
        pairs[t] = (oi[rr], v)
    # 沒配上的輸出框：和不評估區域（0d 區域 + 太小的參考框）IoU ≥ ign_iou 就忽略
    un = o_eval & ~matched_o
    ignored = np.zeros_like(un)
    if un.any():
        ig = (iou >= ign_iou) & r_small[:, None, :]
        ignored |= ig.any(2)
        if ref.ign_pad is not None:
            I, In = ref.ign_pad[idx], ref.ign_n[idx]
            i_slot = np.arange(I.shape[1])[None, :] < In[:, None]
            ignored |= ((_iou3(O, I) >= ign_iou) & i_slot[:, None, :]).any(2)
    ignored &= un
    # mean_iou 的配對（IoU ≥ keep，被忽略的輸出框不計）：簡單幀（雙方都 ≤ 1 個框）直接算，複雜幀用匈牙利配對
    iou_keep = np.where(pair & (iou >= keep) & ~ignored[:, :, None], iou, 0.0).sum((1, 2))
    for t, (oidx, v) in pairs.items():
        ok = (v >= keep) & ~ignored[t, oidx]
        iou_keep[t] = float(v[ok].sum())
    fp = (un & ~ignored).sum(1).astype(np.float64)
    fn = n_re - tp
    n_cnt = n_oe - ignored.sum(1)                                # 計入 mean_iou 分母的輸出框數
    den = np.maximum(n_cnt, n_re)
    has0d = np.zeros(L, bool) if ref.ign_pad is None else ref.ign_n[idx] > 0
    nf = valid & (n_re == 0) & ~has0d
    out[:, 0] = tp
    out[:, 1] = fp
    out[:, 2] = fn
    out[:, 3] = np.where(den > 0, iou_keep / np.maximum(den, 1), 0.0)
    out[:, 4] = den > 0
    out[:, 5] = nf
    out[:, 6] = nf & (fp > 0)
    out[:, 7] = 1.0
    out[~valid] = 0.0
    return out


def eval_outputs(out_pad, out_n, refs: dict, wmin, hit=0.5, keep=0.3, ign_iou=0.5, chunk=4096) -> np.ndarray:
    """任意逐幀輸出（orb_ncc、kalman）的計數總和 [NF × n_refs]。"""
    T = len(out_n)
    tot = []
    for name, ref in refs.items():
        s = np.zeros(NF)
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            s += frame_counts(out_pad[a:b], out_n[a:b], ref, a, b, wmin=wmin, hit=hit, keep=keep, ign_iou=ign_iou).sum(0)
        tot.append(s)
    return np.concatenate(tot)
