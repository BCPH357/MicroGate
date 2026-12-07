"""各方法共用的資料結構。

座標約定：參考框 / 輸出框一律存正規化座標 [x1,y1,x2,y2] ∈ [0,1]；
需要在影像上取點時，乘上 census 解析度 (W, H) 轉成像素。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..boxes import pad_boxes

INIT, VERIFY, TIMEOUT, EMPTY, DIFF = 1, 2, 3, 4, 5
REASON_NAMES = {INIT: "init", VERIFY: "verify", TIMEOUT: "timeout", EMPTY: "empty", DIFF: "diff"}


@dataclass
class SeqData:
    dataset: str
    video: str
    fps_label: str
    fps: float
    frame_ids: np.ndarray          # [T] 對應原始影片的幀號
    gray: np.ndarray               # [T, H, W] uint8，census 解析度
    ref_list: list                 # T 個 [n,4]
    ref_pad: np.ndarray            # [T, Rm, 4]
    ref_n: np.ndarray              # [T]
    small: np.ndarray              # [T, h, w] float32，粗略差分用的降採樣灰階
    diff_valid: np.ndarray         # [h, w] bool，參與差分的格子（排除資料集燒進去的字幕等）
    det_input_bytes: int
    cfg: dict = field(repr=False, default_factory=dict)
    # 人工標註（可選）：gt_pad [T,G,4]、gt_n [T]、gt_valid [T]（False = 這幀沒有標註，不列入 _gt 指標）
    gt_pad: np.ndarray | None = None
    gt_n: np.ndarray | None = None
    gt_valid: np.ndarray | None = None

    @property
    def T(self) -> int:
        return len(self.frame_ids)

    @property
    def W(self) -> int:
        return self.gray.shape[2]

    @property
    def H(self) -> int:
        return self.gray.shape[1]

    @property
    def small_bytes(self) -> int:
        return int(self.small.shape[1] * self.small.shape[2])

    def to_px(self, box) -> np.ndarray:
        return np.asarray(box, np.float64) * np.array([self.W, self.H, self.W, self.H])

    def to_norm(self, box_px) -> np.ndarray:
        return np.asarray(box_px, np.float64) / np.array([self.W, self.H, self.W, self.H])


def make_seq(cfg, dataset, video, fps_label, fps, frame_ids, gray_full, ref_full, det_input_bytes, ignore_rects=(),
             gt=None):
    gray = np.ascontiguousarray(gray_full[frame_ids])
    ref_list = [ref_full[i] for i in frame_ids]
    ref_pad, ref_n = pad_boxes(ref_list)
    ds = int(cfg["preprocess"]["diff_downscale"])
    H, W = gray.shape[1:]
    sw, sh = max(1, W // ds), max(1, H // ds)
    small = np.stack([cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA) for g in gray]).astype(np.float32)
    valid = np.ones((sh, sw), bool)
    cy = (np.arange(sh) + 0.5) / sh
    cx = (np.arange(sw) + 0.5) / sw
    for x1, y1, x2, y2 in ignore_rects:
        valid[np.ix_((cy >= y1) & (cy <= y2), (cx >= x1) & (cx <= x2))] = False
    gt_pad = gt_n = gt_valid = None
    if gt is not None:
        if len(gt) == 2:                         # 舊格式：(boxes [T,4], valid)，每幀一張臉
            gboxes, gvalid = gt
            gboxes, gn, gvalid = gboxes[:, None, :], gvalid.astype(np.int32), gvalid
        else:
            gboxes, gn, gvalid = gt              # boxes [T,G,4]、n [T]、valid [T]
        fid = np.asarray(frame_ids)
        inb = fid < len(gvalid)
        gt_valid = np.zeros(len(fid), bool)
        gt_valid[inb] = gvalid[fid[inb]]
        gt_pad = np.zeros((len(fid), gboxes.shape[1], 4), np.float32)
        gt_pad[inb] = gboxes[fid[inb]]
        gt_n = np.zeros(len(fid), np.int32)
        gt_n[inb] = np.where(gvalid[fid[inb]], gn[fid[inb]], 0)
    return SeqData(
        dataset=dataset, video=video, fps_label=str(fps_label), fps=float(fps),
        frame_ids=np.asarray(frame_ids), gray=gray, ref_list=ref_list, ref_pad=ref_pad, ref_n=ref_n,
        small=small, diff_valid=valid, det_input_bytes=int(det_input_bytes), cfg=cfg,
        gt_pad=gt_pad, gt_n=gt_n, gt_valid=gt_valid,
    )


@dataclass
class SimResult:
    called: np.ndarray             # [T] bool，該幀有跑偵測器
    reason: np.ndarray             # [T] int8，觸發原因
    out_pad: np.ndarray            # [T, Om, 4] 每幀輸出的框
    out_n: np.ndarray              # [T]
    carried_pad: np.ndarray        # [T, Cm, 4] 在呼叫幀上「若不重跑會輸出的框」
    carried_n: np.ndarray          # [T]
    verify_bytes: np.ndarray       # [T] 每幀驗證讀取的 byte 數
    extra: dict = field(default_factory=dict)


def hold_result(seq: SeqData, called: np.ndarray, reason: np.ndarray, verify_bytes: np.ndarray) -> SimResult:
    """非關鍵幀沿用上一次偵測的框（every_frame / fixed_skip / frame_diff / census_gate 用）。"""
    T = seq.T
    idx = np.where(called, np.arange(T), 0)
    src = np.maximum.accumulate(idx)
    prev = np.concatenate([[0], src[:-1]])
    return SimResult(
        called=called, reason=reason,
        out_pad=seq.ref_pad[src], out_n=seq.ref_n[src],
        carried_pad=seq.ref_pad[prev], carried_n=seq.ref_n[prev],
        verify_bytes=verify_bytes.astype(np.float64),
    )


class DiffMemo:
    """粗略畫面差分：和「上一次偵測當下」的降採樣畫面比，算變化格子比例。依關鍵幀快取。"""

    def __init__(self, seq: SeqData):
        self.seq = seq
        self.expand = float(seq.cfg["preprocess"]["diff_box_expand"])
        sh, sw = seq.small.shape[1:]
        self.cy = (np.arange(sh) + 0.5) / sh
        self.cx = (np.arange(sw) + 0.5) / sw
        self._out: dict = {}

    def _frac(self, k: int, a: int, b: int, mask: np.ndarray, pix: float) -> np.ndarray:
        n = int(mask.sum())
        if n == 0 or b <= a:
            return np.zeros(max(0, b - a))
        ch = np.abs(self.seq.small[a:b] - self.seq.small[k][None]) > pix
        return ch[:, mask].sum(1) / n

    def full(self, k: int, a: int, b: int, pix: float) -> np.ndarray:
        """全畫面（扣掉忽略區），幀 a..b-1 相對關鍵幀 k 的變化比例（格子灰階差 > pix 算變化）。"""
        return self._frac(k, a, b, self.seq.diff_valid, pix)

    def outside_mask(self, k: int) -> np.ndarray:
        m = self.seq.diff_valid.copy()
        for x1, y1, x2, y2 in self.seq.ref_list[k]:
            ex, ey = (x2 - x1) * self.expand, (y2 - y1) * self.expand
            m[np.ix_((self.cy >= y1 - ey) & (self.cy <= y2 + ey), (self.cx >= x1 - ex) & (self.cx <= x2 + ex))] = False
        return m

    def outside(self, k: int, L: int, pix: float) -> np.ndarray:
        """框外（框擴大 expand 後的外面），幀 k+1..k+L 的變化比例。"""
        need = max(0, min(L, self.seq.T - 1 - k))
        arr = self._out.get((k, pix))
        if arr is None or len(arr) < need:
            arr = self._frac(k, k + 1, k + 1 + need, self.outside_mask(k), pix)
            self._out[(k, pix)] = arr
        return arr[:need]
