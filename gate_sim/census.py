"""5x5 census 與框邊緣取點。

census 碼：5x5 窗內 24 個鄰點，鄰點比中心亮記 1，否則 0，打包成 24-bit 整數。
"""
from __future__ import annotations

import cv2
import numpy as np

# 24 個鄰點的 (dy, dx)，依列優先排列、略過中心
_OFFS = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if not (dy == 0 and dx == 0)]
DY = np.array([o[0] for o in _OFFS], dtype=np.int64)
DX = np.array([o[1] for o in _OFFS], dtype=np.int64)
_SHIFTS = np.arange(24, dtype=np.uint32)
CENSUS_MARGIN = 2
BYTES_PER_POINT = 25  # 5x5 窗


def census_codes(gray: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """gray [H,W] 或 [n,H,W] uint8；ys, xs [K]（需距邊界 >= 2）。回傳 uint32 [K] 或 [n,K]。"""
    ys = np.asarray(ys, np.int64)
    xs = np.asarray(xs, np.int64)
    yy = ys[:, None] + DY[None, :]
    xx = xs[:, None] + DX[None, :]
    if gray.ndim == 2:
        neigh = gray[yy, xx]                 # [K,24]
        center = gray[ys, xs][:, None]
    else:
        neigh = gray[:, yy, xx]              # [n,K,24]
        center = gray[:, ys, xs][..., None]
    bits = (neigh > center).astype(np.uint32)
    return (bits << _SHIFTS).sum(axis=-1, dtype=np.uint32)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.bitwise_count(np.bitwise_xor(a, b)).astype(np.uint8)


def band_mask(h: int, w: int, box_px, band: int) -> np.ndarray:
    """框線內外各 band 像素的帶狀區域（含框線本身），並排除 census 窗出界的像素。"""
    x1, y1, x2, y2 = [int(round(v)) for v in box_px]
    m = np.zeros((h, w), bool)
    ox1, oy1, ox2, oy2 = max(x1 - band, 0), max(y1 - band, 0), min(x2 + band, w - 1), min(y2 + band, h - 1)
    if ox2 < ox1 or oy2 < oy1:
        return m
    m[oy1 : oy2 + 1, ox1 : ox2 + 1] = True
    ix1, iy1, ix2, iy2 = x1 + band + 1, y1 + band + 1, x2 - band - 1, y2 - band - 1
    if ix2 >= ix1 and iy2 >= iy1:
        m[max(iy1, 0) : max(iy2 + 1, 0), max(ix1, 0) : max(ix2 + 1, 0)] = False
    g = CENSUS_MARGIN
    m[:g, :] = False
    m[-g:, :] = False
    m[:, :g] = False
    m[:, -g:] = False
    return m


def gradient_mag(gray: np.ndarray) -> np.ndarray:
    """3x3 Sobel，L1 強度 |gx|+|gy|（MCU 上較便宜）。"""
    g = gray.astype(np.int16)
    gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)
    return np.abs(gx.astype(np.int32)) + np.abs(gy.astype(np.int32))


def select_points(gray: np.ndarray, box_px, k_max: int, band: int, min_dist: float, grad=None):
    """在帶狀區域內依梯度由大到小貪婪挑點，點距 >= min_dist。

    貪婪挑選有前綴一致性：挑 K 個點的結果 = 挑 k_max 個點結果的前 K 個，
    所以只算一次 k_max，各 K 取前綴即可。回傳 (ys, xs) int64，長度 <= k_max。
    """
    h, w = gray.shape
    m = band_mask(h, w, box_px, band)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    if grad is None:
        grad = gradient_mag(gray)
    mag = grad[ys, xs]
    order = np.lexsort((xs, ys, -mag))  # 梯度降冪，同分時依座標，結果可重現
    ys, xs = ys[order], xs[order]
    sel_y, sel_x = [], []
    md2 = float(min_dist) ** 2
    for y, x in zip(ys.tolist(), xs.tolist()):
        ok = True
        for sy, sx in zip(sel_y, sel_x):
            if (sy - y) ** 2 + (sx - x) ** 2 < md2:
                ok = False
                break
        if ok:
            sel_y.append(y)
            sel_x.append(x)
            if len(sel_y) >= k_max:
                break
    return np.array(sel_y, np.int64), np.array(sel_x, np.int64)
