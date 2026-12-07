"""框的工具：IoU、NMS、匈牙利匹配。框格式一律 [x1, y1, x2, y2]。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [n,4], b [m,4] -> [n,m]"""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def iou_pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐元素 IoU：a, b 形狀相同 [..., 4]"""
    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2])
    y2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float, max_out: int) -> np.ndarray:
    order = np.argsort(-scores)
    keep = []
    while order.size and len(keep) < max_out:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = iou_matrix(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return np.array(keep, dtype=np.int64)


def hungarian(iou: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最大化總 IoU 的一對一匹配，回傳 (row_idx, col_idx)。"""
    if iou.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    r, c = linear_sum_assignment(-iou)
    return r, c


def pad_boxes(box_list: list[np.ndarray], max_n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """list of [n_t,4] -> (pad [T, M, 4], n [T])"""
    n = np.array([len(b) for b in box_list], dtype=np.int32)
    m = int(max(1, n.max() if len(n) else 1)) if max_n is None else max_n
    pad = np.zeros((len(box_list), m, 4), dtype=np.float32)
    for t, b in enumerate(box_list):
        if len(b):
            pad[t, : len(b)] = b
    return pad, n
