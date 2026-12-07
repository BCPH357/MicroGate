"""對照組 kalman（Albireo 式）：每張臉一個等速 Kalman 濾波器；
跳過的幀輸出預測框；預測的中心不確定度 / 框寬 > 門檻、或滿 N 幀才重跑偵測。"""
from __future__ import annotations

import numpy as np

from ..boxes import hungarian, iou_matrix, pad_boxes
from .common import EMPTY, INIT, TIMEOUT, VERIFY, SeqData, SimResult

_F = np.eye(8)
_F[:4, 4:] = np.eye(4)
_H = np.hstack([np.eye(4), np.zeros((4, 4))])


def _box_to_z(bpx):
    x1, y1, x2, y2 = bpx
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def _x_to_box(x):
    cx, cy, w, h = x[:4]
    w, h = max(w, 1.0), max(h, 1.0)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def run_kalman(seq: SeqData, p: dict, unc_thresh: float, N: int) -> SimResult:
    T = seq.T
    rp, rs = float(p["meas_std_pos"]), float(p["meas_std_size"])
    R = np.diag([rp**2, rp**2, rs**2, rs**2])
    qp, qs, qv = float(p["proc_std_pos"]), float(p["proc_std_size"]), float(p["proc_std_vel"])
    Q = np.diag([qp**2, qp**2, qs**2, qs**2] + [qv**2] * 4)
    P0 = np.diag([rp**2, rp**2, rs**2, rs**2] + [float(p["init_std_vel"]) ** 2] * 4)
    N_empty, assoc = int(p["N_empty"]), float(p["assoc_iou"])

    called = np.zeros(T, bool)
    reason = np.zeros(T, np.int8)
    out = [None] * T
    carried = [np.zeros((0, 4), np.float32)] * T
    tracks: list = []   # [x, P]
    k = 0

    def call(t, why):
        nonlocal tracks, k
        called[t], reason[t] = True, why
        out[t] = seq.ref_list[t]
        dets = [seq.to_px(b) for b in seq.ref_list[t]]
        new = []
        used = set()
        if tracks and dets:
            iou = iou_matrix(np.array([_x_to_box(x) for x, _ in tracks]), np.array(dets))
            ri, ci = hungarian(iou)
            for a, b in zip(ri, ci):
                if iou[a, b] < assoc:
                    continue
                x, P = tracks[a]
                z = _box_to_z(dets[b])
                S = _H @ P @ _H.T + R
                Kg = P @ _H.T @ np.linalg.inv(S)
                x = x + Kg @ (z - _H @ x)
                P = (np.eye(8) - Kg @ _H) @ P
                new.append([x, P])
                used.add(b)
        for b, dpx in enumerate(dets):
            if b not in used:
                new.append([np.concatenate([_box_to_z(dpx), np.zeros(4)]), P0.copy()])
        tracks = new
        k = t

    call(0, INIT)
    for t in range(1, T):
        if not tracks:
            if t - k >= N_empty:
                call(t, EMPTY)
            else:
                out[t] = np.zeros((0, 4), np.float32)
            continue
        unc = 0.0
        for tr in tracks:
            tr[0] = _F @ tr[0]
            tr[1] = _F @ tr[1] @ _F.T + Q
            unc = max(unc, np.sqrt(tr[1][0, 0] + tr[1][1, 1]) / max(tr[0][2], 1.0))
        boxes_now = np.clip(np.array([seq.to_norm(_x_to_box(x)) for x, _ in tracks], np.float32), 0, 1).reshape(-1, 4)
        carried[t] = boxes_now
        if t - k >= N:
            call(t, TIMEOUT)
        elif unc > unc_thresh:
            call(t, VERIFY)
        else:
            out[t] = boxes_now
    out_pad, out_n = pad_boxes(out)
    c_pad, c_n = pad_boxes(carried)
    return SimResult(called, reason, out_pad, out_n, c_pad, c_n, np.zeros(T))
