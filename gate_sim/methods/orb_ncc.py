"""對照組 orb_ncc（MARLIN 式）：框內抽 ORB 點，Lucas-Kanade 光流逐幀追蹤並更新框，
再用 NCC 和關鍵幀模板比；NCC < 門檻、追蹤點太少、或滿 N 幀才重跑偵測。"""
from __future__ import annotations

import cv2
import numpy as np

from ..boxes import pad_boxes
from .common import EMPTY, INIT, TIMEOUT, VERIFY, SeqData, SimResult


def _crop_norm(gray: np.ndarray, box_px, size: int):
    H, W = gray.shape
    x1, y1, x2, y2 = box_px
    x1, y1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
    x2, y2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None, 0
    patch = cv2.resize(gray[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch -= patch.mean()
    n = float(np.linalg.norm(patch))
    if n < 1e-6:
        return None, (x2 - x1) * (y2 - y1)
    return patch / n, (x2 - x1) * (y2 - y1)


def run_orb_ncc(seq: SeqData, p: dict, ncc_thresh: float, N: int) -> SimResult:
    T, H, W = seq.T, seq.H, seq.W
    orb = cv2.ORB_create(nfeatures=int(p["orb_nfeatures"]), scaleFactor=float(p["orb_scale"]),
                         nlevels=int(p["orb_nlevels"]), edgeThreshold=int(p["orb_edge"]),
                         patchSize=int(p["orb_patch"]), fastThreshold=int(p["orb_fast"]))
    win, lv = int(p["lk_win"]), int(p["lk_levels"])
    lk = dict(winSize=(win, win), maxLevel=lv, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    min_pts, fb_max, size = int(p["min_points"]), float(p["fb_max_err"]), int(p["ncc_size"])
    N_empty = int(p["N_empty"])
    lk_bytes_per_pt = win * win * 2 * (lv + 1) * 2   # 前後兩幀 × 各金字塔層 × forward-backward

    called = np.zeros(T, bool)
    reason = np.zeros(T, np.int8)
    vb = np.zeros(T)
    out = [None] * T
    carried = [np.zeros((0, 4), np.float32)] * T

    def init_tracks(t):
        trs = []
        for b in seq.ref_list[t]:
            bpx = seq.to_px(b)
            mask = np.zeros((H, W), np.uint8)
            x1, y1, x2, y2 = [int(round(v)) for v in bpx]
            mask[max(0, y1) : max(0, y2 + 1), max(0, x1) : max(0, x2 + 1)] = 255
            kps = orb.detect(seq.gray[t], mask)
            pts = np.array([kp.pt for kp in kps], np.float32).reshape(-1, 1, 2)
            tmpl, _ = _crop_norm(seq.gray[t], bpx, size)
            trs.append({"box": bpx.copy(), "pts": pts, "tmpl": tmpl})
        return trs

    def call(t, why):
        nonlocal tracks, k
        called[t], reason[t] = True, why
        out[t] = seq.ref_list[t]
        tracks = init_tracks(t)
        k = t

    tracks, k = [], 0
    call(0, INIT)
    for t in range(1, T):
        if not tracks:
            if t - k >= N_empty:
                call(t, EMPTY)
            else:
                out[t] = np.zeros((0, 4), np.float32)
            continue
        prev, cur = seq.gray[t - 1], seq.gray[t]
        trig = False
        bytes_t = 0.0
        for tr in tracks:
            p0 = tr["pts"]
            if len(p0) < min_pts:
                trig = True
                continue
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
            fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_max)
            bytes_t += len(p0) * lk_bytes_per_pt
            a, b = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
            if len(a) < min_pts:
                tr["pts"] = b.reshape(-1, 1, 2)
                trig = True
                continue
            dx, dy = np.median(b - a, axis=0)
            s = 1.0
            if len(a) >= 2:
                i, j = np.triu_indices(len(a), 1)
                da = np.linalg.norm(a[i] - a[j], axis=1)
                db = np.linalg.norm(b[i] - b[j], axis=1)
                ok = da > 1.0
                if ok.any():
                    s = float(np.median(db[ok] / da[ok]))
            x1, y1, x2, y2 = tr["box"]
            cx, cy, w, h = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, (x2 - x1) * s, (y2 - y1) * s
            tr["box"] = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            tr["pts"] = b.reshape(-1, 1, 2)
            patch, area = _crop_norm(cur, tr["box"], size)
            bytes_t += area
            ncc = float((patch * tr["tmpl"]).sum()) if (patch is not None and tr["tmpl"] is not None) else -1.0
            if ncc < ncc_thresh:
                trig = True
        boxes_now = np.clip(np.array([seq.to_norm(tr["box"]) for tr in tracks], np.float32), 0, 1).reshape(-1, 4)
        carried[t] = boxes_now
        if t - k >= N:
            call(t, TIMEOUT)
            continue
        vb[t] = bytes_t
        if trig:
            call(t, VERIFY)
        else:
            out[t] = boxes_now
    out_pad, out_n = pad_boxes(out)
    c_pad, c_n = pad_boxes(carried)
    return SimResult(called, reason, out_pad, out_n, c_pad, c_n, vb)
