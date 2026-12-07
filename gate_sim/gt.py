"""人工標註（ground truth）：讀取、換算成臉框、快取。

目前支援：
  pts68 — 300-VW 格式：每支影片資料夾下 annot/000001.pts …（幀號從 1 開始），每檔 68 個特徵點。

特徵點的外接框（眉毛到下巴、左右臉頰）和偵測器的框慣例不同（BlazeFace 的框通常包含額頭）。
為了公平比較，用一個「固定的幾何換算」把特徵點框轉成偵測器慣例：
  box = [x1 + a1·w, y1 + a2·h, x2 + a3·w, y2 + a4·h]
其中 (a1..a4) 是整個資料集上「每幀都跑偵測器的框 vs 特徵點框」偏移量的中位數（scripts/calibrate_gt.py 算）。
這對所有方法都一樣，不是替某個方法調參數。換算前的原始特徵點框也會存，報告會同時列出。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def read_pts(path) -> np.ndarray:
    pts = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        inside = False
        for line in f:
            s = line.strip()
            if s.startswith("{"):
                inside = True
                continue
            if s.startswith("}"):
                break
            if inside and s:
                x, y = s.split()[:2]
                pts.append((float(x), float(y)))
    return np.array(pts, np.float64).reshape(-1, 2)


def to_multi(lm_boxes: np.ndarray, valid: np.ndarray, n=None):
    """舊格式（每幀一張臉 [T,4]）轉成多臉格式 ([T,G,4], n [T], valid [T])。"""
    if lm_boxes.ndim == 2:
        return lm_boxes[:, None, :], valid.astype(np.int32), valid
    return lm_boxes, (n if n is not None else valid.astype(np.int32)), valid


def _chokepoint_eyes(g: dict, src, n_frames: int, orig_size):
    """ChokePoint：groundtruth/<序列>.xml 每幀每人的左右眼座標（人工標註）。

    臉框先用眼睛位置做一個粗略框（之後再用 calibrate_gt 的固定換算對齊偵測器慣例）：
      中心 (cx, cy)、兩眼距 IOD → [cx - IOD, cy - 0.6·IOD, cx + IOD, cy + 1.6·IOD]
    兩眼距 < min_iod 的人太遠，BlazeFace front（近距離模型）本來就看不到；含這種人的幀標成「不評估」。
    沒有人的幀 = 有效、0 張臉（輸出有框就算誤報）。
    """
    import re

    W, H = orig_size
    xml = (Path(g["dir"]) if Path(g["dir"]).is_absolute() else Path(g["root"]) / g["dir"]) / f"{src.name}.xml"
    text = xml.read_text(encoding="utf-8", errors="ignore")
    frames = {}
    for fm in re.finditer(r'<frame number="(\d+)"\s*(/>|>(.*?)</frame>)', text, flags=re.S):
        persons = []
        for pm in re.finditer(r'<leftEye x="(\d+)" y="(\d+)"/>\s*<rightEye x="(\d+)" y="(\d+)"/>', fm.group(3) or ""):
            persons.append(tuple(float(v) for v in pm.groups()))
        frames[int(fm.group(1))] = persons
    nums = [int(Path(f).stem) for f in src.files][:n_frames]
    G = max([len(v) for v in frames.values()] + [1])
    boxes = np.zeros((n_frames, G, 4), np.float32)
    n = np.zeros(n_frames, np.int32)
    valid = np.zeros(n_frames, bool)
    min_iod = float(g.get("min_iod", 0))
    for t, num in enumerate(nums):
        if num not in frames:
            continue
        ps = frames[num]
        if any(abs(lx - rx) < min_iod for lx, ly, rx, ry in ps):
            continue
        for i, (lx, ly, rx, ry) in enumerate(ps):
            cx, cy, iod = (lx + rx) / 2, (ly + ry) / 2, max(abs(lx - rx), 1.0)
            boxes[t, i] = [(cx - iod) / W, (cy - 0.6 * iod) / H, (cx + iod) / W, (cy + 1.6 * iod) / H]
        n[t] = len(ps)
        valid[t] = True
    return np.clip(boxes, 0, 1), n, valid


def load_gt_multi(ds_cfg: dict, src, n_frames: int, orig_size, root: Path):
    """回傳 (boxes [T,G,4], n [T], valid [T])。"""
    g = dict(ds_cfg["gt"], root=str(root))
    if g["format"] == "chokepoint_eyes":
        return _chokepoint_eyes(g, src, n_frames, orig_size)
    b, v = load_gt_landmark_boxes(ds_cfg, src.path, n_frames, orig_size)
    return to_multi(b, v)


def load_gt_landmark_boxes(ds_cfg: dict, video_path: Path, n_frames: int, orig_size) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (boxes [T,4] 正規化的特徵點外接框, valid [T] bool)。每幀最多一張臉（300-VW 是單人影片）。"""
    g = ds_cfg["gt"]
    if g["format"] != "pts68":
        raise ValueError(g["format"])
    W, H = orig_size
    annot = Path(video_path).parent / g.get("dir", "annot")
    start = int(g.get("start_index", 1))
    boxes = np.zeros((n_frames, 4), np.float32)
    valid = np.zeros(n_frames, bool)
    for t in range(n_frames):
        p = annot / f"{t + start:06d}.pts"
        if not p.exists():
            continue
        pts = read_pts(p)
        if len(pts) < 10:
            continue
        x1, y1 = pts.min(0)
        x2, y2 = pts.max(0)
        boxes[t] = [x1 / W, y1 / H, x2 / W, y2 / H]
        valid[t] = True
    return boxes, valid


def apply_calib(lm_boxes: np.ndarray, calib: dict | None) -> np.ndarray:
    if not calib:
        return lm_boxes.copy()
    a = np.array([calib["a1"], calib["a2"], calib["a3"], calib["a4"]], np.float32)
    w = lm_boxes[..., 2:3] - lm_boxes[..., 0:1]
    h = lm_boxes[..., 3:4] - lm_boxes[..., 1:2]
    d = np.concatenate([a[0] * w, a[1] * h, a[2] * w, a[3] * h], -1)
    return np.clip(lm_boxes + d, 0.0, 1.0).astype(np.float32)


def calib_path(cache_root: Path, dataset: str) -> Path:
    return cache_root / dataset / "gt_calib.json"


def load_calib(cache_root: Path, dataset: str) -> dict | None:
    p = calib_path(cache_root, dataset)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
