"""每支影片跑一次偵測器（每幀都跑），把參考框與 census 解析度的灰階幀存到磁碟。

之後所有方法只在「需要重跑偵測」的幀讀快取，參數掃描不必重跑偵測器。

快取格式（cache/<detector>/<dataset>/<video>/）：
  meta.json       : fps, n_frames, orig_size, census_res
  dets.npz        : frame [n], boxes [n,4] 正規化座標, scores [n]（扁平存放）
  gray_WxH.npy    : [T, H, W] uint8，census 解析度的灰階（Y）
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import census_res, resolve_path
from .detectors import make_detector
from .video_io import VideoSource


def cache_dir(cfg: dict, dataset: str, video_name: str) -> Path:
    return resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / dataset / video_name


def is_cached(cfg: dict, dataset: str, video_name: str) -> bool:
    d = cache_dir(cfg, dataset, video_name)
    cw, ch = census_res(cfg)
    ok = (d / "meta.json").exists() and (d / "dets.npz").exists() and (d / f"gray_{cw}x{ch}.npy").exists()
    if ok and cfg["datasets"][dataset].get("gt"):
        ok = (d / "gt.npz").exists()
    return ok


def build_cache(cfg: dict, dataset: str, src: VideoSource) -> str:
    d = cache_dir(cfg, dataset, src.name)
    d.mkdir(parents=True, exist_ok=True)
    det = make_detector(cfg["detector"])
    cw, ch = census_res(cfg)
    same_res = (cw, ch) == tuple(cfg["detector"]["input_size"])
    grays, f_idx, f_boxes, f_scores = [], [], [], []
    orig_size = None
    for i, rgb in enumerate(src.iter_frames()):
        if orig_size is None:
            orig_size = [int(rgb.shape[1]), int(rgb.shape[0])]
        rgb_in = det.resize(rgb)
        boxes, scores = det.detect_resized(rgb_in)
        for b, s in zip(boxes, scores):
            f_idx.append(i)
            f_boxes.append(b)
            f_scores.append(s)
        # census 用的灰階：和偵測器輸入同一張縮放後的影像轉 Y（BT.601）
        g_src = rgb_in if same_res else cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_LINEAR)
        grays.append(cv2.cvtColor(g_src, cv2.COLOR_RGB2GRAY))
    n = len(grays)
    np.save(d / f"gray_{cw}x{ch}.npy", np.stack(grays) if n else np.zeros((0, ch, cw), np.uint8))
    np.savez(
        d / "dets.npz",
        frame=np.array(f_idx, np.int32),
        boxes=np.array(f_boxes, np.float32).reshape(-1, 4),
        scores=np.array(f_scores, np.float32),
    )
    meta = {
        "video": src.name,
        "source": str(src.path),
        "fps": src.fps,
        "n_frames": n,
        "orig_size": orig_size,
        "census_res": [cw, ch],
        "detector": cfg["detector"]["name"],
        "det_input_bytes": det.input_bytes,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if cfg["datasets"][dataset].get("gt"):
        build_gt_cache(cfg, dataset, src, n, orig_size)
    return src.name


def build_gt_cache(cfg: dict, dataset: str, src: VideoSource, n_frames: int, orig_size) -> None:
    """把人工標註換算成每幀的特徵點外接框（正規化座標）存成 gt.npz。"""
    from .config import PROJECT_ROOT
    from .gt import load_gt_multi

    boxes, n, valid = load_gt_multi(cfg["datasets"][dataset], src, n_frames, orig_size, PROJECT_ROOT)
    np.savez(cache_dir(cfg, dataset, src.name) / "gt.npz", lm_boxes=boxes, n=n, valid=valid)


def load_gt_cache(cfg: dict, dataset: str, video_name: str):
    """回傳 (lm_boxes [T,G,4], n [T], valid [T]) 或 None（舊的單臉快取會自動轉成多臉格式）。"""
    from .gt import to_multi

    p = cache_dir(cfg, dataset, video_name) / "gt.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return to_multi(z["lm_boxes"], z["valid"], z["n"] if "n" in z.files else None)


def load_cache(cfg: dict, dataset: str, video_name: str):
    d = cache_dir(cfg, dataset, video_name)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    cw, ch = census_res(cfg)
    gray = np.load(d / f"gray_{cw}x{ch}.npy")
    z = np.load(d / "dets.npz")
    n = meta["n_frames"]
    boxes = [np.zeros((0, 4), np.float32) for _ in range(n)]
    fr, bx = z["frame"], z["boxes"]
    if len(fr):
        order = np.argsort(fr, kind="stable")
        fr, bx = fr[order], bx[order]
        splits = np.searchsorted(fr, np.arange(n + 1))
        for t in range(n):
            boxes[t] = bx[splits[t] : splits[t + 1]]
    return meta, gray, boxes
