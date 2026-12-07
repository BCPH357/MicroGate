"""讀影片：資料夾裡的 mp4/avi/...，或每個子資料夾一段 png / raw 幀序列。

所有讀出的幀都是 RGB uint8, shape [H, W, 3]。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class VideoSource:
    name: str
    kind: str                 # "file" | "images" | "raw"
    path: Path
    fps: float
    files: list = field(default_factory=list)   # images / raw 用
    raw: dict | None = None                     # raw 格式描述
    max_frames: int | None = None               # 只用前幾幀（資料集設定 max_seconds）

    def iter_frames(self) -> Iterator[np.ndarray]:
        if self.kind == "file":
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise IOError(f"cannot open {self.path}")
            try:
                n = 0
                while self.max_frames is None or n < self.max_frames:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    n += 1
                    yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                cap.release()
        elif self.kind == "images":
            prev = None
            for f in self.files:
                bgr = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    # 原始資料集裡損毀的 JPEG（例如 ChokePoint P2E_S1_C3.2 有 3 張）：當成掉幀，重複上一幀
                    if prev is None:
                        raise IOError(f"cannot read {f}")
                    print(f"  warning: cannot decode {f}; repeating previous frame", flush=True)
                    bgr = prev
                prev = bgr
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif self.kind == "raw":
            for f in self.files:
                yield read_raw_frame(f, self.raw)
        else:
            raise ValueError(self.kind)

    def read_frame(self, idx: int) -> np.ndarray:
        """隨機讀第 idx 幀（畫失敗案例截圖用）。"""
        if self.kind == "file":
            cap = cv2.VideoCapture(str(self.path))
            # 用循序讀取，避免某些編碼 seek 不準
            for i, fr in enumerate(self._iter_cap(cap)):
                if i == idx:
                    cap.release()
                    return fr
            cap.release()
            raise IndexError(idx)
        if self.kind == "images":
            bgr = cv2.imdecode(np.fromfile(str(self.files[idx]), dtype=np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return read_raw_frame(self.files[idx], self.raw)

    @staticmethod
    def _iter_cap(cap):
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_raw_frame(path, raw: dict) -> np.ndarray:
    """raw: {width, height, format}; format ∈ gray8 | rgb888 | bgr888 | rgb565 (little-endian)。"""
    w, h, fmt = int(raw["width"]), int(raw["height"]), raw["format"].lower()
    buf = np.fromfile(str(path), dtype=np.uint8)
    if fmt == "gray8":
        g = buf[: w * h].reshape(h, w)
        return np.repeat(g[:, :, None], 3, axis=2)
    if fmt in ("rgb888", "bgr888"):
        img = buf[: w * h * 3].reshape(h, w, 3)
        return img[:, :, ::-1].copy() if fmt == "bgr888" else img.copy()
    if fmt == "rgb565":
        v = buf[: w * h * 2].view("<u2").reshape(h, w).astype(np.uint32)
        r = ((v >> 11) & 0x1F) * 255 // 31
        g = ((v >> 5) & 0x3F) * 255 // 63
        b = (v & 0x1F) * 255 // 31
        return np.stack([r, g, b], axis=2).astype(np.uint8)
    raise ValueError(f"unsupported raw format {fmt}")


def list_videos(ds_cfg: dict, root: Path) -> list[VideoSource]:
    """依資料集設定列出影片。

    type:
      video_dir  : path 下符合 glob 的影片檔，每檔一支影片
      frame_dirs : path 下每個子資料夾一支影片（png/jpg 或 raw 幀，依檔名排序）
    """
    path = Path(ds_cfg["path"])
    if not path.is_absolute():
        path = root / path
    t = ds_cfg["type"]
    out: list[VideoSource] = []
    if t == "video_dir":
        pattern = ds_cfg.get("glob", "*")
        for f in sorted(path.glob(pattern)):
            if f.suffix.lower() not in VIDEO_EXTS:
                continue
            cap = cv2.VideoCapture(str(f))
            fps = cap.get(cv2.CAP_PROP_FPS) or float(ds_cfg.get("fps", 30))
            cap.release()
            # name_from: parent → 用上一層資料夾名當影片名（例如 300-VW 的 001/vid.avi）
            name = f.parent.name if ds_cfg.get("name_from") == "parent" else f.stem
            mx = ds_cfg.get("max_seconds")
            out.append(VideoSource(name=name, kind="file", path=f, fps=float(fps),
                                   max_frames=int(round(float(mx) * float(fps))) if mx else None))
    elif t == "frame_dirs":
        fps = float(ds_cfg.get("fps", 30))
        raw = ds_cfg.get("raw")
        for d in sorted(p for p in path.iterdir() if p.is_dir()):
            if raw:
                files = sorted(d.glob("*.raw"))
                kind = "raw"
            else:
                files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS)
                kind = "images"
            if files:
                out.append(VideoSource(name=d.name, kind=kind, path=d, fps=fps, files=files, raw=raw))
    else:
        raise ValueError(f"unknown dataset type {t}")
    limit = ds_cfg.get("limit")
    return out[: int(limit)] if limit else out


def subsample_indices(n_frames: int, src_fps: float, target) -> tuple[np.ndarray, float]:
    """回傳抽幀後要用的原始幀索引，以及實際 fps。target='orig' 或數字。"""
    if target == "orig" or float(target) >= src_fps - 1e-6:
        return np.arange(n_frames), src_fps
    target = float(target)
    n_out = int(np.floor((n_frames - 1) / src_fps * target)) + 1
    idx = np.floor(np.arange(n_out) * src_fps / target + 0.5).astype(np.int64)
    idx = idx[idx < n_frames]
    return np.unique(idx), target
