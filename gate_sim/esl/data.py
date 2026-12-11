"""讀 ESL 快取成一支影片的資料（座標一律是 letterbox 320 輸入上的正規化座標）。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..boxes import pad_boxes
from ..config import resolve_path
from ..detectors.yolov8_face import orig_to_lb
from ..methods.common import SeqData
from .cache import cache_dir


_WS_CAPPED = False


def cap_working_set(mb: int = 1024) -> None:
    """Windows：把本行程的實體記憶體上限設成 mb（硬上限）。y320 是 memmap，讀過的頁面超過上限就交回
    系統（standby，可回收），避免十幾個行程各自留住 1.5 GB 的映射頁。只影響分頁，不影響計算結果。"""
    global _WS_CAPPED
    if _WS_CAPPED or os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
    QUOTA_LIMITS_HARDWS_MIN_DISABLE, QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x2, 0x4
    k32.SetProcessWorkingSetSizeEx(k32.GetCurrentProcess(), 64 << 20, int(mb) << 20,
                                   QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE)
    _WS_CAPPED = True


def esl_root(cfg) -> Path:
    return resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"]


def load_dets(cfg, ds, video, T):
    z = np.load(cache_dir(cfg, ds, video) / "dets.npz")
    boxes = [np.zeros((0, 4), np.float32) for _ in range(T)]
    fr, bx = z["frame"], z["boxes"]
    if len(fr):
        order = np.argsort(fr, kind="stable")
        fr, bx = fr[order], bx[order]
        sp = np.searchsorted(fr, np.arange(T + 1))
        for t in range(T):
            boxes[t] = bx[sp[t]: sp[t + 1]]
    return boxes


def load_gt_lb(cfg, ds, video, meta, calib: dict | None):
    """人工標註 → (特徵點框 lb 座標 [T,G,4], 換算後框 lb 座標, n [T], valid [T])；沒有標註回傳 None。"""
    p = cache_dir(cfg, ds, video) / "gt.npz"
    if not p.exists():
        return None
    from ..gt import apply_calib, to_multi

    z = np.load(p)
    lm, n, valid = to_multi(z["lm_boxes"], z["valid"], z["n"] if "n" in z.files else None)
    T = int(meta["n_frames"])
    lm, n, valid = lm[:T], n[:T], valid[:T]
    cal = apply_calib(lm, calib) if calib else lm.copy()
    geo = meta["letterbox"]
    return orig_to_lb(lm, geo), orig_to_lb(cal, geo), n.astype(np.int32), valid.astype(bool)


def load_calib(cfg, ds):
    p = esl_root(cfg) / ds / "gt_calib.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def det_size(cfg) -> float:
    return float(cfg["detector"]["input_size"][0])


def wmin_px_of(cfg) -> float | None:
    """設定檔指定的最小評估框寬（320 輸入 px）；None = 用 0c 推出的 min_face.json。"""
    x = cfg.get("esl", {}).get("wmin_px")
    return None if x is None else float(x)


def load_threshold(cfg, px: float | None = None) -> dict:
    """px 或 esl.wmin_px 有值 → 直接用；否則讀 0c 的 min_face.json（34.0 px）。"""
    px = wmin_px_of(cfg) if px is None else float(px)
    if px is not None:
        return {"wmin_px": px, "wmin_norm": px / det_size(cfg), "source": "config"}
    p = esl_root(cfg) / "min_face.json"
    return {**json.loads(p.read_text(encoding="utf-8")), "source": "min_face.json"}


def ignore_name(px: float | None) -> str:
    """0d 不評估區域檔名：0c 門檻 = ignore.npz；其他門檻 = ignore_w<px>.npz。"""
    return "ignore.npz" if px is None else f"ignore_w{px:g}.npz"


def alt_thresholds(cfg) -> list:
    """主掃描要同時計算、寫到別的結果資料夾的門檻：[{px, results_dir}]。"""
    return [dict(px=float(a["px"]), results_dir=str(a["results_dir"])) for a in cfg.get("esl", {}).get("alt_thresholds") or []]


def load_ignore(cfg, ds, video, T, px: float | None = None):
    p = cache_dir(cfg, ds, video) / ignore_name(wmin_px_of(cfg) if px is None else px)
    if not p.exists():
        return None
    z = np.load(p)
    lst = [np.zeros((0, 4), np.float32) for _ in range(T)]
    fr, bx = z["frame"], z["boxes"]
    if len(fr):
        sp = np.searchsorted(fr, np.arange(T + 1))
        for t in range(T):
            lst[t] = bx[sp[t]: sp[t + 1]]
    return lst


@dataclass
class Video:
    dataset: str
    name: str
    T: int
    fps: float
    meta: dict
    seq: SeqData                       # 給 census / 差分 / orb_ncc / kalman 用（gray = y320、ref = YOLO 每幀結果）
    maxarea: np.ndarray                # [T, P] Statues 特徵
    statues_pix: list
    wmin: float                        # 最小評估框寬（正規化，÷320）
    gt_pad: np.ndarray | None = None   # 換算後標註框 [T,G,4]
    gt_n: np.ndarray | None = None
    gt_valid: np.ndarray | None = None
    ign_pad: np.ndarray | None = None  # 0d 不評估區域 [T,I,4]
    ign_n: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def load_video(cfg, ds, video, mmap=True, need_gt=True) -> Video:
    d = cache_dir(cfg, ds, video)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    T = int(meta["n_frames"])
    if mmap:
        cap_working_set()
    y = np.load(d / "y320.npy", mmap_mode="r" if mmap else None)
    small = np.load(d / "small16.npy").astype(np.float32)
    st = np.load(d / "statues.npz")
    dets = load_dets(cfg, ds, video, T)
    ref_pad, ref_n = pad_boxes(dets)
    seq = SeqData(dataset=ds, video=video, fps_label="orig", fps=float(meta["fps"]), frame_ids=np.arange(T),
                  gray=y, ref_list=dets, ref_pad=ref_pad, ref_n=ref_n, small=small,
                  diff_valid=np.ones(small.shape[1:], bool), det_input_bytes=int(meta["det_input_bytes"]), cfg=cfg)
    thr = load_threshold(cfg)
    v = Video(dataset=ds, name=video, T=T, fps=float(meta["fps"]), meta=meta, seq=seq, maxarea=st["maxarea"],
              statues_pix=[int(p) for p in st["pix"]], wmin=float(thr["wmin_norm"]))
    if need_gt and cfg["datasets"][ds].get("gt"):
        g = load_gt_lb(cfg, ds, video, meta, load_calib(cfg, ds))
        if g is not None:
            _, cal, n, valid = g
            v.gt_pad, v.gt_n, v.gt_valid = cal, np.where(valid, n, 0).astype(np.int32), valid
            ign = load_ignore(cfg, ds, video, T)
            if ign is not None:
                v.ign_pad, v.ign_n = pad_boxes(ign)
    return v
