"""ESL 實驗的偵測快取：每幀跑 YOLOv8n-Face 320 INT8，並存方法要讀的影像資料。

cache/<detector>/<dataset>/<video>/
  meta.json       fps、n_frames、orig_size、letterbox 幾何、偵測器設定
  dets.npz        frame [n]、boxes [n,4]（letterbox 320 輸入上的正規化座標）、scores [n]
  y320.npy        [T,320,320] uint8：送進偵測器那張 letterbox RGB 的亮度（cv2 RGB2GRAY = BT.601 定點公式）。
                  census 讀點時「讀 RGB 再換算亮度」和直接讀這張逐位元相同；預先存起來只是省得重算。
  small16.npy     [T,16,16] uint8：y320 每 20×20 區塊整數平均（(和 + 200) // 400），粗略差分用
  statues.npz     pix [P]、maxarea [T,P] int32：y160（y320 每 2×2 整數平均，(和 + 2) >> 2）和前一幀相減，
                  差值 > pix 的像素做 4 連通標記後最大區域的像素數（第 0 幀 = 0）
  gt.npz          人工標註（原圖正規化座標，換算見 gate_sim/esl/data.py）

用法：python -m gate_sim.esl.cache -c configs/base.yaml -c configs/esl.yaml [--datasets ...] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import PROJECT_ROOT, load_config
from ..detectors import make_detector
from ..video_io import VideoSource, list_videos


def cache_dir(cfg: dict, dataset: str, video: str) -> Path:
    from ..config import resolve_path

    return resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / dataset / video


FILES = ("meta.json", "dets.npz", "y320.npy", "small16.npy", "statues.npz")


def is_cached(cfg, dataset, video) -> bool:
    d = cache_dir(cfg, dataset, video)
    ok = all((d / f).exists() for f in FILES)
    if ok and cfg["datasets"][dataset].get("gt"):
        ok = (d / "gt.npz").exists()
    return ok


def block_mean(y: np.ndarray, f: int) -> np.ndarray:
    """[H,W] uint8 → [H/f, W/f] uint8，整數平均四捨五入（板上可用整數運算重現）。"""
    h, w = y.shape
    s = y.reshape(h // f, f, w // f, f).astype(np.uint32).sum((1, 3))
    n = f * f
    return ((s + n // 2) // n).astype(np.uint8)


def finalize_npy(tmp: Path, final: Path, n: int, chunk: int = 512):
    """把預先多配置幀數的 .npy 截成前 n 幀，不把整個陣列讀進記憶體。

    標頭改寫成 shape[0] = n 後長度不變（通常如此，標頭補齊到 64 byte）就直接改標頭、截斷檔案；
    否則分段複製。結果和 np.save(陣列[:n]) 逐位元相同。"""
    import io

    fmt = np.lib.format
    with open(tmp, "rb") as f:
        version = fmt.read_magic(f)
        rd = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        off = f.tell()
    new_shape = (n,) + tuple(shape[1:])
    buf = io.BytesIO()
    fmt.write_array_header_1_0(buf, {"descr": fmt.dtype_to_descr(dtype), "fortran_order": False, "shape": new_shape})
    hdr = buf.getvalue()
    if version == (1, 0) and not fortran and len(hdr) == off:
        with open(tmp, "r+b") as f:
            f.write(hdr)
            f.truncate(off + int(np.prod(new_shape)) * dtype.itemsize)
        os.replace(tmp, final)
        return
    src = np.load(tmp, mmap_mode="r")
    dst = fmt.open_memmap(final.with_name(final.name + ".part"), mode="w+", dtype=dtype, shape=new_shape)
    for a in range(0, n, chunk):
        dst[a:a + chunk] = src[a:min(n, a + chunk)]
        dst.flush()
    del dst, src
    os.replace(final.with_name(final.name + ".part"), final)
    tmp.unlink()


def statues_maxarea(prev160: np.ndarray, cur160: np.ndarray, pix_list) -> np.ndarray:
    d = cv2.absdiff(cur160, prev160)
    out = np.zeros(len(pix_list), np.int32)
    for i, p in enumerate(pix_list):
        m = (d > p).astype(np.uint8)
        if not m.any():
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        if n > 1:
            out[i] = int(stats[1:, cv2.CC_STAT_AREA].max())
    return out


def build(cfg: dict, dataset: str, src: VideoSource) -> str:
    d = cache_dir(cfg, dataset, src.name)
    d.mkdir(parents=True, exist_ok=True)
    det = make_detector(cfg["detector"])
    size = int(cfg["detector"]["input_size"][0])
    grid = int(cfg["preprocess"]["diff_grid"])
    sdown = int(cfg["preprocess"]["statues_down"])
    pix_list = [int(p) for p in cfg["methods"]["statues"]["pix"]]
    n_est = None
    if src.kind == "file":
        cap = cv2.VideoCapture(str(src.path))
        n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if src.max_frames:
            n_est = min(n_est, src.max_frames)
    else:
        n_est = len(src.files)
    n_alloc = n_est + 16                       # 影片的幀數欄位偶爾不準，多留一點，最後再裁
    tmp_y = d / "y320.tmp.npy"
    y_mm = np.lib.format.open_memmap(tmp_y, mode="w+", dtype=np.uint8, shape=(n_alloc, size, size))
    small = np.zeros((n_alloc, grid, grid), np.uint8)
    maxarea = np.zeros((n_alloc, len(pix_list)), np.int32)
    f_idx, f_boxes, f_scores = [], [], []
    orig_size, geo, prev160 = None, None, None
    n = 0
    for i, rgb in enumerate(src.iter_frames()):
        if i >= n_alloc:
            raise RuntimeError(f"{src.name}: more frames than expected ({n_alloc})")
        if orig_size is None:
            orig_size = [int(rgb.shape[1]), int(rgb.shape[0])]
        lb = det.resize(rgb)
        geo = det.geometry
        boxes, scores = det.detect_resized(lb)
        for b, s in zip(boxes, scores):
            f_idx.append(i)
            f_boxes.append(b)
            f_scores.append(s)
        y = cv2.cvtColor(lb, cv2.COLOR_RGB2GRAY)
        y_mm[i] = y
        if i % 500 == 499:
            y_mm.flush()                       # 讓寫過的頁面變乾淨，記憶體吃緊時系統可以直接丟掉
        small[i] = block_mean(y, size // grid)
        y160 = block_mean(y, sdown)
        if prev160 is not None:
            maxarea[i] = statues_maxarea(prev160, y160, pix_list)
        prev160 = y160
        n = i + 1
    y_mm.flush()
    del y_mm
    finalize_npy(tmp_y, d / "y320.npy", n)
    np.save(d / "small16.npy", small[:n])
    np.savez(d / "statues.npz", pix=np.array(pix_list, np.int32), maxarea=maxarea[:n])
    np.savez(d / "dets.npz", frame=np.array(f_idx, np.int32), boxes=np.array(f_boxes, np.float32).reshape(-1, 4),
             scores=np.array(f_scores, np.float32))
    meta = {"video": src.name, "source": str(src.path), "fps": src.fps, "n_frames": n, "orig_size": orig_size,
            "letterbox": geo, "detector": {k: v for k, v in cfg["detector"].items()},
            "det_input_bytes": det.input_bytes, "luma": "cv2.COLOR_RGB2GRAY (BT.601 fixed point)",
            "small": f"{grid}x{grid} block mean of y320", "statues_down": sdown}
    if cfg["datasets"][dataset].get("gt"):
        from ..gt import load_gt_multi

        b, gn, gv = load_gt_multi(cfg["datasets"][dataset], src, n, orig_size, PROJECT_ROOT)
        np.savez(d / "gt.npz", lm_boxes=b, n=gn, valid=gv)
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")   # 最後寫，代表完成
    return src.name


def _job(args):
    cfg, ds, src = args
    t0 = time.time()
    name = build(cfg, ds, src)
    return name, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    datasets = args.datasets or cfg["esl"]["datasets"]
    workers = args.workers or int(cfg["workers"])
    jobs, names = [], []
    for ds in datasets:
        vids = list_videos(cfg["datasets"][ds], PROJECT_ROOT)
        if args.limit:
            vids = vids[: args.limit]
        todo = [v for v in vids if not is_cached(cfg, ds, v.name)]
        print(f"[{ds}] {len(vids)} videos, {len(todo)} to build", flush=True)
        # 長影片先跑，平行時尾巴比較短
        for v in todo:
            jobs.append((cfg, ds, v))
            names.append(f"{ds}/{v.name}")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from ..run import run_isolated

    t0 = time.time()
    cnt = [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  cache {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        tmp = Path(cfg["paths"]["cache_dir"])
        from ..config import resolve_path

        run_isolated(_job, jobs, workers, done, resolve_path(tmp) / cfg["detector"]["name"] / "_tmp", names=names)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
