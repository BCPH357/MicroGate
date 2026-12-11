"""從已核准的資料集抽 RGB 影格，給偵測器 INT8 量化當校正資料（cache/ 底下，不進版本庫：含受試者的臉）。

每個資料集隨機挑影片與幀號（固定 seed），另外切出一份不重疊的 held-out 幀給量化前後的 sanity check。
用法：python scripts/extract_calib_frames.py [--per-dataset 120] [--holdout 40]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gate_sim.config import load_config  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402

DATASETS = ["vw300", "ami", "chokepoint", "mcd_rppg"]


def grab(src, idx):
    if src.kind == "images":
        bgr = cv2.imdecode(np.fromfile(str(src.files[idx]), dtype=np.uint8), cv2.IMREAD_COLOR)
        return bgr
    cap = cv2.VideoCapture(str(src.path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, bgr = cap.read()
    cap.release()
    return bgr if ok else None


def n_frames(src):
    if src.kind == "images":
        return len(src.files)
    cap = cv2.VideoCapture(str(src.path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if src.max_frames:
        n = min(n, src.max_frames)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=120)
    ap.add_argument("--holdout", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs" / "base.yaml")
    out = ROOT / "cache" / "yolo_calib"
    rng = random.Random(args.seed)
    manifest = []
    for ds in DATASETS:
        srcs = list_videos(cfg["datasets"][ds], ROOT)
        if not srcs:
            print(f"{ds}: no videos, skipped")
            continue
        # 先把影片分成校正組／held-out 組，held-out 幀不會和校正幀來自同一支影片
        rng.shuffle(srcs)
        n_hold_vid = max(1, len(srcs) // 5)
        groups = {"holdout": srcs[:n_hold_vid], "calib": srcs[n_hold_vid:]}
        for split, n_want in (("calib", args.per_dataset), ("holdout", args.holdout)):
            got = 0
            tries = 0
            while got < n_want and tries < n_want * 5:
                tries += 1
                src = rng.choice(groups[split])
                n = n_frames(src)
                if n <= 0:
                    continue
                idx = rng.randrange(n)
                bgr = grab(src, idx)
                if bgr is None:
                    continue
                d = out / split / ds
                d.mkdir(parents=True, exist_ok=True)
                fn = d / f"{src.name}_{idx:06d}.png"
                cv2.imencode(".png", bgr)[1].tofile(str(fn))
                manifest.append({"split": split, "dataset": ds, "video": src.name, "frame": idx,
                                 "file": str(fn.relative_to(ROOT)).replace("\\", "/")})
                got += 1
            print(f"{ds} {split}: {got} frames")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {len(manifest)} frames to {out}")


if __name__ == "__main__":
    main()
