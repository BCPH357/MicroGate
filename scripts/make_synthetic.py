"""從 MCD-rPPG 的真實幀合成測試片段（png 序列），用於健全性檢查與量測新臉延遲。

每個來源幀產生：
  static_*      靜止畫面（完全相同的幀）
  static_noise_* 靜止畫面 + 每幀獨立高斯雜訊 σ=2（模擬感測器雜訊）
  pan_*         整張畫面等速水平平移（次像素，warpAffine），無雜訊
  enter_*       臉從畫面右側滑入：視窗從「強模糊背景」平移到原畫面，之後靜止；σ=2 雜訊
  cutin_*       前段是強模糊背景（偵測不到臉），之後突然切成清楚畫面；σ=2 雜訊
  second_*      畫面中已有一張臉（靜止），另一位受試者的頭肩區塊從右側滑入並停住；σ=2 雜訊
                （變體 B「框外差分抓新臉」要處理的情境：已有臉在追蹤時，又有新臉進入）

用法：python scripts/make_synthetic.py [--types static pan enter cutin second]
（只產生指定的類型，不刪除其他類型已存在的片段；second_* 用自己的亂數種子，不影響其他片段）
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_sim.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402


def write_seq(out_dir: Path, frames):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, rgb in enumerate(frames):
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        buf.tofile(str(out_dir / f"{i:06d}.png"))


def shift(img, dx, dy=0.0):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def noisy(img, rng, sigma):
    if sigma <= 0:
        return img
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--types", nargs="*", default=["static", "pan", "enter", "cutin", "second"])
    args = ap.parse_args()
    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml", PROJECT_ROOT / "configs" / "synthetic.yaml"])
    sc = cfg["synthetic_gen"]
    out_root = resolve_path(cfg["datasets"]["synthetic"]["path"])
    vids = list_videos(cfg["datasets"][sc["source_dataset"]], PROJECT_ROOT)
    sigma = float(sc["noise_sigma"])
    old = {"static", "pan", "enter", "cutin"} & set(args.types)
    if old:
        if old != {"static", "pan", "enter", "cutin"}:
            raise SystemExit("static/pan/enter/cutin 共用同一個亂數序列，要重產就四種一起產")
        for d in out_root.glob("*"):
            if d.is_dir() and d.name.split("_")[0] in ("static", "pan", "enter", "cutin"):
                shutil.rmtree(d)
        make_basic(cfg, sc, vids, out_root, sigma)
    if "second" in args.types:
        make_second(cfg, sc, vids, out_root, sigma)


def make_second(cfg, sc, vids, out_root, sigma):
    from gate_sim.cache import load_cache

    rng = np.random.default_rng(int(sc["seed"]) + 1000)
    for d in out_root.glob("second_*"):
        shutil.rmtree(d)
    srcs = [int(v) for v in sc["source_videos"]]
    fidx = int(sc["source_frame"])
    pre_list = sc["second_pre_len"] if isinstance(sc["second_pre_len"], list) else [sc["second_pre_len"]]
    for (a, b), n_pre in [(ab, p) for ab in zip(srcs, srcs[1:] + srcs[:1]) for p in pre_list]:
        base = vids[a].read_frame(fidx)
        H, W = base.shape[:2]
        other = vids[b].read_frame(fidx)
        _, _, boxes = load_cache(cfg, sc["source_dataset"], vids[b].name)
        x1, y1, x2, y2 = boxes[fidx][0] * np.array([W, H, W, H])
        cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        ex, ey = float(sc["second_expand_w"]), float(sc["second_expand_h"])
        cx1, cx2 = int(max(0, cx - bw * ex / 2)), int(min(W, cx + bw * ex / 2))
        cy1, cy2 = int(max(0, cy - bh * ey * 0.45)), int(min(H, cy + bh * ey * 0.55))
        patch = other[cy1:cy2, cx1:cx2]
        max_w = int(float(sc["second_max_width"]) * W)
        if patch.shape[1] > max_w:                              # 太大的頭肩區塊縮小，避免蓋住原本的臉
            s = max_w / patch.shape[1]
            patch = cv2.resize(patch, (max_w, int(patch.shape[0] * s)), interpolation=cv2.INTER_AREA)
        ph, pw = patch.shape[:2]
        y_dst = int(min(H - ph, max(0, cy1)))
        _, _, base_boxes = load_cache(cfg, sc["source_dataset"], vids[a].name)
        base_cx = float(base_boxes[fidx][0][[0, 2]].mean())     # 原本那張臉的中心（正規化）
        from_right = base_cx < 0.5                               # 從遠離原本那張臉的一側滑入
        margin = int(sc["second_margin_px"])
        n_in, n_hold, n_pre = int(sc["second_enter_len"]), int(sc["hold_len"]), int(n_pre)
        frames = []
        for t in range(n_pre + n_in + n_hold):
            k = min(max(t - n_pre, 0), n_in) / n_in
            img = base.copy()
            if from_right:
                x_dst = int(round(W + (W - pw - margin - W) * k))   # 左緣從 W 滑到 W-pw-margin
                vis = min(pw, W - x_dst)
                if vis > 0:
                    img[y_dst : y_dst + ph, x_dst : x_dst + vis] = patch[:, :vis]
            else:
                x_right = int(round((margin + pw) * k))                # 右緣從 0 滑到 margin+pw
                vis = min(pw, x_right)
                if vis > 0:
                    img[y_dst : y_dst + ph, x_right - vis : x_right] = patch[:, pw - vis :]
            frames.append(noisy(img, rng, sigma))
        write_seq(out_root / f"second_s{a:03d}_s{b:03d}_p{n_pre:03d}", frames)
        print("done second", vids[a].name, "+", vids[b].name, flush=True)


def make_basic(cfg, sc, vids, out_root, sigma):
    rng = np.random.default_rng(int(sc["seed"]))
    for vi in sc["source_videos"]:
        src = vids[int(vi)]
        base = src.read_frame(int(sc["source_frame"]))
        H, W = base.shape[:2]
        tag = f"s{int(vi):03d}"
        blur = cv2.GaussianBlur(base, (0, 0), float(sc["blur_sigma"]))

        write_seq(out_root / f"static_{tag}", [base] * int(sc["static_len"]))
        write_seq(out_root / f"static_noise_{tag}", [noisy(base, rng, sigma) for _ in range(int(sc["static_len"]))])

        v = float(sc["pan_speed_px"])
        write_seq(out_root / f"pan_{tag}", [shift(base, v * t) for t in range(int(sc["pan_len"]))])

        canvas = np.concatenate([blur, base], axis=1)       # 左邊模糊背景、右邊原畫面
        n_in, n_hold = int(sc["enter_len"]), int(sc["hold_len"])
        frames = []
        for t in range(n_in + n_hold):
            x = W * min(t, n_in) / n_in                      # 視窗左緣 0 -> W
            M = np.float32([[1, 0, -x], [0, 1, 0]])
            win = cv2.warpAffine(canvas, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            frames.append(noisy(win, rng, sigma))
        write_seq(out_root / f"enter_{tag}", frames)

        n_bg = int(sc["cutin_bg_len"])
        frames = [noisy(blur, rng, sigma) for _ in range(n_bg)] + [noisy(base, rng, sigma) for _ in range(n_hold)]
        write_seq(out_root / f"cutin_{tag}", frames)
        print("done", src.name, flush=True)


if __name__ == "__main__":
    main()
