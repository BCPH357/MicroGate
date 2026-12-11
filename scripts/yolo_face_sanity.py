"""量化後的 YOLOv8n-Face 320 還偵測得到臉嗎？在 held-out 影格上比較 float、INT8 QDQ 與 BlazeFace（快取）。

held-out 影格來自 scripts/extract_calib_frames.py 的 manifest（和校正影格不同支影片）；這裡依幀號循序重讀影片，
避免 AVI seek 不準。GT 用原始（未經 calibrate_gt 換算）的標註框；因為各資料集框的畫法和偵測器不同，
「抓到」定義為偵測框中心落在 GT 框內且 GT 框中心落在偵測框內（不用 IoU 門檻）。
這只是 sanity check，不是正式的準確度評估。

需要 onnxruntime（.venv_export 有）：
  .venv_export/Scripts/python.exe scripts/yolo_face_sanity.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gate_sim.boxes import iou_matrix, nms  # noqa: E402
from gate_sim.cache import load_cache, load_gt_cache  # noqa: E402
from gate_sim.config import load_config  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402

MODELS = {
    "float": ROOT / "models/yolov8n_face_320/yolov8n_face_320_float_stedgeai.onnx",
    "int8": ROOT / "models/yolov8n_face_320/yolov8n_face_320_qdq_int8_stedgeai.onnx",
}
IMGSZ = 320
CONF = 0.5   # 和 BlazeFace 設定相同
NMS_IOU = 0.5


def letterbox(rgb, size=IMGSZ):
    h, w = rgb.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out, r, left, top


def yolo_detect(sess, rgb):
    h, w = rgb.shape[:2]
    img, r, left, top = letterbox(rgb)
    x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # [5, 2100]：cx, cy, w, h（÷輸入尺寸）, score
    cx, cy, bw, bh, s = out * np.array([IMGSZ, IMGSZ, IMGSZ, IMGSZ, 1.0], np.float32)[:, None]
    m = s >= CONF
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    b = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)[m]
    s = s[m]
    keep = nms(b, s, NMS_IOU, 50)
    b, s = b[keep], s[keep]
    b = (b - np.array([left, top, left, top])) / r / np.array([w, h, w, h])  # → 原圖正規化座標
    return np.clip(b, 0, 1).astype(np.float32), s.astype(np.float32)


def centers_match(det, gt):
    """[n,4] × [m,4] → bool [n,m]：雙方中心互相落在對方框內。"""
    if len(det) == 0 or len(gt) == 0:
        return np.zeros((len(det), len(gt)), bool)
    dc = (det[:, :2] + det[:, 2:]) / 2
    gc = (gt[:, :2] + gt[:, 2:]) / 2
    a = (dc[:, None, 0] >= gt[None, :, 0]) & (dc[:, None, 0] <= gt[None, :, 2]) & \
        (dc[:, None, 1] >= gt[None, :, 1]) & (dc[:, None, 1] <= gt[None, :, 3])
    b = (gc[None, :, 0] >= det[:, None, 0]) & (gc[None, :, 0] <= det[:, None, 2]) & \
        (gc[None, :, 1] >= det[:, None, 1]) & (gc[None, :, 1] <= det[:, None, 3])
    return a & b


def count_match(det, gt):
    """貪婪一對一配對：回傳 (配到的 GT 數, 沒配到的偵測數)。"""
    M = centers_match(det, gt)
    used_d, hit = set(), 0
    for j in range(M.shape[1]):
        for i in np.flatnonzero(M[:, j]):
            if i not in used_d:
                used_d.add(i)
                hit += 1
                break
    return hit, len(det) - len(used_d)


def read_frames(src, wanted):
    wanted = sorted(set(wanted))
    out = {}
    if src.kind == "images":
        for i in wanted:
            out[i] = cv2.cvtColor(cv2.imdecode(np.fromfile(str(src.files[i]), np.uint8), cv2.IMREAD_COLOR),
                                  cv2.COLOR_BGR2RGB)
        return out
    cap = cv2.VideoCapture(str(src.path))
    i, last = 0, wanted[-1]
    while i <= last:
        ok, bgr = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(ROOT / "configs" / "base.yaml")
    manifest = json.loads((ROOT / "cache/yolo_calib/manifest.json").read_text(encoding="utf-8"))
    hold = [m for m in manifest if m["split"] == "holdout"]
    sess = {k: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for k, p in MODELS.items()}

    by_vid = defaultdict(list)
    for m in hold:
        by_vid[(m["dataset"], m["video"])].append(m["frame"])

    stats = defaultdict(lambda: defaultdict(float))
    agree = []  # float vs int8 的最佳 IoU
    for (ds, vid), frames in sorted(by_vid.items()):
        src = {s.name: s for s in list_videos(cfg["datasets"][ds], ROOT)}[vid]
        imgs = read_frames(src, frames)
        _, _, bf_boxes = load_cache(cfg, ds, vid)
        gtc = load_gt_cache(cfg, ds, vid)
        for f in frames:
            if f not in imgs:
                continue
            rgb = imgs[f]
            dets = {k: yolo_detect(s, rgb)[0] for k, s in sess.items()}
            dets["blazeface"] = np.asarray(bf_boxes[f], np.float32).reshape(-1, 4)
            if len(dets["float"]) and len(dets["int8"]):
                agree.extend(iou_matrix(dets["float"], dets["int8"]).max(1).tolist())
            st = stats[ds]
            st["frames"] += 1
            for k, d in dets.items():
                st[f"{k}_dets"] += len(d)
                st[f"{k}_any"] += len(d) > 0
            if gtc is not None:
                lm, n, valid = gtc
                if not valid[f]:
                    continue
                g = lm[f][: int(n[f])].reshape(-1, 4)
                st["gt_frames"] += 1
                st["gt_faces"] += len(g)
                for k, d in dets.items():
                    hit, fp = count_match(d, g)
                    st[f"{k}_hit"] += hit
                    st[f"{k}_fp"] += fp

    lines = ["# YOLOv8n-Face 320 量化 sanity check（held-out 影格）", "",
             f"conf ≥ {CONF}、NMS IoU {NMS_IOU}；BlazeFace 是既有快取（ST 前處理、conf 0.5）。",
             "「抓到」＝偵測框與原始 GT 框的中心互相落在對方框內（各資料集框的畫法不同，不用 IoU）。", "",
             "| 資料集 | 影格 | 有 GT 的影格 / 臉 | 模型 | 抓到 GT 臉 | 多出的框 | 有輸出框的影格 |",
             "|---|---|---|---|---|---|---|"]
    for ds, st in stats.items():
        for k in ("float", "int8", "blazeface"):
            has_gt = st["gt_faces"] > 0
            rec = f"{int(st[f'{k}_hit'])}/{int(st['gt_faces'])}" if has_gt else "—（無 GT）"
            fp = str(int(st[f"{k}_fp"])) if has_gt else "—"
            gtcell = f"{int(st['gt_frames'])} / {int(st['gt_faces'])}" if has_gt else "—"
            lines.append(f"| {ds} | {int(st['frames'])} | {gtcell} | {k} | {rec} | {fp} | "
                         f"{int(st[f'{k}_any'])}/{int(st['frames'])} |")
    if agree:
        a = np.array(agree)
        lines += ["", f"float 與 INT8 的框對應（float 每個框配上最近的 INT8 框）：n={len(a)}，"
                      f"IoU 中位數 {np.median(a):.3f}，平均 {a.mean():.3f}，<0.5 的比例 {np.mean(a < 0.5):.3f}"]
    out = ROOT / "results" / "stedgeai" / "yolo_face_sanity.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
