"""YOLOv8n-Face 320 INT8（lindevs 權重，ultralytics format="stedgeai" 匯出的 QDQ ONNX；和 results/stedgeai 編譯的是同一個檔）。

前處理（和 INT8 量化校正時 ultralytics 的流程逐步相同，PC 與板上都照這個規格）：
  1. 長邊縮到 320：r = 320 / max(H0, W0)；新尺寸 (min(ceil(W0·r), 320), min(ceil(H0·r), 320))；
     cv2.resize INTER_LINEAR（r = 1 時不縮）。
  2. letterbox：置中補邊，補邊值 114（三個通道相同）；上 = round(dh/2 - 0.1)、下 = round(dh/2 + 0.1)，
     左右同理（Python round，和 ultralytics LetterBox 相同）。
  3. RGB、÷255、NCHW 送進模型（模型第一層 QuantizeLinear scale = 1/255、zp = -128，等於直接用 uint8 像素 - 128）。
後處理：輸出 [5, 2100] = cx, cy, w, h（已除以輸入尺寸，[0,1]）與分數；分數 ≥ conf、貪婪 NMS、最多 max_detections 個框。

座標約定：框一律用「letterbox 後 320×320 偵測器輸入」上的正規化座標 [0,1]，census、差分、評估都用同一套座標。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..boxes import nms


def letterbox_geometry(w0: int, h0: int, size: int = 320) -> dict:
    """回傳縮放後尺寸與補邊（和 ultralytics load_image + LetterBox(scaleup=False, center=True) 相同）。"""
    r = size / max(h0, w0)
    if r != 1:
        w, h = min(math.ceil(w0 * r), size), min(math.ceil(h0 * r), size)
    else:
        w, h = w0, h0
    # LetterBox：r2 = min(size/h, size/w, 1)；scaleup=False
    r2 = min(size / h, size / w, 1.0)
    nw, nh = max(round(w * r2), 1), max(round(h * r2), 1)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return {"w0": int(w0), "h0": int(h0), "w1": int(w), "h1": int(h), "w2": int(nw), "h2": int(nh),
            "top": int(top), "bottom": int(bottom), "left": int(left), "right": int(right), "size": int(size)}


def letterbox(rgb: np.ndarray, geo: dict, pad: int = 114) -> np.ndarray:
    img = rgb
    if (geo["w1"], geo["h1"]) != (geo["w0"], geo["h0"]):
        img = cv2.resize(img, (geo["w1"], geo["h1"]), interpolation=cv2.INTER_LINEAR)
    if (geo["w2"], geo["h2"]) != (geo["w1"], geo["h1"]):
        img = cv2.resize(img, (geo["w2"], geo["h2"]), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(img, geo["top"], geo["bottom"], geo["left"], geo["right"], cv2.BORDER_CONSTANT,
                              value=(pad, pad, pad))


def orig_to_lb(boxes_norm: np.ndarray, geo: dict) -> np.ndarray:
    """原圖正規化座標 → letterbox 輸入正規化座標（逐軸線性，IoU 不變）。"""
    b = np.asarray(boxes_norm, np.float64)
    sx, sy = geo["w2"] / geo["size"], geo["h2"] / geo["size"]
    ox, oy = geo["left"] / geo["size"], geo["top"] / geo["size"]
    out = b.copy()
    out[..., 0::2] = b[..., 0::2] * sx + ox
    out[..., 1::2] = b[..., 1::2] * sy + oy
    return out.astype(np.float32)


class YoloFaceDetector:
    def __init__(self, cfg: dict):
        import onnxruntime as ort

        from ..config import resolve_path

        self.cfg = cfg
        self.size = int(cfg["input_size"][0])
        self.pad = int(cfg.get("letterbox_pad", 114))
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(cfg.get("num_threads", 1))
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(resolve_path(cfg["model_path"])), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.conf = float(cfg["conf_thresh"])
        self.nms_iou = float(cfg["nms_thresh"])
        self.max_det = int(cfg["max_detections"])
        self._geo = None

    @property
    def input_bytes(self) -> int:
        return self.size * self.size * 3

    def resize(self, rgb: np.ndarray) -> np.ndarray:
        h0, w0 = rgb.shape[:2]
        if self._geo is None or (self._geo["w0"], self._geo["h0"]) != (w0, h0):
            self._geo = letterbox_geometry(w0, h0, self.size)
        return letterbox(rgb, self._geo, self.pad)

    @property
    def geometry(self) -> dict:
        return self._geo

    def detect_resized(self, rgb_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = rgb_in.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.sess.run(None, {self.inp: x})[0][0]          # [5, A]
        s = out[4]
        m = s >= self.conf
        if not m.any():
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        cx, cy, w, h = out[0, m], out[1, m], out[2, m], out[3, m]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).astype(np.float64)
        scores = s[m].astype(np.float64)
        keep = nms(boxes, scores, self.nms_iou, self.max_det)
        return np.clip(boxes[keep], 0.0, 1.0).astype(np.float32), scores[keep].astype(np.float32)

    def detect(self, rgb: np.ndarray):
        return self.detect_resized(self.resize(rgb))
