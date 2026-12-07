"""ST model zoo BlazeFace front 128 (INT8, float I/O) 偵測器。

解碼照 stm32ai-modelzoo-services/face_detection/tf/src/postprocessing/postprocess.py
的 decode_facedetect_front_predictions（MediaPipe SSD anchors，strides [8,16,16,16]）。
回傳的框為正規化座標 [x1,y1,x2,y2] ∈ [0,1]（相對偵測器輸入，也就是相對整張畫面，因為是 fit 拉伸）。
"""
from __future__ import annotations

import cv2
import numpy as np

from ..boxes import nms

_INTERP = {"bilinear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST, "area": cv2.INTER_AREA}


def _ssd_anchors(input_w=128, input_h=128, strides=(8, 16, 16, 16), offset=0.5):
    anchors = []
    layer_id = 0
    n = len(strides)
    while layer_id < n:
        last = layer_id
        repeats = 0
        while last < n and strides[last] == strides[layer_id]:
            last += 1
            repeats += 2  # interpolated_scale_aspect_ratio == 1.0
        stride = strides[layer_id]
        fh, fw = input_h // stride, input_w // stride
        for y in range(fh):
            yc = (y + offset) / fh
            for x in range(fw):
                xc = (x + offset) / fw
                anchors.extend([(xc, yc)] * repeats)
        layer_id = last
    return np.array(anchors, dtype=np.float32)


class BlazeFaceDetector:
    def __init__(self, cfg: dict):
        from ai_edge_litert.interpreter import Interpreter

        self.cfg = cfg
        self.in_w, self.in_h = cfg["input_size"]
        self.interp = Interpreter(model_path=str(cfg["model_path"]), num_threads=int(cfg.get("num_threads", 1)))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()
        self.anchors = _ssd_anchors(self.in_w, self.in_h)
        self.scale = float(cfg["rescale_scale"])
        self.offset = float(cfg["rescale_offset"])
        self.interp_flag = _INTERP[cfg.get("interpolation", "bilinear")]
        assert cfg.get("resize_mode", "fit") == "fit", "只實作 ST 的 fit（直接拉伸）"
        assert cfg.get("color_mode", "rgb") == "rgb"

    @property
    def input_bytes(self) -> int:
        return self.in_w * self.in_h * 3

    def resize(self, rgb: np.ndarray) -> np.ndarray:
        return cv2.resize(rgb, (self.in_w, self.in_h), interpolation=self.interp_flag)

    def detect_resized(self, rgb_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = rgb_in.astype(np.float32) * self.scale + self.offset
        self.interp.set_tensor(self.inp["index"], x[None])
        self.interp.invoke()
        outs = [self.interp.get_tensor(o["index"])[0] for o in self.outs]
        # 依形狀排序：(512,16),(512,1),(384,16),(384,1)
        outs.sort(key=lambda a: (a.shape[0], a.shape[1]), reverse=True)
        out = np.concatenate([np.concatenate([outs[0], outs[1]], 1), np.concatenate([outs[2], outs[3]], 1)], 0)
        raw = out[:, :4].astype(np.float32) / float(self.in_w)
        cx = raw[:, 0] + self.anchors[:, 0]
        cy = raw[:, 1] + self.anchors[:, 1]
        w, h = raw[:, 2], raw[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        scores = 1.0 / (1.0 + np.exp(-np.clip(out[:, 16], -80, 80)))
        m = scores >= float(self.cfg["conf_thresh"])
        boxes, scores = boxes[m], scores[m]
        if len(boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        keep = nms(boxes, scores, float(self.cfg["nms_thresh"]), int(self.cfg["max_detections"]))
        boxes = np.clip(boxes[keep], 0.0, 1.0).astype(np.float32)
        return boxes, scores[keep].astype(np.float32)

    def detect(self, rgb: np.ndarray):
        return self.detect_resized(self.resize(rgb))
