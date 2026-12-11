"""P6–P9 共用：flash 映像讀取、letterbox 影格、偵測器輸出解碼（和板上 C 版同一套算法）、工具路徑。"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gate_sim.boxes import iou_matrix, nms  # noqa: E402

OUT = ROOT / "results" / "n6"
FLASH = ROOT / "cache" / "n6_flash"
BUILD = ROOT / "cache" / "n6_build"
STEDGEAI = Path("C:/ST/STEdgeAI/4.1/Utilities/windows/stedgeai.exe")
CUBEPROG = Path("C:/Program Files/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI.exe")
MODEL = ROOT / "models" / "yolov8n_face_320" / "yolov8n_face_320_qdq_int8_stedgeai.onnx"
NEURALART = "face_deploy@C:/n6_face/n6/fw/mpool/user_neuralart_face.json"
# 部署版編譯選項（P6）：輸入 uint8、channel-last、由應用程式提供輸入緩衝；權重在 flash 尾端 0x77D00000
GEN_OPTS = ["--target", "stm32n6", "--st-neural-art", NEURALART, "--c-api", "st-ai",
            "--inputs-ch-position", "chlast", "--input-data-type", "uint8", "--no-inputs-allocation"]
OUT_SCALE, OUT_ZP = np.float32(0.00434050057083368), -128   # network.c 的輸出量化參數
CONF, NMS_IOU, MAX_DET = 0.5, 0.5, 20


def flash_meta(ds: str) -> dict:
    return json.loads((OUT / "P5_flash" / f"{ds}_clips.json").read_text(encoding="utf-8"))


def read_header(img: bytes) -> list[dict]:
    magic, ver, n, fw, fh, pad = struct.unpack_from("<8sIIHHB", img, 0)
    assert magic == b"N6CLIPS\0" and ver == 1 and (fw, fh, pad) == (320, 320, 114)
    out = []
    for i in range(n):
        name, fps, nf, aw, ah, left, top, fb, off = struct.unpack_from("<24sIIHHHHII", img, 32 + 64 * i)
        out.append(dict(name=name.rstrip(b"\0").decode(), fps=fps / 1000, n_frames=nf, act_w=aw, act_h=ah, left=left, top=top,
                        frame_bytes=fb, data_offset=off))
    return out


def clip_frames(ds: str, clip_idx: int, idx=None) -> np.ndarray:
    """回傳 letterbox 後 320×320×3 uint8（補邊 114），和板上 DMA 搬進預填 114 緩衝區的結果相同。"""
    p = FLASH / f"{ds}_clips.bin"
    with open(p, "rb") as f:
        hdr = f.read(4096)
        c = read_header(hdr)[clip_idx]
        idx = range(c["n_frames"]) if idx is None else idx
        out = np.full((len(idx), 320, 320, 3), 114, np.uint8)
        for k, i in enumerate(idx):
            f.seek(c["data_offset"] + i * c["frame_bytes"])
            a = np.frombuffer(f.read(c["frame_bytes"]), np.uint8).reshape(c["act_h"], c["act_w"], 3)
            out[k, c["top"]: c["top"] + c["act_h"], c["left"]: c["left"] + c["act_w"]] = a
    return out


def decode_q(q: np.ndarray):
    """int8 輸出 [5, 2100] → (boxes [n,4] 正規化 xyxy, scores)；反量化在 float32（和 ONNX DequantizeLinear 一致）。"""
    q = np.asarray(q).reshape(5, -1)
    out = (q.astype(np.float32) - np.float32(OUT_ZP)) * OUT_SCALE
    return decode_f(out)


def decode_f(out: np.ndarray):
    """和 gate_sim/detectors/yolov8_face.py detect_resized 相同。"""
    s = out[4]
    m = s >= CONF
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    cx, cy, w, h = out[0, m], out[1, m], out[2, m], out[3, m]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).astype(np.float64)
    scores = s[m].astype(np.float64)
    keep = nms(boxes, scores, NMS_IOU, MAX_DET)
    return np.clip(boxes[keep], 0.0, 1.0).astype(np.float32), scores[keep].astype(np.float32)


def compare_boxes(pairs):
    """pairs: [(boxes_a, scores_a, boxes_b, scores_b)] → 逐幀框比對統計（座標以 320 px 計）。"""
    from scipy.optimize import linear_sum_assignment

    same_n, max_dpx, min_iou, max_ds, n_boxes = 0, 0.0, 1.0, 0.0, 0
    for ba, sa, bb, sb in pairs:
        same_n += int(len(ba) == len(bb))
        if len(ba) and len(bb):
            iou = iou_matrix(ba.astype(np.float64), bb.astype(np.float64))
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c):
                n_boxes += 1
                min_iou = min(min_iou, float(iou[i, j]))
                max_dpx = max(max_dpx, float(np.abs(ba[i] - bb[j]).max() * 320))
                max_ds = max(max_ds, float(abs(sa[i] - sb[j])))
    return dict(frames=len(pairs), same_count=same_n, matched_boxes=n_boxes, max_coord_diff_px=round(max_dpx, 4),
                min_iou=round(min_iou, 6) if n_boxes else None, max_score_diff=round(max_ds, 6))


def run(cmd, log: Path, timeout=None, cwd=None) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=cwd)
    return p.returncode
