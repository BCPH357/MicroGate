"""把第三方 YOLOv8n-Face（lindevs，MIT，WIDER FACE 訓練）匯出成 ST Edge AI Core 可吃的 320x320 模型。

用 ultralytics 內建的 format="stedgeai"（ST 合作的匯出路徑）：
  - 框座標除以輸入尺寸正規化到 [0, 1]，和類別分數共用一個 INT8 scale；
  - quantize=8 時以 onnxruntime quantize_static 做整張圖 QDQ、權重 per-channel INT8（和 ST 官方
    yolov8_320_qdq_int8_od_coco-person.onnx 同一種格式）。
校正影格來自 scripts/extract_calib_frames.py（cache/yolo_calib/calib，三個已核准資料集）。

只能在 .venv_export（torch + ultralytics）下跑：
  .venv_export/Scripts/python.exe scripts/export_yolov8n_face.py
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "third_party" / "yolov8n-face-lindevs.pt"
WEIGHTS_SHA256 = "b038ca653b503453a94f6e12d76feca6840b2a97d7a1322b4498c5e922f29832"  # lindevs README 公布值
CALIB_DIR = ROOT / "cache" / "yolo_calib"
OUT = ROOT / "models" / "yolov8n_face_320"
IMGSZ = 320
OPSET = 17  # 和 ST 官方 YOLOv8 QDQ 模型相同


def main():
    h = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    assert h == WEIGHTS_SHA256, f"權重雜湊不符：{h}"

    # ultralytics 校正資料用 data yaml 的 val 資料夾（沒有標註檔也能當校正用）
    calib_yaml = CALIB_DIR / "calib.yaml"
    calib_yaml.write_text(
        f"path: {CALIB_DIR.as_posix()}\ntrain: calib\nval: calib\nnames:\n  0: face\n", encoding="utf-8")

    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    for quant in (None, 8):
        work = OUT / ("_work_int8" if quant else "_work_float")
        work.mkdir(exist_ok=True)
        src = work / WEIGHTS.name
        shutil.copy2(WEIGHTS, src)  # ultralytics 把輸出寫在權重旁邊
        kw = dict(format="stedgeai", imgsz=IMGSZ, opset=OPSET, batch=1, simplify=True, device="cpu")
        if quant:
            kw.update(quantize=8, data=str(calib_yaml), fraction=1.0)
        f = Path(YOLO(str(src)).export(**kw))
        dst = OUT / f"yolov8n_face_{IMGSZ}_{'qdq_int8' if quant else 'float'}_stedgeai.onnx"
        shutil.move(str(f), dst)
        shutil.rmtree(work)
        print(f"-> {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
