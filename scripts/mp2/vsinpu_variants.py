"""MP2 第 1 步的診斷：ONNX Runtime VSINPU 跑逐張量模型時當掉，找原因用的子模型與「計算等價」的改寫版。

只寫到 cache/mp2_pt/diag/（不進 git），不動 models/ 裡的部署模型。
  子模型（onnx.utils.extract_model，從輸入切到某一層）：sub_backbone（到 SPPF cv1）、o_m9pool／o_m9（到 SPPF 的第一個 MaxPool／SPPF 結束）、
    c1_neck（頸部三個輸出）；n_* = 同樣切點但 MaxPool 拿掉 dilations 屬性。
  改寫版（整個模型）：
    v_roi          Resize 的 roi 輸入原本是空字串 ''，改成一個明確的空 float 張量（ONNX 規格兩者等價；roi 只在 tf_crop_and_resize 用）
    v_roi_nodil    v_roi ＋ 3 個 MaxPool 拿掉 dilations=[1,1]（= 預設值）
    v_sizes_nodil  v_roi_nodil ＋ Resize 改用 sizes 輸入（不用 scales）
最後在 PC 的 ONNX Runtime CPU 上核對：改寫版和原模型的輸出逐位相同（4 張隨機輸入 ＋ 30 張重播片段真實影格）。

用法：.venv/Scripts/python.exe scripts/mp2/vsinpu_variants.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "models" / "yolov8n_face_320" / "yolov8n_face_320_qdq_int8_pertensor_stedgeai.onnx"
OUT = ROOT / "cache" / "mp2_pt" / "diag"
D = lambda s: s + "_DequantizeLinear_Output"


def drop_dilations(m):
    for n in m.graph.node:
        if n.op_type == "MaxPool":
            keep = [a for a in n.attribute if a.name != "dilations"]
            del n.attribute[:]
            n.attribute.extend(keep)


def variant(roi_fix: bool, sizes_fix: bool, nodil: bool, out: Path):
    m = onnx.load(str(SRC))
    if roi_fix:
        m.graph.initializer.append(numpy_helper.from_array(np.zeros(0, np.float32), "diag_roi_empty"))
    shapes = {"/model.10/Resize": [1, 256, 20, 20], "/model.13/Resize": [1, 128, 40, 40]}
    for n in m.graph.node:
        if n.op_type == "Resize":
            ins = list(n.input)
            if roi_fix:
                ins[1] = "diag_roi_empty"
            if sizes_fix:
                nm = "diag_sizes_" + n.name.split("/")[1]
                m.graph.initializer.append(numpy_helper.from_array(np.array(shapes[n.name], np.int64), nm))
                ins = [ins[0], ins[1], "", nm]
            del n.input[:]
            n.input.extend(ins)
    if nodil:
        drop_dilations(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(out))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    nodil = OUT / "full_nodil.onnx"
    m = onnx.load(str(SRC))
    drop_dilations(m)
    onnx.save(m, str(nodil))
    cuts = {"sub_backbone": [D("/model.9/cv1/act/Mul_output_0")], "m9pool": [D("/model.9/m/MaxPool_output_0")],
            "m9": [D("/model.9/cv2/act/Mul_output_0")], "m10": [D("/model.10/Resize_output_0")],
            "c1_neck": [D(f"/model.{k}/cv2/act/Mul_output_0") for k in (15, 18, 21)]}
    for k, outs in cuts.items():
        if k in ("sub_backbone", "c1_neck"):
            onnx.utils.extract_model(str(SRC), str(OUT / f"{k}.onnx"), ["images"], outs)
        else:
            onnx.utils.extract_model(str(SRC), str(OUT / f"o_{k}.onnx"), ["images"], outs)
            onnx.utils.extract_model(str(nodil), str(OUT / f"n_{k}.onnx"), ["images"], outs)
    V = {"roi": (True, False, False), "roi_nodil": (True, False, True), "sizes_nodil": (True, True, True)}
    for k, v in V.items():
        variant(*v, OUT / f"v_{k}.onnx")

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.log_severity_level = 3
    ref = ort.InferenceSession(str(SRC), so, providers=["CPUExecutionProvider"])
    rs = np.random.RandomState(1)
    xs = [rs.randint(0, 256, (1, 3, 320, 320)).astype(np.float32) / 255.0 for _ in range(4)]
    real = np.load(OUT / "check30.npy") if (OUT / "check30.npy").exists() else np.zeros((0, 320, 320, 3), np.uint8)
    xs += [x.astype(np.float32).transpose(2, 0, 1)[None] / 255.0 for x in real]
    for k in V:
        s = ort.InferenceSession(str(OUT / f"v_{k}.onnx"), so, providers=["CPUExecutionProvider"])
        same = all(np.array_equal(ref.run(None, {"images": x})[0], s.run(None, {"images": x})[0]) for x in xs)
        print(f"v_{k}: 和原模型輸出逐位相同 = {same}（{len(xs)} 張輸入：4 張隨機 + {len(real)} 張重播片段影格）")


if __name__ == "__main__":
    main()
