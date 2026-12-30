"""MP2 用的逐張量 INT8 偵測器：沿用 N6 版的量化流程與校正資料，只把權重改成逐張量。

N6 版（models/yolov8n_face_320/yolov8n_face_320_qdq_int8_stedgeai.onnx）是 scripts/export_yolov8n_face.py 用
ultralytics format="stedgeai"、quantize=8 匯出：ONNX Runtime quantize_static 整張圖 QDQ，權重逐通道
（opset 17 ≥ 13 時 ultralytics 固定 per_channel=True），校正影格 = cache/yolo_calib/calib（360 張）。

這支腳本做兩次完全相同的匯出，只差 quantize_static 的 per_channel：
  1. per_channel=True（重現）：和現有 N6 版逐位比對，確認流程、校正資料、套件版本都沒變；
  2. per_channel=False（MP2 版）：權重（和跟著權重 scale 的 int32 偏置）改逐張量，其他照舊。
激活值的 scale／zero point 只由校正資料決定，和 per_channel 無關；腳本最後也逐一比對確認。

只能在 .venv_export（torch + ultralytics，2026-12-09 匯出 N6 版時的同一個環境）下跑：
  .venv_export/Scripts/python.exe scripts/mp2/quant_pertensor.py
輸出：
  models/yolov8n_face_320/yolov8n_face_320_qdq_int8_pertensor_stedgeai.onnx   （models/ 不進 git）
  results/mp2/quant_pertensor.json                                           （比對摘要）
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models" / "third_party" / "yolov8n-face-lindevs.pt"
WEIGHTS_SHA256 = "b038ca653b503453a94f6e12d76feca6840b2a97d7a1322b4498c5e922f29832"
CALIB_DIR = ROOT / "cache" / "yolo_calib"
OUT = ROOT / "models" / "yolov8n_face_320"
N6_MODEL = OUT / "yolov8n_face_320_qdq_int8_stedgeai.onnx"
PT_MODEL = OUT / "yolov8n_face_320_qdq_int8_pertensor_stedgeai.onnx"
REPRO = ROOT / "cache" / "mp2_pt" / "repro_perchannel_qdq_int8.onnx"
SUMMARY = ROOT / "results" / "mp2" / "quant_pertensor.json"
IMGSZ, OPSET = 320, 17


def export(per_channel: bool, dst: Path) -> None:
    import onnxruntime.quantization as oq
    from ultralytics import YOLO

    orig = oq.quantize_static
    seen = []

    def patched(*a, **kw):                     # ultralytics 在函式內 import quantize_static，改模組屬性即可
        seen.append(kw.get("per_channel"))
        kw["per_channel"] = per_channel
        return orig(*a, **kw)

    oq.quantize_static = patched
    try:
        work = OUT / f"_work_mp2_{'pc' if per_channel else 'pt'}"
        work.mkdir(exist_ok=True)
        src = work / WEIGHTS.name
        shutil.copy2(WEIGHTS, src)
        f = Path(YOLO(str(src)).export(format="stedgeai", imgsz=IMGSZ, opset=OPSET, batch=1, simplify=True, device="cpu",
                                       quantize=8, data=str(CALIB_DIR / "calib.yaml"), fraction=1.0))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), dst)
        shutil.rmtree(work)
    finally:
        oq.quantize_static = orig
    assert seen == [True], f"ultralytics 原本傳的 per_channel 不是 True：{seen}"


def tensors(path: Path):
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    nodes = [(n.op_type, tuple(n.input), tuple(n.output)) for n in m.graph.node]
    return m, init, nodes


def weight_dq(m, init):
    """權重／偏置的 DequantizeLinear：{輸入名: 是否逐通道}。"""
    out = {}
    for n in m.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in init:
            out[n.input[0]] = init[n.input[1]].size > 1
    return out


def act_qparams(m, init):
    """激活值的 QuantizeLinear（輸入不是常數）：{輸出名: (scale, zero point)}。"""
    out = {}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] not in init:
            out[n.output[0]] = (float(init[n.input[1]]), int(init[n.input[2]]))
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    assert sha(WEIGHTS) == WEIGHTS_SHA256, "權重雜湊不符"
    import onnxruntime
    import ultralytics

    export(True, REPRO)
    export(False, PT_MODEL)

    mn, in_, nn = tensors(N6_MODEL)
    mr, ir, nr = tensors(REPRO)
    mp, ip, np_ = tensors(PT_MODEL)

    # 1. 重現：圖結構、每個常數逐位相同
    repro_nodes = nn == nr
    repro_keys = set(in_) == set(ir)
    repro_diff = [k for k in in_ if k in ir and (in_[k].dtype != ir[k].dtype or in_[k].shape != ir[k].shape
                                                  or not np.array_equal(in_[k], ir[k]))]
    print(f"重現逐通道版：節點相同 {repro_nodes}，常數名稱相同 {repro_keys}，不同的常數 {len(repro_diff)} 個；"
          f"檔案雜湊相同 {sha(N6_MODEL) == sha(REPRO)}")

    # 2. 逐張量版：結構相同，只有權重／偏置的量化參數不同；激活值 scale／zp 相同
    wn, wp = weight_dq(mn, in_), weight_dq(mp, ip)
    an, ap = act_qparams(mn, in_), act_qparams(mp, ip)
    same_ops = [n[0] for n in nn] == [n[0] for n in np_]
    act_same = an.keys() == ap.keys() and all(an[k] == ap[k] for k in an)
    changed = sorted(k for k in in_ if k in ip and not (in_[k].shape == ip[k].shape and np.array_equal(in_[k], ip[k])))
    w_names = set(wn)
    scale_zp_of_w = set()
    for n in mn.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in in_:
            scale_zp_of_w |= {n.input[1], n.input[2]} if len(n.input) > 2 else {n.input[1]}
    changed_other = [k for k in changed if k not in w_names and k not in scale_zp_of_w]
    # 3. 量化後權重的實際誤差（相對浮點權重）：用 DQ 還原後比 N6 版
    err = []
    for n in mn.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in in_ and in_[n.input[0]].dtype == np.int8:
            q = n.input[0]
            pn = next(x for x in mp.graph.node if x.op_type == "DequantizeLinear" and x.input[0] == q)
            def dq(init, node):
                w = init[node.input[0]].astype(np.float64)
                s = init[node.input[1]].astype(np.float64)
                z = init[node.input[2]].astype(np.float64) if len(node.input) > 2 else 0.0
                if np.ndim(s) == 1 and s.size > 1:
                    shp = [1] * w.ndim
                    shp[0] = -1
                    s, z = s.reshape(shp), np.reshape(z, shp)
                return (w - z) * s
            a, b = dq(in_, n), dq(ip, pn)
            err.append(dict(weight=q, n=int(a.size), rel_rmse=float(np.sqrt(((a - b) ** 2).mean()) / (np.sqrt((a ** 2).mean()) + 1e-30)),
                            zero_frac_pc=float((in_[q] == 0).mean()), zero_frac_pt=float((ip[q] == 0).mean())))
    rel = np.array([e["rel_rmse"] for e in err])
    summary = dict(
        versions=dict(ultralytics=ultralytics.__version__, onnxruntime=onnxruntime.__version__),
        weights_sha256=WEIGHTS_SHA256,
        calib_frames=sum(1 for _ in (CALIB_DIR / "calib").rglob("*.png")),
        n6_model_sha256=sha(N6_MODEL), repro_sha256=sha(REPRO), pertensor_sha256=sha(PT_MODEL),
        repro=dict(nodes_equal=repro_nodes, initializer_names_equal=repro_keys, initializers_different=len(repro_diff),
                   file_identical=sha(N6_MODEL) == sha(REPRO)),
        pertensor=dict(op_sequence_equal=same_ops, n_nodes=len(np_),
                       weight_dq_perchannel_n6=int(sum(wn.values())), weight_dq_perchannel_pt=int(sum(wp.values())),
                       weight_dq_total=len(wn), activation_qparams_equal=act_same, n_activation_q=len(an),
                       initializers_changed=len(changed), changed_outside_weight_qparams=changed_other,
                       int8_weights=len(err),
                       dequant_weight_rel_rmse_vs_n6=dict(median=float(np.median(rel)), p90=float(np.quantile(rel, 0.9)),
                                                          max=float(rel.max()),
                                                          max_layer=err[int(rel.argmax())]["weight"]),
                       int8_weight_zero_fraction=dict(n6=float(np.mean([e["zero_frac_pc"] for e in err])),
                                                      pt=float(np.mean([e["zero_frac_pt"] for e in err])))),
        per_weight=err)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_weight"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
