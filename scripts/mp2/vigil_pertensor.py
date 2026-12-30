"""MP2 用的 VIGIL 80×80 閘門模型：沿用 N6 版（gate_sim/esl/vigil.py quantize）的量化流程與校正資料，只把權重改成逐張量。
和偵測器的做法相同（scripts/mp2/quant_pertensor.py）：MP2 的 NPU 不支援逐通道 INT8。

N6 版 = results/esl_w16/vigil/models/adapt_ami_f0_s42/backbone_int8.onnx（N6 E2_vigil 量的那一個）：
  quantize_static(QDQ, per_channel=True, activation QInt8, weight QInt8)，校正 = 訓練集（ami_f0）用 default_rng(0) 抽的 512 張。
這裡把同一個呼叫跑兩次，只差 per_channel：True（重現，和 N6 版逐一比對常數）、False（MP2 版）。

  .venv/Scripts/python.exe scripts/mp2/vigil_pertensor.py
輸出：cache/mp2_pt/vigil/backbone_int8_{repro,pertensor}.onnx（不進 git）、results/mp2/vigil_pertensor.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MID, NAME = "adapt_ami_f0_s42", "ami_f0"
SRC = ROOT / "results" / "esl_w16" / "vigil" / "models" / MID
OUT = ROOT / "cache" / "mp2_pt" / "vigil"


def quant(X, dst: Path, per_channel: bool):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    rng = np.random.default_rng(0)
    pick = rng.choice(len(X), size=min(512, len(X)), replace=False)

    class R(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": X[i:i + 1].astype(np.float32)} for i in pick])

        def get_next(self):
            return next(self.it, None)
    quantize_static(str(SRC / "backbone_fp32.onnx"), str(dst), R(), quant_format=QuantFormat.QDQ,
                    per_channel=per_channel, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)


def consts(p: Path):
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(p))
    return m, {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import onnxruntime

    from gate_sim.config import load_config
    from gate_sim.esl import vigil as V

    cfg = load_config([str(ROOT / "configs" / f) for f in ("base.yaml", "esl.yaml", "esl_w16.yaml")])
    ex = V.make_examples(cfg, NAME, V.train_sets(cfg)[NAME])
    X = V.load_inputs(cfg, ex)
    OUT.mkdir(parents=True, exist_ok=True)
    rep, pt = OUT / "backbone_int8_repro.onnx", OUT / "backbone_int8_pertensor.onnx"
    quant(X, rep, True)
    quant(X, pt, False)
    mn, cn = consts(SRC / "backbone_int8.onnx")
    mr, cr = consts(rep)
    mp, cp = consts(pt)
    ops = lambda m: [(n.op_type, tuple(n.input), tuple(n.output)) for n in m.graph.node]
    diff_r = [k for k in cn if k not in cr or not np.array_equal(cn[k], cr[k])]
    w_pc = lambda m, c: sum(1 for n in m.graph.node if n.op_type == "DequantizeLinear" and n.input[0] in c and c[n.input[1]].size > 1)
    act = lambda m, c: {n.output[0]: (float(c[n.input[1]]), int(c[n.input[2]])) for n in m.graph.node
                        if n.op_type == "QuantizeLinear" and n.input[0] not in c}
    s = dict(model=MID, calib_frames=int(min(512, len(X))), train_frames=int(len(X)), onnxruntime=onnxruntime.__version__,
             repro_nodes_equal=ops(mn) == ops(mr), repro_consts_different=len(diff_r), repro_const_names_equal=set(cn) == set(cr),
             pertensor_ops_equal=[o[0] for o in ops(mn)] == [o[0] for o in ops(mp)],
             weight_dq_perchannel_n6=w_pc(mn, cn), weight_dq_perchannel_pt=w_pc(mp, cp),
             activation_qparams_equal=act(mn, cn) == act(mp, cp), n_activation_q=len(act(mn, cn)),
             sha256=dict(n6=hashlib.sha256((SRC / "backbone_int8.onnx").read_bytes()).hexdigest(),
                         repro=hashlib.sha256(rep.read_bytes()).hexdigest(), pertensor=hashlib.sha256(pt.read_bytes()).hexdigest()))
    (ROOT / "results" / "mp2").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "mp2" / "vigil_pertensor.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
