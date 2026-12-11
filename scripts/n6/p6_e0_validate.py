"""P6／E0：`stedgeai validate --mode target`（隨機輸入＋重播片段的真實影格），並把板上 NPU 的 int8 輸出解碼成框，
和 PC ONNX Runtime（同一個 QDQ 模型）逐幀比。

前提：板上已在跑 NPU_Validation 韌體（cache/n6_build/cfg 的 n6_loader 流程；部署版網路，權重在 0x77D00000）。
  .venv/Scripts/python.exe scripts/n6/p6_e0_validate.py
→ results/n6/E0_validate.md、results/n6/E0/（validate 報告、逐幀比對 csv）
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n6_common import BUILD, GEN_OPTS, MODEL, OUT, STEDGEAI, clip_frames, compare_boxes, decode_f, decode_q, flash_meta, run  # noqa: E402

PER_CLIP = 5
E0 = OUT / "E0"


def validate(tag: str, valinput: Path | None) -> Path:
    work = BUILD / f"val_{tag}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    cmd = [STEDGEAI, "validate", "-m", MODEL, *GEN_OPTS, "--mode", "target", "-d", "serial:921600", "-o", work / "out", "-w", work / "ws"]
    if valinput is not None:
        cmd += ["--valinput", valinput]
    rc = run(cmd, work / "validate.log", timeout=3600)
    if rc != 0:
        raise SystemExit(f"validate {tag} 失敗（exit {rc}），見 {work / 'validate.log'}")
    return work / "out"


def parse_report(p: Path) -> dict:
    t = p.read_text(encoding="utf-8", errors="replace")
    d = {}
    m = re.search(r"duration\s*:\s*([\d.]+) ms by sample \(([\d.]+)/([\d.]+)/([\d.]+)\)", t)
    d.update(dur_ms=float(m.group(1)), dur_min_ms=float(m.group(2)), dur_max_ms=float(m.group(3)), dur_std_ms=float(m.group(4)))
    m = re.search(r"CPU cycles\s*:\s*\[([\d,]+)\s+([\d,]+)\s+([\d,]+)\]", t)
    d.update(cyc_ctrl=int(m.group(1).replace(",", "")), cyc_hw=int(m.group(2).replace(",", "")), cyc_sw=int(m.group(3).replace(",", "")))
    m = re.search(r"device\.attrs\s*:\s*(.+?)\s*$", t, re.M)
    d["device_attrs"] = m.group(1)
    m = re.search(r"X-cross #1\s+\S+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([-\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", t)
    d.update(rmse=float(m.group(1)), mae=float(m.group(2)), l2r=float(m.group(3)), snr=float(m.group(6)), nse=float(m.group(7)),
             cos=float(m.group(8)))
    m = re.search(r"HW: ([\d.]+)%, SW: ([\d.]+)%, SW ctrl: ([\d.]+)%", t)
    d.update(hw_pct=float(m.group(1)), sw_pct=float(m.group(2)), swctrl_pct=float(m.group(3)))
    m = re.search(r"(\d+) samples \(", t)
    d["samples"] = int(m.group(1))
    return d


def real_inputs() -> tuple[np.ndarray, list[dict]]:
    frames, meta = [], []
    for ds in ("ami", "vw300"):
        for ci, c in enumerate(flash_meta(ds)["clips"]):
            idx = np.round(np.linspace(0, c["n_frames"] - 1, PER_CLIP)).astype(int).tolist()
            frames.append(clip_frames(ds, ci, idx))
            meta += [dict(dataset=ds, clip=c["name"], frame=i) for i in idx]
    return np.concatenate(frames), meta


def pc_outputs(x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s = ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    return np.stack([s.run(None, {name: (f.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)})[0][0] for f in x])


def main():
    E0.mkdir(parents=True, exist_ok=True)
    rows = {}
    out_r = validate("rand", None)
    rows["random"] = parse_report(out_r / "network_validate_report.txt")
    shutil.copy(out_r / "network_validate_report.txt", E0 / "validate_random_report.txt")

    x, meta = real_inputs()
    vin = BUILD / "val_real_inputs.npy"
    np.save(vin, x)
    out_v = validate("real", vin)
    rows["real"] = parse_report(out_v / "network_validate_report.txt")
    shutil.copy(out_v / "network_validate_report.txt", E0 / "validate_real_report.txt")

    io = np.load(out_v / "network_val_io.npz")
    assert np.array_equal(io["c_inputs_1"], x), "板上收到的輸入和送出的影格不同"
    board_q = io["c_outputs_1"].reshape(len(x), 5, -1)
    pc = pc_outputs(x)
    ref = io["m_outputs_1"].reshape(len(x), 5, -1)
    pc_q = np.clip(np.round(pc / np.float32(0.00434050057083368)) - 128, -128, 127).astype(np.int8)
    per, pairs = [], []
    for k, m in enumerate(meta):
        bb, sb = decode_q(board_q[k])
        bp, sp = decode_f(pc[k])
        pairs.append((bb, sb, bp, sp))
        d = board_q[k].astype(int) - pc_q[k].astype(int)
        per.append(dict(**m, n_board=len(bb), n_pc=len(bp), q_equal=int((d == 0).sum()), q_absdiff_max=int(np.abs(d).max()),
                        q_absdiff_mean=float(np.abs(d).mean())))
    pf = pd.DataFrame(per)
    pf.to_csv(E0 / "real_frames_compare.csv", index=False)
    cmp_ = compare_boxes(pairs)
    ref_vs_pc = float(np.abs(ref - pc).max())
    summary = dict(validate=rows, boxes_board_vs_pc=cmp_, stedgeai_ref_vs_onnxruntime_maxabs=ref_vs_pc,
                   q_equal_frac=float(pf.q_equal.sum() / (len(x) * 5 * board_q.shape[-1])), q_absdiff_max=int(pf.q_absdiff_max.max()),
                   frames=len(x), per_clip=PER_CLIP)
    (E0 / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
