"""用 ST Edge AI Core 把偵測器編譯到 STM32N6（Neural-ART NPU），整理記憶體、epoch 配置與編譯器估算的推論時間。

沒有接板子：推論時間是 Neural-ART 編譯器在 network_c_info.json 的 power_estimates 裡給的逐 epoch 週期估算
（max_cycles＝含記憶體存取的估算、compute_cycles＝理想記憶體），以 NPU 1 GHz 換算成 ms；ST 文件註明
這些是估算、可能和實機不同。另外編譯 ST 官方 YOLOv8n 320（人體）和 BlazeFace 128，好拿 ST 在
STM32N6570-DK 實測公布的數字對照估算的偏差。

產物：cache/stedgeai/<model>__<profile>/（產生的 C 檔與權重 blob，不進版本庫）
      results/stedgeai/reports/<model>__<profile>.txt、results/stedgeai/summary.csv
用法：python scripts/stedgeai_bench.py [--models ...] [--profiles ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEDGEAI_DIR = Path(os.environ.get("STEDGEAI_CORE_DIR", "C:/ST/STEdgeAI/4.1"))
STEDGEAI = STEDGEAI_DIR / "Utilities" / "windows" / "stedgeai.exe"
NPU_HZ = 1.0e9  # 換算估算週期用；ST profiler 文件的 inf/s 也是以 1 GHz 換算

MODELS = {
    # 名稱: (路徑, 說明)
    "yolov8n_face_320": (ROOT / "models/yolov8n_face_320/yolov8n_face_320_qdq_int8_stedgeai.onnx",
                         "lindevs YOLOv8n-Face，本專案匯出（QDQ INT8 per-channel）"),
    "st_yolov8n_person_320_tflite": (ROOT / "models/st_ref/yolov8n_320_quant_pc_uf_od_coco-person.tflite",
                                     "ST 官方 YOLOv8n 320 人體（有 ST 實測數字可對照）"),
    "st_yolov8n_person_320_qdq": (ROOT / "models/st_ref/yolov8_320_qdq_int8_od_coco-person.onnx",
                                  "ST 官方 YOLOv8n 320 人體，QDQ ONNX（和本專案同格式）"),
    "blazeface_front_128": (Path("C:/Users/miat/Downloads/blazeface_front_128_quant_pc_ff_od_widerface.tflite"),
                            "ST model zoo BlazeFace front 128（目前使用中）"),
}

PROFILES = {
    # 名稱: (profile key, profile json)
    "default": ("default", STEDGEAI_DIR / "Utilities/windows/targets/stm32/resources/NPU/STM32N6xx/neural_art.json"),
    "n6_O3": ("profile_default", STEDGEAI_DIR / "Utilities/scripts/N6_scripts/user_neuralart.json"),
}

# ST 在 STM32N6570-DK 實測公布的數字（Hugging Face model card；工具版本和本機不同）
ST_PUBLISHED = {
    "st_yolov8n_person_320_tflite": dict(ms=32.26, int_ram_kib=758.31, weights_kib=2963.51,
                                         src="huggingface.co/STMicroelectronics/yolov8n（STEdgeAI Core 3.0.0）"),
    "blazeface_front_128": dict(ms=5.09, int_ram_kib=528, weights_kib=150.97,
                                src="huggingface.co/STMicroelectronics/face_detect_front（STEdgeAI Core 2.2.0）"),
}

POOL_RE = re.compile(r"^\s*(\w+)\s+\[0x[0-9A-Fa-f]+ - 0x[0-9A-Fa-f]+\]:\s+([\d.]+)\s+(B|kB|MB)\s+/\s+([\d.]+)\s+(B|kB|MB).*?"
                     r"weights:\s+([\d.]+)\s+(B|kB|MB).*?activations:\s+([\d.]+)\s+(B|kB|MB)")
UNIT = {"B": 1, "kB": 1024, "MB": 1024 * 1024}


def parse_report(txt: str) -> dict:
    out = {}
    for key, pat in (("epochs_total", r"Total number of epochs\s+(\d+)"),
                     ("epochs_sw", r"pure software \(SW\) epochs\s+(\d+)"),
                     ("epochs_hybrid", r"hybrid epochs \(using both software and hardware\)\s+(\d+)"),
                     ("epochs_hw", r"pure hardware \(HW or EC\) epochs\s+(\d+)")):
        m = re.search(pat, txt)
        out[key] = int(m.group(1)) if m else None
    pools = {}
    for line in txt.splitlines():
        m = POOL_RE.match(line)
        if m:
            name = m.group(1)
            w = float(m.group(6)) * UNIT[m.group(7)]
            a = float(m.group(8)) * UNIT[m.group(9)]
            if w or a:
                pools[name] = dict(weights=int(round(w)), activations=int(round(a)))
    out["pools"] = pools
    # 不在 NPU 上（純 SW 或混合）的 epoch 用了哪些運算
    out["sw_ops"] = sorted(set(re.findall(r"\|\s*epoch_\d+\s*\|\s*(?:SW|Hybrid)\s*\|\s*([^|]+?)\s*\|", txt)))
    return out


def parse_cinfo(d: dict) -> dict:
    pe = d.get("power_estimates", [])
    mf = d.get("memory_footprint", {})
    g = d["graphs"][0]
    inp = g["original_inputs"][0]
    return dict(
        max_cycles=sum(p.get("max_cycles", 0) for p in pe),
        compute_cycles=sum(p.get("compute_cycles", 0) for p in pe),
        ops=sum(p.get("ops", 0) for p in pe),
        weights_B=mf.get("weights"),
        activations_B=mf.get("activations"),
        input_shape="x".join(str(s) for s in inp.get("shape", [])),
    )


def run_one(model: str, profile: str) -> dict:
    path, desc = MODELS[model]
    key, pjson = PROFILES[profile]
    tag = f"{model}__{profile}"
    work = ROOT / "cache" / "stedgeai" / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    cmd = [str(STEDGEAI), "generate", "-m", str(path), "--target", "stm32n6",
           "--st-neural-art", f"{key}@{pjson.as_posix()}", "-o", str(work / "out"), "-w", str(work / "ws")]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (work / "stdout.log").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"{tag}: stedgeai exit {p.returncode}; see {work / 'stdout.log'}")
    rep = (work / "out" / "network_generate_report.txt").read_text(encoding="utf-8", errors="replace")
    rdir = ROOT / "results" / "stedgeai" / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{tag}.txt").write_text(rep, encoding="utf-8")
    ci = parse_cinfo(json.loads((work / "out" / "network_c_info.json").read_text(encoding="utf-8")))
    rp = parse_report(rep)
    int_act = sum(v["activations"] for k, v in rp["pools"].items() if k.lower().startswith(("npu", "cpu", "flex")))
    ext_act = sum(v["activations"] for k, v in rp["pools"].items() if k.lower() in ("hyperram",))
    row = dict(
        model=model, profile=profile, description=desc, input_shape=ci["input_shape"],
        weights_kib=round(ci["weights_B"] / 1024, 2), activations_kib=round(ci["activations_B"] / 1024, 2),
        act_internal_kib=round(int_act / 1024, 2), act_external_kib=round(ext_act / 1024, 2),
        pools=";".join(f"{k}:w{v['weights']}/a{v['activations']}" for k, v in rp["pools"].items()),
        epochs_total=rp["epochs_total"], epochs_hw=rp["epochs_hw"], epochs_hybrid=rp["epochs_hybrid"],
        epochs_sw=rp["epochs_sw"], sw_or_hybrid_ops=";".join(rp["sw_ops"]),
        npu_ops=ci["ops"], est_max_cycles=ci["max_cycles"], est_compute_cycles=ci["compute_cycles"],
        est_ms_1ghz=round(ci["max_cycles"] / NPU_HZ * 1e3, 2),
        ideal_ms_1ghz=round(ci["compute_cycles"] / NPU_HZ * 1e3, 2),
        compile_s=round(time.time() - t0, 1),
    )
    pub = ST_PUBLISHED.get(model)
    if pub:
        row.update(st_measured_ms=pub["ms"], st_int_ram_kib=pub["int_ram_kib"],
                   st_weights_kib=pub["weights_kib"], st_source=pub["src"])
    print(f"{tag}: est {row['est_ms_1ghz']} ms (ideal {row['ideal_ms_1ghz']}), "
          f"weights {row['weights_kib']} KiB, act {row['activations_kib']} KiB, "
          f"epochs HW/hyb/SW {row['epochs_hw']}/{row['epochs_hybrid']}/{row['epochs_sw']}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--profiles", nargs="*", default=list(PROFILES))
    args = ap.parse_args()
    if not STEDGEAI.exists():
        sys.exit(f"找不到 {STEDGEAI}")
    ver = subprocess.run([str(STEDGEAI), "--version"], capture_output=True, text=True).stdout.strip()
    print(ver.splitlines()[0] if ver else "stedgeai ?")
    rows = [run_one(m, p) for m in args.models for p in args.profiles]
    out = ROOT / "results" / "stedgeai" / "summary.csv"
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
