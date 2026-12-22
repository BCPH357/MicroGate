"""P10 功率分析的命令列入口（核心在 gate_sim/esl/power.py）。

  .venv/Scripts/python.exe scripts/n6/p10_power.py segments cache/n6_power/raw/run01.bin [--r-shunt 0.1]
    → 每段（韌體 pwr_mark 標的 id）的平均功率、各階段純樣本平均、樣本數，以及串流品質（壞位元組、漏掉的轉換、卡住次數）
    → 同名 _segments.csv 寫在原始檔旁邊（cache/，不進 git）

E5–E7 的彙整（模式對照表、擬合、能量表）等量測流程（韌體的排程）定下來後再加；函式都在 power.py，已有單元測試。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gate_sim.esl import power as pw  # noqa: E402


def cmd_segments(path: Path, r_shunt: float | None):
    meta_p = path.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    r = r_shunt or meta.get("r_shunt_ohm")
    assert r, "需要 --r-shunt（或同名 .json 裡的 r_shunt_ohm）"
    h = meta.get("header", {})
    vsh = float(h.get("vshct_us", 588))
    vbus = float(h.get("vbusct_us", 140))
    tr = pw.build_trace(path.read_bytes(), r, vsh, vbus)
    st = pw.segment_stats(tr)
    out = path.with_name(path.stem + "_segments.csv")
    st.to_csv(out, index=False)
    print(json.dumps(dict(tr.info, cycle_us=tr.cycle_us, r_shunt_ohm=r, n_marks=len(tr.marks)), ensure_ascii=False))
    cols = ["id", "dur_s", "n", "P_mean", "P_sd", "V_mean", "I_mean"] + [f"P_{k}" for k in ("IDLE", "DMA", "GATE", "DET")]
    print(st[cols].to_string(index=False))
    print(f"→ {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("segments")
    p.add_argument("raw", type=Path)
    p.add_argument("--r-shunt", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "segments":
        cmd_segments(a.raw, a.r_shunt)


if __name__ == "__main__":
    main()
