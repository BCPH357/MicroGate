"""P10 功率分析的命令列入口（核心在 gate_sim/esl/power.py）。

  .venv/Scripts/python.exe scripts/n6/p10_power.py segments cache/n6_power/raw/run01.bin [--r-shunt 0.1] [--v-rail 5.02]
    → 每段（韌體 pwr_mark 標的 id）的平均功率、各階段純樣本平均、樣本數，以及串流品質（壞位元組、漏掉的轉換、卡住次數、
      USB 丟掉的紀錄、頂到滿刻度的筆數）→ 同名 _segments.csv 寫在原始檔旁邊（cache/，不進 git）
    功率 = 電流 × 5 V 軌實測電壓（--v-rail，或錄製時寫進 .json 的 v_rail_V）；都沒有時退回電流 × INA226 匯流排電壓
    （只有檢查模式 7 有匯流排電壓）。INA226 模式從錄製時的標頭讀（ina_mode）。
  .venv/Scripts/python.exe scripts/n6/p10_power.py range cache/n6_power/raw/range01.bin [--r-shunt 0.1]
    → 量程檢查（B2）：有沒有頂到滿刻度、峰值、99.9 百分位、1 秒移動平均的最大值；持續電流 > 600 mA 就換 0.05 Ω

E5–E7 的彙整（模式對照表、擬合、能量表）等量測排程定下來後再加；函式都在 power.py，已有單元測試。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gate_sim.esl import power as pw  # noqa: E402


def load(path: Path, r_shunt: float | None, v_rail: float | None, k_cal: float = pw.CAL_K):
    meta_p = path.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    r = r_shunt or meta.get("r_shunt_ohm")
    assert r, "需要 --r-shunt（或同名 .json 裡的 r_shunt_ohm）"
    h = meta.get("header", {})
    mode = int(h.get("ina_mode", 5))
    vr = v_rail if v_rail is not None else meta.get("v_rail_V")
    if vr is None and mode != 7:
        print("注意：沒有 5 V 軌電壓（--v-rail），功率欄是 NaN；電流欄照常", file=sys.stderr)
    tr = pw.build_trace(path.read_bytes(), r, float(h.get("vshct_us", 588)), float(h.get("vbusct_us", 140)), mode, vr, k_cal)
    return tr, r, meta


def cmd_segments(path: Path, r_shunt: float | None, v_rail: float | None, k_cal: float):
    tr, r, _ = load(path, r_shunt, v_rail, k_cal)
    st = pw.segment_stats(tr)
    out = path.with_name(path.stem + "_segments.csv")
    st.to_csv(out, index=False)
    print(json.dumps(dict(tr.info, cycle_us=tr.cycle_us, r_shunt_ohm=r, n_marks=len(tr.marks)), ensure_ascii=False))
    if st.empty:
        print("沒有解出任何分段標記（板子沒跑排程，或標記線沒接好）")
        return
    cols = ["id", "dur_s", "n", "I_mean", "P_mean", "P_sd"] + [f"P_{k}" for k in ("IDLE", "DMA", "GATE", "DET")]
    print(st[[c for c in cols if c in st.columns]].to_string(index=False))
    print(f"→ {out}")


def cmd_range(path: Path, r_shunt: float | None, k_cal: float):
    tr, r, _ = load(path, r_shunt, 5.0, k_cal)        # 只看電流；v_rail 隨便給，不用
    rc = pw.range_check(tr.power, r, k_cal=k_cal)
    print(json.dumps(dict(tr.info, **rc), ensure_ascii=False, indent=1))
    # 門檻是 INA226 讀到 60 mV（使用者定的「0.1 Ω 下 600 mA」）；校正後的電流要乘 k 才是同一個門檻
    lim = 0.600 * k_cal
    sat = (f"有 {rc['n_saturated']} 筆頂到滿刻度（開機或接線的突波可以忽略；正常運作中頂到才要換 0.05 Ω）；" if rc["n_saturated"] else "")
    verdict = sat + (f"持續電流（1 秒平均最大）{rc['I_max_mov_A'] * 1000:.0f} mA "
                     + (f"> {lim * 1000:.0f} mA，換 0.05 Ω" if rc["I_max_mov_A"] > lim else f"≤ {lim * 1000:.0f} mA，0.1 Ω 可用"))
    print(f"滿刻度 {rc['fs_A'] * 1000:.0f} mA；峰值 {rc['I_max_A'] * 1000:.0f} mA；99.9% {rc['I_p999_A'] * 1000:.0f} mA → {verdict}")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("segments")
    p.add_argument("raw", type=Path)
    p.add_argument("--r-shunt", type=float)
    p.add_argument("--v-rail", type=float)
    p.add_argument("--k-cal", type=float, default=pw.CAL_K, help=f"電流校正係數（預設 {pw.CAL_K}，2026-12-22 決定）")
    p = sub.add_parser("range")
    p.add_argument("raw", type=Path)
    p.add_argument("--r-shunt", type=float)
    p.add_argument("--k-cal", type=float, default=pw.CAL_K)
    a = ap.parse_args(argv)
    if a.cmd == "segments":
        cmd_segments(a.raw, a.r_shunt, a.v_rail, a.k_cal)
    elif a.cmd == "range":
        cmd_range(a.raw, a.r_shunt, a.k_cal)


if __name__ == "__main__":
    main()
