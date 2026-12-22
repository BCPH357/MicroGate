"""P10：從 ESP32-S3（n6/esp32/n6pwr_logger）錄 INA226＋階段標記的二進位串流。需要 pyserial（ESP32 到了再裝）。

  .venv/Scripts/python.exe scripts/n6/p10_logger.py header --port COM7
  .venv/Scripts/python.exe scripts/n6/p10_logger.py avg --port COM7 --r-shunt 0.1        # 接線檢查（B4）：1000 筆平均，和電表比
  .venv/Scripts/python.exe scripts/n6/p10_logger.py record --port COM7 --seconds 330 --name run01 --r-shunt 0.1
→ cache/n6_power/raw/<name>.bin（原始位元組）、<name>.json（標頭、開始時間、分流電阻、位元組數）

原始檔每次約 5 MB（5.5 分鐘），整個 P10 上百 MB，放 cache/（不進 git）；彙整後的結果放 results/n6/。
分析：gate_sim/esl/power.py（build_trace → segment_stats → aggregate → fit_detector …）。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "cache" / "n6_power" / "raw"


def open_port(port: str, baud: int):
    import serial  # pyserial

    s = serial.Serial(port, baud, timeout=0.2)
    s.write(b"X")
    time.sleep(0.2)
    s.reset_input_buffer()
    return s


def read_line(s, prefix: str, timeout: float = 6.0) -> str:
    t0 = time.time()
    buf = b""
    while time.time() - t0 < timeout:
        buf += s.read(256)
        for line in buf.split(b"\n"):
            if line.startswith(prefix.encode()):
                return line.decode("ascii", "replace").strip()
    raise TimeoutError(f"沒有收到 {prefix}…（收到 {buf[:200]!r}）")


def header(s) -> dict:
    s.write(b"H")
    line = read_line(s, "#N6PWR")
    kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
    kv["line"] = line
    return kv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["header", "avg", "record"])
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=330.0)
    ap.add_argument("--name")
    ap.add_argument("--r-shunt", type=float, help="分流電阻（Ω），量測當天實際用的那顆")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    s = open_port(a.port, a.baud)
    h = header(s)
    print(h["line"])
    if h.get("mfr") != "0x5449" or h.get("die") != "0x2260":
        print("警告：INA226 的 ID 不對（mfr 應為 0x5449、die 應為 0x2260），檢查 I2C 接線與位址", file=sys.stderr)
    if a.cmd == "avg":
        s.write(b"A")
        line = read_line(s, "#AVG", timeout=10)
        print(line)
        if a.r_shunt:
            kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
            i_ma = float(kv["shunt_uV"]) / a.r_shunt / 1000.0
            v = float(kv["bus_mV"]) / 1000.0
            print(f"電流 {i_ma:.2f} mA、負載端電壓 {v:.4f} V、功率 {i_ma * v:.1f} mW")
    elif a.cmd == "record":
        assert a.name and a.r_shunt, "record 需要 --name 和 --r-shunt"
        RAW.mkdir(parents=True, exist_ok=True)
        out_bin, out_json = RAW / f"{a.name}.bin", RAW / f"{a.name}.json"
        assert not out_bin.exists(), f"{out_bin} 已存在"
        s.write(b"Z")
        s.write(b"S")
        t_start = time.time()
        n = 0
        with open(out_bin, "wb") as f:
            while time.time() - t_start < a.seconds:
                d = s.read(65536)
                if d:
                    f.write(d)
                    n += len(d)
        s.write(b"X")
        time.sleep(0.3)
        tail = s.read(65536)
        with open(out_bin, "ab") as f:
            f.write(tail)
        n += len(tail)
        meta = dict(name=a.name, port=a.port, header=h, r_shunt_ohm=a.r_shunt, seconds=a.seconds, bytes=n,
                    start_unix=t_start, note=a.note)
        out_json.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{out_bin}：{n} 位元組（約 {n / 12 / a.seconds:.0f} 筆/秒）")
    s.close()


if __name__ == "__main__":
    main()
