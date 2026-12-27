"""P10：從 ESP32-S3-DevKitM-1（n6/esp32/n6pwr_logger）錄 INA226＋階段標記的二進位串流。需要 pyserial。

紀錄走 ESP32-S3 內建的 USB（USB Serial/JTAG，VID 0x303A）；--port 不給時自動找。走 UART 橋時要給 --port（921600 baud）。

  .venv/Scripts/python.exe scripts/n6/p10_logger.py header
  .venv/Scripts/python.exe scripts/n6/p10_logger.py mode 7                # 切成檢查模式（分流＋匯流排）；mode 5 = 量測模式（只分流，預設）
  .venv/Scripts/python.exe scripts/n6/p10_logger.py avg --seconds 20 --r-shunt 0.1
      # 和電表比（B4）：一台電表 200 mV 檔量分流電阻兩端、一台 20 V 檔量 VIN，同一段時間讀；INA226 用檢查模式平均
  .venv/Scripts/python.exe scripts/n6/p10_logger.py record --seconds 330 --name run01 --r-shunt 0.1 [--v-rail 5.02]
→ cache/n6_power/raw/<name>.bin（原始位元組）、<name>.json（標頭、開始時間、分流電阻、5 V 軌電壓、位元組數、串流統計）

原始檔每次約 6 MB（5.5 分鐘），整個 P10 上百 MB，放 cache/（不進 git）；彙整後的結果放 results/n6/。
分析：scripts/n6/p10_power.py（segments、range）→ gate_sim/esl/power.py。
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
ESPRESSIF_VID = 0x303A


def find_port() -> str:
    from serial.tools import list_ports

    ports = [p for p in list_ports.comports() if p.vid == ESPRESSIF_VID]
    if len(ports) != 1:
        raise SystemExit(f"找不到唯一的 ESP32-S3 內建 USB（VID 0x303A）：{[p.device for p in ports]}；用 --port 指定")
    return ports[0].device


def open_port(port: str | None, baud: int):
    import serial  # pyserial

    # ESP32-S3 內建 USB 會把 DTR／RTS 當成重置與下載模式的控制線：開關埠時翻動它們，晶片可能重開、重新列舉，
    # 剛好在那時寫入會一直卡住（2026-12-22 板上遇到）。開埠前把兩條都設成 0，寫入也加逾時
    s = serial.Serial()
    s.port, s.baudrate, s.timeout, s.write_timeout = port or find_port(), baud, 0.2, 2.0
    s.dtr = False
    s.rts = False
    s.open()
    s.write(b"X")
    # 上一個錄製被強制結束時 ESP32 還在串流，USB 緩衝裡可能積了好幾秒的資料：讀到連續 0.5 s 沒資料為止（最多 15 s）
    # （2026-12-24 遇到：只清一次緩衝，標頭被淹沒、讀標頭逾時）
    t0, quiet_since = time.time(), time.time()
    while time.time() - t0 < 15 and time.time() - quiet_since < 0.5:
        if s.read(65536):
            quiet_since = time.time()
    s.reset_input_buffer()
    return s


def read_line(s, prefix: str, timeout: float = 6.0) -> str:
    t0 = time.time()
    buf = b""
    while time.time() - t0 < timeout:
        buf += s.read(256)
        for line in buf.split(b"\n")[:-1]:          # 只看完整的行（最後一段可能還沒收完）
            if line.startswith(prefix.encode()):
                return line.decode("ascii", "replace").strip()
    raise TimeoutError(f"沒有收到 {prefix}…（收到 {buf[:200]!r}）")


def kv(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def header(s) -> dict:
    s.write(b"H")
    line = read_line(s, "#N6PWR")
    h = kv(line)
    h["line"] = line
    return h


def check_ids(h: dict):
    if h.get("mfr") != "0x5449" or h.get("die") != "0x2260":
        print("警告：INA226 的 ID 不對（mfr 應為 0x5449、die 應為 0x2260），檢查 I2C 接線與位址", file=sys.stderr)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["header", "mode", "avg", "record"])
    ap.add_argument("arg", nargs="?", help="mode 的值：5（量測，只分流）或 7（檢查，分流＋匯流排）")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=330.0)
    ap.add_argument("--name")
    ap.add_argument("--r-shunt", type=float, help="分流電阻（Ω），量測當天實際用的那顆")
    ap.add_argument("--v-rail", type=float, help="5 V 軌實測電壓（V，電表量 CN8 pin 5）；也可以分析時再給")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    s = open_port(a.port, a.baud)
    h = header(s)
    print(h["line"])
    check_ids(h)
    if a.cmd == "mode":
        assert a.arg in ("5", "7"), "mode 5 或 7"
        s.write(f"M{a.arg}\n".encode())
        print(read_line(s, "#N6PWR"))
    elif a.cmd == "avg":
        sec = int(a.seconds) if a.seconds != 330.0 else 20
        s.write(f"A{sec}\n".encode())
        line = read_line(s, "#AVG", timeout=sec + 5)
        print(line)
        d = kv(line)
        print(f"分流電壓 {float(d['shunt_uV_mean']) / 1000:.3f} mV（SD {float(d['shunt_uV_sd']) / 1000:.3f}）"
              f" ← 比 200 mV 檔的電表；VIN（INA226 匯流排）{float(d['bus_mV_mean']) / 1000:.3f} V ← 比 20 V 檔的電表")
        if a.r_shunt:
            print(f"電流 {float(d['shunt_uV_mean']) / a.r_shunt / 1000:.2f} mA（R = {a.r_shunt} Ω）")
    elif a.cmd == "record":
        assert a.name and a.r_shunt, "record 需要 --name 和 --r-shunt"
        if h.get("ina_mode") != "5":
            print(f"注意：INA226 現在是 mode {h.get('ina_mode')}（量測應該用 5，只分流）", file=sys.stderr)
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
        sys.path.insert(0, str(ROOT))
        from gate_sim.esl import power as pw

        st = pw.parse_stream(out_bin.read_bytes())
        s3, s2, s1 = st["status3"], st["status2"], st["status"]
        stats = dict(n_samples=len(st["samples"]), n_edges=len(st["edges"]), bad_bytes=st["bad_bytes"], stalls=st["stalls"],
                     missed=int(s1.missed.iloc[-1]) if len(s1) else None,
                     edge_dropped=int(s1.dropped.iloc[-1]) if len(s1) else None,
                     tx_dropped=int(s2.tx_dropped.iloc[-1]) if len(s2) else None,
                     saturated=int(s2.saturated.iloc[-1]) if len(s2) else None,
                     spurious_alert=int(s3.spurious.iloc[-1]) if len(s3) else None,
                     stale=int(s3.stale.iloc[-1]) if len(s3) else None,
                     ina_reinit=int(s3.reinit.iloc[-1]) if len(s3) else None)
        meta = dict(name=a.name, port=s.port, header=h, r_shunt_ohm=a.r_shunt, v_rail_V=a.v_rail, seconds=a.seconds, bytes=n,
                    start_unix=t_start, note=a.note, stream=stats)
        out_json.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{out_bin}：{n} 位元組（約 {stats['n_samples'] / a.seconds:.0f} 樣本/秒）；{json.dumps(stats, ensure_ascii=False)}")
        if stats["n_samples"] < 0.5 * a.seconds * 1000:
            print("警告：樣本數太少（INA226 可能沒在轉換：檢查 ALERT／VCC 接線）", file=sys.stderr)
        if stats.get("ina_reinit"):
            print(f"注意：錄製中 INA226 被重置、重新設定了 {stats['ina_reinit']} 次（電源被碰到？）；那段前後的資料要看一下", file=sys.stderr)
    s.close()


if __name__ == "__main__":
    main()
