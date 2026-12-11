"""量測韌體的主機端驅動（P7–P9）：燒片段映像、編譯韌體、用 gdb 載入執行、讀回結果。

流程（每次量測）：
  1. STM32_Programmer_CLI powerdown 重置（和 ST n6_loader 相同）
  2. ST-LINK_gdbserver（SWD、AP 1）→ arm-none-eabi-gdb：load bench.elf → 停在 bench_wait() → restore 命令到 0x34150000
     → 繼續 → 停在 bench_done() → dump 0x34160000 起的結果
權重已由 P6 的 n6_loader 燒在 0x77D00000；片段映像燒在 0x70100000（一次一個資料集）。
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n6_common import BUILD, CUBEPROG, FLASH, ROOT  # noqa: E402

IDE = Path("C:/ST/STM32CubeIDE_2.1.0/STM32CubeIDE/plugins")
GCC_BIN = IDE / "com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740/tools/bin"
GDB = GCC_BIN / "arm-none-eabi-gdb.exe"
MAKE = IDE / "com.st.stm32cube.ide.mcu.externaltools.make.win32_2.2.100.202601091506/tools/bin/make.exe"
GDBSERVER = IDE / "com.st.stm32cube.ide.mcu.externaltools.stlink-gdb-server.win32_2.2.400.202601091506/tools/bin/ST-LINK_gdbserver.exe"
STLDR = CUBEPROG.parent / "ExternalLoader" / "MX66UW1G45G_STM32N6570-DK.stldr"
FW = ROOT / "n6" / "fw"
ELF = BUILD / "fw" / "bench.elf"
CLIPS_ADDR = 0x70100000
IN_ADDR, OUT_ADDR = 0x34150000, 0x34160000
OUT_MAX = 0x80000
CMD_MAGIC, RES_MAGIC = 0x43364E42, 0x52364E42
STATE = BUILD / "flash_state.json"
LOG = BUILD / "bench_logs"


def build() -> None:
    p = subprocess.run([str(MAKE), "-j16"], cwd=FW, capture_output=True, text=True)
    (BUILD / "fw_build.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0:
        raise SystemExit("韌體編譯失敗，見 cache/n6_build/fw_build.log")


def flash_clips(ds: str) -> None:
    img = FLASH / f"{ds}_clips.bin"
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    if st.get("sha") == sha:
        return
    LOG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    subprocess.run([str(CUBEPROG), "-q", "-c", "port=SWD", "mode=powerdown", "freq=2000", "ap=1"], capture_output=True)
    cmd = [str(CUBEPROG), "-c", "port=SWD", "mode=HOTPLUG", "ap=1", "--extload", str(STLDR), "--download", str(img),
           hex(CLIPS_ADDR), "--verify"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    (LOG / f"flash_{ds}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0 or "Download verified successfully" not in p.stdout:
        raise SystemExit(f"燒錄 {ds} 片段失敗，見 {LOG / f'flash_{ds}.log'}")
    STATE.write_text(json.dumps(dict(ds=ds, sha=sha, seconds=round(time.time() - t0, 1))))


def current_ds() -> str | None:
    return json.loads(STATE.read_text()).get("ds") if STATE.exists() else None


def pack_cmd(mode: int, args: list[int], payload: bytes = b"") -> bytes:
    a = list(args) + [0] * (28 - len(args))
    return struct.pack("<4I28i", CMD_MAGIC, mode, len(args), len(payload), *a) + payload


def run(mode: int, args: list[int], payload: bytes = b"", out_bytes: int = OUT_MAX, tag: str = "run", timeout: int = 3600) -> tuple[dict, bytes]:
    LOG.mkdir(parents=True, exist_ok=True)
    cmd_bin = LOG / f"{tag}_cmd.bin"
    out_bin = LOG / f"{tag}_out.bin"
    blob = pack_cmd(mode, args, payload)
    assert len(blob) <= 0x10000
    cmd_bin.write_bytes(blob)
    if out_bin.exists():
        out_bin.unlink()
    subprocess.run([str(CUBEPROG), "-q", "-c", "port=SWD", "mode=powerdown", "freq=2000", "ap=1"], capture_output=True)
    gs = subprocess.Popen([str(GDBSERVER), "-d", "--frequency", "2000", "--apid", "1", "-v", "--port-number", "61234", "-cp",
                           str(CUBEPROG.parent)], stdout=open(LOG / f"{tag}_gdbserver.log", "w"), stderr=subprocess.STDOUT)
    try:
        time.sleep(2.0)
        script = LOG / f"{tag}.gdb"
        script.write_text("\n".join([
            "set pagination off", "set confirm off",
            "target remote 127.0.0.1:61234",
            f"load {ELF.as_posix()}",
            "break bench_wait", "break bench_done",
            "continue",
            f"restore {cmd_bin.as_posix()} binary {IN_ADDR:#x}",
            "continue",
            f"dump binary memory {out_bin.as_posix()} {OUT_ADDR:#x} {OUT_ADDR + out_bytes:#x}",
            "print g_stage",
            "detach", "quit"]) + "\n")
        t0 = time.time()
        p = subprocess.run([str(GDB), "-batch", f"--command={script.as_posix()}", str(ELF)], capture_output=True, text=True,
                           timeout=timeout, errors="replace")
        (LOG / f"{tag}_gdb.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        elapsed = time.time() - t0
    finally:
        gs.terminate()
        try:
            gs.wait(10)
        except subprocess.TimeoutExpired:
            gs.kill()
    if not out_bin.exists():
        raise SystemExit(f"{tag}：沒有讀回結果，見 {LOG / f'{tag}_gdb.log'}")
    raw = out_bin.read_bytes()
    h = struct.unpack_from("<8I24I", raw, 0)
    res = dict(magic=h[0], mode=h[1], status=h[2], bytes=h[3], cpu_hz=h[4], n_rec=h[5], rec_bytes=h[6], err=h[7], info=list(h[8:]),
               wall_s=round(elapsed, 1))
    if res["magic"] != RES_MAGIC or res["status"] != 1:
        raise SystemExit(f"{tag}：韌體回報錯誤 {res}，見 {LOG / f'{tag}_gdb.log'}")
    if 128 + res["bytes"] > len(raw):
        raise SystemExit(f"{tag}：結果 {res['bytes']} B 超過讀回範圍 {len(raw)} B")
    return res, raw[128: 128 + res["bytes"]]


if __name__ == "__main__":
    build()
    print(run(9, [], out_bytes=4096, tag="ping")[0])
