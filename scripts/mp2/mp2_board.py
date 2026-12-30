"""MP2（STM32MP257F-DK）板上量測的 PC 端驅動：透過 USB 網路（root@192.168.7.1）用 ssh／scp 操作板子。

  python scripts/mp2/mp2_board.py push     # 原始碼、模型、輸入檔（cache/pc_bench/*.bin，和 PC 版閘門量測同一批）複製到板上
  python scripts/mp2/mp2_board.py build    # 板上原生編譯＋反組譯檢查 NEON → results/mp2/board/build/
  python scripts/mp2/mp2_board.py d        # 偵測器 D（ONNX Runtime＋VSINPU，v_roi_nodil）6 段 × 3 次
  python scripts/mp2/mp2_board.py gates    # 閘門（census、16×16 差分、Statues、kalman、VIGIL 的 CPU 部分、orb_ncc）6 段 × 3 次
  python scripts/mp2/mp2_board.py vigil    # VIGIL 80×80 模型（逐張量 int8，ONNX Runtime＋VSINPU）
  python scripts/mp2/mp2_board.py pull     # 板上結果 → results/mp2/board/raw/

量測環境（每次量測都設、量完還原）：
  CPU 調速器 performance（兩顆核心同一個 policy，1.5 GHz），量完改回原本的值；行程綁核心 1，chrt -f 90（SCHED_FIFO）。
  每段量測前後記錄 scaling_cur_freq、溫度（thermal_zone0/1）；閘門程式另外用 CPU 週期計數器估實際頻率。
板上檔案：/root/mp2/{src,models,data,out}。影格（含人臉）只放在本機的板子上，不外傳。
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_KH = ROOT / "cache" / "mp2_pt" / "known_hosts"   # 板子的 SSH 主機金鑰（不進 git）
HOST = "root@192.168.7.1"
OUT = ROOT / "results" / "mp2" / "board"
PCB = ROOT / "cache" / "pc_bench"
CLIPS = [(ds, c) for ds in ("ami", "vw300") for c in range(3)]
REPS, WARMUP, CPU = 3, 10, 1
ORT_HDR = ROOT / "cache" / "mp2_pt" / "ort_hdr" / "onnxruntime_c_api.h"     # ONNX Runtime v1.19.2 的 C API 標頭檔（GitHub）
MODELS = {"det": ROOT / "cache" / "mp2_pt" / "diag" / "v_roi_nodil.onnx",
          "vigil": ROOT / "cache" / "mp2_pt" / "vigil" / "backbone_int8_pertensor.onnx"}


def ssh_opts():
    SCRATCH_KH.parent.mkdir(parents=True, exist_ok=True)
    return ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30", "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={SCRATCH_KH}"]


def sh(cmd: str, check=True, timeout=None) -> str:
    r = subprocess.run(["ssh", *ssh_opts(), HOST, cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if check and r.returncode != 0:
        raise SystemExit(f"board command failed ({r.returncode}): {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout + (r.stderr if r.returncode else "")


def _rel(p: Path) -> str:
    """scp 的本機路徑用相對於 repo 的 POSIX 路徑（Windows 的 C:\\… 會被 scp 當成主機名稱或整串變成遠端檔名）。"""
    return Path(os.path.relpath(Path(p).resolve(), ROOT)).as_posix()


def scp_to(local: Path, remote: str):
    subprocess.run(["scp", "-q", *ssh_opts(), _rel(local), f"{HOST}:{remote}"], check=True, cwd=ROOT)


def scp_from(remote: str, local: Path):
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", *ssh_opts(), f"{HOST}:{remote}", _rel(local)], check=True, cwd=ROOT)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


ENV_SNAP = ("echo gov=$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor) "
            "cur_khz=$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq) "
            "t0=$(cat /sys/class/thermal/thermal_zone0/temp) t1=$(cat /sys/class/thermal/thermal_zone1/temp) "
            "load=$(cut -d' ' -f1-3 /proc/loadavg)")


def with_perf(cmd: str) -> str:
    """調速器設成 performance → 執行 → 還原；前後各記一次頻率與溫度。"""
    return ("G0=$(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor); "
            "echo performance > /sys/devices/system/cpu/cpufreq/policy0/scaling_governor; sleep 1; "
            f"echo BEFORE $({ENV_SNAP}); {cmd}; RC=$?; echo AFTER $({ENV_SNAP}); "
            "echo $G0 > /sys/devices/system/cpu/cpufreq/policy0/scaling_governor; exit $RC")


def cmd_push():
    sh("mkdir -p /root/mp2/src/gates /root/mp2/src/app /root/mp2/src/mp2bench /root/mp2/src/ort /root/mp2/models /root/mp2/data /root/mp2/out")
    for f in (ROOT / "n6" / "gates").glob("*.[ch]"):
        scp_to(f, "/root/mp2/src/gates/")
    for f in ("orbroi.c", "orbroi.h", "bench.h"):
        scp_to(ROOT / "n6" / "fw" / "app" / f, "/root/mp2/src/app/")
    for f in (ROOT / "n6" / "mp2bench").glob("*"):
        if f.is_file():
            scp_to(f, "/root/mp2/src/mp2bench/")
    scp_to(ORT_HDR, "/root/mp2/src/ort/")
    for k, p in MODELS.items():
        scp_to(p, "/root/mp2/models/")
    for ds, c in CLIPS:
        p = PCB / f"{ds}_c{c}.bin"
        have = sh(f"stat -c %s /root/mp2/data/{p.name} 2>/dev/null || echo 0", check=False).strip()
        if have != str(p.stat().st_size):
            scp_to(p, "/root/mp2/data/")
    log("push done: " + sh("cd /root/mp2 && du -sh src models data | tr '\\n' ' '"))


def cmd_build():
    out = sh("cd /root/mp2/src/mp2bench && sh build_on_board.sh 2>&1")
    (OUT / "build").mkdir(parents=True, exist_ok=True)
    (OUT / "build" / "build_stdout.txt").write_text(out, encoding="utf-8")
    for f in ("mp2_simd_check.txt", "mp2_compiler.txt", "gates_a35.dis"):
        scp_from(f"/root/mp2/src/mp2bench/build/{f}", OUT / "build" / f)
    print(out)


def run_logged(tag: str, cmd: str, timeout=None):
    full = with_perf(f"taskset -c {CPU} chrt -f 90 {cmd}")
    t0 = time.time()
    out = sh(full, timeout=timeout)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    with open(OUT / "logs" / f"{tag}.log", "a", encoding="utf-8") as f:
        f.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} ({time.time() - t0:.0f} s)\n$ {full}\n{out}\n")
    log(f"{tag}: " + " | ".join(l for l in out.splitlines() if l.startswith(("ok", "BEFORE", "AFTER"))))


def cmd_d():
    m = "/root/mp2/models/" + MODELS["det"].name
    for ds, c in CLIPS:
        run_logged("d_bench", f"/root/mp2/src/mp2bench/build/d_bench {m} /root/mp2/data/{ds}_c{c}.bin /root/mp2/out/d_{ds}_c{c}_cold.csv "
                              f"{REPS} {WARMUP} cold {CPU}", timeout=3600)


def cmd_gates():
    for ds, c in CLIPS:
        run_logged("gate_bench", f"/root/mp2/src/mp2bench/build/gate_bench /root/mp2/data/{ds}_c{c}.bin /root/mp2/out/gates_{ds}_c{c}_cold "
                                 f"cold {REPS} {CPU} {WARMUP}", timeout=7200)


def cmd_vigil():
    m = "/root/mp2/models/" + MODELS["vigil"].name
    for ds, c in CLIPS:
        run_logged("vigil_bench", f"/root/mp2/src/mp2bench/build/vigil_bench {m} /root/mp2/data/{ds}_c{c}.bin /root/mp2/out/vigil_{ds}_c{c}_cold.csv "
                                  f"{REPS} {WARMUP} cold {CPU}", timeout=3600)


def cmd_pull():
    names = sh("ls /root/mp2/out/").split()
    for n in names:
        if n.endswith((".csv", ".txt", ".json")):
            scp_from(f"/root/mp2/out/{n}", OUT / "raw" / n)
    log(f"pulled {len(names)} files")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    {"push": cmd_push, "build": cmd_build, "d": cmd_d, "gates": cmd_gates, "vigil": cmd_vigil, "pull": cmd_pull}[cmd]()


if __name__ == "__main__":
    main()
