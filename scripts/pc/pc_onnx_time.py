"""PC 上的 ONNX 計時：偵測器（YOLOv8n-Face 320 FP32）與 VIGIL 80×80 模型（FP32），給 gate_sim/esl/pccost.py 用。
只需要 numpy、onnxruntime（GPU 版在 .venv_gpu）和 scipy（n6_common 的 NMS），兩個 venv 都能跑。

  python scripts/pc/pc_onnx_time.py --what det|vigil --provider cpu|cuda --mode cold|warm --out <csv> [--cpu 2] [--reps 3] [--warmup 10]

計時範圍對齊 N6 的 D（E4：t_a + t_b + t_c）：從記憶體裡已經 letterbox 好的 320×320 RGB uint8 開始，
  前處理 = 轉 float32、HWC→CHW、÷255（和 gate_sim/detectors/yolov8_face.py 相同；N6 這段只有快取同步）；
  推論   = session.run（CUDA：含輸入上傳、輸出下載與同步）；
  後處理 = 解碼、conf 0.5、NMS 0.5（n6_common.decode_f，和 PC 管線相同）。
VIGIL：輸入 = C 程式 vigil_pack 的輸出（80×80×6 uint8，channel-last）；前處理 = 轉 float32 NCHW；推論 = session.run；
  縮圖、組輸入、線性層在 C 計時程式裡量。
單執行緒：intra_op = inter_op = 1、ORT_SEQUENTIAL；HIGH 優先權。CPU：行程綁在一顆 P-core（--cpu）。
CUDA：行程可用所有 P-core（--mask 0xFFFF），主執行緒（前後處理、發送 kernel）固定在 --cpu，CUDA 的輔助執行緒在其他 P-core。
  整個行程綁在一顆邏輯核心時，輔助執行緒和主執行緒互搶，推論時間約變兩倍（2026-12-28 試跑：5.9 ms 對 2.8 ms）；
  只給遮罩時，也會有整段片段變兩倍的情形：GPU 時脈全程 2,850 MHz、使用率約 20%，瓶頸在 CPU 端發送 kernel，
  輔助執行緒被排到主執行緒那顆實體核心（同一顆或超執行緒兄弟）時主執行緒只剩一半速度。
  所以主執行緒固定在 --cpu，其他執行緒在 session 建好後移到不含 --cpu 和它的兄弟（--cpu ^ 1）的 P-core。
冷快取（cold）：每次前把 64 MB 緩衝區每 64 B 寫一次（洗掉 CPU 的 L1／L2／L3；GPU 的快取不受影響）。
片段 = N6 E2／E4 的同一批（每個資料集 3 段）；暖機 = 第一段前 warmup 幀（不記錄）；每幀量 reps 次。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "n6"))
from n6_common import clip_frames, decode_f  # noqa: E402

import onnxruntime as ort  # noqa: E402

DET = ROOT / "models" / "yolov8n_face_320" / "yolov8n_face_320_float_stedgeai.onnx"
VIG = ROOT / "results" / "esl_w16" / "vigil" / "models" / "adapt_ami_f0_s42" / "backbone_fp32.onnx"   # N6 E2_vigil 用的同一個模型
CLIPS = (("ami", 0), ("ami", 1), ("ami", 2), ("vw300", 0), ("vw300", 1), ("vw300", 2))
FLUSH = np.ones(64 << 20, np.uint8)


def pin(cpu: int, mask: int = 0):
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE            # 64 位元 handle：不宣告的話 ctypes 會截成 32 位元
    k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = wintypes.BOOL
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    h = k32.GetCurrentProcess()
    m = mask if mask else (1 << cpu if cpu >= 0 else 0)
    if m and not k32.SetProcessAffinityMask(h, m):
        raise SystemExit(f"SetProcessAffinityMask failed ({ctypes.get_last_error()})")
    if mask and cpu >= 0:
        # 行程可用 mask 裡的核心（之後 CUDA 建立的輔助執行緒沿用行程的遮罩），主執行緒固定在 cpu（和閘門同一顆）
        k32.GetCurrentThread.restype = wintypes.HANDLE
        k32.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetThreadAffinityMask.restype = ctypes.c_size_t
        if not k32.SetThreadAffinityMask(k32.GetCurrentThread(), 1 << cpu):
            raise SystemExit(f"SetThreadAffinityMask failed ({ctypes.get_last_error()})")
    k32.SetPriorityClass(h, 0x80)      # HIGH_PRIORITY_CLASS


def isolate_other_threads(cpu: int, mask: int) -> int:
    """主執行緒以外的執行緒（CUDA／ORT 建立的）移到 mask 裡、不含 cpu 和它的超執行緒兄弟（cpu ^ 1）的核心。回傳移動的執行緒數。"""
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class TE32(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ThreadID", wintypes.DWORD),
                    ("th32OwnerProcessID", wintypes.DWORD), ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD)]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.OpenThread.restype = wintypes.HANDLE
    k32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.SetThreadAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k32.SetThreadAffinityMask.restype = ctypes.c_size_t
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    pid, me = k32.GetCurrentProcessId(), k32.GetCurrentThreadId()
    other = mask & ~((1 << cpu) | (1 << (cpu ^ 1)))
    snap = k32.CreateToolhelp32Snapshot(0x4, 0)            # TH32CS_SNAPTHREAD
    te = TE32()
    te.dwSize = ctypes.sizeof(TE32)
    n = 0
    ok = k32.Thread32First(snap, ctypes.byref(te))
    while ok:
        if te.th32OwnerProcessID == pid and te.th32ThreadID != me:
            h = k32.OpenThread(0x0060, False, te.th32ThreadID)   # THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION
            if h:
                n += bool(k32.SetThreadAffinityMask(h, other))
                k32.CloseHandle(h)
        ok = k32.Thread32Next(snap, ctypes.byref(te))
    k32.CloseHandle(snap)
    return n


def flush():
    FLUSH[::64] += 1


def session(path: Path, provider: str, profile: str | None = None):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile:
        so.enable_profiling = True
        so.profile_file_prefix = profile
    if provider == "cuda":
        ort.preload_dlls()
        prov = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    else:
        prov = ["CPUExecutionProvider"]
    s = ort.InferenceSession(str(path), so, providers=prov)
    want = "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider"
    assert s.get_providers()[0] == want, s.get_providers()
    return s


def node_providers(path: Path, provider: str, x: dict, tmp: Path) -> dict:
    """跑 3 次並開 profiling，數每個 provider 執行的節點數（確認 CUDA 沒有把節點丟回 CPU）。"""
    s = session(path, provider, str(tmp))
    for _ in range(3):
        s.run(None, x)
    f = Path(s.end_profiling())
    ev = json.loads(f.read_text())
    f.unlink()
    cnt = {}
    for e in ev:
        if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
            p = e.get("args", {}).get("provider", "?")
            cnt[p] = cnt.get(p, 0) + 1
    return {k: v // 3 for k, v in cnt.items()}


def down80(rgb: np.ndarray) -> np.ndarray:
    """vigil_down80：每 4×4 整數平均 (和 + 8) >> 4（= C 版）。"""
    s = rgb.reshape(80, 4, 80, 4, 3).astype(np.uint16).sum((1, 3))
    return ((s + 8) >> 4).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["det", "vigil"], required=True)
    ap.add_argument("--provider", choices=["cpu", "cuda"], required=True)
    ap.add_argument("--mode", choices=["cold", "warm"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--mask", type=lambda x: int(x, 0), default=0, help="行程的親和性遮罩（CUDA 用）；主執行緒仍固定在 --cpu")
    ap.add_argument("--isolate", action="store_true", help="（診斷用）把其他執行緒移出 --cpu 那顆實體核心")
    ap.add_argument("--timer1ms", action="store_true", help="timeBeginPeriod(1)：Windows 計時器解析度 1 ms")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args(argv)
    pin(a.cpu, a.mask)
    if a.timer1ms:
        ctypes.WinDLL("winmm").timeBeginPeriod(1)
    cold = a.mode == "cold"
    ns = time.perf_counter_ns
    frames = {(ds, c): clip_frames(ds, c) for ds, c in CLIPS}
    path = DET if a.what == "det" else VIG
    s = session(path, a.provider)
    iname = s.get_inputs()[0].name
    moved = 0
    if a.mask and a.cpu >= 0:
        k0 = next(iter(frames))
        x = frames[k0][0].astype(np.float32).transpose(2, 0, 1)[None] / 255.0 if a.what == "det" else None
        if x is not None:
            for _ in range(3):
                s.run(None, {iname: x})                  # 先跑幾次，讓 CUDA 把輔助執行緒建好
        moved = isolate_other_threads(a.cpu, a.mask) if a.isolate else 0
    if a.what == "vigil":
        vin = {}
        for key, fr in frames.items():
            sm = np.stack([down80(f) for f in fr]).astype(np.int16)
            prv = np.concatenate([sm[:1], sm[:-1]])
            vin[key] = np.concatenate([sm, np.abs(sm - prv)], axis=3).astype(np.uint8)   # = vigil_pack（channel-last）
    rows = []
    sink = 0.0
    for rep in range(-1, a.reps):
        done = 0
        for ds, c in CLIPS:
            fr = frames[(ds, c)]
            for k in range(len(fr)):
                if rep < 0 and done >= a.warmup:
                    break
                done += 1
                if cold:
                    flush()
                if a.what == "det":
                    rgb = fr[k]
                    t0 = ns()
                    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
                    t1 = ns()
                    out = s.run(None, {iname: x})[0]
                    t2 = ns()
                    b, sc = decode_f(out[0])
                    t3 = ns()
                    if rep >= 0:
                        b0 = b[0] if len(b) else [np.nan] * 4
                        rows.append((rep, ds, c, k, (t1 - t0) / 1e3, (t2 - t1) / 1e3, (t3 - t2) / 1e3, len(b), *map(float, b0)))
                else:
                    v = vin[(ds, c)][k]
                    t0 = ns()
                    x = v.transpose(2, 0, 1)[None].astype(np.float32)
                    t1 = ns()
                    out = s.run(None, {iname: x})[0]
                    t2 = ns()
                    sink += float(out[0, 0])
                    if rep >= 0:
                        rows.append((rep, ds, c, k, (t1 - t0) / 1e3, (t2 - t1) / 1e3, float(out[0, 0])))
            if rep < 0 and done >= a.warmup:
                break
    cols = (["rep", "dataset", "clip", "frame", "pre_us", "run_us", "post_us", "nbox", "b0x1", "b0y1", "b0x2", "b0y2"] if a.what == "det"
            else ["rep", "dataset", "clip", "frame", "pre_us", "run_us", "feat0"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    k0 = next(iter(frames))
    x0 = ({iname: frames[k0][0].astype(np.float32).transpose(2, 0, 1)[None] / 255.0} if a.what == "det"
          else {iname: vin[k0][0].transpose(2, 0, 1)[None].astype(np.float32)})
    meta = dict(what=a.what, provider=a.provider, mode=a.mode, cpu=a.cpu, affinity_mask=hex(a.mask) if a.mask else hex(1 << a.cpu),
                main_thread_cpu=a.cpu, other_threads_moved=moved, timer_1ms=a.timer1ms, reps=a.reps, warmup=a.warmup, model=str(path.relative_to(ROOT)),
                onnxruntime=ort.__version__, numpy=np.__version__, python=platform.python_version(), providers=s.get_providers(),
                threads=dict(intra_op=1, inter_op=1, execution_mode="ORT_SEQUENTIAL", graph_opt="ORT_ENABLE_ALL"),
                flush_bytes=int(FLUSH.nbytes) if cold else 0, n_rows=len(rows),
                node_providers=node_providers(path, a.provider, x0, out.with_suffix("")))
    if a.provider == "cuda":
        meta["cuda_provider_options"] = s.get_provider_options().get("CUDAExecutionProvider", {})
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(a.what, a.provider, a.mode, "rows", len(rows), "median run_us", float(np.median([r[5] for r in rows])), flush=True)


if __name__ == "__main__":
    main()
