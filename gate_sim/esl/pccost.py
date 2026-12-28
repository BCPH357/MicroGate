"""PC 上的「閘門成本 ÷ 一次偵測」，和 N6 並排（使用者 2026-12-28 要求；只用 PC，不上板，不改論文表格）。

同一台 PC、同一顆 CPU 核心跑閘門，只換偵測跑在哪裡：
  偵測器  YOLOv8n-Face 320 FP32 ONNX：ONNX Runtime CPU 單執行緒、ONNX Runtime CUDA（batch 1，含上傳下載）
          計時範圍對齊 N6 的 D（前處理＋推論＋後處理，從記憶體裡 letterbox 好的 320×320 RGB 開始）：scripts/pc/pc_onnx_time.py
  閘門    N6 的同一份 C（n6/gates、n6/fw/app/orbroi.c，RGB 版），純量（關自動向量化）：n6/host/pcbench/pc_bench.c
          輸入和 N6 E2／E4 逐幀相同（同一批片段、框、參數；orb_ncc 重播 E4 的呼叫序列與 N6 偵測框）
  VIGIL   縮圖、組輸入、線性層用 C；80×80 模型（N6 用的同一個，FP32）用 ONNX Runtime CPU 單執行緒
量法：行程綁在同一顆 P-core（預設邏輯 CPU 2）、HIGH 優先權、電源計畫「高效能」（量完切回「平衡」）。
  例外：CUDA 偵測器的行程可用 8 顆 P-core，主執行緒仍固定在同一顆（CUDA 的輔助執行緒和主執行緒擠在同一顆時推論約變兩倍）。
  冷快取（主值）：每個量測前寫 64 MB 緩衝區洗掉 L1／L2／L3（對應 N6 E2 的 D-cache clean+invalidate）；熱快取附參考。
  每項暖機 10 幀，每幀量 3 次取中位數；表報各幀的中位數與 IQR；成本模型照 n6cost 用平均。
成本模型：n6cost.trace 不改，把單位成本換成 PC 的（paper.DS），主表各操作點（paper_main.csv 的設定）。

  python -m gate_sim.esl.pccost $C all          # prep → gates → onnx → summary（自動切電源計畫）
  python -m gate_sim.esl.pccost $C prep|gates|onnx|summary
→ results/esl_w16/pc_cost/（PC_COST.md、unit_cost_table.csv、gate_ratio_main.csv、unit_costs_long.csv、unit_costs_pc.json、env.json、raw/）
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from . import n6cost
from .analyze import esl_out
from .events import all_rows

ROOT = PROJECT_ROOT
N6 = ROOT / "results" / "n6"
EXE = ROOT / "n6" / "host" / "pcbench" / "build" / "pc_bench.exe"
PY_CPU = ROOT / ".venv" / "Scripts" / "python.exe"
PY_GPU = ROOT / ".venv_gpu" / "Scripts" / "python.exe"
ONNX_SCRIPT = ROOT / "scripts" / "pc" / "pc_onnx_time.py"
DATASETS = ("ami", "vw300")
NCLIP = 3
KS = (8, 12, 20, 32)
CPU = 2
PCORE_MASK = "0xFFFF"     # 邏輯 CPU 0–15 = 8 顆 P-core（EfficiencyClass 1）；16–27 是 E-core（2026-12-28 查過）
REPS = 3
WARMUP = 10
MODES = ("cold", "warm")    # 兩種都量；報告和主表操作點只用冷快取（熱快取不報，2026-12-28 使用者定），熱快取留在 unit_costs_long.csv
REPORT_MODE = "cold"
GPU_PLATS = ("pc_gpu", "pc_gpu_slow")
VIGIL_KEYS = ("vigil_down", "vigil_gate", "vigil_pack", "vigil_model", "vigil_head")   # GPU 欄不放：VIGIL 模型在 CPU 上跑，數字偏貴
PLAN_HIGH = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
PLAN_BAL = "381b4222-f694-41f0-9685-ff5bb260df2e"
PAPER = ["fixed_best", "frame_diff_T", "statues_T", "kalman", "orb_ncc", "census_A"]
MNAME = {"every_frame": "每幀都跑", "fixed_best": "fixed", "frame_diff_T": "16×16 差分", "statues_T": "Statues", "kalman": "kalman",
         "orb_ncc": "ORB＋LK＋NCC", "census_A": "BoxCensus", "vigil_adapt": "VIGIL"}
DSN = {"ami": "AMI", "vw300": "300-VW"}


def out_dir(cfg) -> Path:
    return esl_out(cfg) / "pc_cost"


def raw_dir(cfg) -> Path:
    return out_dir(cfg) / "raw"


def bin_dir() -> Path:
    return ROOT / "cache" / "pc_bench"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- prep：和 N6 E2／E4 相同的輸入
def e2_inputs(cfg, ds):
    """照 scripts/n6/p8_e2.py 組 E2 的參數與框（每段：band、d、min_dist、差分 pix、Statues pix、kalman 參數、PC 每幀框 ≤ 4）。"""
    clips = pd.read_csv(N6 / "P5_clips.csv")
    sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
    sel = sel[(sel.ref == "det") & (sel.constraint == "cap30") & ((sel.target - 0.95).abs() < 1e-9)]
    kc = cfg["methods"]["kalman"]
    tab = all_rows(cfg, ds)
    out = []
    with np.load(N6 / "P5_reference" / f"{ds}.npz") as ref:
        cc = clips[clips.dataset == ds].sort_values("clip")
        for c in range(int(ref["n_clips"])):
            col = f"cfg_f{int(cc.iloc[c].fold)}"
            s = sel[sel.dataset == ds].set_index("method")
            rc = tab.loc[int(ref[f"c{c}_C+D*_cfg"])]
            rs = tab.loc[int(s.loc["statues_T", col])]
            rk = tab.loc[int(s.loc["kalman", col])]
            T = int(len(ref[f"c{c}_ref_n"]))
            kprm = np.array([kc["meas_std_pos"], kc["meas_std_size"], kc["proc_std_pos"], kc["proc_std_size"], kc["proc_std_vel"],
                             kc["init_std_vel"], kc["assoc_iou"], float(rk.thr), int(rk.N), int(rk.Ne)], np.float64)
            nb = np.minimum(ref[f"c{c}_ref_n"], 4).astype(np.uint8)
            bx = np.zeros((T, 4, 4), np.float32)
            rp = ref[f"c{c}_ref_pad"]
            bx[:, : min(4, rp.shape[1])] = rp[:, :4]
            prm = dict(band=int(rc.band), d=int(rc.d), mdm=int(round(float(cfg["methods"]["census_gate"]["min_dist"]) * 1000)),
                       pix16=int(rc.pix), pixst=int(rs.pix))
            out.append((c, T, prm, kprm, nb, bx))
    return out


def e4_orb_inputs(ds, c, T):
    """E4 orb_ncc 的呼叫序列與 N6 偵測框（第 0 次重播；3 次重播的呼叫序列相同）。"""
    d = pd.read_csv(N6 / "E4_logs" / f"e4_{ds}_c{c}_orb_ncc.csv")
    seqs = [g.sort_values("frame").called.to_numpy() for _, g in d.groupby("rep")]
    assert all((s == seqs[0]).all() for s in seqs), (ds, c)
    g = d[d.rep == 0].sort_values("frame")
    assert len(g) == T
    called = g.called.to_numpy().astype(np.uint8)
    n = np.where(called == 1, g.n.to_numpy(), 0).astype(np.uint8)
    bx = np.zeros((T, 4, 4), np.float32)
    with np.load(N6 / "E4_logs" / f"e4_{ds}_c{c}_orb_ncc_boxes.npz") as z:
        for k in np.flatnonzero(called):
            b = z[f"r0_t{k}"]
            assert len(b) == n[k], (ds, c, k, len(b), n[k])
            bx[k, : min(4, len(b))] = b[:4]
    return called, n, bx


def cmd_prep(cfg):
    sys.path.insert(0, str(ROOT / "scripts" / "n6"))
    from n6_common import clip_frames
    bin_dir().mkdir(parents=True, exist_ok=True)
    chk = []
    for ds in DATASETS:
        for c, T, prm, kprm, nb, bx in e2_inputs(cfg, ds):
            e2 = pd.read_csv(N6 / "E2" / f"{ds}_c{c}.csv")
            ok = (len(e2) == T and int(e2.census_band.iloc[0]) == prm["band"] and int(e2.census_d.iloc[0]) == prm["d"]
                  and int(e2.d16_pix.iloc[0]) == prm["pix16"] and int(e2.st_pix.iloc[0]) == prm["pixst"]
                  and (e2.nface.to_numpy() == nb).all())
            assert ok, (ds, c, prm)
            called, n4, b4 = e4_orb_inputs(ds, c, T)
            fr = clip_frames(ds, c)
            assert fr.shape == (T, 320, 320, 3)
            hdr = struct.pack("<4s7i10d", b"PCB1", T, prm["band"], prm["d"], prm["mdm"], prm["pix16"], prm["pixst"], 1, *kprm)
            p = bin_dir() / f"{ds}_c{c}.bin"
            with open(p, "wb") as f:
                for part in (hdr, nb.tobytes(), bx.tobytes(), called.tobytes(), n4.tobytes(), b4.tobytes(), fr.tobytes()):
                    f.write(part)
            chk.append(dict(dataset=ds, clip=c, T=T, **prm, e4_calls=int(called.sum()), e2_params_match=True))
            log(f"prep {ds} c{c} T={T} {prm} calls={int(called.sum())}")
    out_dir(cfg).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(chk).to_csv(out_dir(cfg) / "inputs.csv", index=False)


# ---------------------------------------------------------------- 量測
def cmd_gates(cfg):
    if not EXE.exists():
        raise SystemExit("先編 C 計時程式：PATH=\"/c/msys64/mingw64/bin:$PATH\" bash n6/host/pcbench/build.sh")
    raw_dir(cfg).mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        for ds in DATASETS:
            for c in range(NCLIP):
                pre = raw_dir(cfg) / f"gates_{ds}_c{c}_{mode}"
                r = subprocess.run([str(EXE), str(bin_dir() / f"{ds}_c{c}.bin"), str(pre), mode, str(REPS), str(CPU), str(WARMUP)],
                                   capture_output=True, text=True)
                if r.returncode != 0:
                    raise SystemExit(f"pc_bench failed {ds} c{c} {mode}: {r.stderr}")
                log(f"gates {ds} c{c} {mode}: {r.stdout.strip()}")


def onnx_jobs(cuda_only=False):
    for mode in MODES:
        if not cuda_only:
            yield "det", "cpu", mode, PY_CPU
        yield "det", "cuda", mode, PY_GPU
        if not cuda_only:
            yield "vigil", "cpu", mode, PY_CPU


def cmd_onnx(cfg, cuda_only=False, tag="", reps=REPS):
    """CUDA 的檔名加 tag（_run1、_run2 …）：GPU 有快／慢兩種狀態，彙整時把各次合併再依片段分類（見 det_cuda_states）。"""
    raw_dir(cfg).mkdir(parents=True, exist_ok=True)
    for what, prov, mode, py in onnx_jobs(cuda_only):
        name = f"onnx_{what}_{prov}_{mode}{tag if prov == 'cuda' else ''}"
        out = raw_dir(cfg) / f"{name}.csv"
        extra = ["--mask", PCORE_MASK] if prov == "cuda" else []
        r = subprocess.run([str(py), str(ONNX_SCRIPT), "--what", what, "--provider", prov, "--mode", mode, "--out", str(out),
                            "--cpu", str(CPU), "--reps", str(reps), "--warmup", str(WARMUP)] + extra, capture_output=True, text=True)
        (raw_dir(cfg) / f"{name}.log").write_text(r.stdout + "\n--- stderr\n" + r.stderr, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"onnx {what} {prov} {mode} failed:\n{r.stderr[-2000:]}")
        log(f"onnx {name}: {r.stdout.strip()}")


def powercfg(guid=None) -> str:
    if guid:
        subprocess.run(["powercfg", "/setactive", guid], check=True)
    r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True)
    return r.stdout.decode("cp950", errors="replace").strip()


def env_info(cfg, plan_during):
    def sh(cmd):
        try:
            r = subprocess.run(cmd, capture_output=True)
            return r.stdout.decode("cp950", errors="replace").strip()
        except OSError as e:
            return f"error: {e}"
    ps = "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json"
    env = dict(date=time.strftime("%Y-%m-%d %H:%M"), cpu=json.loads(sh(["powershell", "-NoProfile", "-Command", ps]) or "{}"),
               gpu=sh(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,clocks.max.sm,clocks.max.mem,power.limit", "--format=csv"]),
               power_plan_during=plan_during, pinned_logical_cpu=CPU, reps=REPS, warmup_frames=WARMUP,
               compiler=(ROOT / "n6" / "host" / "pcbench" / "build" / "pc_compiler.txt").read_text(encoding="utf-8").strip(),
               simd_check=(ROOT / "n6" / "host" / "pcbench" / "build" / "pc_simd_check.txt").read_text(encoding="utf-8").strip())
    (out_dir(cfg) / "env.json").write_text(json.dumps(env, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_measure(cfg, steps=("gates", "onnx"), cuda_tag="_run2", cuda_reps=REPS):
    """切到高效能 → C 閘門 → ONNX → 切回平衡（出錯也切回）。"""
    before = powercfg()
    try:
        plan = powercfg(PLAN_HIGH)
        log(f"power plan: {plan}")
        env_info(cfg, plan)
        if "gates" in steps:
            cmd_gates(cfg)
        if "onnx" in steps:
            cmd_onnx(cfg, tag=cuda_tag)
        if "cuda" in steps:
            cmd_onnx(cfg, cuda_only=True, tag=cuda_tag, reps=cuda_reps)
    finally:
        log(f"power plan restored: {powercfg(PLAN_BAL)} (before: {before})")


# ---------------------------------------------------------------- 彙整
def stats(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, median=np.nan, q1=np.nan, q3=np.nan, mean=np.nan)
    q1, md, q3 = np.percentile(x, [25, 50, 75])
    return dict(n=int(len(x)), median=float(md), q1=float(q1), q3=float(q3), mean=float(x.mean()))


def pc_items(cfg, ds, mode) -> dict:
    """PC 每項的逐單位時間（µs）陣列。每幀先取 3 次重複的中位數。"""
    R = raw_dir(cfg)
    e2 = []
    e4 = []
    for c in range(NCLIP):
        d = pd.read_csv(R / f"gates_{ds}_c{c}_{mode}_e2.csv")
        g = d.groupby("frame").median(numeric_only=True).reset_index()
        g["clip"] = c
        e2.append(g)
        d = pd.read_csv(R / f"gates_{ds}_c{c}_{mode}_e4.csv")
        g = d.groupby("frame").median(numeric_only=True).reset_index()
        g["clip"] = c
        e4.append(g)
    e2, e4 = pd.concat(e2, ignore_index=True), pd.concat(e4, ignore_index=True)
    it = {}
    for K in KS:
        m = e2.nprev > 0
        it[f"census_ver_{K}"] = (e2[f"ver_K{K}"][m] / e2.nprev[m]).to_numpy()
        m = e2.nface > 0
        it[f"census_sel_{K}"] = (e2[f"sel_K{K}"][m] / e2.nface[m]).to_numpy()
    it["diff"] = e2.d16.to_numpy()
    it["statues"] = e2.st.to_numpy()
    it["kalman"] = e2.kf.to_numpy()
    it["orb_track"] = e4[(e4.kind == 1) & (e4.sn > 0)].us.to_numpy()
    it["orb_key"] = e4[(e4.kind == 2) & (e4.n > 0)].us.to_numpy()
    it["vigil_down"] = e2.vigil_down.to_numpy()
    # VIGIL 閘門 = 組輸入（C）＋模型（ORT：轉 float＋推論）＋線性層（C），同一幀對齊
    v = pd.read_csv(R / f"onnx_vigil_cpu_{mode}.csv")
    v = v[v.dataset == ds].assign(t=lambda x: x.pre_us + x.run_us).groupby(["clip", "frame"]).t.median().reset_index()
    j = e2.merge(v, on=["clip", "frame"], how="inner")
    assert len(j) == len(e2), (ds, mode, len(j), len(e2))
    it["vigil_model"] = j.t.to_numpy()
    it["vigil_pack"] = j.vigil_pack.to_numpy()
    it["vigil_head"] = j.vigil_head.to_numpy()
    it["vigil_gate"] = (j.vigil_pack + j.t + j.vigil_head).to_numpy()
    d = pd.read_csv(R / f"onnx_det_cpu_{mode}.csv")
    d = d[d.dataset == ds].assign(t=lambda x: x.pre_us + x.run_us + x.post_us)
    g = d.groupby(["clip", "frame"])[["t", "pre_us", "run_us", "post_us"]].median()
    it["det_cpu"] = g.t.to_numpy()
    for s in ("pre", "run", "post"):
        it[f"det_cpu_{s}"] = g[f"{s}_us"].to_numpy()
    c = det_cuda_states(cfg, mode)
    for state, name in (("fast", "det_cuda"), ("slow", "det_cuda_slow")):
        x = c[(c.dataset == ds) & (c.state == state)]
        g = x.groupby(["clip", "frame"])[["t", "pre_us", "run_us", "post_us"]].median()
        it[name] = g.t.to_numpy()
        for s in ("pre", "run", "post"):
            it[f"{name}_{s}"] = g[f"{s}_us"].to_numpy()
    return it


CUDA_SPLIT_US = 4500.0      # GPU 推論段的片段中位數：快狀態約 2.9 ms、慢狀態約 5.9 ms，中間沒有值


def det_cuda_states(cfg, mode) -> pd.DataFrame:
    """合併各次 CUDA 量測（_run1、_run2 …），每段（第幾次、重複、資料集、片段）依推論段中位數分成快／慢狀態。"""
    fs = sorted(raw_dir(cfg).glob(f"onnx_det_cuda_{mode}_run*.csv"))
    assert fs, mode
    d = pd.concat([pd.read_csv(f).assign(run=f.stem.split("_")[-1]) for f in fs], ignore_index=True)
    d["t"] = d.pre_us + d.run_us + d.post_us
    med = d.groupby(["run", "rep", "dataset", "clip"]).run_us.transform("median")
    d["state"] = np.where(med < CUDA_SPLIT_US, "fast", "slow")
    return d


def cuda_state_table(cfg) -> pd.DataFrame:
    rows = []
    for mode in MODES:
        d = det_cuda_states(cfg, mode)
        for (run, state), g in d.groupby(["run", "state"]):
            rows.append(dict(mode=mode, run=run, state=state, chunks=int(g.groupby(["rep", "dataset", "clip"]).ngroups),
                             frames=len(g), run_us_median=float(g.run_us.median()), total_us_median=float(g.t.median())))
    return pd.DataFrame(rows)


def n6_items(ds) -> dict:
    """N6 的逐單位時間（µs）陣列，從板上逐幀原始紀錄算（比對的臉數用同一段片段的上一幀）。"""
    it = {}
    e2 = []
    for c in range(NCLIP):
        d = pd.read_csv(N6 / "E2" / f"{ds}_c{c}.csv")
        d["prevn"] = d.nface.shift(1).fillna(0)
        e2.append(d)
    e2 = pd.concat(e2, ignore_index=True)
    us = 1e6 / float(e2.cpu_hz.iloc[0])
    for K in KS:
        m = (e2.prevn > 0) & (e2.frame > 0)
        it[f"census_ver_{K}"] = (e2[f"ver_cyc_K{K}"][m] / e2.prevn[m] * us).to_numpy()
        m = e2.nface > 0
        it[f"census_sel_{K}"] = (e2[f"sel_cyc_K{K}"][m] / e2.nface[m] * us).to_numpy()
    it["diff"] = (e2.d16_cyc * us).to_numpy()
    it["statues"] = (e2.st_cyc * us).to_numpy()
    it["kalman"] = ((e2.kf_step_cyc + e2.kf_upd_cyc) * us).to_numpy()
    det, trk, key = [], [], []
    for c in range(NCLIP):
        d = pd.read_csv(N6 / "E4_logs" / f"e4_{ds}_c{c}_every_frame.csv")
        hz = float(d.cpu_hz.iloc[0])
        x = d[d.called == 1]
        det.append(((x.t_a + x.t_b + x.t_c) / hz * 1e6).to_numpy())
        d = pd.read_csv(N6 / "E4_logs" / f"e4_{ds}_c{c}_orb_ncc.csv")
        for _, g in d.groupby("rep"):
            g = g.sort_values("frame")
            sn = g.n.where(g.called == 1).ffill().shift(1)
            trk.append((g[(g.called == 0) & (sn > 0)].t_gate / hz * 1e6).to_numpy())
            key.append((g[(g.called == 1) & (g.n > 0)].t_key / hz * 1e6).to_numpy())
    it["det"] = np.concatenate(det)
    it["orb_track"] = np.concatenate(trk)
    it["orb_key"] = np.concatenate(key)
    v = pd.concat([pd.read_csv(N6 / "E2_vigil" / f"ami_c{c}.csv") for c in range(NCLIP)], ignore_index=True)   # AMI 實測，兩個資料集共用（同 n6cost）
    vu = 1e6 / float(v.cpu_hz.iloc[0])
    it["vigil_down"] = (v.down_cyc * vu).to_numpy()
    it["vigil_pack"] = (v.pack_cyc * vu).to_numpy()
    it["vigil_model"] = ((v.sa_cyc + v.npu_cyc) * vu).to_numpy()
    it["vigil_head"] = (v.head_cyc * vu).to_numpy()
    it["vigil_gate"] = ((v.pack_cyc + v.sa_cyc + v.npu_cyc + v.head_cyc) * vu).to_numpy()
    return it


ROWS = ([("det", "偵測器 D", "每次")]
        + [(f"census_ver_{K}", f"BoxCensus 比對 K={K}", "每張臉") for K in KS]
        + [(f"census_sel_{K}", f"BoxCensus 取點 K={K}", "每張臉（呼叫後）") for K in KS]
        + [("diff", "16×16 差分", "每幀"), ("statues", "Statues 式差分", "每幀"),
           ("orb_track", "ORB＋LK＋NCC 追蹤幀", "每幀"), ("orb_key", "ORB＋LK＋NCC 關鍵幀", "每次呼叫"),
           ("kalman", "Kalman", "每幀"), ("vigil_down", "VIGIL 縮圖 320→80", "每幀"),
           ("vigil_gate", "VIGIL 閘門（組輸入＋80×80 模型＋線性層）", "每幀")])
SUB = [("vigil_pack", "　VIGIL 組輸入", "每幀"), ("vigil_model", "　VIGIL 80×80 模型（PC：轉 float＋ORT；N6：快取同步＋NPU）", "每幀"),
       ("vigil_head", "　VIGIL 線性層", "每幀")]


def unit_model(it: dict, det_key: str) -> dict:
    """n6cost.unit_costs 同樣鍵名的平均單位成本（µs）。"""
    U = {"census_ver": {K: float(np.mean(it[f"census_ver_{K}"])) for K in KS},
         "census_sel": {K: float(np.mean(it[f"census_sel_{K}"])) for K in KS}}
    for k in ("diff", "statues", "kalman", "orb_track", "orb_key", "vigil_down", "vigil_gate"):
        U[k] = float(np.mean(it[k]))
    U["det"] = float(np.mean(it[det_key]))
    return U


def gate_ratios(cfg, Upc: dict) -> pd.DataFrame:
    """主表各操作點：每幀閘門成本 ÷ D、每幀總時間 ÷ D（n6cost.trace，單位成本換成各平台的）。"""
    from . import paper
    T = pd.read_csv(esl_out(cfg) / "paper" / "paper_main.csv")
    rows = []
    for ds in DATASETS:
        d = paper.DS(cfg, ds)
        Un6 = n6cost.unit_costs(ds)
        plats = [("n6", "cold", Un6)] + [(p, REPORT_MODE, Upc[ds][REPORT_MODE][p]) for p in ("pc_cpu", "pc_gpu", "pc_gpu_slow")]
        res = {}
        for plat, mode, U in plats:
            d.U, d._cost = U, {}
            for r in T[T.dataset == ds].itertuples():
                if not r.reached:
                    continue
                key = (r.ref, r.target_kind, r.target, r.method)
                if r.method == "every_frame" or r.method in PAPER:
                    ids = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
                    tot, det = d.per_video(ids).sum(), d.per_video(ids, "det").sum()
                    F = d.frames().sum()
                    gate_us, calls = (tot - det) / F, det / F / U["det"]
                elif r.method == "vigil_adapt":
                    if plat in GPU_PLATS:                                   # GPU 欄不放 VIGIL（模型在 CPU 上跑）
                        continue
                    gn6 = (r.ms - r.det_ms) * 1e3                           # N6 每幀閘門時間（各 seed 平均）
                    frac = (gn6 - Un6["vigil_down"]) / Un6["vigil_gate"]    # 閘門有判斷的幀比例
                    gate_us, calls = U["vigil_down"] + frac * U["vigil_gate"], r.det_ms * 1e3 / Un6["det"]
                else:
                    continue
                res.setdefault(key, dict(dataset=ds, ref=r.ref, target_kind=r.target_kind, target=r.target, method=r.method,
                                         call_rate=r.call_rate, f1=r.f1, paper_gate_ms_n6=r.gate_ms))
                res[key][f"gate_us_{plat}_{mode}"] = gate_us
                res[key][f"gate_over_D_{plat}_{mode}"] = gate_us / U["det"]
                res[key][f"total_over_D_{plat}_{mode}"] = calls + gate_us / U["det"]
                res[key][f"det_calls_per_frame_{plat}_{mode}"] = calls
        rows += list(res.values())
    G = pd.DataFrame(rows)
    G["check_n6_vs_paper_us"] = G.gate_us_n6_cold - G.paper_gate_ms_n6 * 1e3
    return G


R_STRUCT = 30                              # 結構上限：最長不呼叫 29 幀 → 任何閘門的呼叫率 ≥ 1/30
SCREEN_PLATS = ("n6", "pc_cpu", "pc_gpu", "pc_gpu_slow")
GATES = ["frame_diff_T", "statues_T", "kalman", "orb_ncc", "census_A", "vigil_adapt"]


def prop2_screen(G: pd.DataFrame, f1_min: float = 0.95):
    """命題 2 的篩選：每幀閘門成本 ÷ D 超過「fixed 呼叫率 − 1/30」的閘門不可能比 fixed 便宜。

    只看 F1 ≥ 0.95 的目標（偵測器參考 0.95／0.98、人工標註參考三個）。每個平台、目標、閘門列出：
    是否被排除（gate_over_D > 上限）、每幀總時間是否低於 fixed；被排除又贏過 fixed 的組數應該是 0。
    """
    G = G.copy()
    sel = ((G.ref == "det") & (G.target >= f1_min)) | (G.ref == "gt")
    rows = []
    for (ds, ref, kind, tgt), g in G[sel].groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        fx = g[g.method == "fixed_best"].iloc[0]
        for plat in SCREEN_PLATS:
            a_fx = float(fx[f"det_calls_per_frame_{plat}_cold"])
            tot_fx = float(fx[f"total_over_D_{plat}_cold"])
            cap = a_fx - 1.0 / R_STRUCT
            for r in g[g.method.isin(GATES)].itertuples():
                gd = getattr(r, f"gate_over_D_{plat}_cold", np.nan)
                if not np.isfinite(gd):
                    continue
                tot = getattr(r, f"total_over_D_{plat}_cold")
                rows.append(dict(platform=plat, dataset=ds, ref=ref, target_kind=kind, target=tgt, method=r.method,
                                 fixed_call_rate=float(fx.call_rate), fixed_calls_per_frame=a_fx, fixed_gate_over_D=float(fx[f"gate_over_D_{plat}_cold"]),
                                 cap_over_D=cap, gate_over_D=gd, calls_per_frame=getattr(r, f"det_calls_per_frame_{plat}_cold"),
                                 total_over_D=tot, fixed_total_over_D=tot_fx, excluded=bool(gd > cap), beats_fixed=bool(tot < tot_fx),
                                 total_vs_fixed=tot / tot_fx))
    S = pd.DataFrame(rows)
    S["call_rate_ge_1_over_R"] = S.calls_per_frame >= 1.0 / R_STRUCT - 1e-12
    SS = (S.groupby(["platform", "method"], sort=False)
          .agg(groups=("excluded", "size"), excluded=("excluded", "sum"), beats_fixed=("beats_fixed", "sum"),
               excluded_and_beats=("excluded", lambda x: int((x & S.loc[x.index, "beats_fixed"]).sum())),
               min_calls_per_frame=("calls_per_frame", "min"))
          .reset_index())
    return S, SS


def fmt_t(s: dict) -> str:
    if not s["n"]:
        return "—"
    m = s["median"]
    f = (lambda v: f"{v:,.0f}") if m >= 100 else ((lambda v: f"{v:,.1f}") if m >= 10 else (lambda v: f"{v:.2f}"))
    return f"{f(m)} [{f(s['q1'])}–{f(s['q3'])}]"


def fmt_r(x: float) -> str:
    if not np.isfinite(x):
        return "—"
    if x >= 0.1:
        return f"{x:.2f}"
    if x >= 0.001:
        return f"{x * 100:.2f}%"
    return f"{x * 100:.3f}%"


def bitexact_checks(cfg) -> dict:
    """PC 的計算結果（不是時間）和 N6 逐幀比：同一份 C、同一份輸入，應該完全相同。"""
    out = {}
    cols = [f"sel_pts_K{K}" for K in KS] + [f"ver_fail_K{K}" for K in KS] + ["d16_cnt", "st_area", "kf_r"]
    for mode in MODES:
        bad = dict.fromkeys(cols + ["orb_lk_iters", "orb_pyr_px"], 0)
        n2 = n4 = 0
        for ds in DATASETS:
            for c in range(NCLIP):
                ref = pd.read_csv(N6 / "E2" / f"{ds}_c{c}.csv")
                d = pd.read_csv(raw_dir(cfg) / f"gates_{ds}_c{c}_{mode}_e2.csv")
                for _, g in d.groupby("rep"):
                    g = g.sort_values("frame")
                    for k in cols:
                        bad[k] += int((g[k].to_numpy() != ref[k].to_numpy()).sum())
                    n2 += len(g)
                q = pd.read_csv(N6 / "E4_logs" / f"e4_{ds}_c{c}_orb_ncc.csv")
                q = q[q.rep == 0].sort_values("frame")
                e = pd.read_csv(raw_dir(cfg) / f"gates_{ds}_c{c}_{mode}_e4.csv")
                for _, g in e.groupby("rep"):
                    g = g.sort_values("frame")
                    m = (g.kind == 1).to_numpy()
                    bad["orb_lk_iters"] += int((g.lk_iters.to_numpy()[m] != q.lk_iters.to_numpy()[m]).sum())
                    bad["orb_pyr_px"] += int((g.pyr_px.to_numpy()[m] != q.pyr_px.to_numpy()[m]).sum())
                    n4 += int(m.sum())
        out[mode] = dict(e2_frames_compared=n2, e4_track_frames_compared=n4, mismatches=bad, all_equal=not any(bad.values()))
    return out


def det_agreement(cfg) -> dict:
    """偵測器 FP32：CPU 和 CUDA 的框數逐幀比、第一個框的座標差。"""
    a = pd.read_csv(raw_dir(cfg) / "onnx_det_cpu_cold.csv")
    b = pd.read_csv(sorted(raw_dir(cfg).glob("onnx_det_cuda_cold_run*.csv"))[0])
    a, b = a[a.rep == 0].set_index(["dataset", "clip", "frame"]), b[b.rep == 0].set_index(["dataset", "clip", "frame"])
    j = a.join(b, lsuffix="_cpu", rsuffix="_gpu")
    same_n = int((j.nbox_cpu == j.nbox_gpu).sum())
    both = j[(j.nbox_cpu > 0) & (j.nbox_gpu > 0)]
    dmax = float(np.nanmax(np.abs(both[[f"{c}_cpu" for c in ("b0x1", "b0y1", "b0x2", "b0y2")]].to_numpy()
                                  - both[[f"{c}_gpu" for c in ("b0x1", "b0y1", "b0x2", "b0y2")]].to_numpy()))) if len(both) else np.nan
    return dict(frames=len(j), same_box_count=same_n, max_abs_diff_first_box_norm=dmax, max_abs_diff_first_box_px=dmax * 320)


def cmd_summary(cfg):
    O = out_dir(cfg)
    checks = dict(bitexact_vs_n6=bitexact_checks(cfg), det_cpu_vs_cuda=det_agreement(cfg))
    (O / "checks.json").write_text(json.dumps(checks, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"checks: {json.dumps(checks, ensure_ascii=False)}")
    long, table, Upc = [], [], {}
    meta = {}
    for f in sorted(raw_dir(cfg).glob("gates_*_meta.txt")):
        meta[f.stem] = dict(l.split("=", 1) for l in f.read_text().split("\n") if "=" in l)
    for f in sorted(raw_dir(cfg).glob("onnx_*.json")):
        meta[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    for ds in DATASETS:
        N = n6_items(ds)
        Un6 = n6cost.unit_costs(ds)
        P = {m: pc_items(cfg, ds, m) for m in MODES}
        Upc[ds] = {m: {"pc_cpu": unit_model(P[m], "det_cpu"), "pc_gpu": unit_model(P[m], "det_cuda"),
                       "pc_gpu_slow": unit_model(P[m], "det_cuda_slow")} for m in MODES}
        sN = {k: stats(v) for k, v in N.items()}
        for m in MODES:
            for k, v in P[m].items():
                long.append(dict(dataset=ds, platform="pc", mode=m, item=k, **stats(v)))
        for k, v in N.items():
            long.append(dict(dataset=ds, platform="n6", mode="cold", item=k, **stats(v)))
        for key, name, unit in ROWS + SUB:
            row = dict(dataset=ds, item=key, name=name, unit=unit)
            for m in (REPORT_MODE,):
                sP = {k: stats(v) for k, v in P[m].items()}
                dcpu, dgpu, dslow = sP["det_cpu"]["median"], sP["det_cuda"]["median"], sP["det_cuda_slow"]["median"]
                if key == "det":
                    row[f"pc_cpu_{m}"], row[f"pc_gpu_{m}"] = fmt_t(sP["det_cpu"]), fmt_t(sP["det_cuda"])
                    row[f"pc_gpu_slow_{m}"] = fmt_t(sP["det_cuda_slow"])
                    row[f"pc_cpu_med_{m}"], row[f"pc_gpu_med_{m}"], row[f"pc_gpu_slow_med_{m}"] = dcpu, dgpu, dslow
                    row[f"r_cpu_{m}"] = row[f"r_gpu_{m}"] = row[f"r_gpu_slow_{m}"] = 1.0
                else:
                    s = sP[key]
                    row[f"pc_{m}"] = fmt_t(s)
                    row[f"pc_med_{m}"], row[f"pc_mean_{m}"] = s["median"], s["mean"]
                    row[f"r_cpu_{m}"], row[f"r_gpu_{m}"], row[f"r_gpu_slow_{m}"] = s["median"] / dcpu, s["median"] / dgpu, s["median"] / dslow
                    if key in VIGIL_KEYS:
                        row[f"r_gpu_{m}"] = row[f"r_gpu_slow_{m}"] = np.nan
            s = sN[key]
            row["n6"] = fmt_t(s)
            row["n6_med"], row["n6_mean_raw"] = s["median"], s["mean"]
            row["r_n6"] = s["median"] / sN["det"]["median"]
            base = key.split("_")
            if key.startswith("census_"):
                row["n6_mean_paper"] = Un6["census_ver" if "ver" in key else "census_sel"][int(base[-1])]
            elif key in Un6:
                row["n6_mean_paper"] = Un6[key]
            table.append(row)
    L = pd.DataFrame(long)
    L.to_csv(O / "unit_costs_long.csv", index=False)
    TT = pd.DataFrame(table)
    TT.to_csv(O / "unit_cost_table.csv", index=False)
    (O / "unit_costs_pc.json").write_text(json.dumps(Upc, indent=1, ensure_ascii=False), encoding="utf-8")
    G = gate_ratios(cfg, Upc)
    G.to_csv(O / "gate_ratio_main.csv", index=False)
    S, SS = prop2_screen(G)
    S.to_csv(O / "prop2_screen.csv", index=False)
    SS.to_csv(O / "prop2_screen_summary.csv", index=False)
    CS = cuda_state_table(cfg)
    CS.to_csv(O / "cuda_states.csv", index=False)
    write_md(cfg, TT, G, L, meta, CS, S, SS)
    log(f"summary → {O}")


def write_md(cfg, TT, G, L, meta, CS, S, SS):
    env = json.loads((out_dir(cfg) / "env.json").read_text(encoding="utf-8"))
    md = ["# PC 上的閘門成本 ÷ 一次偵測（和 N6 並排）", "",
          "程式：`gate_sim/esl/pccost.py`、`n6/host/pcbench/pc_bench.c`、`scripts/pc/pc_onnx_time.py`。結論見 `docs/acceptance/pc_cost.md`。", "",
          "## 環境", "",
          f"- CPU：{env['cpu'].get('Name', '?')}；綁在邏輯 CPU {env['pinned_logical_cpu']}"
          f"（EfficiencyClass = {next(iter(v['efficiency_class'] for k, v in meta.items() if k.startswith('gates_')), '?')}，P-core）；電源計畫：{env['power_plan_during']}",
          f"- 實際核心頻率（相依 imul 鏈估計，各次 C 量測的開始／結束）：{_ghz_range(meta)} GHz",
          f"- GPU：{env['gpu'].splitlines()[-1] if env['gpu'] else '?'}",
          f"- 編譯：{env['compiler'].splitlines()[0]}；`{env['compiler'].splitlines()[1].replace('flags: ', '')}`；"
          f"反組譯 packed SIMD 運算指令 {_simd_count(env)} 道",
          f"- ONNX Runtime：CPU {_ort(meta, 'cpu')}、GPU {_ort(meta, 'cuda')}；節點分配 {_nodes(meta)}",
          f"- 每項暖機 {WARMUP} 幀，每幀 {REPS} 次取中位數（CUDA 合併 3 次量測）；表裡是各幀的中位數 [IQR]；成本模型用平均（同 n6cost）",
          "- 全部用冷快取（每次量之前把快取洗掉，同 N6 E2）；熱快取也量了，不報（數字留在 `unit_costs_long.csv`）",
          "- PC-GPU 欄不放 VIGIL：它的 80×80 模型在 CPU 上跑（實際的 GPU 系統會放到 GPU），數字偏貴；PC-CPU 和 N6 欄照放", "",
          "## GPU 偵測器的兩種狀態", "",
          "ORT CUDA（batch 1）的推論段在這台 Windows 桌機上有兩種狀態：約 2.9 ms（快）和約 5.9 ms（慢），一進入就持續整段片段。"
          "慢狀態時 GPU 時脈仍是 2,850 MHz（P1）、使用率約 20%，瓶頸在 CPU 端送出 kernel（WDDM 模式，GPU 同時給桌面程式用）；"
          "改綁核心、計時器解析度都沒有穩定消除。每段（第幾次、重複、資料集、片段）依推論段中位數 4.5 ms 分類。"
          "**PC-GPU 主值用快狀態**（偵測被加速最多的情況）；慢狀態的數字留在偵測器那一列、主表操作點的最後一欄和 `gate_ratio_main.csv`。", "",
          "| 快取 | 第幾次 | 狀態 | 段數 | 幀數 | 推論段中位數（µs） | D 中位數（µs） |", "|---|---|---|---|---|---|---|"]
    for r in CS.itertuples():
        md.append(f"| {r.mode} | {r.run} | {'快' if r.state == 'fast' else '慢'} | {r.chunks} | {r.frames} | {r.run_us_median:,.0f} | {r.total_us_median:,.0f} |")
    md.append("")
    for ds in DATASETS:
        t = TT[TT.dataset == ds]
        for m in (REPORT_MODE,):
            md += [f"## 單項成本：{DSN[ds]}（冷快取）", "",
                   "| 項目 | 單位 | PC（µs） | ÷ D，PC-CPU | ÷ D，PC-GPU | N6（µs） | ÷ D，N6 |", "|---|---|---|---|---|---|---|"]
            for r in t.itertuples():
                if r.item == "det":
                    md.append(f"| **{r.name}** | {r.unit} | CPU {getattr(r, 'pc_cpu_' + m)}<br>GPU 快 {getattr(r, 'pc_gpu_' + m)}"
                              f"<br>GPU 慢 {getattr(r, 'pc_gpu_slow_' + m)} | 1 | 1 | {r.n6} | 1 |")
                else:
                    md.append(f"| {r.name} | {r.unit} | {getattr(r, 'pc_' + m)} | {fmt_r(getattr(r, 'r_cpu_' + m))} | "
                              f"{fmt_r(getattr(r, 'r_gpu_' + m))} | {r.n6} | {fmt_r(r.r_n6)} |")
            md.append("")
            md.append("— ：PC-GPU 欄不放 VIGIL（模型在 CPU 上跑）。")
            md.append("")
        dl = L[(L.dataset == ds) & (L.platform == "pc") & (L["mode"] == "cold")].set_index("item")
        md += [f"偵測器分段（{DSN[ds]}，冷快取，中位數 µs）："
               f"CPU 前處理 {dl.loc['det_cpu_pre', 'median']:.0f}、推論 {dl.loc['det_cpu_run', 'median']:,.0f}、後處理 {dl.loc['det_cpu_post', 'median']:.0f}；"
               f"GPU 快狀態 前處理 {dl.loc['det_cuda_pre', 'median']:.0f}、推論（含上傳下載）{dl.loc['det_cuda_run', 'median']:,.0f}、後處理 {dl.loc['det_cuda_post', 'median']:.0f}；"
               f"慢狀態推論 {dl.loc['det_cuda_slow_run', 'median']:,.0f}。", ""]
    md += ["## 主表操作點：每幀閘門成本 ÷ D（括號內：每幀總時間 ÷ D）", "",
           "n6cost.trace 不改，單位成本換成各平台的（冷快取）。N6 欄和論文主表的閘門時間逐列相同"
           f"（最大差 {G.check_n6_vs_paper_us.abs().max():.2e} µs）。VIGIL 用 N6 主表的每幀閘門時間反推「閘門有判斷的幀比例」再換成 PC 的單位成本。", ""]
    for (ds, ref, kind, tgt), g in G.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        md += [f"### {DSN[ds]}，{_tgt(ref, kind, tgt)}", "", "| 方法 | 呼叫率 | F1 | PC-CPU | PC-GPU（快） | N6 | PC-GPU（慢） |", "|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            cells = [f"{fmt_r(getattr(r, f'gate_over_D_{p}_cold'))}（{getattr(r, f'total_over_D_{p}_cold'):.3f}）"
                     if np.isfinite(getattr(r, f'gate_over_D_{p}_cold', np.nan)) else "—" for p in ("pc_cpu", "pc_gpu", "n6", "pc_gpu_slow")]
            md.append(f"| {MNAME.get(r.method, r.method)} | {r.call_rate:.3f} | {r.f1:.3f} | " + " | ".join(cells) + " |")
        md.append("")
    md += prop2_md(S, SS)
    (out_dir(cfg) / "PC_COST.md").write_text("\n".join(md) + "\n", encoding="utf-8")


PNAME = {"n6": "N6", "pc_cpu": "PC-CPU", "pc_gpu": "PC-GPU（快）", "pc_gpu_slow": "PC-GPU（慢，參考）"}


def prop2_md(S, SS) -> list:
    md = ["## 命題 2 的篩選（F1 ≥ 0.95 的 7 組目標）", "",
          "上限 ÷ D = fixed 在該目標的呼叫率 − 1/30。任何閘門的呼叫率 ≥ 1/30（最長不呼叫 29 幀），"
          "所以每幀閘門成本 ÷ D 超過上限的閘門，每幀總時間一定高於 fixed。"
          f"所有組的呼叫率都 ≥ 1/30：{'是' if S.call_rate_ge_1_over_R.all() else '否'}"
          f"（最低 {S.calls_per_frame.min():.4f}）；fixed 的閘門成本 ÷ D 最大 {S.fixed_gate_over_D.abs().max():.1e}。", "",
          "| 平台 | 閘門 | 組數 | 被排除 | 贏過 fixed | 被排除又贏過 fixed |", "|---|---|---|---|---|---|"]
    for r in SS.itertuples():
        md.append(f"| {PNAME[r.platform]} | {MNAME.get(r.method, r.method)} | {r.groups} | {r.excluded} | {r.beats_fixed} | {r.excluded_and_beats} |")
    md += ["", "每組的上限、每幀閘門 ÷ D、每幀總時間 ÷ fixed 見 `prop2_screen.csv`。", ""]
    return md


def _tgt(ref, kind, tgt):
    if ref == "det":
        return f"偵測器參考 F1 ≥ {tgt:.2f}"
    return f"人工標註參考，F1 ≥ 每幀都跑 − {tgt:.2f}"


def _ghz_range(meta):
    v = [float(m[k]) for m in meta.values() if isinstance(m, dict) and "ghz_start" in m for k in ("ghz_start", "ghz_end")]
    return f"{min(v):.2f}–{max(v):.2f}" if v else "?"


def _simd_count(env):
    for l in env["simd_check"].splitlines():
        if l.startswith("packed SIMD 運算指令"):
            return l.split("：")[-1]
    return "?"


def _ort(meta, prov):
    for k, m in meta.items():
        if k.startswith(f"onnx_det_{prov}_"):
            return m.get("onnxruntime", "?")
    return "?"


def _nodes(meta):
    out = []
    for k, m in meta.items():
        if k.startswith("onnx_") and "_cold" in k:
            out.append(f"{k[5:].split('_cold')[0]}：{m.get('node_providers')}")
    return "；".join(dict.fromkeys(out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["prep", "gates", "onnx", "measure", "measure_onnx", "measure_cuda", "summary", "all"])
    ap.add_argument("--tag", default="_run3", help="measure_cuda 的檔名標記")
    ap.add_argument("--reps", type=int, default=5, help="measure_cuda 的重複次數")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd in ("prep", "all"):
        cmd_prep(cfg)
    if a.cmd == "gates":
        cmd_gates(cfg)
    if a.cmd == "onnx":
        cmd_onnx(cfg)
    if a.cmd in ("measure", "all"):
        cmd_measure(cfg)
    if a.cmd == "measure_onnx":
        cmd_measure(cfg, ("onnx",))
    if a.cmd == "measure_cuda":
        cmd_measure(cfg, ("cuda",), cuda_tag=a.tag, cuda_reps=a.reps)
    if a.cmd in ("summary", "all"):
        cmd_summary(cfg)


if __name__ == "__main__":
    main()
