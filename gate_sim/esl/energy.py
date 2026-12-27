"""能量常數與每幀能量（計畫書 4.6.3、4.6.4；2026-12-22／12-27 使用者定案）。

主表各目標的能量 = 實測常數 + 成本模型（n6cost 的分項時間），板上實測點（E7）只當驗證，和時間的做法一樣：
  每幀能量（整板）     = P_底線 ÷ 幀率 + Σ 閘門項 (功率差 × 時間) + 呼叫次數 × E_偵測
  每幀能量（扣掉底線） = Σ 閘門項 (功率差 × 時間) + 呼叫次數 × E_偵測

常數的來源（都是板上實測、已乘電流校正係數 k = 1.094、5 V 等效）：
  P_底線、幀率、E_偵測   results/n6/E5_E7/<run>_e6.json、<run>_seg.csv（每個資料集自己量；E6 = fixed 掃呼叫比例的擬合斜率；
                         幀率 = 底線量測用的片段 0：AMI 25 fps、300-VW 29.97 fps）
  閘門功率差             results/n6/gateloop/gl_vw300_run2_summary.json（只在 300-VW 量，兩個資料集共用；2026-12-22 定）
  VIGIL 兩項             results/n6/gateloop/vgl_vw300_run1_summary.json 的 model_items[ds]["subtract"]
                         （扣除法，2026-12-27 使用者定；論文只放每次總能量 = 兩項 × E2 時間的合計）
不確定度：
  Type A（重複量測）：P_底線用 4 段底線的標準差（含漂移，保守）；E_偵測用擬合斜率的標準誤；
                      閘門功率差用 3 輪的標準差 ÷ √3。各項獨立，線性傳遞到每幀能量。
  Type B：分流電阻 ±1%（2026-12-22 定），所有功率、能量同乘一個因子，另外寫明，不併進 Type A。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from . import n6cost
from . import power as pw

N6 = PROJECT_ROOT / "results" / "n6"
E57 = N6 / "E5_E7"
RUNS = {"vw300": "e57_vw300_run1", "ami": "e57d_ami_run1"}
GL_SUMMARY = N6 / "gateloop" / "gl_vw300_run2_summary.json"
VGL_SUMMARY = N6 / "gateloop" / "vgl_vw300_run1_summary.json"
VIGIL_SPLIT = "subtract"
TYPE_B_REL = 0.01
ITEMS = ("census_verify", "census_select", "diff16", "statues", "kalman", "orb_track", "vigil_down", "vigil_gate")


def available(ds: str) -> bool:
    return (E57 / f"{RUNS[ds]}_e6.json").exists() and (E57 / f"{RUNS[ds]}_seg.csv").exists() and GL_SUMMARY.exists() and VGL_SUMMARY.exists()


def _rel(p: Path) -> str:
    return p.relative_to(PROJECT_ROOT).as_posix()


@lru_cache(maxsize=None)
def constants(ds: str) -> dict:
    run = RUNS[ds]
    e6p, segp = E57 / f"{run}_e6.json", E57 / f"{run}_seg.csv"
    e6 = json.loads(e6p.read_text(encoding="utf-8"))
    seg = pd.read_csv(segp)
    # 底線（E5，hold kind 3）照片段 0 的幀率搬影格；整板每幀能量的 P_底線 ÷ 幀率 用同一個幀率（300-VW 片段 1 是 30 fps，差 0.1%）
    fps = sorted(set(np.round(seg[seg["clip"] == 0].fps.to_numpy(float), 6)))
    assert len(fps) == 1, (ds, fps)
    base = np.array([b["P_W"] for b in e6["baselines"]], float)
    gl = json.loads(GL_SUMMARY.read_text(encoding="utf-8"))
    dP, dP_se = {}, {}
    for g in gl["gates"]:
        if g["gate"] == "cold_prep":
            continue
        dP[g["item"]] = g["dP_mW"] / 1e3
        dP_se[g["item"]] = g["dP_sd_mW"] / 1e3 / np.sqrt(g["n_rounds"])
    vg = json.loads(VGL_SUMMARY.read_text(encoding="utf-8"))
    mi = vg["model_items"][ds][VIGIL_SPLIT]
    nr = int(vg["n_segments"])
    for it in ("vigil_down", "vigil_gate"):
        dP[it] = mi[it]["dP_mW"] / 1e3
        dP_se[it] = mi[it]["E_sd_uJ"] / mi[it]["unit_us"] / np.sqrt(nr)       # E 的輪次間 SD（µJ）÷ 時間（µs）= dP 的 SD（W）
    U = n6cost.unit_costs(ds)
    assert abs(mi["vigil_down"]["unit_us"] - U["vigil_down"]) < 1e-6 and abs(mi["vigil_gate"]["unit_us"] - U["vigil_gate"]) < 1e-6
    fit = e6["e6_fit_fixed_all"]
    return dict(dataset=ds, run=run, fps=float(fps[0]), P_base_W=float(base.mean()), P_base_sd_W=float(base.std(ddof=1)), n_baselines=len(base),
                baseline_drift_rel=float(e6["baseline_drift_rel"]), E_det_J=float(e6["E_det_J"]), E_det_se_J=float(fit["slope_se"]),
                E_det_ci95_J=[float(x) for x in fit["slope_ci95"]], E_det_r2=float(fit["r2"]), E_det_check_npu_J=float(e6["E_det_check_npu_phase_J"]),
                det_unit_us=float(U["det"]), dP_W=dP, dP_se_W=dP_se, vigil_split=VIGIL_SPLIT, type_b_rel=TYPE_B_REL,
                sources=dict(e6=_rel(e6p), seg=_rel(segp), gates=_rel(GL_SUMMARY), vigil=_rel(VGL_SUMMARY)))


def item_times(comp_us: dict) -> dict:
    """n6cost 分項時間 → 長迴圈項目的時間（µs）。"""
    t = {}
    for comp, item in pw.COMP_ITEM.items():
        x = float(comp_us.get(comp, 0.0))
        if x:
            t[item] = t.get(item, 0.0) + x
    return t


def frame_energy(comp_us: dict, T: float, ds: str) -> dict:
    """每幀能量（mJ）兩欄與 Type A 標準差。comp_us = n6cost.summarize() 的分項總時間（可以是多支影片加總），T = 總幀數。"""
    C = constants(ds)
    e = pw.frame_energy(comp_us, T, C["dP_W"], C["E_det_J"], C["det_unit_us"], C["P_base_W"], C["fps"])
    t = item_times(comp_us)
    var_g = sum((C["dP_se_W"][k] * v * 1e-6 / T) ** 2 for k, v in t.items())
    var_d = (e["calls_per_frame"] * C["E_det_se_J"]) ** 2
    var_b = (C["P_base_sd_W"] / C["fps"]) ** 2
    return dict(whole_mJ=e["whole_J"] * 1e3, above_mJ=e["above_J"] * 1e3, gate_mJ=e["gate_J"] * 1e3, det_mJ=e["det_J"] * 1e3,
                calls_per_frame=e["calls_per_frame"], whole_sdA_mJ=float(np.sqrt(var_g + var_d + var_b)) * 1e3,
                above_sdA_mJ=float(np.sqrt(var_g + var_d)) * 1e3, base_mJ=C["P_base_W"] / C["fps"] * 1e3)


def vigil_comp(ds: str, ms: float, det_ms: float) -> dict:
    """VIGIL 的每幀分項時間（µs）：縮圖每幀都做（n6cost.trace），閘門 = 閘門總時間 − 縮圖。"""
    U = n6cost.unit_costs(ds)
    gate = (ms - det_ms) * 1e3 - U["vigil_down"]
    assert gate > -1e-6, (ds, ms, det_ms)
    return {"det": det_ms * 1e3, "vigil_down": U["vigil_down"], "vigil_gate": max(gate, 0.0)}


def unit_energy(ds: str) -> dict:
    """表 III 的「每次能量」（µJ）：偵測器 = E6；閘門 = 功率差 × 這個資料集的 E2 時間；VIGIL = 兩項合計。"""
    C, U = constants(ds), n6cost.unit_costs(ds)
    d = C["dP_W"]
    out = {"det": C["E_det_J"] * 1e6,
           "census_ver": {K: d["census_verify"] * U["census_ver"][K] for K in (8, 12, 20, 32)},
           "census_sel": {K: d["census_select"] * U["census_sel"][K] for K in (8, 12, 20, 32)},
           "diff": d["diff16"] * U["diff"], "statues": d["statues"] * U["statues"], "kalman": d["kalman"] * U["kalman"],
           "orb_track": d["orb_track"] * U["orb_track"], "orb_key": d["orb_track"] * U["orb_key"],
           "vigil": d["vigil_down"] * U["vigil_down"] + d["vigil_gate"] * U["vigil_gate"],
           "vigil_us": U["vigil_down"] + U["vigil_gate"]}
    return out


def constants_json(path: Path, datasets=("ami", "vw300")):
    out = {}
    for ds in datasets:
        if available(ds):
            c = dict(constants(ds))
            c["unit_energy_uJ"] = {k: ({str(K): x for K, x in v.items()} if isinstance(v, dict) else v) for k, v in unit_energy(ds).items()}
            out[ds] = c
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
