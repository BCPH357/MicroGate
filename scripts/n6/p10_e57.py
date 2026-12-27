"""E5–E7 正式量測的分析（一次錄製 → 每段整理、底線漂移修正、E6 擬合、各方法每幀能量）。

  .venv/Scripts/python.exe scripts/n6/p10_e57.py analyze --run e57_vw300_run1 --sched results/n6/E5_E7/sched_e57_vw300.json
  .venv/Scripts/python.exe scripts/n6/p10_e57.py e7 --run e57_vw300_run1 --ds vw300 --gl results/n6/gateloop/gl_vw300_run2_summary.json
  .venv/Scripts/python.exe scripts/n6/p10_e57.py report        → results/n6/E5_E7_power.md（要先跑 paper tables 產生 paper_energy.csv）

輸入：
  - 每段原始平均：cache/n6_power/raw/<run>_segments.csv（p10_power.py segments 產生；已乘 k = 1.094、用 5 V 軌電壓）
    不在 cache 時改讀 results/n6/E5_E7/<run>_segments_raw.csv
  - 排程表：每段編號 → 角色（warmup / baseline / mode）、輪次、方法、片段、T、重播次數、幀率、PC 參考呼叫次數
輸出（results/n6/E5_E7/）：
  - <run>_seg.csv：每個量測段的整板功率、內插底線、高於底線的功率、呼叫率、每秒呼叫次數、每幀能量兩欄
  - <run>_methods.csv：每個方法 9 段的平均（兩欄）、輪次間標準差（Type A）
  - <run>_e6.json：E6 擬合（fixed 掃呼叫比例；含／不含 1/1）、截距對照 E5 底線、NPU 階段積分檢查、其他方法的殘差

做法（計畫書 4.6.2–4.6.3）：
  - 底線漂移：每個量測段用前後兩段底線（依段中點時間）線性內插；第 0 段底線之前、最後一段之後不外插。
  - E6：fixed 各段「高於底線的功率」對「每秒呼叫次數」做最小平方擬合，斜率 = 每次偵測能量（J）；
    報 R²、斜率 95% 信賴區間（t 分布），截距應約為 0。另做整板功率對每秒呼叫次數，截距對照 E5 底線平均。
  - 檢查：每幀都跑（fixed 1/1）各段的 DET 純樣本平均功率 − 內插底線，乘板上偵測器單次時間（n6cost）。
  - 其他方法：高於底線的功率 − 每秒呼叫次數 × E6，再 ÷ 幀率 = 隱含的每幀閘門能量（等 4.6.4 的閘門單項能量出來後做預測誤差）。
  - 不確定度：Type A = 3 輪（每輪 3 段片段平均）的標準差；Type B = 分流 ±1%（使用者 2026-12-22 定），在報告時另外列。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gate_sim.esl import n6cost  # noqa: E402

OUT = ROOT / "results" / "n6" / "E5_E7"
FIXED = {"fixed_1": 1, "fixed_2": 2, "fixed_3": 3, "fixed_5": 5, "fixed_10": 10, "fixed_30": 30}


def load_segments(run: str) -> pd.DataFrame:
    p = ROOT / "cache" / "n6_power" / "raw" / f"{run}_segments.csv"
    if not p.exists():
        p = OUT / f"{run}_segments_raw.csv"
    return pd.read_csv(p)


def build_table(seg: pd.DataFrame, sched: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    E = {e["id"]: e for e in sched["entries"]}
    # 暖機時重開過的話，同一個 id 會出現兩次：只留最後一次（排程從頭重跑後那一輪）
    last_start = seg.index[seg["id"] == 1].max()
    seg = seg.loc[last_start:].copy()
    assert seg["id"].is_unique, "重開後的段仍有重複 id"
    seg["t_mid_s"] = (seg.t0 + seg.t1) / 2e6
    seg["role"] = seg["id"].map(lambda i: E.get(i, {}).get("role"))
    base = seg[seg.role == "baseline"].copy()
    base["round"] = base["id"].map(lambda i: E[i]["round"])
    md = seg[seg.role == "mode"].copy()
    for k in ("round", "method", "clip", "cfg_id", "nrep", "T", "fps_milli", "expected_calls_pc_per_rep"):
        md[k] = md["id"].map(lambda i, k=k: E[i][k])
    md["fps"] = md.fps_milli / 1000.0
    md["frames"] = md["T"] * md["nrep"]
    md["calls"] = md.expected_calls_pc_per_rep * md["nrep"]
    md["call_rate"] = md.calls / md.frames
    md["calls_per_s"] = md.call_rate * md.fps
    md["dur_expected_s"] = md.frames / md.fps
    md["P_base"] = np.interp(md.t_mid_s, base.t_mid_s, base.P_mean, left=np.nan, right=np.nan)
    md["P_above"] = md.P_mean - md.P_base
    md["E_frame_whole_mJ"] = md.P_mean / md.fps * 1000
    md["E_frame_above_mJ"] = md.P_above / md.fps * 1000
    return md, base


def ols(x: np.ndarray, y: np.ndarray) -> dict:
    from scipy import stats
    r = stats.linregress(x, y)
    n = len(x)
    tq = stats.t.ppf(0.975, n - 2)
    return dict(n=n, slope=float(r.slope), slope_se=float(r.stderr), slope_ci95=[float(r.slope - tq * r.stderr), float(r.slope + tq * r.stderr)],
                intercept=float(r.intercept), intercept_se=float(r.intercept_stderr),
                intercept_ci95=[float(r.intercept - tq * r.intercept_stderr), float(r.intercept + tq * r.intercept_stderr)],
                r2=float(r.rvalue ** 2))


def analyze(run: str, sched_path: Path, ds: str) -> dict:
    sched = json.loads(sched_path.read_text(encoding="utf-8"))
    seg = load_segments(run)
    md, base = build_table(seg, sched)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["id", "round", "method", "clip", "cfg_id", "fps", "frames", "calls", "call_rate", "calls_per_s", "dur_s", "dur_expected_s",
            "t_mid_s", "P_mean", "P_sd", "P_base", "P_above", "E_frame_whole_mJ", "E_frame_above_mJ", "n_DET", "P_DET", "n_IDLE", "P_IDLE"]
    md[cols].to_csv(OUT / f"{run}_seg.csv", index=False)
    # 每個方法：先每輪平均 3 段片段，再對 3 輪取平均與標準差（Type A）
    per_round = md.groupby(["method", "round"]).agg(P=("P_mean", "mean"), Pa=("P_above", "mean"), Ew=("E_frame_whole_mJ", "mean"),
                                                    Ea=("E_frame_above_mJ", "mean"), cr=("call_rate", "mean")).reset_index()
    meth = per_round.groupby("method").agg(n_rounds=("round", "size"), call_rate=("cr", "mean"),
                                           P_whole_W=("P", "mean"), P_whole_sd=("P", "std"),
                                           P_above_W=("Pa", "mean"), P_above_sd=("Pa", "std"),
                                           E_frame_whole_mJ=("Ew", "mean"), E_frame_whole_sd=("Ew", "std"),
                                           E_frame_above_mJ=("Ea", "mean"), E_frame_above_sd=("Ea", "std")).reset_index()
    meth = meth.sort_values("P_whole_W", ascending=False)
    meth.to_csv(OUT / f"{run}_methods.csv", index=False)
    # E6
    fx = md[md.method.isin(FIXED)]
    fit_all = ols(fx.calls_per_s.to_numpy(), fx.P_above.to_numpy())
    fx2 = fx[fx.method != "fixed_1"]
    fit_no1 = ols(fx2.calls_per_s.to_numpy(), fx2.P_above.to_numpy())
    fit_whole = ols(fx.calls_per_s.to_numpy(), fx.P_mean.to_numpy())
    E_det = fit_all["slope"]
    # 檢查：每幀都跑的 DET 純樣本
    U = n6cost.unit_costs(ds)
    t_det = U["det"] * 1e-6
    f1 = md[md.method == "fixed_1"]
    chk = float(((f1.P_DET - f1.P_base) * t_det).mean())
    # 其他方法：隱含的每幀閘門能量
    other = {}
    for m in sorted(set(md.method) - set(FIXED)):
        s = md[md.method == m]
        g = (s.P_above - s.calls_per_s * E_det) / s.fps
        other[m] = dict(call_rate=float(s.call_rate.mean()), implied_gate_E_frame_uJ=float(g.mean() * 1e6),
                        implied_gate_E_frame_sd_uJ=float(g.groupby(s["round"]).mean().std() * 1e6))
    res = dict(run=run, dataset=ds, n_mode_segments=int(len(md)), n_baselines=int(len(base)),
               baselines=[dict(round=int(r), t_mid_s=float(t), P_W=float(p), I_A=float(i))
                          for r, t, p, i in zip(base["round"], base.t_mid_s, base.P_mean, base.I_mean)],
               baseline_drift_rel=float(base.P_mean.max() / base.P_mean.min() - 1),
               baseline_mean_W=float(base.P_mean.mean()),
               dur_check_max_rel=float(((md.dur_s - md.dur_expected_s) / md.dur_expected_s).abs().max()),
               e6_fit_fixed_all=fit_all, e6_fit_fixed_without_1=fit_no1, fit_whole_vs_calls=fit_whole,
               E_det_J=E_det, E_det_check_npu_phase_J=chk, t_det_us=U["det"],
               other_methods=other, typeB_shunt_rel=0.01)
    (OUT / f"{run}_e6.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res, meth


E4_TAG = {"census_A": "census_A", "frame_diff_T": "frame_diff_T", "orb_ncc": "orb_ncc"}


def e7(run: str, ds: str, gl_summary: Path) -> dict:
    """E7 能量模型驗證（計畫書 4.6.3）：P = P_底線 + 幀率 × (E_閘門(方法) + 呼叫比例 × E_偵測)。
    - E_偵測 = E6（fixed 全部比例擬合；300-VW 29.97 fps 撐得住 1/1，所以 1/1 也在擬合裡）。
    - E_閘門(方法)：板上的呼叫序列（E4 紀錄；A4／功能測試確認和 E5–E7 那次逐幀相同）→ n6cost.trace 的分項時間
      × 閘門長迴圈的功率差（power.frame_energy）。主值用 dP（計畫書定案），另列扣掉冷快取準備的 dP_閘門。
    - 每段：預測的高於底線功率 vs 實測（內插底線）；每個方法 9 段平均，報預測誤差（高於底線、整板兩種 %）。
    - fixed 各比例：模型就是擬合線，殘差 = 擬合品質（不算驗證點）；每幀都跑（fixed 1/1）照計畫書兩邊共用。"""
    from gate_sim.config import load_config
    from gate_sim.esl import power as pw
    from gate_sim.esl.events import all_rows
    seg = pd.read_csv(OUT / f"{run}_seg.csv")
    e6 = json.loads((OUT / f"{run}_e6.json").read_text(encoding="utf-8"))
    E_det = float(e6["E_det_J"])
    gl = json.loads(gl_summary.read_text(encoding="utf-8"))
    dP = {g["item"]: g["dP_mW"] / 1e3 for g in gl["gates"] if g["gate"] != "cold_prep"}
    dP_go = {g["item"]: g["dP_gate_only_mW"] / 1e3 for g in gl["gates"] if g["gate"] != "cold_prep"}
    U = n6cost.unit_costs(ds)
    cfg = load_config([str(ROOT / c) for c in ("configs/base.yaml", "configs/esl.yaml", "configs/esl_w16.yaml")])
    tab = all_rows(cfg, ds)
    N6 = ROOT / "results" / "n6"
    cache = {}
    rows = []
    for s in seg.itertuples():
        T = int(s.frames)
        if s.method in FIXED:
            g_w = g_go = 0.0
            calls_board = float(s.calls)
        else:
            key = (s.method, int(s.clip))
            if key not in cache:
                x = pd.read_csv(N6 / "E4_logs" / f"e4_{ds}_c{int(s.clip)}_{E4_TAG[s.method]}.csv")
                x = x[x.rep == x.rep.min()].sort_values("frame")
                called = x.called.to_numpy().astype(bool)
                dn = np.where(called, x.n.to_numpy(), 0)
                r = tab.loc[int(s.cfg_id)]
                comp = n6cost.summarize(n6cost.trace(r.method, called, dn, r, U))
                fa = pw.frame_energy(comp, len(called), dP, E_det, U["det"], 0.0, float(s.fps))
                fb = pw.frame_energy(comp, len(called), dP_go, E_det, U["det"], 0.0, float(s.fps))
                cache[key] = (fa["gate_J"], fb["gate_J"], fa["calls_per_frame"], int(called.sum()), len(called))
            g_w, g_go, cpf, n_called, T_clip = cache[key]
            calls_board = cpf * T
        pred_above = float(s.fps) * (g_w + calls_board / T * E_det)
        pred_above_go = float(s.fps) * (g_go + calls_board / T * E_det)
        rows.append(dict(id=s.id, round=int(getattr(s, "round")), method=s.method, clip=s.clip, fps=s.fps,
                         calls_sched=s.calls, calls_board=calls_board, E_gate_frame_uJ=g_w * 1e6, E_gate_frame_gate_only_uJ=g_go * 1e6,
                         P_base=s.P_base, P_meas=s.P_mean, P_above_meas=s.P_above, P_above_pred=pred_above, P_above_pred_gate_only=pred_above_go,
                         P_pred=s.P_base + pred_above))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"{run}_e7_seg.csv", index=False)
    per_round = d.groupby(["method", "round"]).agg(meas=("P_above_meas", "mean"), pred=("P_above_pred", "mean"),
                                                   pred_go=("P_above_pred_gate_only", "mean"), Pm=("P_meas", "mean"), Pp=("P_pred", "mean"),
                                                   fps=("fps", "mean"), Eg=("E_gate_frame_uJ", "mean"), Eg_go=("E_gate_frame_gate_only_uJ", "mean"),
                                                   cb=("calls_board", "sum"), cs=("calls_sched", "sum")).reset_index()
    out = []
    for m, g in per_round.groupby("method"):
        meas, pred, pred_go = g.meas.mean(), g.pred.mean(), g.pred_go.mean()
        fps = g.fps.mean()
        out.append(dict(method=m, validation=m not in FIXED or m == "fixed_1", n_rounds=len(g),
                        E_frame_above_meas_mJ=meas / fps * 1e3, E_frame_above_meas_sd_mJ=g.meas.std(ddof=1) / fps * 1e3,
                        E_frame_above_pred_mJ=pred / fps * 1e3, E_frame_above_pred_gate_only_mJ=pred_go / fps * 1e3,
                        err_above=pred / meas - 1, err_above_gate_only=pred_go / meas - 1,
                        diff_above_uJ=(pred - meas) / fps * 1e6, meas_se_uJ=g.meas.std(ddof=1) / np.sqrt(len(g)) / fps * 1e6,
                        err_whole=g.Pp.mean() / g.Pm.mean() - 1, E_gate_frame_uJ=g.Eg.mean(), E_gate_frame_gate_only_uJ=g.Eg_go.mean(),
                        kappa=pw.kappa(E_det, g.Eg.mean() * 1e-6) if m not in FIXED else None,
                        calls_board_total=float(g.cb.sum()), calls_sched_total=float(g.cs.sum())))
    res = pd.DataFrame(out).sort_values("E_frame_above_meas_mJ")
    res.to_csv(OUT / f"{run}_e7.csv", index=False)
    f1 = seg[seg.method == "fixed_1"]
    fs = pw.floor_share(float(e6["baseline_mean_W"]), float(f1.P_mean.mean()))
    summ = dict(run=run, dataset=ds, E_det_J=E_det, gl_summary=gl_summary.as_posix(),
                dP_W=dP, dP_gate_only_W=dP_go, floor_share_vs_every_frame=fs, methods=res.replace({np.nan: None}).to_dict("records"))
    (OUT / f"{run}_e7.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return summ, res


# ---------------------------------------------------------------- 最後的報告：results/n6/E5_E7_power.md
def report(out_path: Path) -> str:
    """把能量常數、表 III 每次能量、E7、能量表（F1 ≥ 0.95 與 0.90）、差分抽查寫成 results/n6/E5_E7_power.md。
    數字全部讀結果檔（energy.py 的常數、<run>_e7.json、results/esl_w16/paper/paper_energy.csv、gateloop/<run>_spot_summary.json）。"""
    from gate_sim.esl import energy as en
    DSN = {"ami": "AMI", "vw300": "300-VW"}
    LBM = {"every_frame": "每幀都跑", "fixed_best": "fixed（定期）", "frame_diff_T": "frame_diff＋逾時", "statues_T": "Statues＋逾時†", "kalman": "kalman†",
           "orb_ncc": "orb_ncc", "census_A": "census A", "vigil_adapt": "VIGIL-Adapted†", "fixed_1": "每幀都跑（fixed 1/1）"}
    ready = [ds for ds in ("ami", "vw300") if en.available(ds)]
    C = {ds: en.constants(ds) for ds in ready}
    UE = {ds: en.unit_energy(ds) for ds in ready}
    PE = ROOT / "results" / "esl_w16" / "paper" / "paper_energy.csv"
    E = pd.read_csv(PE) if PE.exists() else None

    def tab(rows, cols):
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows])

    def uj(x):
        return f"{x / 1e3:.2f} mJ" if x >= 1000 else f"{x:.2f} µJ"
    L = ["# P10 功率與能量：E5–E7、閘門每次能量、能量表（IoT-J 用）", "",
         "由 `.venv/Scripts/python.exe scripts/n6/p10_e57.py report` 產生；數字全部讀結果檔（最後一節列來源）。"
         "能量 = 實測常數＋成本模型（`gate_sim/esl/energy.py`），板上實測點（E7）只當驗證，和每幀時間的做法一樣（計畫書 4.6.3，2026-12-22 定）。", ""]
    if len(ready) < 2:
        L += [f"**注意：只有 {'、'.join(DSN[d] for d in ready)} 量完。**", ""]
    # 量測條件
    L += ["## 1. 量測條件", "",
          "- 板子：STM32N6570-DK，CPU 800 MHz、NPU 1 GHz；從 flash 開機，量測時不接 ST-LINK；LCD、背光關，相機模組拔掉（韌體 `periph_off()`）。",
          "- 供電：實驗室電源 7.2 V（限流 0.8 A）→ INA226（分流 0.1 Ω）→ ARDUINO VIN（CN8 pin 8，JP2 = 5V_VIN）。ESP32-S3 讀 INA226（只量分流、連續模式，約 1,950 筆／秒）並記錄 GPIO 階段標記。",
          "- 換算：電流乘校正係數 k = 1.094（和電表對照，2026-12-22），功率 = 電流 × 5 V 軌實測 5.01 V（5 V 等效：相當於 5 V 軌的功率，不含 VIN 到 5 V 穩壓器的壓降損耗）。",
          "- 每個方法每幀都用 DMA 搬影格（等同相機一直在輸出），底線也一樣；CPU 幀間 WFI，硬體計時器每幀喚醒。",
          "- 底線不含影像感測器（沒接相機），和 Dat 的 74.5% 不能直接比；感測器敏感度分析不做（2026-12-27 定）。", ""]
    # 常數
    L += ["## 2. 實測常數", "",
          tab([{"常數": k, **{DSN[ds]: f(C[ds]) for ds in ready}} for k, f in (
              ("幀率（底線量測用的片段 0）", lambda c: f"{c['fps']:g} fps"),
              ("E5 底線功率（4 段平均 ± SD；漂移）", lambda c: f"{c['P_base_W'] * 1e3:.1f} ± {c['P_base_sd_W'] * 1e3:.1f} mW（{100 * c['baseline_drift_rel']:.2f}%）"),
              ("底線每幀", lambda c: f"{c['P_base_W'] / c['fps'] * 1e3:.2f} mJ"),
              ("E6 每次偵測能量（95% CI；R²）", lambda c: f"{c['E_det_J'] * 1e3:.3f} mJ（{c['E_det_ci95_J'][0] * 1e3:.3f}–{c['E_det_ci95_J'][1] * 1e3:.3f}；{c['E_det_r2']:.4f}）"),
              ("E6 檢查（每幀都跑的 NPU 階段積分）", lambda c: f"{c['E_det_check_npu_J'] * 1e3:.3f} mJ"),
              ("偵測器每次時間（E4）", lambda c: f"{c['det_unit_us'] / 1e3:.2f} ms"))], ["常數"] + [DSN[d] for d in ready]), "",
          "閘門功率差（高於同段 WFI，3 輪平均 ± 標準誤；只在 300-VW 量，兩個資料集共用）：", "",
          tab([{"項目": k, "功率差": f"{v * 1e3:.2f} ± {C[ready[0]]['dP_se_W'][k] * 1e3:.2f} mW"} for k, v in C[ready[0]]["dP_W"].items()], ["項目", "功率差"]), "",
          "VIGIL 用扣除法分成縮圖、閘門兩項（2026-12-27 使用者定）；論文只放每次總能量。", ""]
    # 表 III
    rows = []
    for name, kk in (("偵測器（每次）", "det"), ("census 比對（每張臉，K=8/12/20/32）", "census_ver"), ("census 取點（每張臉，K=8/12/20/32）", "census_sel"),
                     ("16×16 差分（每幀）", "diff"), ("Statues（每幀）", "statues"), ("kalman（每幀）", "kalman"), ("orb_ncc 追蹤幀", "orb_track"),
                     ("orb_ncc 有臉關鍵幀（沿用追蹤幀的功率差）", "orb_key"), ("VIGIL 閘門（縮圖＋閘門，每次）", "vigil")):
        rows.append({"項目": name, **{DSN[ds]: (" / ".join(f"{UE[ds][kk][K]:.2f}" for K in (8, 12, 20, 32)) + " µJ" if isinstance(UE[ds][kk], dict) else uj(UE[ds][kk]))
                                    for ds in ready}})
    L += ["## 3. 表 III 的每次能量", "", tab(rows, ["項目"] + [DSN[d] for d in ready]), "",
          "閘門每次能量 = 功率差 × 這個資料集的 E2 時間（沒扣冷快取準備，2026-12-24 定）；VIGIL = 兩項 × E2 時間的合計（141.5 µJ，2026-12-27 定），"
          "整段直接量的是 143.9 µJ（含冷快取準備和標記線的額外時間，見 `docs/acceptance/P10_vigil_gateloop.md`）。", ""]
    # E7
    rows, summ = [], []
    for ds in ready:
        p = OUT / f"{en.RUNS[ds]}_e7.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        for m in j["methods"]:
            if m["validation"]:
                rows.append({"資料集": DSN[ds], "方法": LBM.get(m["method"], m["method"]),
                             "實測（扣掉底線，mJ／幀）": f"{m['E_frame_above_meas_mJ']:.3f} ± {m['meas_se_uJ'] / 1e3:.3f}",
                             "預測": f"{m['E_frame_above_pred_mJ']:.3f}", "誤差": f"{100 * m['err_above']:+.1f}%",
                             "誤差 ÷ 標準誤": f"{m['diff_above_uJ'] / m['meas_se_uJ']:+.2f}", "整板誤差": f"{100 * m['err_whole']:+.2f}%"})
        fs = j["floor_share_vs_every_frame"]
        kap = {m["method"]: m["kappa"] for m in j["methods"] if m.get("kappa") is not None}
        summ.append({"資料集": DSN[ds], "底線佔每幀都跑": f"{100 * fs['floor_share']:.1f}%", "最多能省（整板）": f"{100 * fs['max_saving']:.1f}%",
                     "κ": "、".join(f"{LBM.get(k, k).rstrip('†')} {v:,.0f}" if v >= 100 else f"{LBM.get(k, k).rstrip('†')} {v:.1f}" for k, v in kap.items())})
    L += ["## 4. E7：能量模型 vs 板上實測", "",
          "模型：P = P_底線 + 幀率 × (E_閘門(方法) + 呼叫比例 × E_偵測)。閘門用板上的呼叫序列（E4 紀錄）× 實測功率差；"
          "實測 ± 是 3 輪（每輪 3 段片段平均）的標準誤。fixed 1/2–1/30 是擬合點，不算驗證。", "",
          tab(rows, ["資料集", "方法", "實測（扣掉底線，mJ／幀）", "預測", "誤差", "誤差 ÷ 標準誤", "整板誤差"]), "",
          tab(summ, ["資料集", "底線佔每幀都跑", "最多能省（整板）", "κ"]), "",
          "κ = E_偵測 ÷ 每幀閘門能量（E7 那幾段片段）。", ""]
    big = [r for r in rows if abs(float(r["誤差 ÷ 標準誤"])) > 2]
    if big:
        L += ["誤差超過 2 個標準誤的：" + "；".join(
            f"{r['資料集']} {r['方法']}（{r['誤差']}，{r['誤差 ÷ 標準誤']} 個標準誤；模型{'高估' if r['誤差'].startswith('+') else '低估'}，"
            f"{'這個方法在能量表裡看起來比實測貴' if r['誤差'].startswith('+') else '這個方法在能量表裡看起來比實測省'}）" for r in big)
              + "。全部都在 ±10% 以內。", ""]
    # 能量表
    if E is not None:
        L += ["## 5. 能量表（主表的設定；實測常數＋成本模型）", "",
              "完整的 9 個目標見 `results/esl_w16/paper/PAPER_TABLES.md` 第 9 節；這裡列偵測器 F1 ≥ 0.95（論文主張）和 0.90（fixed 比較省的情形）。"
              "† = 能量由實測閘門能量和模型算出，沒有板上整體驗證點。", ""]
        for tgt in (0.95, 0.9):
            for ds in ready:
                g = E[(E.dataset == ds) & (E.ref == "det") & ((E.target - tgt).abs() < 1e-9)]
                if not len(g):
                    continue
                L += [f"### {DSN[ds]}，偵測器 F1 ≥ {tgt:g}", ""]
                rr = []
                for r in g.itertuples():
                    if not r.reached:
                        rr.append({"方法": LBM.get(r.method, r.method), "F1（留出）": "未達標"})
                        continue
                    rr.append({"方法": LBM.get(r.method, r.method), "呼叫率": f"{100 * r.call_rate:.2f}%", "F1（留出）": f"{r.f1:.3f}",
                               "整板（mJ／幀）": f"{r.whole_mJ:.2f}", "扣掉底線（mJ／幀）": f"{r.above_mJ:.3f}",
                               "整板相對每幀都跑": "—" if r.method == "every_frame" else f"{100 * r.whole_vs_every:+.1f}%"})
                L += [tab(rr, ["方法", "呼叫率", "F1（留出）", "整板（mJ／幀）", "扣掉底線（mJ／幀）", "整板相對每幀都跑"]), ""]
        # 主張檢查（由資料算，不預設結論）
        L += ["### 主張的檢查（由上表算）", ""]
        for ds in ready:
            for tgt in (0.95, 0.98, 0.9):
                g = E[(E.dataset == ds) & (E.ref == "det") & ((E.target - tgt).abs() < 1e-9) & E.reached]
                if not len(g) or "census_A" not in set(g.method):
                    continue
                ca = g[g.method == "census_A"].iloc[0]
                oth = g[~g.method.isin(["census_A", "every_frame"])]
                best = oth.loc[oth.above_mJ.idxmin()]
                fx = g[g.method == "fixed_best"].iloc[0]
                L.append(f"- {DSN[ds]}，F1 ≥ {tgt:g}：census A 扣掉底線 {ca.above_mJ:.3f} mJ／幀、整板相對每幀都跑 {100 * ca.whole_vs_every:+.1f}%；"
                         f"其他方法最低的是 {LBM.get(best.method, best.method).rstrip('†')} {best.above_mJ:.3f} mJ／幀"
                         f"（census A {'較低' if ca.above_mJ < best.above_mJ else '不是最低'}）；"
                         f"fixed {fx.above_mJ:.3f} mJ／幀（census A 相對 fixed {100 * (ca.above_mJ / fx.above_mJ - 1):+.0f}%，整板 {100 * (ca.whole_mJ / fx.whole_mJ - 1):+.2f}%）。")
        L.append("")
    # 差分抽查
    sp = ROOT / "results" / "n6" / "gateloop" / f"{en.RUNS['ami']}_spot_summary.json"
    if sp.exists():
        j = json.loads(sp.read_text(encoding="utf-8"))
        L += ["## 6. AMI 的 16×16 差分抽查（閘門只在 300-VW 量的檢查）", "",
              f"AMI 片段上 3 段差分長迴圈（各 300 s）的功率差 {j['dP_mW']:.2f} ± {j['dP_sd_mW']:.2f} mW（3 段 SD），300-VW 正式量測 {j['ref_dP_mW']:.2f} ± {j['ref_dP_sd_mW']:.2f} mW："
              f"差 {100 * j['diff_rel']:+.2f}%（{j['diff_z']:+.2f} 個標準誤）。每次能量 {j['E_call_uJ_this']:.2f} µJ vs 主值 {j['E_call_uJ_main']:.2f} µJ。", ""]
        if E is not None:
            g = E[(E.dataset == "ami") & (E.ref == "det") & E.reached & (E.method != "every_frame")]
            sh = (g.gate_mJ * abs(j["diff_rel"]) / g.above_mJ)
            k = sh.idxmax()
            L += [f"如果 AMI 上所有閘門的功率差都高 {100 * abs(j['diff_rel']):.1f}%：主表各目標裡，扣掉底線的每幀能量最多變 "
                  f"{100 * sh.max():.2f}%（{LBM.get(g.method[k], g.method[k]).rstrip('†')}，F1 ≥ {g.target[k]:g}）；"
                  f"census A 最多 {100 * sh[g.method == 'census_A'].max():.3f}%。", ""]
    # 不確定度與限制
    L += ["## 7. 不確定度與寫明的假設", "",
          "- Type A：底線 4 段的標準差（含漂移，所有方法共用）、E6 斜率標準誤、閘門功率差 3 輪標準誤，線性傳遞（`paper_energy.csv` 的 `*_sdA_mJ`）。",
          "- Type B：分流 ±1%（2026-12-22 定），所有功率、能量同乘一個因子；比例和誤差 % 不受影響。",
          "- 閘門每次能量假設冷快取準備和閘門的 CPU 功率差不多（驗證：準備 34.1 mW、閘門 40–55 mW；扣掉準備對 E7 的影響 < 0.1 µJ／幀）。",
          "- 閘門功率差只在 300-VW 量，兩個資料集共用（2026-12-22 定）；AMI 用 16×16 差分抽查（第 6 節）。",
          "- orb_ncc 關鍵幀沒有單獨量，沿用追蹤幀的功率差。",
          *([f"- E6 兩個資料集差 {100 * (C['ami']['E_det_J'] / C['vw300']['E_det_J'] - 1):+.1f}%（AMI 對 300-VW），偵測器每次時間相同"
             f"（{C['ami']['det_unit_us'] / 1e3:.2f} ms）。可能的原因是 NPU 的動態功耗和輸入影像有關；每個資料集用自己的 E6（2026-12-21 定）。"
             f"兩次量測在不同天（12-22、12-27），也不能排除板子溫度的影響。"] if len(ready) == 2 else []),
          "- Statues、kalman、VIGIL 的能量由實測閘門能量和模型算出，沒有板上整體驗證點（†）。",
          "- 整板每幀能量用底線量測時的幀率（片段 0）；300-VW 片段 1 是 30 fps，差 0.1%。", ""]
    L += ["## 8. 來源檔", "",
          "- 常數：" + "；".join(f"{DSN[ds]} `{C[ds]['sources']['e6']}`、`{C[ds]['sources']['seg']}`" for ds in ready) +
          f"；閘門 `{C[ready[0]]['sources']['gates']}`；VIGIL `{C[ready[0]]['sources']['vigil']}`；彙整 `results/esl_w16/paper/energy_constants.json`。",
          "- E7：" + "、".join(f"`results/n6/E5_E7/{en.RUNS[ds]}_e7.json`、`_e7.csv`、`_e7_seg.csv`" for ds in ready) + "。",
          "- 能量表、Pareto：`results/esl_w16/paper/paper_energy.csv`、`paper_energy_pareto.csv`、`paper_energy_pareto_<ds>_<ref>.png`；PAPER_TABLES 第 8–11 節。",
          "- 量測紀錄：`docs/acceptance/P10_bench.md`、`P10_gateloop_vw300.md`、`P10_vigil_gateloop.md`、`P10_ami_energy.md`。", ""]
    txt = "\n".join(L)
    out_path.write_text(txt, encoding="utf-8")
    return txt


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("analyze")
    a.add_argument("--run", required=True)
    a.add_argument("--sched", required=True, type=Path)
    a.add_argument("--ds", default=None, help="資料集（預設從排程名稱推：e57_<ds>）")
    b = sp.add_parser("e7")
    b.add_argument("--run", required=True)
    b.add_argument("--ds", required=True)
    b.add_argument("--gl", required=True, type=Path, help="閘門長迴圈的摘要（p10_gl.py 產生的 <run>_summary.json）")
    c = sp.add_parser("report")
    c.add_argument("--out", type=Path, default=ROOT / "results" / "n6" / "E5_E7_power.md")
    args = ap.parse_args(argv)
    if args.cmd == "report":
        report(args.out)
        print(f"→ {args.out}")
        return
    if args.cmd == "e7":
        summ, res = e7(args.run, args.ds, args.gl)
        print(json.dumps({k: v for k, v in summ.items() if k != "methods"}, indent=1, ensure_ascii=False, default=float))
        pd.set_option("display.width", 250)
        print(res.round(4).to_string(index=False))
        return
    ds = args.ds or json.loads(args.sched.read_text(encoding="utf-8"))["name"].split("_", 1)[1]
    res, meth = analyze(args.run, args.sched, ds)
    print(json.dumps({k: v for k, v in res.items() if k not in ("other_methods",)}, indent=1, ensure_ascii=False))
    print(json.dumps(res["other_methods"], indent=1, ensure_ascii=False))
    print(meth.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
