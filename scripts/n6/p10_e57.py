"""E5–E7 正式量測的分析（一次錄製 → 每段整理、底線漂移修正、E6 擬合、各方法每幀能量）。

  .venv/Scripts/python.exe scripts/n6/p10_e57.py analyze --run e57_vw300_run1 --sched results/n6/E5_E7/sched_e57_vw300.json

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


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("analyze")
    a.add_argument("--run", required=True)
    a.add_argument("--sched", required=True, type=Path)
    a.add_argument("--ds", default=None, help="資料集（預設從排程名稱推：e57_<ds>）")
    args = ap.parse_args(argv)
    ds = args.ds or json.loads(args.sched.read_text(encoding="utf-8"))["name"].split("_", 1)[1]
    res, meth = analyze(args.run, args.sched, ds)
    print(json.dumps({k: v for k, v in res.items() if k not in ("other_methods",)}, indent=1, ensure_ascii=False))
    print(json.dumps(res["other_methods"], indent=1, ensure_ascii=False))
    print(meth.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
