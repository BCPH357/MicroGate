"""閘門長迴圈的分析（計畫書 4.6.4；韌體 n6/fw/app/gl.c；排程 p10_boot.py gl_<ds>）。

  .venv/Scripts/python.exe scripts/n6/p10_gl.py analyze --run gl_vw300_run2 --sched results/n6/gateloop/sched_gl_vw300.json \
      --fcold results/n6/gateloop/gltest_devtest.txt

輸入：
  - 錄製檔 cache/n6_power/raw/<run>.bin（乘 k = 1.094、5 V 軌 5.01 V）
  - 排程表：每段編號 → 輪次、閘門、片段、census K
  - --fcold：除錯器功能測試（gltest，片段 0）的結果表頭，用 DWT 週期數算「冷快取準備佔閘門段的時間比例」；
    --readlog（可選）：正式量測跑完後熱插拔讀回的每段表頭，有的話每段用自己的比例
輸出（results/n6/gateloop/）：
  - <run>_seg.csv：每段的功率差（閘門段純樣本 − 同段 WFI 純樣本）、標準誤、樣本數、閘門段次數與平均長度、整板平均功率、
    冷快取比例、扣掉冷快取準備後的功率差
  - <run>_gates.csv：每個閘門 3 輪的平均與輪次間標準差；每次能量（兩個資料集各自的 E2 時間；census 每個 K）
  - <run>_summary.json：上面兩者的摘要、錄製統計、E5–E7 隱含的每幀閘門能量（對照用）

做法：
  - 功率差 dP = power.gateloop_stats（同一段內交錯，不扣 E5 底線）。
  - 每次能量 = dP × E2 單次時間（計畫書定案的主值；假設冷快取準備和閘門功率差不多）。
  - 檢查：dP_閘門 = power.cold_correct(dP, dP_冷快取準備（3 輪平均）, 冷快取比例) → 扣掉準備後的每次能量，一起列。
  - census 的功率差只在 K = 32 量（census A 的設定）；其他 K 的每次能量用同一個功率差乘各自的 E2 時間。
  - 不確定度：Type A = 3 輪的標準差（每輪一段片段）；Type B = 分流 ±1%（報告時另列）。

VIGIL 閘門長迴圈（2026-12-24；韌體 n6/fw_vigil 的 run_vgateloop；排程 p10_boot.py vgl_<ds> --fw vigil）：

  .venv/Scripts/python.exe scripts/n6/p10_gl.py vigil --run vgl_vw300_run1 --sched results/n6/gateloop/sched_vgl_vw300.json \
      [--devtest results/n6/gateloop/vgltest_devtest.txt]

  - 每段 power.vigil_loop_stats：閘門段（碼 2 其他 CPU、碼 4 NPU、碼 6 縮圖）純樣本 − 同段 WFI；呼叫次數 = 碼 4 的次數；
    每次時間 = 閘門段總時間 ÷ 次數（從標記線，不用除錯器）；每次能量 = dP × 每次時間（計畫書 4.6.4 的 VIGIL 算法）。
  - 樣本時間窗的延遲：先用 power.window_lag_scan 在 0–300 µs 掃（每 25 µs），取迴歸殘差最小的，再用這個延遲算各段
    （功能測試找到 150 µs；一次呼叫 2.2 ms 裡換三種碼，不修正時迴歸會把 NPU 的功率分到前後；每次總能量幾乎不受影響）。
  - 成本模型的兩項（n6cost 的 vigil_down、vigil_gate）× E2 的時間（兩個資料集都用 AMI 片段的 E2 實測）：
      主值「扣除」：縮圖 = 完全落在縮圖裡的樣本的功率差；閘門 = 每次總能量扣掉縮圖，除以其他 CPU＋NPU 的時間；
      對照：「迴歸」（各碼功率）、「同功率」（整段功率差直接乘兩項的時間）、延遲 ±25 µs 的扣除值、延遲 0 的扣除值。
  - --devtest：除錯器功能測試的結果表頭（每段片段的 DWT／TIM2：每次時間、冷快取準備、CPU 部分、NPU 時間），和標記線的時間對照。
  - 輸出 results/n6/gateloop/<run>_seg.csv、<run>_summary.json。
16×16 差分抽查（2026-12-24；另一個資料集只抽查差分，計畫書 1.4；排程 p10_boot.py e57d_<ds> 最後 3 段）：
  .venv/Scripts/python.exe scripts/n6/p10_gl.py spot --run e57d_ami_run1 --sched results/n6/E5_E7/sched_e57d_ami.json \
      --ref results/n6/gateloop/gl_vw300_run2_gates.csv
  - 只取排程裡 role = gateloop 的段；每段 power.gateloop_stats（和 analyze 同一個做法）；3 輪平均、標準差。
  - 和參考資料集（300-VW）的差分功率差比：差、相對差、兩組 3 輪平均差的標準誤；每次能量 = 這次的功率差 × 這個資料集的 E2 時間，
    和主值（參考資料集的功率差 × 這個資料集的 E2 時間）並列。
  - 輸出 results/n6/gateloop/<run>_spot_seg.csv、<run>_spot_summary.json。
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
from gate_sim.esl import power as P  # noqa: E402

OUT = ROOT / "results" / "n6" / "gateloop"
RAW = ROOT / "cache" / "n6_power" / "raw"
E57 = ROOT / "results" / "n6" / "E5_E7"
GATE_ITEM = {"census_ver": "census_verify", "census_sel": "census_select", "diff16": "diff16", "statues": "statues",
             "kalman": "kalman", "orb_track": "orb_track"}          # 右邊 = power.COMP_ITEM 用的名稱
UNIT_KEY = {"census_ver": "census_ver", "census_sel": "census_sel", "diff16": "diff", "statues": "statues", "kalman": "kalman",
            "orb_track": "orb_track"}                                # 右邊 = n6cost.unit_costs 的鍵
KS = (8, 12, 20, 32)


def read_headers(path: Path) -> dict:
    """devtest／readlog 的輸出（每行一個 json）→ {id: dict(gate, calls, gate_cyc, cold_cyc, f_cold, us_per_call)}。"""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if "info" not in r or r.get("mode") != 13:
            continue
        i = r["info"]
        gc, cc = i[7] + (i[8] << 32), i[9] + (i[10] << 32)
        out[int(r["id"])] = dict(gate_id=int(i[0]), calls=int(i[4]), gate_cyc=int(gc), cold_cyc=int(cc), f_cold=cc / (gc + cc),
                                 us_per_call=gc / 800.0 / max(int(i[4]), 1), status=r["status"])
    return out


def read_vheaders(path: Path) -> dict:
    """VIGIL 功能測試（MODE_VGATELOOP = 14）的結果表頭 → {id: 每次時間（TIM2）、冷快取準備／CPU 部分（DWT，800 MHz）、NPU 時間（TIM2）}。"""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if "info" not in r or r.get("mode") != 14:
            continue
        i = r["info"]
        calls, thz = max(int(i[4]), 1), float(i[11])
        burst, cpu, cold, npu = i[5] + (i[6] << 32), i[7] + (i[8] << 32), i[9] + (i[10] << 32), i[13] + (i[14] << 32)
        out[int(r["id"])] = dict(calls=int(i[4]), bursts=int(i[3]), t_call_us=burst / thz * 1e6 / calls, t_cold_us=cold / 800.0 / calls,
                                 t_cpu_us=cpu / 800.0 / calls, t_npu_us=npu / thz * 1e6 / calls, dma_err=int(i[12]), npu_err=int(i[18]),
                                 calls_per_burst=int(i[20]), status=r["status"])
    return out


def vigil(run: str, sched_path: Path, devtest_path: Path | None) -> tuple[dict, pd.DataFrame]:
    sched = json.loads(sched_path.read_text(encoding="utf-8"))
    ds = sched["name"].split("_", 1)[1]
    E = {e["id"]: e for e in sched["entries"]}
    raw = (RAW / f"{run}.bin").read_bytes()
    tr0 = P.build_trace(raw, 0.1, v_rail_V=5.01, k_cal=P.CAL_K)
    del raw
    segs = tr0.segs
    assert segs["id"].is_unique and set(segs["id"]) == set(E), f"段落編號不完整或重複：{segs['id'].tolist()}"
    spans = [(s.t0 + 50_000.0, s.t1 - 50_000.0) for s in segs.itertuples()]
    scan = P.window_lag_scan(tr0, spans, range(0, 301, 25))
    lag = float(scan.loc[scan.resid_sd_W.idxmin(), "lag_us"])
    OUT.mkdir(parents=True, exist_ok=True)
    scan.to_csv(OUT / f"{run}_lagscan.csv", index=False)
    PW = tr0.power.P_W.to_numpy()

    def seg_table(tr):
        rows = []
        for s in segs.itertuples():
            e = E[s.id]
            m = P.in_window(tr, s.t0, s.t1, 50_000.0)
            st = P.vigil_loop_stats(tr, s.t0, s.t1)
            rows.append(dict(id=s.id, round=e["round"], clip=e["clip"], dur_s=(s.t1 - s.t0) / 1e6, P_whole_W=float(PW[m].mean()),
                             lag_us=float(tr.info["lag_us"]), **st))
        return pd.DataFrame(rows).sort_values("id")
    seg = seg_table(P.relag(tr0, lag))
    seg.to_csv(OUT / f"{run}_seg.csv", index=False)
    alt = {f"lag{int(L)}": seg_table(P.relag(tr0, L)) for L in sorted({0.0, max(lag - 25, 0.0), lag + 25}) if L != lag}
    cols = ["dP_W", "t_call_us", "E_call_J", "dP_down_W", "dP_down_pure_W", "dP_gate_cpu_W", "dP_npu_W", "dP_vigil_gate_W",
            "dP_gate_rem_W", "ols_resid_W", "t_down_us", "t_gate_us", "t_npu_us", "E_down_J", "E_vigil_gate_J", "E_down_pure_J",
            "E_gate_rem_J", "P_idle_W", "P_whole_W"]
    agg = {c: dict(mean=float(seg[c].mean()), sd=float(seg[c].std(ddof=1)) if len(seg) > 1 else None) for c in cols}
    # 成本模型兩項 × E2 的時間（n6cost；300-VW 沿用 AMI 片段的 E2 實測）。主值「扣除」，其他當對照
    splits = {"subtract": ("dP_down_pure_W", "dP_gate_rem_W"), "regression": ("dP_down_W", "dP_vigil_gate_W"),
              "same_dP": ("dP_W", "dP_W")}

    def items(tab, U, kd, kg):
        r = {}
        for item, dpk in (("vigil_down", kd), ("vigil_gate", kg)):
            e_r = tab[dpk] * U[item] * 1e-6
            r[item] = dict(unit_us=float(U[item]), dP_mW=float(tab[dpk].mean() * 1e3),
                           E_uJ=float(e_r.mean() * 1e6), E_sd_uJ=float(e_r.std(ddof=1) * 1e6) if len(tab) > 1 else None)
        r["full_call_uJ"] = r["vigil_down"]["E_uJ"] + r["vigil_gate"]["E_uJ"]
        return r
    model = {}
    for dsn in ("vw300", "ami"):
        U = n6cost.unit_costs(dsn)
        r = {name: items(seg, U, kd, kg) for name, (kd, kg) in splits.items()}
        r.update({f"subtract_{k}": items(t, U, *splits["subtract"]) for k, t in alt.items()})
        r["main"] = "subtract"
        model[dsn] = r
    dev = read_vheaders(devtest_path) if devtest_path else {}
    res = dict(run=run, dataset=ds, n_segments=int(len(seg)), trace_info=dict(tr0.info, lag_us=lag), lag_us=lag,
               lag_scan=scan[["lag_us", "resid_sd_W"]].to_dict("records"),
               idle_sd_W=float(np.mean([tr0.power.P_W.to_numpy()[P.in_window(tr0, a, b) & (tr0.occ[:, P.PH["IDLE"]] >= 0.99)].std()
                                        for a, b in spans])),
               alt_lags={k: {c: float(t[c].mean()) for c in ("E_call_J", "dP_down_pure_W", "dP_gate_rem_W", "dP_gate_cpu_W", "dP_npu_W",
                                                              "dP_down_W", "ols_resid_W")} for k, t in alt.items()},
               seg_dur_s=[float(seg.dur_s.min()), float(seg.dur_s.max())],
               calls_total=int(seg.n_calls.sum()), calls_per_burst=[int(seg.calls_per_burst_min.min()), int(seg.calls_per_burst_max.max())],
               rounds=agg, E_call_uJ_mean=agg["E_call_J"]["mean"] * 1e6,
               E_call_uJ_sd=(agg["E_call_J"]["sd"] or 0.0) * 1e6, model_items=model, typeB_shunt_rel=0.01,
               devtest={str(k): v for k, v in dev.items()} if dev else None)
    (OUT / f"{run}_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res, seg


def unit_us(U: dict, gate: str, K: int) -> float:
    v = U[UNIT_KEY[gate]]
    return float(v[K]) if isinstance(v, dict) else float(v)


def analyze(run: str, sched_path: Path, fcold_path: Path, readlog_path: Path | None) -> dict:
    sched = json.loads(sched_path.read_text(encoding="utf-8"))
    ds = sched["name"].split("_", 1)[1]
    E = {e["id"]: e for e in sched["entries"]}
    raw = (RAW / f"{run}.bin").read_bytes()
    tr = P.build_trace(raw, 0.1, v_rail_V=5.01, k_cal=P.CAL_K)
    del raw
    segs = tr.segs.copy()
    assert segs["id"].is_unique and set(segs["id"]) == set(E), f"段落編號不完整或重複：{segs['id'].tolist()}"
    # 冷快取比例：功能測試（片段 0）每個閘門一個值；有 readlog 時每段用自己的
    test = {h["gate_id"]: h for h in read_headers(fcold_path).values()}
    rl = read_headers(readlog_path) if readlog_path else {}
    U = n6cost.unit_costs(ds)
    PW = tr.power.P_W.to_numpy()
    rows = []
    for s in segs.itertuples():
        e = E[s.id]
        g = e["gate"]
        m = P.in_window(tr, s.t0, s.t1, 50_000.0)
        st = P.gateloop_stats(tr, s.t0, s.t1)
        src = rl.get(s.id) or test[e["gate_id"]]
        rows.append(dict(id=s.id, round=e["round"], gate=g, clip=e["clip"], K=e["K"], dur_s=(s.t1 - s.t0) / 1e6,
                         dP_W=st["dP_W"], dP_se_W=st["dP_se"], n_gate=st["n_gate"], n_idle=st["n_idle"], n_bursts=st["n_bursts"],
                         burst_mean_us=st["burst_mean_us"], burst_s=st["burst_s"], P_whole_W=float(PW[m].mean()),
                         f_cold=src["f_cold"], f_cold_src="readlog" if s.id in rl else "gltest_clip0",
                         us_per_call_dwt=src["us_per_call"] if g != "cold_prep" else np.nan))
    seg = pd.DataFrame(rows).sort_values("id")
    cold = seg[seg.gate == "cold_prep"]
    dP_cold = float(cold.dP_W.mean())
    seg["dP_gate_only_W"] = [P.cold_correct(r.dP_W, dP_cold, r.f_cold) if r.gate != "cold_prep" else np.nan for r in seg.itertuples()]
    OUT.mkdir(parents=True, exist_ok=True)
    seg.to_csv(OUT / f"{run}_seg.csv", index=False)
    # 每個閘門：3 輪的平均、標準差
    U_other = n6cost.unit_costs("ami" if ds == "vw300" else "vw300")
    units = {ds: U, ("ami" if ds == "vw300" else "vw300"): U_other}
    gates = []
    for g, d in seg.groupby("gate", sort=False):
        r = dict(gate=g, item=GATE_ITEM.get(g, g), n_rounds=len(d), dP_mW=d.dP_W.mean() * 1e3, dP_sd_mW=d.dP_W.std(ddof=1) * 1e3,
                 dP_se_within_mW=float(np.sqrt((d.dP_se_W ** 2).sum()) / len(d) * 1e3), f_cold=d.f_cold.mean(),
                 dP_gate_only_mW=d.dP_gate_only_W.mean() * 1e3, dP_gate_only_sd_mW=d.dP_gate_only_W.std(ddof=1) * 1e3,
                 us_per_call_dwt=d.us_per_call_dwt.mean())
        if g != "cold_prep":
            for dsn, Ud in units.items():
                Klist = KS if isinstance(Ud[UNIT_KEY[g]], dict) else (None,)
                for K in Klist:
                    u = unit_us(Ud, g, K) if K else unit_us(Ud, g, 0)
                    sfx = f"_{dsn}" + (f"_K{K}" if K else "")
                    r["unit_us" + sfx] = u
                    r["E_call_uJ" + sfx] = r["dP_mW"] * u * 1e-3
                    r["E_call_sd_uJ" + sfx] = r["dP_sd_mW"] * u * 1e-3
                    r["E_call_gate_only_uJ" + sfx] = r["dP_gate_only_mW"] * u * 1e-3
        gates.append(r)
    gt = pd.DataFrame(gates)
    gt.to_csv(OUT / f"{run}_gates.csv", index=False)
    e57 = E57 / f"e57_{ds}_run1_e6.json"
    implied = json.loads(e57.read_text(encoding="utf-8"))["other_methods"] if e57.exists() else None
    res = dict(run=run, dataset=ds, n_segments=int(len(seg)), trace_info=tr.info, dP_cold_prep_mW=dP_cold * 1e3,
               dP_cold_prep_rounds_mW=(cold.dP_W * 1e3).round(3).tolist(), f_cold_source="readlog" if rl else "gltest（片段 0）",
               seg_dur_s=[float(seg.dur_s.min()), float(seg.dur_s.max())], typeB_shunt_rel=0.01,
               gates=gt.replace({np.nan: None}).to_dict("records"), e57_implied_gate_energy_per_frame=implied)
    (OUT / f"{run}_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res, seg, gt


def spot(run: str, sched_path: Path, ref_path: Path) -> tuple[dict, pd.DataFrame]:
    sched = json.loads(sched_path.read_text(encoding="utf-8"))
    ds = sched["name"].split("_", 1)[1]
    E = {e["id"]: e for e in sched["entries"] if e.get("role") == "gateloop"}
    assert E and all(e["gate"] == "diff16" for e in E.values()), "排程裡沒有差分抽查段"
    raw = (RAW / f"{run}.bin").read_bytes()
    tr = P.build_trace(raw, 0.1, v_rail_V=5.01, k_cal=P.CAL_K)
    del raw
    assert tr.segs["id"].is_unique, f"段落編號重複：{tr.segs['id'].tolist()}"
    segs = tr.segs[tr.segs["id"].isin(list(E))]
    assert set(segs["id"]) == set(E), f"差分抽查段不完整：{segs['id'].tolist()}"
    PW = tr.power.P_W.to_numpy()
    rows = []
    for s in segs.itertuples():
        e = E[s.id]
        m = P.in_window(tr, s.t0, s.t1, 50_000.0)
        st = P.gateloop_stats(tr, s.t0, s.t1)
        rows.append(dict(id=s.id, round=e["round"], gate=e["gate"], clip=e["clip"], dur_s=(s.t1 - s.t0) / 1e6, dP_W=st["dP_W"],
                         dP_se_W=st["dP_se"], n_gate=st["n_gate"], n_idle=st["n_idle"], n_bursts=st["n_bursts"],
                         burst_mean_us=st["burst_mean_us"], P_whole_W=float(PW[m].mean())))
    seg = pd.DataFrame(rows).sort_values("id")
    OUT.mkdir(parents=True, exist_ok=True)
    seg.to_csv(OUT / f"{run}_spot_seg.csv", index=False)
    ref = pd.read_csv(ref_path).set_index("gate").loc["diff16"]
    n = len(seg)
    dP, sd = float(seg.dP_W.mean() * 1e3), float(seg.dP_W.std(ddof=1) * 1e3)
    rP, rsd, rn = float(ref.dP_mW), float(ref.dP_sd_mW), int(ref.n_rounds)
    se = float(np.sqrt(sd ** 2 / n + rsd ** 2 / rn))
    unit = float(n6cost.unit_costs(ds)["diff"])
    res = dict(run=run, dataset=ds, ref=str(ref_path.name), n_rounds=n, trace_info=tr.info,
               seg_dur_s=[float(seg.dur_s.min()), float(seg.dur_s.max())], burst_mean_us=float(seg.burst_mean_us.mean()),
               dP_mW=dP, dP_sd_mW=sd, dP_rounds_mW=(seg.dP_W * 1e3).round(3).tolist(), ref_dP_mW=rP, ref_dP_sd_mW=rsd,
               diff_mW=dP - rP, diff_rel=(dP - rP) / rP, diff_se_mW=se, diff_z=(dP - rP) / se if se > 0 else np.nan,
               unit_us=unit, E_call_uJ_this=dP * unit * 1e-3, E_call_uJ_main=rP * unit * 1e-3, typeB_shunt_rel=0.01)
    (OUT / f"{run}_spot_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res, seg


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("analyze")
    a.add_argument("--run", required=True)
    a.add_argument("--sched", required=True, type=Path)
    a.add_argument("--fcold", required=True, type=Path)
    a.add_argument("--readlog", type=Path, default=None)
    v = sp.add_parser("vigil")
    v.add_argument("--run", required=True)
    v.add_argument("--sched", required=True, type=Path)
    v.add_argument("--devtest", type=Path, default=None)
    sp_ = sp.add_parser("spot")
    sp_.add_argument("--run", required=True)
    sp_.add_argument("--sched", required=True, type=Path)
    sp_.add_argument("--ref", type=Path, default=OUT / "gl_vw300_run2_gates.csv")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    if args.cmd == "spot":
        res, seg = spot(args.run, args.sched, args.ref)
        print(json.dumps({k: v for k, v in res.items() if k != "trace_info"}, indent=1, ensure_ascii=False, default=float))
        print(seg.round(6).to_string(index=False))
        return
    if args.cmd == "vigil":
        res, seg = vigil(args.run, args.sched, args.devtest)
        print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
        print(seg.round(6).T.to_string())
        return
    res, seg, gt = analyze(args.run, args.sched, args.fcold, args.readlog)
    print(json.dumps({k: v for k, v in res.items() if k not in ("gates",)}, indent=1, ensure_ascii=False, default=float))
    pd.set_option("display.width", 250)
    print(seg[["id", "round", "gate", "clip", "dur_s", "dP_W", "dP_se_W", "n_gate", "n_idle", "n_bursts", "burst_mean_us", "P_whole_W",
               "f_cold", "dP_gate_only_W"]].round(5).to_string(index=False))
    cols = [c for c in gt.columns if not c.startswith("unit_us") and ("K8" not in c and "K12" not in c and "K20" not in c)]
    print(gt[cols].round(3).T.to_string())


if __name__ == "__main__":
    main()
