"""gate_sim/esl/power.py（P10 功率分析）：用合成的 ESP32 串流驗證解析、時間窗佔比、分段標記、每段統計、擬合與能量模型。"""
import numpy as np
import pandas as pd
import pytest

from gate_sim.esl import power as pw

R = 0.1          # Ω
V = 5.0          # 匯流排電壓（V）
VSH, VBUS = 588.0, 140.0
CYCLE = VSH + VBUS


def rec(type_, a, t, b=0, c=0):
    r = np.zeros(1, pw.REC_DTYPE)
    r["sync"], r["type"], r["a"], r["t"], r["b"], r["c"] = pw.SYNC, type_, a, t & 0xFFFFFFFF, b, c
    return r.tobytes()


def mark_edges(t0, mid):
    """韌體 pwr_mark(mid) 產生的階段事件（從 t0 開始），回傳 (事件列表, 內容開始時間)。"""
    ev = [(t0, pw.PH["SYNC"])]
    t = t0 + pw.MARK_SYNC_US
    for b in range(7, -1, -1):
        ev.append((t, pw.MARK_BIT1 if (mid >> b) & 1 else pw.MARK_BIT0))
        t += pw.MARK_BIT_US
    ev.append((t, pw.PH["SYNC"]))
    t += pw.MARK_SYNC_US
    ev.append((t, pw.PH["IDLE"]))
    return ev, t


def synth(events, t_end, P_code, seed=0, noise=0.0, t_first=1000.0, mode=7, lag=0.0):
    """事件（時間, 碼）＋各碼功率 → INA226 樣本（時間窗平均）＋串流位元組。
    mode 7 = 分流＋匯流排輪流（週期 728 µs）；mode 5 = 只分流（週期 588 µs，匯流排填 0xFFFF）。功率 = 電流 × V。
    lag：真正的時間窗比時間戳早多少 µs。"""
    rng = np.random.default_rng(seed)
    te = np.array([e[0] for e in events], float)
    cd = np.array([e[1] for e in events], int)
    cyc = CYCLE if mode == 7 else VSH
    ts = np.arange(t_first + cyc, t_end, cyc)
    a, b = ts - cyc, (ts - cyc * VBUS / cyc) if mode == 7 else ts
    occ = pw.occupancy(te, cd, a - lag, b - lag)
    P = occ @ np.array([P_code.get(c, 0.0) for c in range(8)])
    P = P + rng.normal(0, noise, len(P)) if noise else P
    I = P / V
    shunt = np.round(I * R / pw.SHUNT_LSB_V).astype(int)
    bus = int(round(V / pw.BUS_LSB_V)) if mode == 7 else pw.BUS_NONE
    out = []
    recs = [(t, 0, i) for i, t in enumerate(ts)] + [(t, 1, c) for t, c in events]
    recs.sort(key=lambda x: (x[0], x[1]))
    k = 0
    for t, kind, v in recs:
        if kind == 0:
            out.append(rec(pw.T_SAMPLE, k % 65536, int(t), int(shunt[v]), bus))
            k += 1
        else:
            out.append(rec(pw.T_EDGE, v, int(t)))
    return b"".join(out), P


def test_parse_resync_and_unwrap():
    raw = (b"#N6PWR v1 header\n" + rec(1, 0, 0xFFFFFF00, 100, 4000) + b"\x00\x13" + rec(2, 3, 0xFFFFFFF0) + rec(1, 1, 0x00000100, 101, 4001)
           + rec(5, 7, 0x00000200, 3, 0x401D) + rec(6, 250, 0x00000200, 2, 0))
    s = pw.parse_stream(raw)
    assert len(s["samples"]) == 2 and len(s["edges"]) == 1
    assert s["status2"].tx_dropped.iloc[0] == 7 and s["status2"].saturated.iloc[0] == 3 and s["status2"].ina_cfg.iloc[0] == 0x401D
    assert s["status3"].spurious.iloc[0] == 250 and s["status3"].stale.iloc[0] == 2
    assert s["bad_bytes"] == len(b"#N6PWR v1 header\n") + 2
    t = s["samples"].t_us.to_numpy()
    assert t[1] - t[0] == 0x200          # 跨過 32 位元回繞
    assert s["edges"].code.iloc[0] == 3


def test_occupancy():
    te = np.array([0.0, 100.0, 300.0])
    cd = np.array([0, 3, 0])
    occ = pw.occupancy(te, cd, np.array([50.0, 100.0, 250.0]), np.array([150.0, 300.0, 350.0]))
    assert occ[0, 0] == pytest.approx(0.5) and occ[0, 3] == pytest.approx(0.5)
    assert occ[1, 3] == pytest.approx(1.0)
    assert occ[2, 3] == pytest.approx(0.5) and occ[2, 0] == pytest.approx(0.5)


@pytest.mark.parametrize("mid", [0, 1, 0x80, 0xA5, 0x7E, 254])
def test_decode_marks(mid):
    ev, tc = mark_edges(5000.0, mid)
    te, cd = pw.code_timeline(pd.DataFrame(dict(t_us=[e[0] for e in ev], code=[e[1] for e in ev])))
    m = pw.decode_marks(te, cd)
    assert list(m.id) == [mid]
    assert m.t_content.iloc[0] == pytest.approx(tc)


def schedule_events():
    """兩段：id 1 = 閒置（WFI）；id 2 = 每 40 ms 一次 DMA 1 ms＋偵測 22 ms 的「每幀都跑」；最後結束標記。"""
    ev, t = mark_edges(2000.0, 1)
    t_seg1 = t
    t += 2_000_000
    e2, t = mark_edges(t, 2)
    ev += e2
    t_seg2 = t
    for k in range(50):
        s = t + k * 40_000
        ev += [(s, pw.PH["DMA"]), (s + 1_000, pw.PH["GATE"]), (s + 1_050, pw.PH["DET"]), (s + 23_050, pw.PH["AUX"]),
               (s + 23_100, pw.PH["IDLE"])]
    t += 50 * 40_000
    e3, t = mark_edges(t, pw.MARK_END)
    ev += e3
    return ev, t + 10_000, t_seg1, t_seg2


P_CODE = {0: 1.00, 1: 1.10, 2: 1.20, 3: 1.60, 4: 1.0, 5: 1.05, 7: 1.0}


def test_trace_segments_and_det_direct():
    ev, t_end, t1, t2 = schedule_events()
    raw, _ = synth(ev, t_end, P_CODE)
    tr = pw.build_trace(raw, R, VSH, VBUS, ina_mode=7)
    assert list(tr.segs.id) == [1, 2]
    assert tr.segs.t0.iloc[0] == pytest.approx(t1) and tr.segs.t0.iloc[1] == pytest.approx(t2)
    st = pw.segment_stats(tr)
    # 閒置段 = 1.00 W（量化誤差：25 µA × 5 V = 0.125 mW）
    assert st.P_mean.iloc[0] == pytest.approx(1.0, abs=2e-4)
    # 每幀都跑段：時間加權平均
    exp = (1_000 * 1.10 + 50 * 1.20 + 22_000 * 1.60 + 50 * 1.05 + (40_000 - 23_100) * 1.00) / 40_000
    assert st.P_mean.iloc[1] == pytest.approx(exp, abs=2e-3)
    assert st.P_DET.iloc[1] == pytest.approx(1.60, abs=2e-4)
    d = pw.det_direct(tr, tr.segs.t0.iloc[1], tr.segs.t1.iloc[1])
    assert d["n_calls"] == 50
    assert d["t_det_s"] == pytest.approx(0.022)
    assert d["E_det_J"] == pytest.approx(0.60 * 0.022, rel=2e-3)


def test_fit_detector_recovers_slope():
    E_det, P0, fps = 0.0125, 1.30, 25.0
    rng = np.random.default_rng(1)
    rows = []
    for a in (1 / 2, 1 / 3, 1 / 5, 1 / 10, 1 / 30):
        for r in range(3):
            rows.append(dict(mode=f"fixed_{a:.3f}", P_mean=P0 + fps * a * E_det + rng.normal(0, 0.0005)))
    agg = pw.aggregate(pd.DataFrame(rows))
    agg["calls_per_s"] = [fps * float(m.split("_")[1]) for m in agg["mode"]]
    f = pw.fit_detector(agg, n_mc=4000)
    assert f["E_det_J"] == pytest.approx(E_det, rel=0.02)
    assert f["P0_W"] == pytest.approx(P0, abs=1e-3)
    assert f["r2"] > 0.999
    lo, hi = f["E_det_ci"]
    assert lo < E_det < hi
    # ±1% 分流至少讓區間寬到 ±1% 附近
    assert (hi - lo) / f["E_det_J"] > 0.015


def test_frame_energy_and_kappa():
    comp = {"det": 2 * 21900.0, "census_verify": 100 * 10.0, "census_select": 2 * 650.0}
    dP = {"census_verify": 0.30, "census_select": 0.25}
    e = pw.frame_energy(comp, T=100, dP_W=dP, E_det_J=0.012, det_unit_us=21900.0, P_base_W=1.2, fps=25.0)
    gate = (0.30 * 1000 + 0.25 * 1300) * 1e-6 / 100
    assert e["gate_J"] == pytest.approx(gate)
    assert e["det_J"] == pytest.approx(2 * 0.012 / 100)
    assert e["above_J"] == pytest.approx(gate + 2 * 0.012 / 100)
    assert e["whole_J"] == pytest.approx(1.2 / 25 + e["above_J"])
    assert pw.kappa(0.012, gate) == pytest.approx(0.012 / gate)
    with pytest.raises(KeyError):
        pw.frame_energy({"diff": 10.0}, 1, {}, 0.01, 21900.0, 1.0, 25.0)
    fs = pw.floor_share(1.2, 1.6)
    assert fs["floor_share"] == pytest.approx(0.75) and fs["max_saving"] == pytest.approx(0.25)


def test_shunt_only_mode_rail_power_and_range():
    """量測模式（只分流，2026-12-22）：時間窗 [t − 週期, t]、週期 588 µs；功率 = 電流 × 5 V 軌實測電壓（不用匯流排）。"""
    ev, t_end, t1, t2 = schedule_events()
    raw, _ = synth(ev, t_end, P_CODE, mode=5)
    v_rail = 5.0                                   # synth 用 V = 5 V 換算電流
    tr = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=v_rail)
    assert tr.cycle_us == pytest.approx(VSH)
    assert np.isnan(tr.power.V_V).all()
    st = pw.segment_stats(tr)
    assert st.P_mean.iloc[0] == pytest.approx(1.0, abs=2e-4)
    exp = (1_000 * 1.10 + 50 * 1.20 + 22_000 * 1.60 + 50 * 1.05 + (40_000 - 23_100) * 1.00) / 40_000
    assert st.P_mean.iloc[1] == pytest.approx(exp, abs=2e-3)
    assert st.P_DET.iloc[1] == pytest.approx(1.60, abs=2e-4)
    # 5 V 軌電壓不同時，功率等比例變（電流不變）
    tr2 = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=5.1)
    assert pw.segment_stats(tr2).P_mean.iloc[1] == pytest.approx(exp * 5.1 / 5.0, abs=2e-3)
    rc = pw.range_check(tr.power, R, window_s=1.0)
    assert rc["n_saturated"] == 0
    assert rc["fs_A"] == pytest.approx(0.0819175 / R)
    assert rc["I_max_A"] == pytest.approx(1.60 / V, abs=1e-4)          # 偵測階段 22 ms ＞ 時間窗，會有完整落在裡面的樣本
    assert exp / V < rc["I_max_mov_A"] < 1.60 / V                        # 1 秒移動平均落在平均與峰值之間


def test_calibration_factor_scales_current_power_and_full_scale():
    """校正係數（2026-12-22，k = 1.094）：電流、功率、量程的滿刻度都乘 k；沒校正的電流留在 I_ina_A。"""
    ev, t_end, t1, t2 = schedule_events()
    raw, _ = synth(ev, t_end, P_CODE, mode=5)
    k = pw.CAL_K
    tr0 = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=5.0)
    tr1 = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=5.0, k_cal=k)
    assert np.allclose(tr1.power.I_A, tr0.power.I_A * k) and np.allclose(tr1.power.I_ina_A, tr0.power.I_A)
    s0, s1 = pw.segment_stats(tr0), pw.segment_stats(tr1)
    assert s1.P_mean.iloc[1] == pytest.approx(s0.P_mean.iloc[1] * k, rel=1e-9)
    assert s1.P_DET.iloc[1] == pytest.approx(s0.P_DET.iloc[1] * k, rel=1e-9)
    rc = pw.range_check(tr1.power, R, k_cal=k)
    assert rc["fs_A"] == pytest.approx(0.0819175 / R * k) and rc["k_cal"] == k
    assert tr1.info["k_cal"] == k


def test_range_check_counts_saturation():
    p = pd.DataFrame(dict(t_us=np.arange(10) * 588.0, shunt_raw=[100] * 7 + [32767, 32767, -32768]))
    p["I_A"] = p.shunt_raw * pw.SHUNT_LSB_V / R
    assert pw.range_check(p, R)["n_saturated"] == 3


def gateloop_events(n_cyc=60, burst=20_000, idle=20_000):
    """閘門長迴圈的一段（gl.c）：每週期 準備 0.3 ms（碼 5）→ DMA 0.8 ms（碼 1）→ 準備 0.1 ms → WFI → 閘門段。"""
    ev, t = mark_edges(2000.0, 1)
    t_seg = t
    for _ in range(n_cyc):
        ev += [(t, pw.PH["AUX"]), (t + 300, pw.PH["DMA"]), (t + 1_100, pw.PH["AUX"]), (t + 1_200, pw.PH["IDLE"]),
               (t + 1_200 + idle, pw.PH["GATE"])]
        t += 1_200 + idle + burst
    ev.append((t, pw.PH["IDLE"]))
    e2, t = mark_edges(t + 1_000, pw.MARK_END)
    return ev + e2, t + 10_000, t_seg


def test_gateloop_stats_unit_and_fixed_calls():
    ev, t_end, _ = gateloop_events()
    raw, _ = synth(ev, t_end, {0: 1.00, 1: 1.10, 2: 1.30, 5: 1.05, 7: 1.0}, mode=5)
    tr = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=V)
    s = tr.segs.iloc[0]
    g = pw.gateloop_stats(tr, s.t0, s.t1, unit_us=35.0)
    assert g["dP_W"] == pytest.approx(0.30, abs=2e-4)
    assert g["n_bursts"] == 60 and g["burst_mean_us"] == pytest.approx(20_000)
    assert g["E_call_J"] == pytest.approx(0.30 * 35e-6, rel=2e-3)
    v = pw.gateloop_stats(tr, s.t0, s.t1, calls_per_burst=8)        # VIGIL 式：整段時間 ÷ 次數
    assert v["t_call_us"] == pytest.approx(2_500) and v["E_call_J"] == pytest.approx(0.30 * 2.5e-3, rel=2e-3)


def vigil_events(n_cyc=60, calls=9, cold=15, down=1_600, cpu=335, npu=270, head=2, idle=20_000):
    """VIGIL 閘門長迴圈的一段（run_vgateloop）：準備 1.6 ms（碼 5）→ DMA 0.8 ms → WFI → 9 次 ×
    [冷快取 碼 2 → 縮圖 碼 6 → 組輸入＋同步 碼 2 → NPU 碼 4 → 線性層 碼 2]。"""
    ev, t = mark_edges(2000.0, 1)
    for _ in range(n_cyc):
        ev += [(t, pw.PH["AUX"]), (t + 1_600, pw.PH["DMA"]), (t + 2_400, pw.PH["IDLE"])]
        t += 2_400 + idle
        for _ in range(calls):
            ev += [(t, pw.PH["GATE"]), (t + cold, pw.PH["RSV"]), (t + cold + down, pw.PH["GATE"]),
                   (t + cold + down + cpu, pw.PH["VIGIL_NPU"]), (t + cold + down + cpu + npu, pw.PH["GATE"])]
            t += cold + down + cpu + npu + head
    ev.append((t, pw.PH["IDLE"]))
    e2, t = mark_edges(t + 1_000, pw.MARK_END)
    return ev + e2, t + 10_000


def test_vigil_loop_stats():
    ev, t_end = vigil_events()
    raw, _ = synth(ev, t_end, {0: 1.00, 1: 1.10, 2: 1.25, 4: 1.20, 5: 1.05, 6: 1.32, 7: 1.0}, mode=5)
    tr = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=V)
    s = tr.segs.iloc[0]
    g = pw.vigil_loop_stats(tr, s.t0, s.t1)
    assert g["n_bursts"] == 60 and g["n_calls"] == 540
    assert g["calls_per_burst_min"] == 9 and g["calls_per_burst_max"] == 9
    assert g["t_call_us"] == pytest.approx(2_222) and g["t_npu_us"] == pytest.approx(270)
    assert g["t_down_us"] == pytest.approx(1_600) and g["t_gate_us"] == pytest.approx(352)
    w = (352 * 0.25 + 270 * 0.20 + 1_600 * 0.32) / 2_222        # 時間加權的閘門段功率差
    assert g["dP_W"] == pytest.approx(w, rel=5e-3)
    assert g["E_call_J"] == pytest.approx(w * 2.222e-3, rel=5e-3)
    assert g["dP_down_W"] == pytest.approx(0.32, abs=2e-3) and g["dP_down_pure_W"] == pytest.approx(0.32, abs=1e-3)
    assert g["dP_gate_cpu_W"] == pytest.approx(0.25, abs=5e-3) and g["dP_npu_W"] == pytest.approx(0.20, abs=5e-3)
    assert g["dP_vigil_gate_W"] == pytest.approx((352 * 0.25 + 270 * 0.20) / 622, abs=3e-3)
    assert g["E_down_J"] + g["E_vigil_gate_J"] == pytest.approx(g["E_call_J"], rel=1e-2)
    assert g["dP_gate_rem_W"] == pytest.approx((352 * 0.25 + 270 * 0.20) / 622, abs=3e-3)
    assert g["E_down_pure_J"] + g["E_gate_rem_J"] == pytest.approx(g["E_call_J"], rel=1e-9)
    assert g["ols_resid_W"] < 1e-3


def test_window_lag_scan_and_relag():
    # 真正的時間窗比時間戳早 150 µs：不修正時迴歸分錯；掃延遲找回 150，修正後各碼功率差正確
    ev, t_end = vigil_events(n_cyc=40)
    P_code = {0: 1.00, 1: 1.10, 2: 1.25, 4: 1.20, 5: 1.05, 6: 1.32, 7: 1.0}
    raw, _ = synth(ev, t_end, P_code, mode=5, lag=150.0)
    tr = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=V)
    s = tr.segs.iloc[0]
    sc = pw.window_lag_scan(tr, [(s.t0, s.t1)], range(0, 301, 25))
    assert sc.loc[sc.resid_sd_W.idxmin(), "lag_us"] == 150.0
    g0 = pw.vigil_loop_stats(tr, s.t0, s.t1)
    t1 = pw.relag(tr, 150.0)
    assert t1.info["lag_us"] == 150.0 and tr.info["lag_us"] == 0.0
    t2 = pw.build_trace(raw, R, VSH, VBUS, ina_mode=5, v_rail_V=V, lag_us=150.0)
    assert np.allclose(t1.occ, t2.occ) and np.allclose(t1.power.a_us, t2.power.a_us)
    g = pw.vigil_loop_stats(t1, s.t0, s.t1)
    assert g["dP_gate_cpu_W"] == pytest.approx(0.25, abs=5e-3) and g["dP_npu_W"] == pytest.approx(0.20, abs=5e-3)
    assert g["dP_down_pure_W"] == pytest.approx(0.32, abs=1e-3)
    assert abs(g0["dP_gate_cpu_W"] - 0.25) > 0.02          # 不修正時分錯
    assert g0["E_call_J"] == pytest.approx(g["E_call_J"], rel=1e-2)   # 每次總能量幾乎不受影響


def test_cold_correct():
    # 閘門段 40% 時間在做冷快取準備（功率差 0.20 W），閘門本身 0.35 W → 混合 0.29 W
    assert pw.cold_correct(0.4 * 0.20 + 0.6 * 0.35, 0.20, 0.4) == pytest.approx(0.35)
    with pytest.raises(ValueError):
        pw.cold_correct(0.3, 0.2, 1.0)
