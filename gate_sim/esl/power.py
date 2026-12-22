"""P10 功率分析（計畫書 4.6）：ESP32-S3 串流 → 功率時間序列 → 分段 → 每段平均功率 → 偵測器能量擬合、閘門能量、
能量模型與論文用的能量表。

資料來源：n6/esp32/n6pwr_logger（INA226 原始分流／匯流排電壓＋N6 的 3 條 GPIO 階段標記，12 位元組紀錄）。
  供電走 ARDUINO VIN（2026-12-22 決定）：分流電阻串在 VIN（實驗室電源 7.2 V），板上 LDO 再降成 5 V。
  論文的絕對值一律報 5 V 等效：功率 = 分流電流 × 5 V 軌實測電壓（電表量 CN8 pin 5 一次，v_rail_V），
  LDO 的壓降損耗不算進去；LDO 的靜態電流會算進去（常數，落在底線）。方法之間的比例不受影響。
  沒給 v_rail_V 時退回「負載端匯流排電壓 × 電流」（舊的 USB 供電做法，需要檢查模式的匯流排電壓）。
  不用 INA226 的電流、功率暫存器。分流電阻值由呼叫端給（量測當天實際用的那顆）。
  INA226 兩種模式（ESP32 的 'M5'／'M7'；標頭的 ina_mode）：
    5 = 只轉換分流、連續（量測用）：時間窗 = [t − 週期, t]，一筆接一筆；
    7 = 分流＋匯流排輪流（檢查用）：時間窗 = [t − 週期, t − 週期 × VBUSCT／(VSHCT + VBUSCT)]（先分流後匯流排）。
  t = 轉換完成的 ALERT 時間；週期用實際 ALERT 間隔的中位數估（INA226 的轉換時間 588 µs 是典型值，上限 646 µs）。
  樣本屬於哪個階段：用階段標記的時間軸算每個時間窗在各個碼的佔比（occupancy）。

報法（計畫書 1.4、4.6.3，2026-12-21 定案）：
  - 偵測器每次能量 = fixed 掃呼叫比例對平均功率的線性擬合斜率（照 Dat 2026）：P = P0 + (幀率 × 呼叫比例) × E_det。
  - 不確定度照 Dat 的做法（JCGM 101 Monte Carlo）：每個模式的平均用 t 分布（ν = 次數 − 1）抽樣（Type A），
    分流電阻 ±1% 用均勻分布當共同的比例因子（Type B），報 95% 區間。
  - 能量表兩欄：整板（底線＋閘門＋偵測器）與扣掉底線後的部分。
  - κ（Dat 的定義）= E_active／E_idle：E_active = 每次偵測的邊際能量；E_idle = 閘門模式每幀的邊際能量（高於底線）。
    底線佔比 = 底線功率／滿載（每幀都跑）功率；最多能省 = 1 − 底線佔比。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REC_DTYPE = np.dtype([("sync", "u1"), ("type", "u1"), ("a", "<u2"), ("t", "<u4"), ("b", "<i2"), ("c", "<u2")])
SYNC = 0xA5
T_SAMPLE, T_EDGE, T_STATUS, T_STALL, T_STATUS2, T_STATUS3 = 1, 2, 3, 4, 5, 6
SHUNT_LSB_V = 2.5e-6
SHUNT_FS_RAW = 32767           # 滿刻度 81.9175 mV（INA226 SBOS547C）
# 校正係數（2026-12-22 使用者決定）：真實電流 = CAL_K × INA226 分流電壓 / 0.1 Ω。DM-3200 200 mV 檔量分流電阻本體兩端，
# 四個電流（433–522 mA）比值 1.0916–1.0953，過原點擬合 1.094；等於有效電阻約 91.4 mΩ。來源 results/n6/P10_bench/cal_k.json
CAL_K = 1.094
BUS_LSB_V = 1.25e-3
BUS_NONE = 0xFFFF              # 量測模式（只分流）沒量匯流排
PH = dict(IDLE=0, DMA=1, GATE=2, DET=3, VIGIL_NPU=4, AUX=5, RSV=6, SYNC=7)
# 分段標記（韌體 pwr_mark()，n6/fw/app/pwr.h）
MARK_SYNC_US, MARK_BIT_US, MARK_NBITS, MARK_BIT0, MARK_BIT1 = 10_000, 2_000, 8, 4, 5
MARK_END = 255


# ---------------------------------------------------------------- 讀串流
def parse_stream(raw: bytes) -> dict:
    """二進位串流 → {'samples', 'edges', 'status', 'stalls'}（DataFrame，時間 t_us 已展開成 int64），'bad_bytes'。
    串流可能夾雜 ASCII 標頭或斷掉的紀錄：照同步位元組重新對齊。"""
    buf = np.frombuffer(raw, np.uint8)
    n = len(buf)
    starts, bad, i = [], 0, 0
    ok_type = {T_SAMPLE, T_EDGE, T_STATUS, T_STALL, T_STATUS2, T_STATUS3}
    while i + REC_DTYPE.itemsize <= n:
        if buf[i] == SYNC and int(buf[i + 1]) in ok_type:
            # 快速路徑：從這裡起連續對齊的紀錄一次收下
            m = (n - i) // REC_DTYPE.itemsize
            blk = buf[i:i + m * REC_DTYPE.itemsize].reshape(m, REC_DTYPE.itemsize)
            good = (blk[:, 0] == SYNC) & np.isin(blk[:, 1], list(ok_type))
            run = int(np.argmin(good)) if not good.all() else m
            starts.extend(range(i, i + run * REC_DTYPE.itemsize, REC_DTYPE.itemsize))
            i += run * REC_DTYPE.itemsize
            if run == 0:
                i += 1
                bad += 1
        else:
            i += 1
            bad += 1
    bad += n - i
    if starts:
        idx = np.asarray(starts)
        recs = np.stack([buf[idx + k] for k in range(REC_DTYPE.itemsize)], axis=1).copy().view(REC_DTYPE).ravel()
    else:
        recs = np.zeros(0, REC_DTYPE)
    t = unwrap_us(recs["t"])
    df = pd.DataFrame(dict(type=recs["type"], a=recs["a"], t_us=t, b=recs["b"], c=recs["c"]))
    s = df[df.type == T_SAMPLE]
    e = df[df.type == T_EDGE]
    st = df[df.type == T_STATUS]
    s2 = df[df.type == T_STATUS2]
    s3 = df[df.type == T_STATUS3]
    return dict(
        samples=pd.DataFrame(dict(t_us=s.t_us.to_numpy(), seq=s.a.to_numpy().astype(np.int64), shunt_raw=s.b.to_numpy().astype(np.int64),
                                  bus_raw=s.c.to_numpy().astype(np.int64))),
        edges=pd.DataFrame(dict(t_us=e.t_us.to_numpy(), code=e.a.to_numpy().astype(np.int64) & 7)),
        status=pd.DataFrame(dict(t_us=st.t_us.to_numpy(), code=st.a.to_numpy() & 7, missed=st.b.to_numpy(), dropped=st.c.to_numpy())),
        status2=pd.DataFrame(dict(t_us=s2.t_us.to_numpy(), tx_dropped=s2.a.to_numpy(), saturated=s2.b.to_numpy(), ina_cfg=s2.c.to_numpy())),
        status3=pd.DataFrame(dict(t_us=s3.t_us.to_numpy(), spurious=s3.a.to_numpy(), stale=s3.b.to_numpy(), reinit=s3.c.to_numpy())),
        stalls=int((df.type == T_STALL).sum()),
        bad_bytes=int(bad),
    )


def unwrap_us(t32: np.ndarray) -> np.ndarray:
    """u32 µs 時間（約 71 分鐘回繞）→ int64。紀錄依產生順序，但樣本和階段事件分別排隊，相鄰紀錄可能小幅倒退；
    只把倒退超過半個範圍的當成回繞。"""
    t = np.asarray(t32, np.int64)
    if len(t) == 0:
        return t
    d = np.diff(t)
    wraps = np.concatenate([[0], np.cumsum(np.where(d < -(1 << 31), 1, 0) - np.where(d > (1 << 31), 1, 0))])
    return t + wraps * (1 << 32)


# ---------------------------------------------------------------- 功率與時間窗
def to_power(samples: pd.DataFrame, r_shunt_ohm: float, v_rail_V: float | None = None, k_cal: float = 1.0) -> pd.DataFrame:
    """I_A = 分流電流 × k_cal（校正後）；I_ina_A = 沒校正的；V_V = INA226 量到的匯流排電壓（沒量時 NaN）；
    P_W = I_A × v_rail_V（5 V 等效），沒給時 I_A × V_V。"""
    out = samples.copy()
    out["I_ina_A"] = out.shunt_raw * SHUNT_LSB_V / r_shunt_ohm
    out["I_A"] = out.I_ina_A * k_cal
    out["V_V"] = np.where(out.bus_raw.to_numpy() == BUS_NONE, np.nan, out.bus_raw * BUS_LSB_V)
    out["P_W"] = out.I_A * (v_rail_V if v_rail_V is not None else out.V_V)
    return out


def sample_windows(samples: pd.DataFrame, vshct_us: float, vbusct_us: float, ina_mode: int = 5) -> tuple[np.ndarray, np.ndarray, float]:
    """每筆樣本分流量測的時間窗 [a, b]（µs），以及估出來的轉換週期。ina_mode 5 = 只分流、7 = 分流＋匯流排輪流。"""
    assert ina_mode in (5, 7), ina_mode
    t = samples.t_us.to_numpy(np.float64)
    seq = samples.seq.to_numpy()
    d = np.diff(t)
    consec = (np.diff(seq) % 65536) == 1
    nominal = vshct_us + (vbusct_us if ina_mode == 7 else 0.0)
    good = consec & (d > 0.5 * nominal) & (d < 1.5 * nominal)
    cycle = float(np.median(d[good])) if good.any() else float(nominal)
    a = t - cycle
    b = t - cycle * vbusct_us / nominal if ina_mode == 7 else t.copy()
    return a, b, cycle


def range_check(power: pd.DataFrame, r_shunt_ohm: float, window_s: float = 1.0, k_cal: float = 1.0) -> dict:
    """量程檢查（B2，2026-12-22）：INA226 自己看有沒有頂到滿刻度，以及持續電流（window_s 秒移動平均的最大值）。
    持續電流超過約 600 mA 就換 0.05 Ω（使用者定的門檻；0.1 Ω 的滿刻度約 819 mA）。"""
    raw = power.shunt_raw.to_numpy()
    I = power.I_A.to_numpy()
    t = power.t_us.to_numpy(np.float64)
    if len(I) == 0:
        return {}
    cyc = float(np.median(np.diff(t))) if len(t) > 1 else np.nan
    k = max(1, int(round(window_s * 1e6 / cyc))) if np.isfinite(cyc) else 1
    mov = np.convolve(I, np.ones(k) / k, mode="valid") if len(I) >= k else np.array([I.mean()])
    return dict(n=len(I), fs_A=SHUNT_FS_RAW * SHUNT_LSB_V / r_shunt_ohm * k_cal, k_cal=k_cal, n_saturated=int((np.abs(raw) >= SHUNT_FS_RAW).sum()),
                I_mean_A=float(I.mean()), I_max_A=float(I.max()), I_p999_A=float(np.percentile(I, 99.9)),
                I_max_mov_A=float(mov.max()), window_s=window_s, cycle_us=cyc)


def code_timeline(edges: pd.DataFrame, t_start: float | None = None, code0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """階段事件 → 分段常數的時間軸（edge 時間、從該時間起的碼），去掉沒改變碼的事件。"""
    e = edges.sort_values("t_us", kind="stable")
    t = e.t_us.to_numpy(np.float64)
    c = e.code.to_numpy(np.int64)
    if t_start is not None and (len(t) == 0 or t_start < t[0]):
        t = np.concatenate([[t_start], t])
        c = np.concatenate([[code0], c])
    keep = np.concatenate([[True], c[1:] != c[:-1]]) if len(c) else np.zeros(0, bool)
    return t[keep], c[keep]


def occupancy(t_edge: np.ndarray, code: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """每個時間窗 [a, b] 在 8 種碼的佔比（n × 8）。第一個 edge 之前的時間不計（佔比加總會 < 1）。"""
    out = np.zeros((len(a), 8))
    if len(t_edge) == 0:
        return out
    dur = np.diff(np.concatenate([t_edge, [np.inf]]))
    for c in range(8):
        on = code == c
        cum = np.concatenate([[0.0], np.cumsum(np.where(on, dur, 0.0))[:-1]])   # 到第 i 個 edge 為止在碼 c 的累計時間

        def F(x):
            i = np.searchsorted(t_edge, x, side="right") - 1
            valid = i >= 0
            ii = np.maximum(i, 0)
            val = cum[ii] + np.where(on[ii], x - t_edge[ii], 0.0)
            return np.where(valid, val, 0.0)
        out[:, c] = F(b) - F(a)
    w = (b - a)[:, None]
    return out / np.where(w > 0, w, np.inf)


# ---------------------------------------------------------------- 分段
def decode_marks(t_edge: np.ndarray, code: np.ndarray, tol_us: float = 500.0) -> pd.DataFrame:
    """解碼 pwr_mark()：SYNC → 8 個位元（碼 4／5，各 2 ms）→ SYNC。回傳每個標記的 id、標頭開始、內容開始時間。"""
    rows = []
    n = len(t_edge)
    dur = np.diff(np.concatenate([t_edge, [np.inf]]))
    i = 0
    while i < n:
        if code[i] == PH["SYNC"] and abs(dur[i] - MARK_SYNC_US) <= tol_us:
            bits, j, okb = [], i + 1, True
            while j < n and code[j] in (MARK_BIT0, MARK_BIT1) and len(bits) < MARK_NBITS:
                k = dur[j] / MARK_BIT_US
                kr = int(round(k))
                if kr < 1 or abs(dur[j] - kr * MARK_BIT_US) > tol_us:
                    okb = False
                    break
                bits += [1 if code[j] == MARK_BIT1 else 0] * kr
                j += 1
            if okb and len(bits) == MARK_NBITS and j < n and code[j] == PH["SYNC"] and abs(dur[j] - MARK_SYNC_US) <= tol_us:
                mid = int("".join(map(str, bits)), 2)
                rows.append(dict(id=mid, t_mark=float(t_edge[i]), t_content=float(t_edge[j] + dur[j])))
                i = j + 1
                continue
        i += 1
    return pd.DataFrame(rows, columns=["id", "t_mark", "t_content"])


def segments(marks: pd.DataFrame, t_end: float) -> pd.DataFrame:
    """標記 → 每段內容的時間範圍 [t0, t1)：從這個標記的內容開始，到下一個標記（或資料結束）。id 255 是結束標記。"""
    m = marks.sort_values("t_mark").reset_index(drop=True)
    rows = []
    for k in range(len(m)):
        if int(m.id[k]) == MARK_END:
            continue
        t1 = float(m.t_mark[k + 1]) if k + 1 < len(m) else float(t_end)
        rows.append(dict(seg=k, id=int(m.id[k]), t0=float(m.t_content[k]), t1=t1))
    return pd.DataFrame(rows, columns=["seg", "id", "t0", "t1"])


@dataclass
class Trace:
    """一次記錄（一個檔）整理好的結果。"""
    power: pd.DataFrame      # t_us、seq、shunt_raw、bus_raw、I_A、V_V、P_W、a_us、b_us
    occ: np.ndarray          # n × 8
    t_edge: np.ndarray
    code: np.ndarray
    marks: pd.DataFrame
    segs: pd.DataFrame
    cycle_us: float
    info: dict


def build_trace(raw: bytes, r_shunt_ohm: float, vshct_us: float = 588.0, vbusct_us: float = 140.0, ina_mode: int = 5,
                v_rail_V: float | None = None, k_cal: float = 1.0) -> Trace:
    s = parse_stream(raw)
    p = to_power(s["samples"], r_shunt_ohm, v_rail_V, k_cal)
    a, b, cyc = sample_windows(p, vshct_us, vbusct_us, ina_mode)
    p["a_us"], p["b_us"] = a, b
    te, c = code_timeline(s["edges"])
    occ = occupancy(te, c, a, b)
    marks = decode_marks(te, c)
    t_end = float(p.t_us.max()) if len(p) else 0.0
    segs = segments(marks, t_end)
    st = s["status"]
    s2 = s["status2"]
    s3 = s["status3"]
    info = dict(n_samples=len(p), n_edges=len(s["edges"]), bad_bytes=s["bad_bytes"], stalls=s["stalls"], ina_mode=ina_mode, k_cal=k_cal,
                v_rail_V=v_rail_V, tx_dropped_final=int(s2.tx_dropped.iloc[-1]) if len(s2) else 0,
                saturated_final=int(s2.saturated.iloc[-1]) if len(s2) else 0,
                spurious_alert_final=int(s3.spurious.iloc[-1]) if len(s3) else 0, stale_final=int(s3.stale.iloc[-1]) if len(s3) else 0,
                reinit_final=int(s3.reinit.iloc[-1]) if len(s3) else 0,
                missed_final=int(st.missed.iloc[-1]) if len(st) else 0, dropped_final=int(st.dropped.iloc[-1]) if len(st) else 0,
                seq_gaps=int(((np.diff(p.seq.to_numpy()) % 65536) != 1).sum()) if len(p) > 1 else 0)
    return Trace(p, occ, te, c, marks, segs, cyc, info)


# ---------------------------------------------------------------- 每段統計
def in_window(tr: Trace, t0: float, t1: float, guard_us: float = 0.0) -> np.ndarray:
    return (tr.power.a_us.to_numpy() >= t0 + guard_us) & (tr.power.b_us.to_numpy() <= t1 - guard_us)


def segment_stats(tr: Trace, guard_us: float = 50_000.0, pure: float = 0.99) -> pd.DataFrame:
    """每段：平均功率（整段，時間窗完全落在段內的樣本；頭尾各留 guard_us 不用）、標準差、樣本數、時長，
    以及各階段「純」樣本（該碼佔比 ≥ pure）的平均功率與樣本數。"""
    rows = []
    P = tr.power.P_W.to_numpy()
    for s in tr.segs.itertuples():
        m = in_window(tr, s.t0, s.t1, guard_us)
        r = dict(seg=s.seg, id=s.id, t0=s.t0, t1=s.t1, dur_s=(s.t1 - s.t0) / 1e6, n=int(m.sum()),
                 P_mean=float(P[m].mean()) if m.any() else np.nan, P_sd=float(P[m].std(ddof=1)) if m.sum() > 1 else np.nan,
                 V_mean=float(tr.power.V_V.to_numpy()[m].mean()) if m.any() else np.nan,
                 I_mean=float(tr.power.I_A.to_numpy()[m].mean()) if m.any() else np.nan)
        for name, c in PH.items():
            mc = m & (tr.occ[:, c] >= pure)
            r[f"n_{name}"] = int(mc.sum())
            r[f"P_{name}"] = float(P[mc].mean()) if mc.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def phase_runs(tr: Trace, code: int, t0: float, t1: float) -> np.ndarray:
    """段內某個碼每一次連續出現的時長（µs）。"""
    te, c = tr.t_edge, tr.code
    dur = np.diff(np.concatenate([te, [np.inf]]))
    m = (c == code) & (te >= t0) & (te + dur <= t1)
    return dur[m]


def inseg_delta(tr: Trace, t0: float, t1: float, code: int, ref: int = PH["IDLE"], pure: float = 0.99) -> dict:
    """同一段內「碼 = code」的純樣本平均功率減「碼 = ref」的純樣本平均功率（W），附標準誤。
    用同一段的閒置樣本當基準，不受溫度漂移影響（每幀都跑的 NPU 階段積分檢查用；長迴圈也可以用）。"""
    m = in_window(tr, t0, t1)
    P = tr.power.P_W.to_numpy()
    x, y = P[m & (tr.occ[:, code] >= pure)], P[m & (tr.occ[:, ref] >= pure)]
    if len(x) < 2 or len(y) < 2:
        return dict(delta=np.nan, se=np.nan, n_code=len(x), n_ref=len(y))
    return dict(delta=float(x.mean() - y.mean()), se=float(np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))),
                n_code=len(x), n_ref=len(y))


def det_direct(tr: Trace, t0: float, t1: float) -> dict:
    """偵測器每次能量的直接量法（檢查用）：(DET 純樣本平均 − 同段 IDLE 純樣本平均) × DET 階段平均時長。"""
    d = inseg_delta(tr, t0, t1, PH["DET"], PH["IDLE"])
    runs = phase_runs(tr, PH["DET"], t0, t1)
    t_det = float(runs.mean()) / 1e6 if len(runs) else np.nan
    return dict(E_det_J=d["delta"] * t_det, dP_W=d["delta"], dP_se=d["se"], t_det_s=t_det, n_calls=len(runs),
                n_det=d["n_code"], n_idle=d["n_ref"])


def gateloop_stats(tr: Trace, t0: float, t1: float, unit_us: float | None = None, calls_per_burst: int | None = None,
                   pure: float = 0.99) -> dict:
    """閘門長迴圈的一段（計畫書 4.6.4；韌體 n6/fw/app/gl.c）：閘門段（碼 2）和 WFI（碼 0）交錯。
    功率差 dP = 碼 2 純樣本平均 − 同段碼 0 純樣本平均（inseg_delta）。每次能量兩種算法：
      unit_us（E2 的單次時間，µs）給定時：E = dP × unit_us（census、差分、Statues、kalman、orb_ncc；冷快取準備算在閘門段裡，
        假設準備和閘門功率差不多，見 cold_correct）；
      calls_per_burst 給定時（每段閘門固定呼叫次數，VIGIL 用）：E = dP × 閘門段總時間 ÷ (段數 × calls_per_burst)。"""
    d = inseg_delta(tr, t0, t1, PH["GATE"], PH["IDLE"], pure)
    runs = phase_runs(tr, PH["GATE"], t0, t1)
    out = dict(dP_W=d["delta"], dP_se=d["se"], n_gate=d["n_code"], n_idle=d["n_ref"], n_bursts=int(len(runs)),
               burst_s=float(runs.sum()) / 1e6, burst_mean_us=float(runs.mean()) if len(runs) else np.nan)
    if unit_us is not None:
        out["E_call_J"] = d["delta"] * unit_us * 1e-6
        out["E_call_se"] = d["se"] * unit_us * 1e-6
    if calls_per_burst:
        n = len(runs) * calls_per_burst
        out["t_call_us"] = out["burst_s"] * 1e6 / n if n else np.nan
        out["E_call_J"] = d["delta"] * out["burst_s"] / n if n else np.nan
        out["E_call_se"] = d["se"] * out["burst_s"] / n if n else np.nan
    return out


def cold_correct(dP_mix: float, dP_cold: float, f_cold: float) -> float:
    """閘門段 = 冷快取準備（時間比例 f_cold，功率差 dP_cold，由「只做冷快取準備」那段量）＋閘門 → 只算閘門部分的功率差。
    f_cold 用除錯器功能測試的 DWT 週期數（gl.c info 的冷快取／閘門部分週期數）。"""
    if not 0 <= f_cold < 1:
        raise ValueError(f_cold)
    return (dP_mix - f_cold * dP_cold) / (1 - f_cold)


# ---------------------------------------------------------------- 重複量測與 Monte Carlo
def aggregate(stats: pd.DataFrame, key: str = "mode") -> pd.DataFrame:
    """同一模式的多次（不同段）→ 平均、次數、次數間標準差、標準誤、自由度。"""
    g = stats.groupby(key).P_mean
    out = pd.DataFrame(dict(P=g.mean(), runs=g.count(), sd_runs=g.std(ddof=1)))
    out["se"] = out.sd_runs / np.sqrt(out.runs)
    out["nu"] = out.runs - 1
    return out.reset_index()


def mc_means(agg: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray:
    """每個模式平均的 Type A 抽樣（t 分布，ν = 次數 − 1；只有 1 次時不抽樣）。回傳 n × 模式數。"""
    P = agg.P.to_numpy(float)
    se = np.nan_to_num(agg.se.to_numpy(float))
    nu = agg.nu.to_numpy(float)
    z = np.where(nu[None, :] >= 1, rng.standard_t(np.maximum(nu, 1), size=(n, len(P))), 0.0)
    return P[None, :] + z * se[None, :]


def shunt_scale(n: int, rng: np.random.Generator, rel: float = 0.01) -> np.ndarray:
    """分流電阻 ±rel 的 Type B（均勻分布）：電流、功率、能量都乘上同一個因子。"""
    return 1.0 + rng.uniform(-rel, rel, n)


def _ols(x, y):
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef  # [截距, 斜率]


def fit_detector(points: pd.DataFrame, n_mc: int = 20000, seed: int = 0, shunt_rel: float = 0.01) -> dict:
    """偵測器每次能量（照 Dat）：fixed 掃呼叫比例的每個模式一點，x = 每秒呼叫次數（幀率 × 呼叫比例），y = 平均功率。
    points 欄位：mode、calls_per_s、P、runs、sd_runs、se、nu（aggregate() 的輸出再加 calls_per_s）。
    斜率 = E_det（J/次），截距 = P0（應該等於 E5 底線）。95% 區間用 Monte Carlo（Type A t 分布 × Type B 分流 ±1%）。"""
    x = points.calls_per_s.to_numpy(float)
    y = points.P.to_numpy(float)
    b0, b1 = _ols(x, y)
    yhat = b0 + b1 * x
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    rng = np.random.default_rng(seed)
    Y = mc_means(points, n_mc, rng) * shunt_scale(n_mc, rng, shunt_rel)[:, None]
    A = np.vstack([np.ones_like(x), x]).T
    coefs = np.linalg.lstsq(A, Y.T, rcond=None)[0]       # 2 × n_mc
    lo, hi = np.percentile(coefs, [2.5, 97.5], axis=1)
    return dict(E_det_J=float(b1), P0_W=float(b0), r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
                E_det_ci=(float(lo[1]), float(hi[1])), P0_ci=(float(lo[0]), float(hi[0])), n_points=len(x),
                resid_max_rel=float(np.max(np.abs(y - yhat) / y)))


def model_power(P_base: float, fps: float, E_gate_frame: float, call_rate: float, E_det: float) -> float:
    """計畫書 4.6.3 E7：P = P_底線 + 幀率 × (E_閘門(方法) + 呼叫比例 × E_偵測)。"""
    return P_base + fps * (E_gate_frame + call_rate * E_det)


def kappa(E_det: float, E_gate_frame: float) -> float:
    """Dat 的 κ = E_active／E_idle（兩者都是高於底線的邊際能量；E_idle = 閘門模式每幀）。"""
    return E_det / E_gate_frame if E_gate_frame > 0 else np.inf


def floor_share(P_base: float, P_full: float) -> dict:
    """底線佔滿載（每幀都跑）功率的比例，和最多能省的比例。"""
    s = P_base / P_full
    return dict(floor_share=s, max_saving=1 - s)


# ---------------------------------------------------------------- 能量模型（接 n6cost 的分項時間）
# n6cost.COMPONENTS → 長迴圈量的哪一項閘門（4.6.4）。偵測器另外用 E6 的每次能量。
COMP_ITEM = {
    "census_verify": "census_verify", "census_select": "census_select",
    "diff": "diff16", "diff_ref": "diff16",
    "statues": "statues", "kalman": "kalman",
    "orb_track": "orb_track", "orb_key": "orb_track",       # 關鍵幀沒有單獨量，沿用追蹤幀的功率差（論文寫明）
    "vigil_down": "vigil_down", "vigil_gate": "vigil_gate",
}


def frame_energy(comp_us: dict, T: int, dP_W: dict, E_det_J: float, det_unit_us: float, P_base_W: float, fps: float) -> dict:
    """每幀能量（J）兩欄：whole = 整板（底線 + 閘門 + 偵測器）；above = 扣掉底線後的部分（閘門 + 偵測器）。
    comp_us：n6cost.summarize() 的分項總時間（µs，整支影片）；T：幀數；dP_W：COMP_ITEM 右邊各項的功率差（W，高於閒置）；
    偵測器：呼叫次數 = det 總時間 ÷ 每次時間（det_unit_us），× E_det。"""
    gate = 0.0
    for comp, item in COMP_ITEM.items():
        t = float(comp_us.get(comp, 0.0))
        if t > 0:
            if item not in dP_W:
                raise KeyError(f"缺少 {item} 的功率差（{comp} 有 {t:.0f} µs）")
            gate += dP_W[item] * t * 1e-6
    calls = float(comp_us.get("det", 0.0)) / det_unit_us
    det = calls * E_det_J
    above = (gate + det) / T
    whole = P_base_W / fps + above
    return dict(whole_J=whole, above_J=above, gate_J=gate / T, det_J=det / T, calls_per_frame=calls / T)
