"""N6 每幀成本模型：把呼叫序列換成板上的每幀時間（ms）。

單位成本全部讀板上實測的結果檔（不寫死）：
  results/n6/E2_gates.csv     census 比對／取點（每張臉，K = 8/12/20/32）、16×16 差分、Statues、kalman（冷快取平均）
  results/n6/E4_logs/*.csv    偵測器（前處理＋NPU＋後處理）、orb_ncc 追蹤幀與關鍵幀（板上實測，有臉的幀）

每一幀的成本照板上 policy.c（和 PC engine）每一步實際做的事：
  呼叫幀                                   偵測器
  census 方法，有臉狀態，非逾時的幀          每張臉一次 census 比對（K 個點全比 = 上限）；逾時（距上次呼叫滿 N 幀）的幀不比對
  census 方法，有臉的關鍵幀                 每張臉一次 census 取點
  差分類（C+D*、D* 沒臉時；frame_diff_T 每幀），非逾時的幀   16×16 差分
  差分類的關鍵幀                            算差分參考縮圖（= 一次差分）；差分觸發的那一幀已算過，沿用 = 0
  statues_T                               每幀一次 Statues（不提早結束 = 上限）
  kalman                                  有臉狀態每幀每張臉一次（預測＋更新）
  orb_ncc                                 有臉狀態、非呼叫的幀 = 追蹤幀（E4 實測平均）；有臉的關鍵幀 = E4 實測平均
  vigil                                   每幀一次 80×80 縮圖（下一幀的差要用，呼叫幀也要做）；閘門（組輸入＋同步＋NPU＋線性層）
                                          在第 1 幀起、非 A_max 強制呼叫的幀（results/n6/E2_vigil.csv，AMI 片段實測；
                                          工作量和內容無關，300-VW 用同一組數字）
  census A 沒臉狀態、fixed                 0

「硬體免費縮圖」情境（unit_costs(ds, free_downscale=True)，敏感度分析）：相機前處理硬體另外輸出閘門要的縮圖，CPU 不用讀整張畫面。
  16×16 差分 = 只做比對（E2_vigil 實測）；Statues = E2 紀錄中去掉 160×160 縮圖的部分；VIGIL 縮圖 = 0；census 不變（本來就只讀框邊）。
狀態：第 t 幀的狀態看 t 之前最後一次呼叫那一幀的偵測框數（每幀都跑的偵測器輸出，不限大小，最多 10 = 板上上限）。
"""
from __future__ import annotations

import glob
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT

MAXDET = 10
N6 = PROJECT_ROOT / "results" / "n6"
COMPONENTS = ("det", "census_verify", "census_select", "diff", "diff_ref", "statues", "kalman", "orb_track", "orb_key", "vigil_down",
              "vigil_gate")
CENSUS = ("census_A", "C+D*")
DIFF_EMPTY = ("C+D*", "D*")


@lru_cache(maxsize=None)
def unit_costs(ds: str, free_downscale: bool = False) -> dict:
    """{名稱: µs}；census_ver/census_sel 是 {K: µs}。free_downscale = 「硬體免費縮圖」情境（見模組說明）。"""
    e = pd.read_csv(N6 / "E2_gates.csv", encoding="utf-8")
    e = e[e.dataset == ds]

    def item(pat):
        x = e[e.item.str.contains(pat, regex=True)]
        assert len(x) == 1, (ds, pat, len(x))
        return float(x.mean_us.iloc[0])
    U = {"census_ver": {}, "census_sel": {}}
    for K in (8, 12, 20, 32):
        U["census_ver"][K] = item(rf"^census K={K} 比對")
        U["census_sel"][K] = item(rf"^census K={K} 取點")
    U["diff"] = item(r"^16×16")
    U["statues"] = item(r"^Statues")
    U["kalman"] = item(r"^kalman")
    det, trk, key = [], [], []
    for f in sorted(glob.glob(str(N6 / "E4_logs" / f"e4_{ds}_c*_*.csv"))):
        name = Path(f).stem
        if name.endswith("_boxes"):
            continue
        d = pd.read_csv(f)
        hz = float(d.cpu_hz.iloc[0])
        c = d[d.called == 1]
        if name.endswith("_every_frame"):
            det.append(((c.t_a + c.t_b + c.t_c) / hz * 1e6).to_numpy())
        if name.endswith("_orb_ncc"):
            for _, g in d.groupby("rep"):
                g = g.sort_values("frame")
                sn = g.n.where(g.called == 1).ffill().shift(1)              # 上一次呼叫的框數
                nc = g[(g.called == 0) & (sn > 0)]
                trk.append((nc.t_gate / hz * 1e6).to_numpy())
                k = g[(g.called == 1) & (g.n > 0)]
                key.append((k.t_key / hz * 1e6).to_numpy())
    vf = N6 / "E2_vigil.csv"
    if vf.exists():
        v = pd.read_csv(vf, encoding="utf-8")
        v = v[v.dataset == "ami"].set_index("col").mean_us
        U["vigil_down"] = float(v["down_cyc"])
        U["vigil_gate"] = float(v["pack_cyc"] + v["sa_cyc"] + v["npu_cyc"] + v["head_cyc"])
        U["d16_cmp"] = float(v["d16cmp_cyc"])
    if free_downscale:
        if "d16_cmp" not in U:
            raise FileNotFoundError("free_downscale 需要 results/n6/E2_vigil.csv")
        sr = e[e.item.str.contains(r"^Statues", regex=True)].iloc[0]
        hz_us = float(sr.mean_cyc) / float(sr.mean_us)                       # 每 µs 的週期數（E2 同一份換算）
        st = []
        for f in sorted(glob.glob(str(N6 / "E2" / f"{ds}_c*.csv"))):
            x = pd.read_csv(f)
            st.append(((x.st_cyc - x.st_y160_cyc) / hz_us).to_numpy())
        U["statues"] = float(np.concatenate(st).mean())
        U["diff"] = U["d16_cmp"]
        U["vigil_down"] = 0.0
    U["det"] = float(np.concatenate(det).mean())
    U["orb_track"] = float(np.concatenate(trk).mean())
    U["orb_key"] = float(np.concatenate(key).mean())
    U["n_det"] = int(sum(len(x) for x in det))
    U["n_orb_track"] = int(sum(len(x) for x in trk))
    U["n_orb_key"] = int(sum(len(x) for x in key))
    return U


def unit_costs_json(path: Path):
    path.write_text(json.dumps({ds: unit_costs(ds) for ds in ("ami", "vw300")}, indent=1, ensure_ascii=False), encoding="utf-8")


def _num(row, k, default=None):
    x = row[k] if k in row else default
    return default if x is None or (isinstance(x, float) and not np.isfinite(x)) else x


def trace(method: str, called: np.ndarray, dn: np.ndarray, row, U: dict, look_every: int = 1) -> dict:
    """每幀成本（µs）分項、狀態與原因。method = 設定表的 method（fixed_best 請傳實際的 fixed_skip / fixed_skip_E）。
    look_every = m：V4 隔幀看，閘門只在框齡是 m 的倍數的幀判斷、付比對價錢（census A 的比對、frame_diff_T 的差分）；
    預設 1 = 每幀都看，和原本逐位相同。"""
    called = np.asarray(called, bool)
    T = len(called)
    nb = np.minimum(np.asarray(dn, np.int64), MAXDET)
    idx = np.flatnonzero(called)
    pos = np.searchsorted(idx, np.arange(T), side="left") - 1
    kprev = np.where(pos >= 0, idx[np.maximum(pos, 0)], -1)
    valid = kprev >= 0
    sn = np.where(valid, nb[np.maximum(kprev, 0)], -1)
    gap = np.where(valid, np.arange(T) - kprev, 0)
    face, empty = valid & (sn > 0), valid & (sn == 0)
    N = int(_num(row, "N", 1)) if method != "every_frame" else 1
    Ne = int(_num(row, "Ne", N))
    comp = {k: np.zeros(T) for k in COMPONENTS}
    reason = np.full(T, "", object)
    reason[0] = "init" if called[0] else ""
    comp["det"][called] = U["det"]
    if method in ("every_frame", "fixed_skip", "fixed_skip_E"):
        reason[called & valid] = "timeout"
    elif method in CENSUS or method == "D*":
        to_face = called & face & (gap >= N)
        reason[to_face] = "timeout"
        reason[called & face & (gap < N)] = "verify" if method in CENSUS else "?"
        if method in CENSUS:
            K = int(row["K"])
            fv = face & ~to_face & (gap % look_every == 0)
            comp["census_verify"][fv] = sn[fv] * U["census_ver"][K]
            kf = called & (nb > 0)
            comp["census_select"][kf] = nb[kf] * U["census_sel"][K]
        if method in DIFF_EMPTY:
            to_e = called & empty & (gap >= Ne)
            reason[to_e] = "timeout"
            reason[called & empty & (gap < Ne)] = "diff"
            comp["diff"][empty & ~to_e] = U["diff"]
            kr = called & (nb == 0) & (reason != "diff")
            comp["diff_ref"][kr] = U["diff"]
        else:
            reason[called & empty] = "timeout"
    elif method == "frame_diff_T":
        to = called & valid & (gap >= N)
        reason[to] = "timeout"
        reason[called & valid & (gap < N)] = "diff"
        comp["diff"][valid & ~to & (gap % look_every == 0)] = U["diff"]
        comp["diff_ref"][called & (reason != "diff")] = U["diff"]
    elif method == "statues_T":
        reason[called & valid & (gap >= N)] = "timeout"
        reason[called & valid & (gap < N)] = "statues"
        comp["statues"][:] = U["statues"]
    elif method == "kalman":
        reason[called & valid] = "kalman"
        comp["kalman"][face] = sn[face] * U["kalman"]
    elif method == "vigil":
        Amax = int(row["N"])
        comp["vigil_down"][:] = U["vigil_down"]
        ev = valid & (gap < Amax)                                  # 閘門有判斷的幀（A_max 強制呼叫的幀不跑閘門）
        comp["vigil_gate"][ev] = U["vigil_gate"]
        reason[called & ev] = "vigil"
        reason[called & valid & ~ev] = "timeout"
    elif method == "orb_ncc":
        reason[called & valid] = "orb"
        tr = face & ~called
        comp["orb_track"][tr] = U["orb_track"]
        comp["orb_key"][called & (nb > 0)] = U["orb_key"]
    else:
        raise ValueError(method)
    total = sum(comp.values())
    return dict(comp=comp, total=total, face=face, empty=empty, valid=valid, reason=reason, sn=sn, gap=gap)


def summarize(tr: dict) -> dict:
    """單支影片的加總（µs、幀數）。"""
    out = {k: float(v.sum()) for k, v in tr["comp"].items()}
    out["total"] = float(tr["total"].sum())
    out["T"] = len(tr["total"])
    out["face_frames"] = int(tr["face"].sum())
    out["empty_frames"] = int(tr["empty"].sum())
    out["face_cost"] = float(tr["total"][tr["face"]].sum())
    out["empty_cost"] = float(tr["total"][tr["empty"]].sum())
    out["init_cost"] = float(tr["total"][~tr["valid"]].sum())
    return out


def dets_count(cfg, ds, video, T) -> np.ndarray:
    from .cache import cache_dir

    z = np.load(cache_dir(cfg, ds, video) / "dets.npz")
    return np.bincount(np.asarray(z["frame"], np.int64), minlength=T)[:T]

