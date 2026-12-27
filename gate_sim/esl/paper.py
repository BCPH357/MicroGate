"""論文正文用的表和圖：census A 是主方法，C+D* 是消融（沒臉時另外加差分）。

calls    python -m gate_sim.esl.paper -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml calls
         → <results>/paper/calls/<ds>/<video>.npz：正文用到的每個設定的呼叫序列（主表、Pareto、消融）
tables   python -m gate_sim.esl.paper -c ... tables
         → <results>/paper/：主表、Pareto、消融、空畫面比例圖、census A vs C+D*、E4 模型驗證、PAPER_TABLES.md

只用現有結果：設定 = 主掃描在訓練折挑出的（heldout_all.csv，加限制 cap30），不重跑掃描、不重挑參數。
每幀時間 = n6cost 的板上成本模型（單位成本讀 results/n6/E2、E4）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config, resolve_path
from ..video_io import list_videos
from . import n6cost
from .analyze import STRUCT_MAX_GAP, Data, ablation, esl_out, metrics, struct_max_gap
from .events import all_rows, find_runs, load_calls
from .folds import assign_folds

DATASETS = ("ami", "vw300")
PAPER = ["fixed_best", "frame_diff_T", "statues_T", "kalman", "orb_ncc", "census_A"]
LB = {"every_frame": "每幀都跑", "fixed_best": "fixed（定期）", "fixed_skip": "fixed_skip（純定期）", "frame_diff_T": "frame_diff＋逾時",
      "statues_T": "Statues＋逾時", "kalman": "kalman", "orb_ncc": "orb_ncc", "census_A": "census A", "C+D*": "C+D*（census A＋沒臉差分）",
      "vigil_adapt": "VIGIL-Adapted（驗證集挑 θ）", "vigil_orig": "VIGIL-Original（原文設定）",
      "sad_same_points": "SAD（同樣取樣點）"}
VIGIL = ["vigil_adapt"]        # 主表只放 VIGIL-Adapted（2026-12-14 使用者決定）；VIGIL-Original 只在 Pareto 圖畫一個點（vigil_orig_points）
DSN = {"ami": "AMI", "vw300": "300-VW"}
COLOR = {"census_A": "#2a78d6", "frame_diff_T": "#eb6834", "statues_T": "#1baf7a", "orb_ncc": "#eda100", "kalman": "#e87ba4",
         "fixed_best": "#52514e", "every_frame": "#8a8984", "C+D*": "#6250d6", "vigil_adapt": "#c03b6e", "vigil_orig": "#c03b6e"}
MARK = {"census_A": "o", "frame_diff_T": "s", "statues_T": "^", "orb_ncc": "D", "kalman": "v", "fixed_best": "P", "every_frame": "*",
        "C+D*": "o", "vigil_adapt": "X", "vigil_orig": "h"}


def vigil_summary(cfg):
    """VIGIL 對照方法（3 個 seed 平均）；沒有跑過就回傳 None。"""
    p = esl_out(cfg) / "vigil" / "vigil_summary.csv"
    if not p.exists():
        return None
    v = pd.read_csv(p)
    v["method"] = np.where(v.version == "adapt", "vigil_adapt", "vigil_orig")
    # 正文：VIGIL-Adapted 用驗證集挑 θ（在閘門自己的訓練影片上挑會偏樂觀，留出 F1 低於目標；見 vigil/VIGIL.md）；VIGIL-Original 用原文規則
    return v[((v.version == "adapt") & (v.rule == "val")) | ((v.version == "orig") & (v.rule == "paper"))]


def vigil_pareto(cfg):
    p = esl_out(cfg) / "vigil" / "vigil_heldout.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p)
    r = r[(r.version == "adapt") & (r.rule == "val") & r.reached]
    g = r.groupby(["dataset", "ref", "set", "target_kind", "target"]).agg(call_rate=("call_rate", "mean"), f1=("f1", "mean"), ms=("ms", "mean"),
                                                                           n=("seed", "size")).reset_index()
    return g[g.n == len(set(r.seed))]
R = STRUCT_MAX_GAP + 1


def pdir(cfg) -> Path:
    return esl_out(cfg) / "paper"


def heldout(cfg) -> pd.DataFrame:
    h = pd.read_csv(esl_out(cfg) / "step2" / "heldout_all.csv")
    return h[h.constraint == "cap30"].copy()


def toggle_pairs(h: pd.DataFrame, tab: pd.DataFrame, ds: str) -> list:
    """只開關差分：A = census A 在該目標、該折挑出的設定；B = 同樣的 census 參數（K、r、d、band、N、Ne），
    加上同目標、同折 C+D* 挑出的差分參數（g、pix）。"""
    out = []
    hm = h[(h.dataset == ds) & (h.set == "main")]
    for (ref, kind, tgt), g in hm.groupby(["ref", "target_kind", "target"]):
        a, c = g[g.method == "census_A"].iloc[0], g[g.method == "C+D*"].iloc[0]
        if not (a.reached and c.reached):
            continue
        A = {f: int(a[f"cfg_f{f}"]) for f in (0, 1)}
        C = {f: int(c[f"cfg_f{f}"]) for f in (0, 1)}
        B = {}
        cd = tab[tab.method == "C+D*"]
        for f in (0, 1):
            ra, rc = tab.loc[A[f]], tab.loc[C[f]]
            m = cd[(cd.K == ra.K) & (cd.r == ra.r) & (cd.d == ra.d) & (cd.band == ra.band) & (cd.N == ra.N) & (cd.Ne == ra.Ne)
                   & (cd.g == rc.g) & (cd.pix == rc.pix)]
            assert len(m) == 1, (ds, ref, tgt, f, len(m))
            B[f] = int(m.index[0])
        out.append(dict(ref=ref, target_kind=kind, target=float(tgt), A=A, B=B, C=C))
    return out


def needed_ids(h: pd.DataFrame, tab: pd.DataFrame, ds: str) -> list:
    x = h[h.dataset == ds]
    ids = {0}
    p = x[x.method.isin(PAPER)]
    ids |= {int(v) for v in pd.concat([p.cfg_f0, p.cfg_f1]).dropna()}
    c = x[(x.method == "C+D*") & (x.set == "main")]
    ids |= {int(v) for v in pd.concat([c.cfg_f0, c.cfg_f1]).dropna()}
    for t in toggle_pairs(h, tab, ds):
        ids |= set(t["A"].values()) | set(t["B"].values())
    return sorted(ids)


# ---------------------------------------------------------------- calls
def job_calls(args):
    from .data import load_video
    from .stage_c import _engine, outputs_for
    from .sweep import make_refs

    cfg, ds, video, ids = args
    t0 = time.time()
    v = load_video(cfg, ds, video)
    eng = _engine(cfg, v, make_refs(v))
    rows = all_rows(cfg, ds)
    calls = []
    for cid in ids:
        c = np.zeros(v.T, bool)
        c[outputs_for(eng, v, SimpleNamespace(**rows.loc[cid].to_dict()))[2]] = True
        calls.append(np.packbits(c))
    out = pdir(cfg) / "calls" / ds / f"{video}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, cfg_id=np.array(ids), calls=np.stack(calls), T=v.T)
    os.replace(tmp, out)
    return video, time.time() - t0


def cmd_calls(cfg, workers):
    h = heldout(cfg)
    jobs, names, sizes = [], [], []
    for ds in DATASETS:
        tab = all_rows(cfg, ds)
        ids = needed_ids(h, tab, ds)
        print(f"[{ds}] {len(ids)} configs", flush=True)
        for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            out = pdir(cfg) / "calls" / ds / f"{src.name}.npz"
            if out.exists() and list(np.load(out)["cfg_id"]) == ids:
                continue
            m = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds / src.name / "meta.json"
            jobs.append((cfg, ds, src.name, ids))
            names.append(f"{ds}/{src.name}")
            sizes.append(json.loads(m.read_text(encoding="utf-8"))["n_frames"])
    order = np.argsort(sizes)[::-1] if jobs else []
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from ..run import run_isolated

    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  paper calls {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        run_isolated(job_calls, jobs, workers, done, pdir(cfg) / "_tmp", names=names)
    print("done", flush=True)


# ---------------------------------------------------------------- 讀資料、算成本
def fixed_calls(row, dn, T):
    """fixed_skip / fixed_skip_E 的呼叫序列（和 engine.nxt_fixed / nxt_fixed_E 相同）。"""
    c = np.zeros(T, bool)
    k, N = 0, int(row.N)
    Ne = int(row.Ne) if row.method == "fixed_skip_E" else N
    while k < T:
        c[k] = True
        k += N if (row.method == "fixed_skip" or dn[k] > 0) else Ne
    return c


class DS:
    """一個資料集：每支影片的呼叫序列、偵測框數、present（≥ 門檻的臉）、每個設定的成本加總。"""

    def __init__(self, cfg, ds):
        self.cfg, self.ds = cfg, ds
        self.folds = assign_folds(cfg, ds)
        self.videos = sorted(self.folds)
        self.fold = np.array([self.folds[v] for v in self.videos])
        self.tab = all_rows(cfg, ds)
        self.U = n6cost.unit_costs(ds)
        self.calls, self.dn, self.pres, self.T = {}, {}, {}, {}
        self.mismatch_vs_events = 0
        self.checked_vs_events = 0
        for v in self.videos:
            z = np.load(pdir(cfg) / "calls" / ds / f"{v}.npz")
            T = int(z["T"])
            cl = np.unpackbits(z["calls"], axis=1, count=T).astype(bool)
            self.calls[v] = dict(zip((int(x) for x in z["cfg_id"]), cl))
            ecid, ecl, pr = load_calls(cfg, ds, v)
            for c, x in zip(ecid, ecl):                       # 和 P2 存的呼叫序列比（重疊的設定）
                if int(c) in self.calls[v]:
                    self.checked_vs_events += 1
                    self.mismatch_vs_events += int((self.calls[v][int(c)] != x).sum())
            self.pres[v] = pr
            self.T[v] = T
            self.dn[v] = n6cost.dets_count(cfg, ds, v, T)
        self._cost = {}
        self.entries = {v: [(s, e) for s, e in find_runs(self.pres[v]) if s >= R and (self.dn[v][s - R:s] == 0).all()]
                        for v in self.videos}

    def called(self, v, cid):
        if cid in self.calls[v]:
            return self.calls[v][cid]
        r = self.tab.loc[cid]
        if r.method in ("fixed_skip", "fixed_skip_E"):
            return fixed_calls(r, self.dn[v], self.T[v])
        raise KeyError((self.ds, v, cid))

    def trace(self, v, cid):
        r = self.tab.loc[cid]
        return n6cost.trace(r.method, self.called(v, cid), self.dn[v], r, self.U)

    def cost(self, v, cid) -> dict:
        key = (v, cid)
        if key not in self._cost:
            self._cost[key] = n6cost.summarize(self.trace(v, cid))
        return self._cost[key]

    def per_video(self, ids: dict, key="total") -> np.ndarray:
        """ids = {fold: cfg_id}：每支影片用它當留出時的設定，回傳 [V] 的 key 加總。"""
        return np.array([self.cost(v, ids[f])[key] for v, f in zip(self.videos, self.fold)])

    def frames(self) -> np.ndarray:
        return np.array([self.T[v] for v in self.videos], float)

    def ms(self, ids: dict, key="total") -> float:
        return float(self.per_video(ids, key).sum() / self.frames().sum() / 1e3)

    def entry_lat(self, ids: dict, min_len=0):
        """進場事件（前 30 幀偵測器完全沒有框）的延遲：[(video_index, length, latency 或 −1)]。"""
        out = []
        for i, (v, f) in enumerate(zip(self.videos, self.fold)):
            idx = np.flatnonzero(self.called(v, ids[f]))
            for s, e in self.entries[v]:
                if e - s < min_len:
                    continue
                j = np.searchsorted(idx, s)
                out.append((i, e - s, int(idx[j] - s) if j < len(idx) and idx[j] < e else -1))
        return out


def boot_idx(rng, V, n):
    return rng.integers(0, V, (n, V))


def ci(x):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def pct(x, d=1):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.{d}f}%"


def md_table(rows: list, cols: list) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def tgt_name(ref, kind, tgt):
    return f"偵測器 F1 ≥ {tgt:g}" if kind == "det" else f"人工標註 F1 −{tgt:g}"


# ---------------------------------------------------------------- 主表
def main_table(cfg, h, D):
    rows = []
    ef = pd.read_csv(esl_out(cfg) / "step2" / "every_frame.csv")
    for ds, d in D.items():
        x = h[(h.dataset == ds) & (h.set == "main")]
        for (ref, kind, tgt), g in x.groupby(["ref", "target_kind", "target"], sort=False):
            e = ef[(ef.dataset == ds) & (ef.ref == ref)].iloc[0]
            ids0 = {0: 0, 1: 0}
            rows.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, method="every_frame", reached=True,
                             call_rate=1.0, f1=float(e.all_f1), ms=d.ms(ids0), gate_ms=d.ms(ids0) - d.ms(ids0, "det"),
                             struct_bound=0, cfg_f0=0, cfg_f1=0))
            for m in PAPER:
                r = g[g.method == m].iloc[0]
                row = dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, method=m, reached=bool(r.reached))
                if r.reached:
                    ids = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
                    tot, det = d.ms(ids), d.ms(ids, "det")
                    sb = struct_max_gap(d.tab.loc[[ids[0], ids[1]]].reset_index())
                    row.update(call_rate=float(r.ho_call_rate), f1=float(r.ho_f1), ms=tot, gate_ms=tot - det, det_ms=det,
                               struct_bound=int(max(sb)), max_gap=int(r.ho_max_gap), cfg_f0=ids[0], cfg_f1=ids[1],
                               desc_f0=r.desc_f0, desc_f1=r.desc_f1)
                rows.append(row)
            vs = vigil_summary(cfg)
            if vs is not None:
                for m in VIGIL:
                    q = vs[(vs.dataset == ds) & (vs.ref == ref) & ((vs.target - tgt).abs() < 1e-9) & (vs.method == m)]
                    if not len(q):
                        continue
                    r = q.iloc[0]
                    row = dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, method=m, reached=bool(r.reached == r.seeds),
                               seeds=f"{int(r.reached)}/{int(r.seeds)}")
                    if r.reached:
                        row.update(call_rate=float(r.call_rate), f1=float(r.f1), ms=float(r.ms), gate_ms=float(r.ms - r.det_ms), det_ms=float(r.det_ms),
                                   struct_bound=29 if m == "vigil_adapt" else 3, max_gap=int(r.max_gap), call_rate_sd=float(r.call_rate_sd),
                                   f1_sd=float(r.f1_sd), ms_sd=float(r.ms_sd))
                    rows.append(row)
    T = pd.DataFrame(rows)
    # 相對 fixed 的每幀時間
    for (ds, ref, tgt), g in T.groupby(["dataset", "ref", "target"]):
        fx = g[g.method == "fixed_best"].ms.iloc[0]
        T.loc[g.index, "ms_vs_fixed"] = g.ms / fx - 1
    T.to_csv(pdir(cfg) / "paper_main.csv", index=False)
    return T


def main_md(T):
    out = []
    for (ds, ref, kind, tgt), g in T.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        out.append(f"### {DSN[ds]}，{tgt_name(ref, kind, tgt)}")
        out.append("")
        rows = []
        for r in g.itertuples():
            sv = getattr(r, "seeds", None)
            sv = sv if isinstance(sv, str) else None
            if not r.reached:
                rows.append({"方法": LB[r.method], "達標": "✗" + (f"（seed {sv}）" if sv else "")})
                continue
            sd = (lambda c, f: f" ± {f(getattr(r, c + '_sd'))}") if sv else (lambda c, f: "")   # noqa: E731
            rows.append({"方法": LB[r.method], "達標": "✓" + (f"（seed {sv}）" if sv else ""),
                         "呼叫率": pct(r.call_rate, 2) + sd("call_rate", lambda x: f"{100 * x:.2f}"),
                         "F1（留出）": fmt(r.f1, 3) + sd("f1", lambda x: f"{x:.3f}"),
                         "每幀時間（ms）": fmt(r.ms, 3) + sd("ms", lambda x: f"{x:.3f}"), "其中閘門（ms）": fmt(r.gate_ms, 3),
                         "相對 fixed": "—" if r.method == "fixed_best" else f"{100 * r.ms_vs_fixed:+.0f}%",
                         "結構上限（幀）": int(r.struct_bound)})
        out.append(md_table(rows, ["方法", "達標", "呼叫率", "F1（留出）", "每幀時間（ms）", "其中閘門（ms）", "相對 fixed", "結構上限（幀）"]))
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------- Pareto
def pareto(cfg, h, D, T):
    rows = []
    ef = pd.read_csv(esl_out(cfg) / "step2" / "every_frame.csv")
    for ds, d in D.items():
        x = h[(h.dataset == ds) & h.method.isin(PAPER) & h.reached]
        for r in x.itertuples():
            ids = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
            rows.append(dict(dataset=ds, ref=r.ref, set=r.set, target_kind=r.target_kind, target=r.target, method=r.method,
                             cfg_f0=ids[0], cfg_f1=ids[1], call_rate=float(r.ho_call_rate), f1=float(r.ho_f1), ms=d.ms(ids)))
        vs = vigil_summary(cfg)
        if vs is not None:                       # VIGIL-Original：原文設定點（呼叫率固定約 25%，和目標無關），每張圖一個點
            for ref in sorted(set(x.ref)):
                q = vs[(vs.dataset == ds) & (vs.ref == ref) & (vs.method == "vigil_orig") & (vs.reached == vs.seeds)]
                if len(q):
                    r = q.iloc[0]
                    rows.append(dict(dataset=ds, ref=ref, set="point", target_kind="", target=np.nan, method="vigil_orig", cfg_f0=-1, cfg_f1=-1,
                                     call_rate=float(r.call_rate), f1=float(r.f1), ms=float(r.ms)))
        vp = vigil_pareto(cfg)
        if vp is not None:
            for r in vp[vp.dataset == ds].itertuples():
                k = int(round(r.target * 1000))
                rows.append(dict(dataset=ds, ref=r.ref, set=r.set, target_kind=r.target_kind, target=r.target, method="vigil_adapt",
                                 cfg_f0=-k, cfg_f1=-k, call_rate=float(r.call_rate), f1=float(r.f1), ms=float(r.ms)))
        for ref in sorted(set(x.ref)):
            e = ef[(ef.dataset == ds) & (ef.ref == ref)].iloc[0]
            rows.append(dict(dataset=ds, ref=ref, set="ref", target_kind="", target=np.nan, method="every_frame", cfg_f0=0, cfg_f1=0,
                             call_rate=1.0, f1=float(e.all_f1), ms=d.ms({0: 0, 1: 0})))
    P = pd.DataFrame(rows)
    P.to_csv(pdir(cfg) / "paper_pareto.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    style()
    for (ds, ref), g in P.groupby(["dataset", "ref"]):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
        for m in ["every_frame"] + PAPER + ["vigil_adapt", "vigil_orig"]:
            q = g[g.method == m].drop_duplicates(["cfg_f0", "cfg_f1"])
            if not len(q):
                continue
            for ax, xc, sc in ((axes[0], "call_rate", 100.0), (axes[1], "ms", 1.0)):
                q2 = q.sort_values(xc)
                ax.plot(q2[xc] * sc, q2.f1, color=COLOR[m], marker=MARK[m], ms=9 if m in ("every_frame", "vigil_orig") else 5,
                        lw=1.6 if m == "census_A" else 1.2, label=LB[m], ls="none" if m == "vigil_orig" else "-", mec="white", mew=0.6,
                        zorder=3 if m == "census_A" else 2)
        axes[0].set_xscale("log")
        axes[0].set_xlabel("呼叫率（%，對數）")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("每幀時間（ms，N6 板上成本模型，對數）")
        for ax in axes:
            ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.grid(True, color="#e6e5e0", lw=0.6)
        axes[0].set_ylabel("偵測器為參考的 F1（留出）" if ref == "det" else "人工標註為參考的 F1（留出）")
        fig.suptitle(f"{DSN[ds]}：Pareto（16 px、最長不呼叫上限 29 幀）", fontsize=9, color="#52514e")
        h1, l1 = axes[1].get_legend_handles_labels()
        fig.legend(h1, l1, loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.1, 1, 0.95))
        fig.savefig(pdir(cfg) / f"paper_pareto_{ds}_{ref}.png", dpi=200)
        plt.close(fig)
    return P


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False,
                         "font.sans-serif": ["Microsoft JhengHei", "DejaVu Sans"], "axes.unicode_minus": False})


# ---------------------------------------------------------------- 消融 1：census A vs 定期
def ablation_periodic(cfg, D, n_boot):
    rows = []
    rng_t = np.random.default_rng(3)
    for ds, dd in D.items():
        d = Data(cfg, ds)
        tmp = []
        ablation(cfg, d, tmp, n_boot, np.random.default_rng(2), pairs=[("census_A", "fixed_best"), ("census_A", "fixed_skip")])
        for r in tmp:
            if r["constraint"] != "cap30" or not r.get("reached"):
                continue
            A = {0: int(r["cfg_a"][0]), 1: int(r["cfg_a"][1])}
            B = {0: int(r["cfg_b"][0]), 1: int(r["cfg_b"][1])}
            ta, tb = dd.per_video(A), dd.per_video(B)
            ix = boot_idx(rng_t, len(ta), n_boot)
            ratio = ta.sum() / tb.sum()
            rb = ta[ix].sum(1) / tb[ix].sum(1)
            fr = dd.frames().sum()
            row = {k: r[k] for k in ("dataset", "ref", "target_kind", "target", "method", "baseline", "call_ratio", "call_ratio_lo",
                                     "call_ratio_hi", "f1_a", "f1_b", "f1_diff", "f1_diff_lo", "f1_diff_hi", "call_rate_a", "call_rate_b")}
            row.update(cfg_a=f"{A[0]}/{A[1]}", cfg_b=f"{B[0]}/{B[1]}", ms_a=ta.sum() / fr / 1e3, ms_b=tb.sum() / fr / 1e3,
                       time_ratio=ratio, time_ratio_lo=ci(rb)[0], time_ratio_hi=ci(rb)[1])
            rows.append(row)
    A = pd.DataFrame(rows)
    A.to_csv(pdir(cfg) / "paper_ablation_periodic.csv", index=False)
    return A


def ablation_periodic_md(A, B=None):
    """B（選配）：census A vs SAD 的列，接在同一個目標的 fixed 兩列後面；SAD 不報每幀時間。"""
    rows = []
    key = lambda r: (r.dataset, r.ref, r.target_kind, round(float(r.target), 9))  # noqa: E731
    extra = {key(b): b for b in B.itertuples()} if B is not None and len(B) else {}
    recs = list(A.itertuples())
    for i, r in enumerate(recs):
        rows.append({"資料集": DSN[r.dataset], "目標": tgt_name(r.ref, r.target_kind, r.target), "比較": f"census A vs {LB[r.baseline]}",
                     "呼叫率 A / 基準": f"{pct(r.call_rate_a, 2)} / {pct(r.call_rate_b, 2)}",
                     "呼叫比 [95% CI]": f"{r.call_ratio:.2f} [{r.call_ratio_lo:.2f}, {r.call_ratio_hi:.2f}]",
                     "每幀時間 A / 基準（ms）": f"{r.ms_a:.3f} / {r.ms_b:.3f}",
                     "時間比 [95% CI]": f"{r.time_ratio:.2f} [{r.time_ratio_lo:.2f}, {r.time_ratio_hi:.2f}]",
                     "F1 差 A − 基準 [95% CI]": f"{r.f1_diff:+.3f} [{r.f1_diff_lo:+.3f}, {r.f1_diff_hi:+.3f}]"})
        b = extra.get(key(r))
        if b is not None and (i + 1 == len(recs) or key(recs[i + 1]) != key(r)):
            rows.append({"資料集": DSN[b.dataset], "目標": tgt_name(b.ref, b.target_kind, b.target), "比較": f"census A vs {LB[b.baseline]}",
                         "呼叫率 A / 基準": f"{pct(b.call_rate_a, 2)} / {pct(b.call_rate_b, 2)}",
                         "呼叫比 [95% CI]": f"{b.call_ratio:.2f} [{b.call_ratio_lo:.2f}, {b.call_ratio_hi:.2f}]",
                         "每幀時間 A / 基準（ms）": f"{b.ms_a:.3f} / —", "時間比 [95% CI]": "—",
                         "F1 差 A − 基準 [95% CI]": f"{b.f1_diff:+.3f} [{b.f1_diff_lo:+.3f}, {b.f1_diff_hi:+.3f}]"})
    return md_table(rows, ["資料集", "目標", "比較", "呼叫率 A / 基準", "呼叫比 [95% CI]", "每幀時間 A / 基準（ms）", "時間比 [95% CI]",
                           "F1 差 A − 基準 [95% CI]"])


# ---------------------------------------------------------------- 消融 1b：同樣取樣點，census 比對換成 SAD（2026-12-23 使用者決定放進表）
SAD_DIR = "ablation_sad"          # scripts/esl/ablation_sad.py 的輸出（<results>/ablation_sad/）


def ablation_sad(cfg, n_boot, A1):
    """census A vs SAD（同樣取樣點、K、N、Ne、band；SAD 的 r、τ 在訓練折挑）。只列偵測器 F1 ≥ 0.95 與人工標註目標；
    F1 0.90 不列（SAD 的最佳設定等於關掉閘門，見 checks.json 的 f090_vs_timeout）。SAD 的 N6 單位成本沒實測，不報每幀時間。
    CI 和 analyze.ablation 同一套（依影片重抽、兩邊同一組重抽），亂數另用 default_rng(4)，不影響其他消融的 CI。"""
    sd = esl_out(cfg) / SAD_DIR
    pj = json.loads((sd / "plan.json").read_text(encoding="utf-8"))
    S = pd.read_csv(sd / "ablation_sad.csv")
    taus, rs = pj["taus"], [float(x) for x in cfg["methods"]["census_gate"]["r"]]
    rng = np.random.default_rng(4)
    rows = []
    for ds in DATASETS:
        d = Data(cfg, ds)
        bases = [tuple(b) for b in pj["plans"][ds]["bases"]]
        Msad, keys = [], None
        for v in d.videos:
            with np.load(sd / "per_video" / ds / f"{v}.npz") as z:
                assert [str(c) for c in z["cols"]] == d.cols, (ds, v)
                Msad.append(z["M_sad"])
                keys = keys or [tuple(int(x) for x in k) for k in z["sad_keys"]]
        Msad = np.stack(Msad)                                                     # [V, combos, cols]
        kidx = {k: i for i, k in enumerate(keys)}
        ic = d.cols.index("n_calls")
        for r in S[S.dataset == ds].itertuples():
            if (r.ref == "det" and r.target < 0.95 - 1e-9) or not r.sad_reached:
                continue
            sel_c, sel_s = {}, {}
            for f in (0, 1):
                pr = [x for x in pj["plans"][ds]["rows"] if x["ref"] == r.ref and x["kind"] == r.target_kind
                      and abs(x["val"] - r.target) < 1e-9 and x["test_fold"] == f][0]
                sel_c[f] = int(pr["cfg_id"])
                sel_s[f] = kidx[(int(pr["base"]), rs.index(float(getattr(r, f"r_f{f}"))), taus.index(float(getattr(r, f"tau_f{f}"))))]
            # census A 的兩折設定要和表裡 census A vs fixed 那列相同
            a1 = A1[(A1.dataset == ds) & (A1.ref == r.ref) & (A1.target_kind == r.target_kind) & (np.isclose(A1.target, r.target))]
            assert len(a1) and (a1.cfg_a == f"{sel_c[0]}/{sel_c[1]}").all(), (ds, r.ref, r.target)
            P = d.per_video([sel_c[0], sel_c[1]])                                 # [V, 2, cols]
            fa = np.where(d.fold[:, None] == 0, P[:, 0], P[:, 1])
            fb = np.where(d.fold[:, None] == 0, Msad[:, sel_s[0]], Msad[:, sel_s[1]])
            V = len(d.videos)
            idx = rng.integers(0, V, (n_boot, V))

            def stats(ix):
                A, B = fa[ix].sum(-2), fb[ix].sum(-2)
                ma, mb = metrics(A, d.cols, r.ref), metrics(B, d.cols, r.ref)
                return A[..., ic] / B[..., ic], ma["f1"], mb["f1"], ma["f1"] - mb["f1"], ma["call_rate"], mb["call_rate"]
            full, boot = stats(np.arange(V)), stats(idx)
            row = dict(dataset=ds, ref=r.ref, target_kind=r.target_kind, target=r.target, method="census_A", baseline="sad_same_points",
                       cfg_a=f"{sel_c[0]}/{sel_c[1]}", cfg_b=f"{r.sad_desc_f0} / {r.sad_desc_f1}",
                       ms_a=float(a1.ms_a.iloc[0]), ms_b=np.nan, time_ratio=np.nan, time_ratio_lo=np.nan, time_ratio_hi=np.nan)
            for nm, x, bx in zip(["call_ratio", "f1_a", "f1_b", "f1_diff", "call_rate_a", "call_rate_b"], full, boot):
                row[nm] = float(x)
                row[nm + "_lo"], row[nm + "_hi"] = (float(v) for v in np.nanpercentile(bx, [2.5, 97.5]))
            # 和 ablation_sad.csv 的留出數字一致
            assert np.isclose(row["call_rate_b"], r.sad_call_rate) and np.isclose(row["f1_b"], r.sad_f1), (ds, r.ref, r.target)
            assert np.isclose(row["call_rate_a"], r.census_call_rate) and np.isclose(row["f1_a"], r.census_f1), (ds, r.ref, r.target)
            rows.append(row)
    A = pd.DataFrame(rows)
    A.to_csv(pdir(cfg) / "paper_ablation_sad.csv", index=False)
    return A


def ablation_sad_note(cfg, A1) -> str:
    sd = esl_out(cfg) / SAD_DIR
    S = pd.read_csv(sd / "ablation_sad.csv")
    chk = json.loads((sd / "checks.json").read_text(encoding="utf-8"))
    s90 = S[(S.ref == "det") & np.isclose(S.target, 0.90)]
    fx = A1[(A1.ref == "det") & np.isclose(A1.target, 0.90) & (A1.baseline == "fixed_skip")]
    taus = sorted({float(t) for t in pd.concat([s90.tau_f0, s90.tau_f1])})
    same = "、".join(f"{DSN[ds]} 測試折 {c['test_fold']}（τ = {c['tau']:g}）"
                     for ds in DATASETS for c in chk[ds].get("f090_vs_timeout", []) if c["frames_differ"] == 0)
    diff = "；".join(f"{DSN[ds]} 測試折 {c['test_fold']}（τ = {c['tau']:g}）呼叫 {c['calls_selected']} 次，只剩逾時是 {c['calls_timeout_only']} 次"
                     for ds in DATASETS for c in chk[ds].get("f090_vs_timeout", []) if c["frames_differ"] != 0)
    return ("「SAD（同樣取樣點）」列：取樣點、K、N、Ne、band 都用 census A 在該訓練折挑出的值，只把每點 5×5 census 碼的漢明距離換成"
            "每點 5×5 區塊的 SAD（失效：SAD > 25·τ）；SAD 的 r、τ 在訓練折上掃（`scripts/esl/ablation_sad.py`，結果 `ablation_sad/`）。"
            "SAD 在 N6 上的單位成本沒有實測，所以不報每幀時間。\n\n"
            "內文用（偵測器 F1 0.90 不列入表）：F1 0.90 時 SAD 在訓練折挑到的 τ 是 " + "、".join(f"{t:g}" for t in taus) +
            "（每個像素平均差這麼多灰階才算失效），等於把閘門關掉，只剩逾時，和 fixed 1/30 相同："
            + "、".join(f"{DSN[x.dataset]} SAD 呼叫率 {pct(x.sad_call_rate, 2)}、fixed_skip（純定期）{pct(fx[fx.dataset == x.dataset].call_rate_b.iloc[0], 2)}"
                       for x in s90.itertuples()) +
            f"；逐幀和只剩逾時相同的：{same}" + (f"；{diff}" if diff else "") + "（`ablation_sad/checks.json`）。"
            "census 的 d 最大是 8（漢明距離最大 24），網格裡沒有關掉閘門的選項。\n\n"
            "內文用（可能原因，沒有驗證）：census 碼只看每個鄰點和中心的大小關係，不受整體亮度、增益變化影響；SAD 直接比灰階值，會受影響。")


# ---------------------------------------------------------------- 消融 2：只開關差分
def ablation_toggle(cfg, h, D, n_boot):
    rows = []
    rng = np.random.default_rng(4)
    for ds, dd in D.items():
        d = Data(cfg, ds)
        for t in toggle_pairs(h, dd.tab, ds):
            A, B = t["A"], t["B"]
            P = d.per_video([A[0], A[1], B[0], B[1]])
            fa = np.where(d.fold[:, None] == 0, P[:, 0], P[:, 1])
            fb = np.where(d.fold[:, None] == 0, P[:, 2], P[:, 3])
            assert list(d.videos) == list(dd.videos)
            ref = t["ref"]
            ma, mb = metrics(fa.sum(0), d.cols, ref), metrics(fb.sum(0), d.cols, ref)
            ta, tb = dd.per_video(A), dd.per_video(B)
            ea, eb = dd.per_video(A, "empty_frames"), dd.per_video(B, "empty_frames")
            V = len(ta)
            ix = boot_idx(rng, V, n_boot)
            tr_b = tb[ix].sum(1) / ta[ix].sum(1)
            fbs = metrics(fb[ix].sum(1), d.cols, ref)["f1"] - metrics(fa[ix].sum(1), d.cols, ref)["f1"]
            fr = dd.frames().sum()
            row = dict(dataset=ds, ref=ref, target_kind=t["target_kind"], target=t["target"], cfg_A=f"{A[0]}/{A[1]}", cfg_B=f"{B[0]}/{B[1]}",
                       same_as_selected_cdstar=(B == t["C"]), call_rate_A=float(ma["call_rate"]), call_rate_B=float(mb["call_rate"]),
                       f1_A=float(ma["f1"]), f1_B=float(mb["f1"]), f1_diff=float(mb["f1"] - ma["f1"]), f1_diff_lo=ci(fbs)[0],
                       f1_diff_hi=ci(fbs)[1], ms_A=ta.sum() / fr / 1e3, ms_B=tb.sum() / fr / 1e3, time_ratio=tb.sum() / ta.sum(),
                       time_ratio_lo=ci(tr_b)[0], time_ratio_hi=ci(tr_b)[1], empty_state_A=ea.sum() / fr, empty_state_B=eb.sum() / fr,
                       desc_B0=_desc(dd.tab, B[0]), desc_B1=_desc(dd.tab, B[1]))
            la = dd.entry_lat(A, R)
            lb = dd.entry_lat(B, R)
            if la:
                vi = np.array([x[0] for x in la])
                xa = np.array([x[2] for x in la], float)
                xb = np.array([x[2] for x in lb], float)
                row.update(entries_ge30=len(la), missed_A=int((xa < 0).sum()), missed_B=int((xb < 0).sum()))
                ok = (xa >= 0) & (xb >= 0)
                row.update(lat_med_A=float(np.median(xa[ok])), lat_med_B=float(np.median(xb[ok])), lat_p95_A=float(np.percentile(xa[ok], 95)),
                           lat_p95_B=float(np.percentile(xb[ok], 95)), lat_max_A=float(xa[ok].max()), lat_max_B=float(xb[ok].max()),
                           lat_mean_diff=float((xb[ok] - xa[ok]).mean()))
                bs_md, bs_med = [], []
                for k in range(n_boot):
                    pick = np.concatenate([np.flatnonzero((vi == j) & ok) for j in ix[k]]) if len(vi) else np.zeros(0, int)
                    if len(pick):
                        bs_md.append((xb[pick] - xa[pick]).mean())
                        bs_med.append(np.median(xb[pick]) - np.median(xa[pick]))
                row.update(lat_mean_diff_lo=ci(bs_md)[0], lat_mean_diff_hi=ci(bs_md)[1],
                           lat_med_diff=float(np.median(xb[ok]) - np.median(xa[ok])), lat_med_diff_lo=ci(bs_med)[0],
                           lat_med_diff_hi=ci(bs_med)[1])
            else:
                row.update(entries_ge30=0)
            rows.append(row)
    A = pd.DataFrame(rows)
    A.to_csv(pdir(cfg) / "paper_ablation_diff_toggle.csv", index=False)
    return A


def _desc(tab, cid):
    r = tab.loc[cid]
    keys = [k for k in ("N", "Ne", "K", "r", "d", "band", "g", "pix") if k in r and r[k] == r[k]]
    return f"{r.method}(" + ", ".join(f"{k}={r[k]:g}" for k in keys) + ")"


def ablation_toggle_md(A):
    rows = []
    for r in A.itertuples():
        lat = "—（沒有進場事件）"
        if getattr(r, "entries_ge30", 0):
            lat = (f"{r.lat_med_A:g} → {r.lat_med_B:g}（差 {r.lat_med_diff:+g} [{r.lat_med_diff_lo:+g}, {r.lat_med_diff_hi:+g}]）；"
                   f"P95 {r.lat_p95_A:.1f} → {r.lat_p95_B:.1f}；最大 {r.lat_max_A:g} → {r.lat_max_B:g}")
        rows.append({"資料集": DSN[r.dataset], "目標": tgt_name(r.ref, r.target_kind, r.target),
                     "呼叫率 關 → 開": f"{pct(r.call_rate_A, 2)} → {pct(r.call_rate_B, 2)}",
                     "F1 差（開 − 關）[95% CI]": f"{r.f1_diff:+.4f} [{r.f1_diff_lo:+.4f}, {r.f1_diff_hi:+.4f}]",
                     "每幀時間 關 → 開（ms）": f"{r.ms_A:.3f} → {r.ms_B:.3f}",
                     "時間比 開/關 [95% CI]": f"{r.time_ratio:.3f} [{r.time_ratio_lo:.3f}, {r.time_ratio_hi:.3f}]",
                     "≥ 30 幀進場延遲中位數 關 → 開（幀）": lat})
    return md_table(rows, ["資料集", "目標", "呼叫率 關 → 開", "F1 差（開 − 關）[95% CI]", "每幀時間 關 → 開（ms）", "時間比 開/關 [95% CI]",
                           "≥ 30 幀進場延遲中位數 關 → 開（幀）"])


# ---------------------------------------------------------------- 每幀成本 vs 空畫面比例
def empty_curve(cfg, h, D, ds="ami", target=None):
    target = float(cfg["esl"]["targets"]["primary_det"]) if target is None else target
    d = D[ds]
    x = h[(h.dataset == ds) & (h.set == "main") & (h.ref == "det") & ((h.target - target).abs() < 1e-9)]
    rows = []
    for m in ["every_frame"] + PAPER + ["C+D*"]:
        if m == "every_frame":
            ids = {0: 0, 1: 0}
        else:
            r = x[x.method == m].iloc[0]
            if not r.reached:
                continue
            ids = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
        fc, ff = d.per_video(ids, "face_cost").sum(), d.per_video(ids, "face_frames").sum()
        ec, efr = d.per_video(ids, "empty_cost").sum(), d.per_video(ids, "empty_frames").sum()
        tot, fr = d.per_video(ids).sum(), d.frames().sum()
        if m == "every_frame":       # 每幀都跑沒有狀態之分
            fc, ff, ec, efr = tot, fr, tot, fr
        rows.append(dict(method=m, cfg_f0=ids[0], cfg_f1=ids[1], c_face_ms=fc / ff / 1e3, c_empty_ms=ec / efr / 1e3,
                         p_actual=efr / fr if m != "every_frame" else np.nan, ms_actual=tot / fr / 1e3,
                         face_frames=int(ff), empty_frames=int(efr)))
    vs = vigil_summary(cfg)
    if vs is not None:
        q = vs[(vs.dataset == ds) & (vs.ref == "det") & ((vs.target - target).abs() < 1e-9) & (vs.method == "vigil_adapt")]
        if len(q) and q.iloc[0].reached == q.iloc[0].seeds:
            r = q.iloc[0]
            rows.append(dict(method="vigil_adapt", cfg_f0=-1, cfg_f1=-1, c_face_ms=float(r.c_face_ms), c_empty_ms=float(r.c_empty_ms),
                             p_actual=float(r.p_empty), ms_actual=float(r.ms), face_frames=np.nan, empty_frames=np.nan))
    C = pd.DataFrame(rows)
    C.to_csv(pdir(cfg) / f"paper_empty_curve_{ds}.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    style()
    p = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for r in C.itertuples():
        y = (1 - p) * r.c_face_ms + p * r.c_empty_ms
        ax.plot(p * 100, y, color=COLOR[r.method], lw=1.8 if r.method == "census_A" else 1.2, ls="--" if r.method in ("C+D*", "every_frame") else "-",
                label=LB[r.method], zorder=3 if r.method == "census_A" else 2)
        if np.isfinite(r.p_actual):
            ax.plot([r.p_actual * 100], [r.ms_actual], marker=MARK[r.method], color=COLOR[r.method], ms=5, mec="white", mew=0.6, zorder=4)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("沒臉狀態的幀比例（%）")
    ax.set_ylabel("每幀時間（ms，N6 板上成本模型，對數）")
    ax.grid(True, color="#e6e5e0", lw=0.6)
    pa = C[C.method == "census_A"].p_actual.iloc[0] * 100
    ax.axvline(pa, color="#8a8984", lw=0.8, ls=":")
    ax.text(pa + 1, ax.get_ylim()[0] * 1.15, f"AMI 實際約 {pa:.0f}%", fontsize=7, color="#52514e")
    ax.set_title(f"{DSN[ds]}：每幀時間 vs 空畫面比例（偵測器 F1 至少 {target:g} 挑出的設定；點 = 實際值）", fontsize=8, color="#52514e")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(pdir(cfg) / f"paper_empty_curve_{ds}.png", dpi=200)
    plt.close(fig)
    return C


# ---------------------------------------------------------------- census A vs C+D*（主方法評估）
def censusA_vs_cdstar(cfg, h, D):
    rows, paired = [], []
    for ds, d in D.items():
        x = h[(h.dataset == ds) & (h.set == "main")]
        for (ref, kind, tgt), g in x.groupby(["ref", "target_kind", "target"], sort=False):
            for m in ("fixed_best", "census_A", "C+D*"):
                r = g[g.method == m].iloc[0]
                if not r.reached:
                    continue
                ids = {0: int(r.cfg_f0), 1: int(r.cfg_f1)}
                fr = d.frames().sum()
                n_diff = n_hit = emp_calls = 0
                for v, f in zip(d.videos, d.fold):
                    tr = d.trace(v, ids[f])
                    c = d.called(v, ids[f])
                    dm = tr["reason"] == "diff"
                    n_diff += int(dm.sum())
                    n_hit += int((dm & (d.dn[v] > 0)).sum())
                    emp_calls += int((c & tr["empty"]).sum())
                la = d.entry_lat(ids)
                lat = np.array([z[2] for z in la], float)
                okk = lat >= 0
                la30 = np.array([z[2] for z in la if z[1] >= R], float)
                ef = d.per_video(ids, "empty_frames").sum()
                rows.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, method=m, call_rate=float(r.ho_call_rate),
                                 f1=float(r.ho_f1), empty_state=ef / fr, ms=d.ms(ids), ms_det=d.ms(ids, "det"),
                                 ms_census_verify=d.ms(ids, "census_verify"), ms_census_select=d.ms(ids, "census_select"),
                                 ms_diff=d.ms(ids, "diff"), ms_diff_ref=d.ms(ids, "diff_ref"),
                                 empty_calls_per_1k_empty=1e3 * emp_calls / max(ef, 1), diff_calls=n_diff, diff_calls_found_face=n_hit,
                                 entries=len(lat), entries_missed=int((~okk).sum()),
                                 lat_med=float(np.median(lat[okk])) if okk.any() else np.nan,
                                 lat_p95=float(np.percentile(lat[okk], 95)) if okk.any() else np.nan,
                                 lat_max=float(lat[okk].max()) if okk.any() else np.nan,
                                 entries_ge30=len(la30), missed_ge30=int((la30 < 0).sum()),
                                 lat30_med=float(np.median(la30[la30 >= 0])) if (la30 >= 0).any() else np.nan,
                                 lat30_p95=float(np.percentile(la30[la30 >= 0], 95)) if (la30 >= 0).any() else np.nan,
                                 lat30_max=float(la30[la30 >= 0].max()) if (la30 >= 0).any() else np.nan))
            a, c = g[g.method == "census_A"].iloc[0], g[g.method == "C+D*"].iloc[0]
            if a.reached and c.reached:
                la = d.entry_lat({0: int(a.cfg_f0), 1: int(a.cfg_f1)})
                lc = d.entry_lat({0: int(c.cfg_f0), 1: int(c.cfg_f1)})
                for (vi, L, xa), (_, _, xc) in zip(la, lc):
                    paired.append(dict(dataset=ds, ref=ref, target_kind=kind, target=tgt, video=d.videos[vi], length=L, lat_A=xa, lat_C=xc))
    S = pd.DataFrame(rows)
    S.to_csv(pdir(cfg) / "censusA_vs_cdstar_summary.csv", index=False)
    Pp = pd.DataFrame(paired)
    Pp.to_csv(pdir(cfg) / "censusA_vs_cdstar_entry_paired.csv", index=False)
    ev = []
    for ds, d in D.items():
        fr = d.frames().sum()
        ent = [e for v in d.videos for e in d.entries[v]]
        ev.append(dict(dataset=ds, frames=int(fr), empty_frame_frac=sum(int((d.dn[v] == 0).sum()) for v in d.videos) / fr,
                       entries=len(ent), entries_ge30=sum(1 for s, e in ent if e - s >= R),
                       videos_with_entry=sum(1 for v in d.videos if d.entries[v]),
                       videos_with_entry_ge30=sum(1 for v in d.videos if any(e - s >= R for s, e in d.entries[v])),
                       short_len_hist=json.dumps({int(k): int(n) for k, n in zip(*np.unique([e - s for s, e in ent if e - s < R], return_counts=True))})))
    E = pd.DataFrame(ev)
    E.to_csv(pdir(cfg) / "censusA_vs_cdstar_events.csv", index=False)
    return S, Pp, E


# ---------------------------------------------------------------- E4 模型驗證
E4_TAGS = {"fixed_best": "fixed_best", "frame_diff_T": "frame_diff_T", "C+D*": "CpDs", "census_A": "census_A"}


def e4_check(cfg, D):
    rows = []
    N6 = PROJECT_ROOT / "results" / "n6"
    for ds, d in D.items():
        ref = dict(np.load(N6 / "P5_reference" / f"{ds}.npz"))
        pa = N6 / "P5_reference" / f"{ds}_census_A.npz"
        if pa.exists():
            ref.update(dict(np.load(pa)))
        for m, tag in E4_TAGS.items():
            for c in range(int(ref["n_clips"])):
                f = N6 / "E4_logs" / f"e4_{ds}_c{c}_{tag}.csv"
                if not f.exists() or f"c{c}_{m}_cfg" not in ref:
                    continue
                x = pd.read_csv(f)
                cid = int(ref[f"c{c}_{m}_cfg"])
                r = d.tab.loc[cid]
                for rep, g in x.groupby("rep"):
                    g = g.sort_values("frame")
                    called = g.called.to_numpy().astype(bool)
                    dn = np.where(called, g.n.to_numpy(), 0)
                    tr = n6cost.trace(r.method, called, dn, r, d.U)
                    hz = float(g.cpu_hz.iloc[0])
                    meas = ((g.t_gate + g.t_key + np.where(called, g.t_a + g.t_b + g.t_c, 0)) / hz * 1e3).to_numpy()
                    gmeas = ((g.t_gate + g.t_key) / hz * 1e3).to_numpy()
                    pred = tr["total"] / 1e3
                    rows.append(dict(dataset=ds, clip=c, method=m, rep=int(rep), cfg_id=cid, frames=len(g), pred_ms=pred.mean(), meas_ms=meas.mean(),
                                     err=pred.mean() / meas.mean() - 1, gate_pred_ms=(pred - tr["comp"]["det"] / 1e3).mean(),
                                     gate_meas_ms=gmeas.mean()))
    E = pd.DataFrame(rows)
    E.to_csv(pdir(cfg) / "paper_e4_model_check.csv", index=False)
    return E


# ---------------------------------------------------------------- 能量（P10，計畫書 4.6.3；2026-12-27）
# 能量 = 實測常數（gate_sim/esl/energy.py）＋成本模型（n6cost 的分項時間，和每幀時間同一份呼叫序列）
EN_NOTE = {"statues_T", "kalman", "vigil_adapt", "vigil_orig"}    # 加註：能量由實測閘門能量和模型算出，沒有板上整體驗證點（2026-12-22 定）
EN_FIELDS = ("whole_mJ", "above_mJ", "gate_mJ", "det_mJ", "base_mJ", "whole_sdA_mJ", "above_sdA_mJ")


def _en_ready():
    from . import energy as en
    return [ds for ds in DATASETS if en.available(ds)]


def _comp_sum(d, ids):
    return {k: float(d.per_video(ids, k).sum()) for k in n6cost.COMPONENTS}, float(d.frames().sum())


def _vigil_seeds(cfg):
    p = esl_out(cfg) / "vigil" / "vigil_heldout.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p)
    return r[(r.version == "adapt") & (r.rule == "val")]


def _en_mean(ds, recs):
    """VIGIL：每個 seed 的 (ms, det_ms) → 每幀能量，回傳平均和 seed 間標準差。"""
    from . import energy as en
    es = [en.frame_energy(en.vigil_comp(ds, ms, dm), 1.0, ds) for ms, dm in recs]
    out = {k: float(np.mean([e[k] for e in es])) for k in EN_FIELDS}
    out["whole_sd_seed_mJ"] = float(np.std([e["whole_mJ"] for e in es], ddof=1)) if len(es) > 1 else np.nan
    out["above_sd_seed_mJ"] = float(np.std([e["above_mJ"] for e in es], ddof=1)) if len(es) > 1 else np.nan
    return out


def energy_table(cfg, D, T):
    """能量表：主表的每一列（方法 × 目標）→ 每幀能量兩欄（整板、扣掉底線）。"""
    from . import energy as en
    ready = _en_ready()
    vh = _vigil_seeds(cfg)
    rows = []
    for r in T.itertuples():
        if r.dataset not in ready:
            continue
        row = dict(dataset=r.dataset, ref=r.ref, target_kind=r.target_kind, target=r.target, method=r.method, reached=bool(r.reached),
                   call_rate=getattr(r, "call_rate", np.nan), f1=getattr(r, "f1", np.nan), ms=getattr(r, "ms", np.nan), note=r.method in EN_NOTE)
        if r.reached and (r.method == "every_frame" or r.method in PAPER):
            comp, Tf = _comp_sum(D[r.dataset], {0: int(r.cfg_f0), 1: int(r.cfg_f1)})
            row.update(en.frame_energy(comp, Tf, r.dataset))
        elif r.reached and r.method == "vigil_adapt":
            q = vh[(vh.dataset == r.dataset) & (vh.ref == r.ref) & (vh.set == "main") & ((vh.target - r.target).abs() < 1e-9) & vh.reached]
            row.update(_en_mean(r.dataset, list(zip(q.ms, q.det_ms))), seeds=len(q))
        rows.append(row)
    E = pd.DataFrame(rows)
    for _, g in E.groupby(["dataset", "ref", "target"]):
        ef = g[g.method == "every_frame"].iloc[0]
        E.loc[g.index, "whole_vs_every"] = g.whole_mJ / ef.whole_mJ - 1
        E.loc[g.index, "above_vs_every"] = g.above_mJ / ef.above_mJ - 1
    E.to_csv(pdir(cfg) / "paper_energy.csv", index=False)
    return E


def energy_md(E):
    out = []
    for (ds, ref, kind, tgt), g in E.groupby(["dataset", "ref", "target_kind", "target"], sort=False):
        out += [f"### {DSN[ds]}，{tgt_name(ref, kind, tgt)}", ""]
        rows = []
        for r in g.itertuples():
            name = LB[r.method] + ("†" if r.note else "")
            if not r.reached:
                rows.append({"方法": name, "達標": "✗"})
                continue
            sv = r.method == "vigil_adapt"
            sd = (lambda c, d: f" ± {getattr(r, c):.{d}f}") if sv else (lambda c, d: "")   # noqa: E731
            rows.append({"方法": name, "達標": "✓", "呼叫率": pct(r.call_rate, 2), "F1（留出）": fmt(r.f1, 3),
                         "整板（mJ／幀）": fmt(r.whole_mJ, 2) + sd("whole_sd_seed_mJ", 2), "扣掉底線（mJ／幀）": fmt(r.above_mJ, 3) + sd("above_sd_seed_mJ", 3),
                         "其中閘門（mJ／幀）": fmt(r.gate_mJ, 3),
                         "整板相對每幀都跑": "—" if r.method == "every_frame" else f"{100 * r.whole_vs_every:+.1f}%"})
        out += [md_table(rows, ["方法", "達標", "呼叫率", "F1（留出）", "整板（mJ／幀）", "扣掉底線（mJ／幀）", "其中閘門（mJ／幀）", "整板相對每幀都跑"]), ""]
    return "\n".join(out)


def energy_pareto(cfg, D, P):
    """能量 Pareto：F1 對每幀能量，一張圖兩個子圖（(a) 整板、(b) 扣掉底線；2026-12-22 定），點和時間 Pareto 相同。"""
    from . import energy as en
    ready = _en_ready()
    vh = _vigil_seeds(cfg)
    vs = vigil_summary(cfg)
    rows = []
    for r in P.itertuples(index=False):
        if r.dataset not in ready:
            continue
        row = r._asdict()
        if r.method == "every_frame" or r.method in PAPER:
            comp, Tf = _comp_sum(D[r.dataset], {0: int(r.cfg_f0), 1: int(r.cfg_f1)})
            row.update(en.frame_energy(comp, Tf, r.dataset))
        elif r.method == "vigil_adapt":
            q = vh[(vh.dataset == r.dataset) & (vh.ref == r.ref) & (vh.set == r.set) & (vh.target_kind == r.target_kind)
                   & ((vh.target - r.target).abs() < 1e-9) & vh.reached]
            assert abs(q.ms.mean() - r.ms) < 1e-9, (r, q.ms.mean())
            row.update(_en_mean(r.dataset, list(zip(q.ms, q.det_ms))))
        elif r.method == "vigil_orig":
            q = vs[(vs.dataset == r.dataset) & (vs.ref == r.ref) & (vs.method == "vigil_orig")].iloc[0]
            assert abs(q.ms - r.ms) < 1e-9
            row.update(_en_mean(r.dataset, [(float(q.ms), float(q.det_ms))]))
        rows.append(row)
    Q = pd.DataFrame(rows)
    Q.to_csv(pdir(cfg) / "paper_energy_pareto.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    style()
    for (ds, ref), g in Q.groupby(["dataset", "ref"]):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
        for m in ["every_frame"] + PAPER + ["vigil_adapt", "vigil_orig"]:
            q = g[g.method == m].drop_duplicates(["cfg_f0", "cfg_f1"])
            if not len(q):
                continue
            for ax, xc in ((axes[0], "whole_mJ"), (axes[1], "above_mJ")):
                q2 = q.sort_values(xc)
                ax.plot(q2[xc], q2.f1, color=COLOR[m], marker=MARK[m], ms=9 if m in ("every_frame", "vigil_orig") else 5,
                        lw=1.6 if m == "census_A" else 1.2, label=LB[m] + ("†" if m in EN_NOTE else ""), ls="none" if m == "vigil_orig" else "-",
                        mec="white", mew=0.6, zorder=3 if m == "census_A" else 2)
        axes[0].set_xlabel("(a) 整板每幀能量（mJ，5 V 等效）")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("(b) 扣掉底線的每幀能量（mJ，對數）")
        axes[1].xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
        for ax in axes:
            ax.grid(True, color="#e6e5e0", lw=0.6)
        axes[0].set_ylabel("偵測器為參考的 F1（留出）" if ref == "det" else "人工標註為參考的 F1（留出）")
        fig.suptitle(f"{DSN[ds]}：能量 Pareto（實測常數＋成本模型；† 沒有板上整體驗證點）", fontsize=9, color="#52514e")
        h1, l1 = axes[1].get_legend_handles_labels()
        fig.legend(h1, l1, loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.1, 1, 0.95))
        fig.savefig(pdir(cfg) / f"paper_energy_pareto_{ds}_{ref}.png", dpi=200)
        plt.close(fig)
    return Q


def e7_table():
    """E7（能量模型 vs 板上實測）與 E6、底線、κ 的摘要：讀 results/n6/E5_E7/<run>_e7.json、_e6.json。"""
    from . import energy as en
    rows, summ = [], []
    for ds in _en_ready():
        run = en.RUNS[ds]
        p = en.E57 / f"{run}_e7.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        C = en.constants(ds)
        kap = {}
        for m in j["methods"]:
            if m["validation"]:
                rows.append(dict(dataset=ds, method=m["method"], meas=m["E_frame_above_meas_mJ"], meas_se=m["meas_se_uJ"] / 1e3,
                                 pred=m["E_frame_above_pred_mJ"], err=m["err_above"], z=m["diff_above_uJ"] / m["meas_se_uJ"], err_whole=m["err_whole"]))
            if m.get("kappa") is not None:
                kap[m["method"]] = m["kappa"]
        fs = j["floor_share_vs_every_frame"]
        summ.append(dict(dataset=ds, fps=C["fps"], P_base_W=C["P_base_W"], P_base_sd_W=C["P_base_sd_W"], drift=C["baseline_drift_rel"],
                         E_det_mJ=C["E_det_J"] * 1e3, E_det_ci=[x * 1e3 for x in C["E_det_ci95_J"]], r2=C["E_det_r2"],
                         npu_mJ=C["E_det_check_npu_J"] * 1e3, floor_share=fs["floor_share"], max_saving=fs["max_saving"], kappa=kap,
                         src=f"`results/n6/E5_E7/{run}_e6.json`、`{run}_e7.json`"))
    return pd.DataFrame(rows), summ


def energy_md_sections(cfg, E, Q):
    from . import energy as en
    ready = _en_ready()
    L = ["## 8. 能量：常數", ""]
    if len(ready) < len(DATASETS):
        L += [f"**注意：** 只有 {'、'.join(DSN[d] for d in ready)} 的 E5–E7 量完；其他資料集的能量還沒算。", ""]
    C = {ds: en.constants(ds) for ds in ready}
    L += ["能量 = 實測常數＋成本模型（`gate_sim/esl/energy.py`），和每幀時間用同一份呼叫序列；板上實測點（E7，第 11 節）只當驗證。"
          "常數見 `energy_constants.json`。整板 = 5 V 等效（VIN 電流 × 5 V 軌實測 5.01 V，電流已乘校正係數 k = 1.094）。", "",
          md_table([{"常數": k, **{DSN[ds]: f(C[ds]) for ds in ready}} for k, f in (
              ("幀率（底線量測用的片段 0）", lambda c: f"{c['fps']:g} fps"),
              ("E5 底線功率（4 段平均 ± SD）", lambda c: f"{c['P_base_W'] * 1e3:.1f} ± {c['P_base_sd_W'] * 1e3:.1f} mW（漂移 {100 * c['baseline_drift_rel']:.2f}%）"),
              ("底線每幀（P_底線 ÷ 幀率）", lambda c: f"{c['P_base_W'] / c['fps'] * 1e3:.2f} mJ"),
              ("E6 每次偵測能量（fixed 掃呼叫比例擬合；95% CI）", lambda c: f"{c['E_det_J'] * 1e3:.3f} mJ（{c['E_det_ci95_J'][0] * 1e3:.3f}–{c['E_det_ci95_J'][1] * 1e3:.3f}；R² {c['E_det_r2']:.4f}）"),
              ("E6 檢查：每幀都跑的 NPU 階段積分", lambda c: f"{c['E_det_check_npu_J'] * 1e3:.3f} mJ"))],
                   ["常數"] + [DSN[ds] for ds in ready]), "",
          "閘門功率差（高於同段 WFI；只在 300-VW 量，兩個資料集共用，2026-12-22 定）：" +
          "、".join(f"{k} {v * 1e3:.1f} ± {C[ready[0]]['dP_se_W'][k] * 1e3:.2f} mW" for k, v in C[ready[0]]["dP_W"].items()) +
          "（± 是 3 輪的標準誤）。VIGIL 用扣除法分成縮圖、閘門兩項（2026-12-27 定），論文只放每次總能量（表 III）。", "",
          "不確定度：Type A 由底線 4 段的標準差（含漂移，各方法共用）、E6 斜率標準誤、閘門功率差標準誤線性傳遞，見 `paper_energy.csv` 的 `*_sdA_mJ`；"
          "Type B = 分流 ±1%，所有能量同乘一個因子，另外寫明。", ""]
    L += ["## 9. 能量表（每幀能量；整板／扣掉底線，2026-12-21 定）", "",
          "設定、呼叫率、F1 和主表（第 1 節）相同。† = 能量由實測閘門能量和模型算出，沒有板上整體驗證點（Statues、kalman、VIGIL；2026-12-22 定）。"
          "VIGIL-Adapted 是 3 個 seed 的平均 ± 標準差。資料：`paper_energy.csv`。", "", energy_md(E)]
    L += ["## 10. 能量 Pareto", "",
          "圖：" + "、".join(f"`paper_energy_pareto_{ds}_{ref}.png`" for ds, ref in sorted(set(zip(Q.dataset, Q.ref)))) +
          "（(a) 整板、(b) 扣掉底線；點和第 2 節的時間 Pareto 相同，fixed 也畫）。資料：`paper_energy_pareto.csv`。", ""]
    V, S = e7_table()
    if len(S):
        L += ["## 11. 能量模型 vs 板上實測（E7）與內文用的數字", "",
              md_table([{"資料集": DSN[r.dataset], "方法": LB.get(r.method, "每幀都跑（fixed 1/1）" if r.method == "fixed_1" else r.method),
                         "實測（扣掉底線，mJ／幀）": f"{r.meas:.3f} ± {r.meas_se:.3f}", "預測（mJ／幀）": f"{r.pred:.3f}",
                         "誤差（扣掉底線）": f"{100 * r.err:+.1f}%", "誤差 ÷ 實測標準誤": f"{r.z:+.2f}", "誤差（整板）": f"{100 * r.err_whole:+.2f}%"}
                        for r in V.itertuples()],
                       ["資料集", "方法", "實測（扣掉底線，mJ／幀）", "預測（mJ／幀）", "誤差（扣掉底線）", "誤差 ÷ 實測標準誤", "誤差（整板）"]), "",
              md_table([{"資料集": DSN[s["dataset"]], "底線佔每幀都跑": pct(s["floor_share"]), "最多能省（整板）": pct(s["max_saving"]),
                         "κ = E_偵測 ÷ 每幀閘門能量": "、".join(f"{LB.get(k, k)} {v:,.0f}" if v >= 100 else f"{LB.get(k, k)} {v:.1f}" for k, v in s["kappa"].items()),
                         "來源": s["src"]} for s in S],
                       ["資料集", "底線佔每幀都跑", "最多能省（整板）", "κ = E_偵測 ÷ 每幀閘門能量", "來源"]), "",
              "實測 ± 是 3 輪的標準誤。κ 用 E7 那幾段片段（板上呼叫序列）的每幀閘門能量。", ""]
    return L


def unit_energy_cols(U):
    """表 III 的「每次能量」欄（µJ；≥ 1000 µJ 用 mJ）。"""
    from . import energy as en
    ready = _en_ready()
    UE = {ds: en.unit_energy(ds) for ds in ready}

    def f(x):
        return f"{x / 1e3:.2f} mJ" if x >= 1000 else f"{x:.2f} µJ"

    def cell(ds, kk):
        if ds not in UE:
            return "（待量）"
        v = UE[ds][kk]
        return " / ".join(f"{v[K]:.2f}" for K in (8, 12, 20, 32)) + " µJ" if isinstance(v, dict) else f(v)
    return cell, ready


# ---------------------------------------------------------------- tables
def cmd_tables(cfg):
    out = pdir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    n6cost.unit_costs_json(out / "unit_costs.json")
    h = heldout(cfg)
    n_boot = int(cfg["esl"]["bootstrap"])
    D = {ds: DS(cfg, ds) for ds in DATASETS}
    chk = {ds: dict(configs_checked=d.checked_vs_events, mismatch_frames=d.mismatch_vs_events) for ds, d in D.items()}
    print("calls vs P2 events:", chk, flush=True)
    T = main_table(cfg, h, D)
    P = pareto(cfg, h, D, T)
    A1 = ablation_periodic(cfg, D, n_boot)
    A1s = ablation_sad(cfg, n_boot, A1)
    A2 = ablation_toggle(cfg, h, D, n_boot)
    C = empty_curve(cfg, h, D)
    S, Pp, E = censusA_vs_cdstar(cfg, h, D)
    M = e4_check(cfg, D)
    En = None
    if _en_ready():
        from . import energy as en
        en.constants_json(out / "energy_constants.json")
        En = (energy_table(cfg, D, T), energy_pareto(cfg, D, P))
    write_md(cfg, T, P, A1, A2, C, S, Pp, E, M, chk, A1s, En)


def write_md(cfg, T, P, A1, A2, C, S, Pp, E, M, chk, A1s=None, En=None):
    U = {ds: n6cost.unit_costs(ds) for ds in DATASETS}
    L = ["# 論文正文用的表和圖（census A 為主方法；16 px、結構上限 ≤ 29）", "",
         "由 `python -m gate_sim.esl.paper -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml tables` 產生。",
         "設定 = 主掃描在訓練折挑出的（`step2/heldout_all.csv`，加限制），呼叫率與 F1 是留出折；每幀時間 = N6 板上成本模型（`gate_sim/esl/n6cost.py`，"
         "單位成本讀 `results/n6/E2_gates.csv` 與 `results/n6/E4_logs/`，見 `unit_costs.json`）。", "",
         "- VIGIL-Adapted（2026-12-14 加入）來自 `results/esl_w16/vigil/`（`gate_sim/esl/vigil.py`）：3 個 seed 的平均 ± 標準差，"
         "θ 在驗證集挑（閘門只用訓練折一半訓練）。VIGIL-Original（原文設定，最多連跳 3 幀）不放主表，只在 Pareto 圖畫一個點："
         "它的呼叫率固定約 25%、F1 0.994–0.997，遠高於目標，不是同品質的比較。完整比較見 `vigil/VIGIL.md`。",
         f"- 呼叫序列：`paper/calls/` 重新模擬；和 P2 存的序列重疊的設定逐幀比對：" +
         "；".join(f"{DSN[k]} {v['configs_checked']} 組（影片×設定）不同 {v['mismatch_frames']} 幀" for k, v in chk.items()), ""]
    UNIT_ROWS = (("偵測器（每次）", "det"), ("census 比對（每張臉，K=8/12/20/32）", "census_ver"),
                 ("census 取點（每張臉，K=8/12/20/32）", "census_sel"), ("16×16 差分（每幀）", "diff"),
                 ("Statues（每幀，不提早結束）", "statues"), ("kalman（每幀）", "kalman"),
                 ("orb_ncc 追蹤幀（有臉、非呼叫）", "orb_track"), ("orb_ncc 有臉關鍵幀", "orb_key"))

    def tcell(ds, kk):
        return (f"{U[ds][kk]:.1f} µs" if not isinstance(U[ds][kk], dict) else " / ".join(f"{U[ds][kk][K]:.1f}" for K in (8, 12, 20, 32)) + " µs")
    if En is None:
        L += ["## 單位成本（板上實測）", "",
              md_table([{"項目": k, **{DSN[ds]: tcell(ds, kk) for ds in DATASETS}} for k, kk in UNIT_ROWS], ["項目"] + [DSN[ds] for ds in DATASETS]), ""]
    else:
        cell, ready = unit_energy_cols(U)
        ecol = {ds: f"每次能量 {DSN[ds]}" for ds in DATASETS}
        rows = [{"項目": k, **{DSN[ds]: tcell(ds, kk) for ds in DATASETS}, **{ecol[ds]: cell(ds, kk) for ds in DATASETS}} for k, kk in UNIT_ROWS]
        rows.append({"項目": "VIGIL 閘門（縮圖＋組輸入＋同步＋NPU＋線性層，每次）",
                     **{DSN[ds]: f"{U[ds]['vigil_down'] + U[ds]['vigil_gate']:.1f} µs" for ds in DATASETS},
                     **{ecol[ds]: cell(ds, "vigil") for ds in DATASETS}})
        L += ["## 單位成本（板上實測；表 III）", "",
              md_table(rows, ["項目"] + [DSN[ds] for ds in DATASETS] + [ecol[ds] for ds in DATASETS]), "",
              "每次能量（2026-12-21 定，表 III 多一欄）：偵測器 = E6（每個資料集自己量）；閘門 = 長迴圈的功率差（300-VW 量，兩個資料集共用）× 這個資料集的時間；"
              "orb_ncc 關鍵幀沿用追蹤幀的功率差；VIGIL = 縮圖、閘門兩項（扣除法）× E2 時間的合計，論文只放這個總值（2026-12-27 定）。"
              "時間欄和之前相同；VIGIL 這列是新加的（時間 = E2_vigil 的縮圖＋閘門）。常數見第 8 節。", ""]
    L += ["## 1. 主表", "", main_md(T)]
    L += ["## 2. Pareto", "", "圖：" + "、".join(f"`paper_pareto_{ds}_{ref}.png`" for ds, ref in sorted(set(zip(P.dataset, P.ref)))) +
          "（左：呼叫率；右：每幀時間）。資料：`paper_pareto.csv`。", ""]
    L += ["## 3. 消融：census A vs 定期呼叫（依影片重抽 1000 次的 95% CI）", "", ablation_periodic_md(A1, A1s), ""]
    if A1s is not None and len(A1s):
        L += [ablation_sad_note(cfg, A1), ""]
    L += ["## 4. 消融：只開關差分（census 參數 = census A 挑出的；差分 g、pix = 同目標、同折 C+D* 挑出的）", "",
          ablation_toggle_md(A2), "",
          "進場延遲只算 ≥ 30 幀的進場事件（前 30 幀偵測器完全沒有框；兩者都抓到的事件），CI 依影片重抽。"
          "「開」的設定是否和 C+D* 挑出的相同：" + "、".join(f"{DSN[r.dataset]} {tgt_name(r.ref, r.target_kind, r.target)} {'是' if r.same_as_selected_cdstar else '否'}"
                                              for r in A2.itertuples()), ""]
    L += ["## 5. 每幀時間 vs 空畫面比例（AMI，偵測器 F1 ≥ 0.95 挑出的設定）", "",
          "圖：`paper_empty_curve_ami.png`。每幀時間 = (1 − p) × 有臉狀態每幀成本 + p × 沒臉狀態每幀成本，兩項都從 AMI 實測的呼叫序列算。", "",
          md_table([{"方法": LB[r.method], "有臉狀態（ms／幀）": fmt(r.c_face_ms), "沒臉狀態（ms／幀）": fmt(r.c_empty_ms),
                     "AMI 實際沒臉比例": pct(r.p_actual), "AMI 實際每幀（ms）": fmt(r.ms_actual),
                     "p = 50%": fmt(0.5 * r.c_face_ms + 0.5 * r.c_empty_ms), "p = 90%": fmt(0.1 * r.c_face_ms + 0.9 * r.c_empty_ms)}
                    for r in C.itertuples()],
                   ["方法", "有臉狀態（ms／幀）", "沒臉狀態（ms／幀）", "AMI 實際沒臉比例", "AMI 實際每幀（ms）", "p = 50%", "p = 90%"]), ""]
    L += ["## 6. census A vs C+D*（主方法評估）", "",
          md_table([{"資料集": DSN[r.dataset], "目標": tgt_name(r.ref, r.target_kind, r.target), "方法": LB[r.method],
                     "呼叫率": pct(r.call_rate, 2), "F1": fmt(r.f1), "沒臉狀態": pct(r.empty_state, 2), "每幀（ms）": fmt(r.ms),
                     "其中沒臉差分＋參考（ms）": fmt(r.ms_diff + r.ms_diff_ref), "差分呼叫（找到臉）": f"{r.diff_calls}（{r.diff_calls_found_face}）",
                     "≥30 幀進場延遲 中位數/P95/最大": (f"{r.lat30_med:g} / {r.lat30_p95:.1f} / {r.lat30_max:g}" if r.entries_ge30 else "—")}
                    for r in S.itertuples()],
                   ["資料集", "目標", "方法", "呼叫率", "F1", "沒臉狀態", "每幀（ms）", "其中沒臉差分＋參考（ms）", "差分呼叫（找到臉）",
                    "≥30 幀進場延遲 中位數/P95/最大"]), "",
          md_table([{"資料集": DSN[r.dataset], "幀數": r.frames, "偵測器完全沒框的幀": pct(r.empty_frame_frac, 2), "進場事件": r.entries,
                     "≥30 幀": r.entries_ge30, "有進場的影片": r.videos_with_entry, "有 ≥30 幀進場的影片": r.videos_with_entry_ge30,
                     "<30 幀事件長度分布": r.short_len_hist} for r in E.itertuples()],
                   ["資料集", "幀數", "偵測器完全沒框的幀", "進場事件", "≥30 幀", "有進場的影片", "有 ≥30 幀進場的影片", "<30 幀事件長度分布"]), ""]
    if len(M):
        g = M.groupby(["dataset", "method"]).agg(clips=("clip", "nunique"), err_min=("err", "min"), err_max=("err", "max"),
                                                 pred=("pred_ms", "mean"), meas=("meas_ms", "mean")).reset_index()
        L += ["## 7. 成本模型 vs E4 板上實測（每段片段 × 每次重播）", "",
              md_table([{"資料集": DSN[r.dataset], "方法": LB[r.method], "片段": r.clips, "預測／實測平均（ms）": f"{r.pred:.3f} / {r.meas:.3f}",
                         "誤差範圍": f"{100 * r.err_min:+.1f}% ～ {100 * r.err_max:+.1f}%"} for r in g.itertuples()],
                       ["資料集", "方法", "片段", "預測／實測平均（ms）", "誤差範圍"]), "",
              "orb_ncc 的單位成本就是從 E4 紀錄取的，不列入驗證。", ""]
    if En is not None:
        L += energy_md_sections(cfg, *En)
    (pdir(cfg) / "PAPER_TABLES.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["calls", "tables"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "calls":
        cmd_calls(cfg, args.workers)
    else:
        cmd_tables(cfg)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
