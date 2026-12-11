"""segment_split 的分析：census gate 省下的呼叫來自「有臉」還是「沒臉」的片段；拿掉 census 之後還剩多少。

輸出 results/SEGMENT_SPLIT.md、results/segment_split.png。由 `python -m gate_sim.segment_split --analyze` 呼叫。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .aggregate import pareto_mask
from .config import resolve_path
from .report import md_table

# 目標 mean_iou 與各資料集 REPORT 相同（原始幀率）
TARGETS = {
    ("chokepoint", ""): [0.5, 0.6, 0.7, 0.75, 0.8], ("chokepoint", "_gt"): [0.4, 0.5, 0.55, 0.6],
    ("ami", ""): [0.8, 0.85, 0.88, 0.9, 0.92],
    ("vw300", ""): [0.8, 0.85, 0.88, 0.9], ("vw300", "_gt"): [0.6, 0.62, 0.63, 0.64, 0.65],
}
PRIMARY = {("chokepoint", ""): 0.6, ("chokepoint", "_gt"): 0.5, ("ami", ""): 0.85, ("vw300", ""): 0.85,
           ("vw300", "_gt"): 0.62}
DS_LABEL = {"chokepoint": "ChokePoint", "ami": "AMI 近拍", "vw300": "300-VW"}
REF_LABEL = {"": "偵測器", "_gt": "人工標註"}
LABEL = {
    "fixed_best": "fixed_best（固定間隔，兩種取較好）", "frame_diff": "frame_diff（全畫面差分，無逾時）",
    "fixed_skip_E": "P = fixed_skip_E（沒臉每 5 幀輪詢）", "O+P": "O+P", "D": "D（固定間隔；沒臉時改差分）",
    "O+D": "O+D（= B 拿掉 census）", "C+P": "C+P = census A", "C+O+P": "C+O+P（B 沒臉改輪詢）",
    "C+D": "C+D（B 拿掉框外差分）", "C+O+D": "C+O+D = census B",
    "D*": "D*（D，沒臉逾時 Ne 可獨立調）", "O+D*": "O+D*（B 拿掉 census，Ne 可獨立調）",
    "C+D*": "C+D*（Ne 可獨立調）", "C+O+D*": "C+O+D*（census B，Ne 可獨立調）",
}
KO = ["fixed_skip_E", "O+P", "D", "O+D", "C+P", "C+O+P", "C+D", "C+O+D"]
STAR = ["D*", "O+D*", "C+D*", "C+O+D*"]        # 第一輪（Ne = N）與第二輪（Ne 獨立）的聯集
ID_COLS = ("dataset", "video", "fps_label", "method", "params")


# ---------- 讀取與彙總 ----------

def load(cfg, ds) -> pd.DataFrame:
    def pick(name):                              # 超過 GitHub 100 MB 的檔只提交 .csv.gz（見 .gitignore）
        q = resolve_path(cfg["paths"]["results_dir"]) / ds / name
        return q if q.exists() else q.with_name(name + ".gz")
    p = pick("segment_split.csv")
    d = pd.read_csv(p, dtype={"video": str, "fps_label": str, "params": str})
    p2 = pick("segment_split_dec.csv")
    if p2.exists():
        d2 = pd.read_csv(p2, dtype={"video": str, "fps_label": str, "params": str})
        star = []
        for m in ("D", "O+D", "C+D", "C+O+D"):
            star.append(pd.concat([d[d.method == m], d2[d2.method == m + "~"]]).assign(method=m + "*"))
        d = pd.concat([d] + star, ignore_index=True)
    d = d[d.fps_label == "orig"]
    fx = d[d.method.isin(["fixed_skip", "fixed_skip_E"])].copy()
    fx["params"] = fx.method.map({"fixed_skip": "F", "fixed_skip_E": "E"}) + ":" + fx.params
    fx["method"] = "fixed_best"
    return pd.concat([d, fx], ignore_index=True)


def derive(a: pd.DataFrame) -> pd.DataFrame:
    a = a.copy()
    a["call_rate"] = a.n_calls / a.n_frames
    for s in ("", "_gt"):
        if f"n_iou{s}" not in a.columns:
            continue
        nz = lambda c: a[c].replace(0, np.nan)  # noqa: E731
        a[f"mean_iou{s}"] = a[f"iou_sum{s}"] / nz(f"n_iou{s}")
        a[f"face_cr{s}"] = a[f"calls_face{s}"] / nz(f"n_face{s}")
        a[f"face_iou{s}"] = a[f"sc_face{s}"] / nz(f"n_face{s}")
        a[f"empty_cr{s}"] = a[f"calls_empty{s}"] / nz(f"n_empty{s}")
        a[f"empty_ok{s}"] = 1 - a[f"stale_empty{s}"] / nz(f"n_empty{s}")
        a[f"part_face{s}"] = a[f"calls_face{s}"] / a.n_frames
        a[f"part_empty{s}"] = a[f"calls_empty{s}"] / a.n_frames
        a[f"part_other{s}"] = (a.n_calls - a[f"calls_face{s}"] - a[f"calls_empty{s}"]) / a.n_frames
    return a


def agg(d: pd.DataFrame, by=("method", "params")) -> pd.DataFrame:
    num = [c for c in d.columns if c not in ID_COLS and c not in ("subject", "fold")]
    return derive(d.groupby(list(by))[num].sum().reset_index())


def per_video(d: pd.DataFrame) -> pd.DataFrame:
    return derive(d)


# ---------- 前緣內插 ----------

def interp(s: pd.DataFrame, x: str, y: str, target: float, comps=()):
    """沿 (x 越小越好, y 越大越好) 的 Pareto 前緣在 y = target 內插：x 在 log 上線性（同 report.interp_callrate_at_iou），
    comps 其他欄位用同一權重線性內插。params = 前緣上第一個達標的點（= 達標且 x 最小的參數）。"""
    s = s.replace([np.inf, -np.inf], np.nan).dropna(subset=[x, y])
    if s.empty:
        return None
    f = s[pareto_mask(s[x].to_numpy(float), s[y].to_numpy(float))].sort_values(x)
    if f[y].max() < target:
        return None
    i = int(np.argmax(f[y].to_numpy() >= target))
    b = f.iloc[i]
    if i == 0:
        return {"x": float(b[x]), "flag": "≤", "params": b.params, **{c: float(b[c]) for c in comps}}
    a = f.iloc[i - 1]
    w = (target - a[y]) / max(b[y] - a[y], 1e-12)
    if a[x] > 0 and b[x] > 0:
        xv = math.exp(math.log(a[x]) + w * (math.log(b[x]) - math.log(a[x])))
    else:
        xv = a[x] + w * (b[x] - a[x])
    return {"x": float(xv), "flag": "", "params": b.params, **{c: float((1 - w) * a[c] + w * b[c]) for c in comps}}


def ratio_cell(r, base):
    if r is None:
        return "達不到"
    s = f"{r['flag']}{r['x']:.4f}"
    return s + (f"（×{r['x'] / base['x']:.2f}）" if base and base["x"] > 0 else "")


def decompose(a, m, sfx, t):
    """整體 mean_iou = t 時，該方法的 call_rate 拆成「有臉幀 / 沒臉幀 / 不評估幀」上的呼叫（每幀平均，加總 = call_rate）。"""
    comps = [f"part_face{sfx}", f"part_empty{sfx}", f"part_other{sfx}", f"face_iou{sfx}", f"empty_ok{sfx}"]
    r = interp(a[a.method == m], "call_rate", f"mean_iou{sfx}", t, comps)
    if r is None:
        return None
    lin = r[comps[0]] + r[comps[1]] + r[comps[2]]
    k = r["x"] / lin if lin > 0 else 1.0
    return {"total": r["x"], "flag": r["flag"], "face": r[comps[0]] * k, "empty": r[comps[1]] * k,
            "other": r[comps[2]] * k, "face_iou": r[comps[3]], "empty_ok": r[comps[4]], "params": r["params"]}


# ---------- 表格 ----------

def tbl_composition(dd, keys):
    rows = []
    for ds, sfx in keys:
        a = dd[ds]
        r = a[a.method == "fixed_skip"].iloc[0]
        n = r.n_frames
        rows.append({"資料集": DS_LABEL[ds], "參考答案": REF_LABEL[sfx], "總幀數": int(n),
                     "有臉幀": f"{r[f'n_face{sfx}'] / n:.1%}", "沒臉幀": f"{r[f'n_empty{sfx}'] / n:.1%}",
                     "不評估幀": f"{(n - r[f'n_face{sfx}'] - r[f'n_empty{sfx}']) / n:.1%}" if sfx else "–"})
    return md_table(pd.DataFrame(rows))


DECOMP_METHODS = ["fixed_best", "frame_diff", "D", "D*", "O+D", "O+D*", "C+P", "C+O+D", "C+O+D*"]


def present(a, ms):
    have = set(a.method.unique())
    return [m for m in ms if m in have]


def tbl_decompose(a, sfx, t):
    base = decompose(a, "fixed_best", sfx, t)
    rows = []
    for m in present(a, DECOMP_METHODS):
        r = decompose(a, m, sfx, t)
        if r is None:
            rows.append({"方法": LABEL[m], "call_rate": "達不到"})
            continue
        row = {"方法": LABEL[m],
               "call_rate": f"{r['flag']}{r['total']:.4f}" + (f"（×{r['total'] / base['total']:.2f}）" if base else ""),
               "有臉幀上的呼叫": f"{100 * r['face']:.2f}", "沒臉幀上的呼叫": f"{100 * r['empty']:.2f}"}
        if sfx:
            row["不評估幀上的呼叫"] = f"{100 * r['other']:.2f}"
        if base and m != "fixed_best":
            dt = base["total"] - r["total"]
            row["比 fixed_best 少（有臉 / 沒臉）"] = f"{100 * (base['face'] - r['face']):+.2f} / {100 * (base['empty'] - r['empty']):+.2f}"
            row["省下的來自有臉幀"] = f"{(base['face'] - r['face']) / dt:.0%}" if dt > 1e-4 else "–"
        else:
            row["比 fixed_best 少（有臉 / 沒臉）"] = "–"
            row["省下的來自有臉幀"] = "–"
        row["有臉幀 IoU"] = f"{r['face_iou']:.3f}"
        row["沒臉幀無殘留框"] = f"{r['empty_ok']:.3f}"
        rows.append(row)
    return md_table(pd.DataFrame(rows).fillna("–"))


def tbl_decompose_all_targets(a, sfx, ts, methods=("C+O+D", "C+O+D*", "O+D*", "D*", "frame_diff")):
    """每個目標：各方法相對 fixed_best 省下的呼叫（每 100 幀），拆成有臉 / 沒臉幀。"""
    methods = present(a, methods)
    rows = []
    for t in ts:
        base = decompose(a, "fixed_best", sfx, t)
        if base is None:
            continue
        row = {"目標": t, "fixed_best（有臉 / 沒臉）": f"{100 * base['face']:.2f} / {100 * base['empty']:.2f}"}
        for m in methods:
            r = decompose(a, m, sfx, t)
            row[LABEL[m]] = "達不到" if r is None else (
                f"{100 * (base['face'] - r['face']):+.2f} / {100 * (base['empty'] - r['empty']):+.2f}")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


SEG_METHODS = ["fixed_best", "frame_diff"] + KO + STAR


def tbl_segment_iso(a, sfx, kind):
    """kind = face：只看有臉幀，(有臉幀 call_rate, 有臉幀 IoU) 的前緣；目標 = fixed_skip N=3/5/10/30 在有臉幀上的 IoU。
    kind = empty：只看沒臉幀，(沒臉幀 call_rate, 沒臉幀無殘留框比例) 的前緣；目標 = fixed_skip_E N=5/10/30 的值。"""
    if kind == "face":
        x, y, anchor, Ns = f"face_cr{sfx}", f"face_iou{sfx}", "fixed_skip", [3, 5, 10, 30]
    else:
        x, y, anchor, Ns = f"empty_cr{sfx}", f"empty_ok{sfx}", "fixed_skip_E", [5, 10, 30]
    ts = []
    for n in Ns:
        r = a[(a.method == anchor) & (a.params == f"N={n}")]
        if len(r) and np.isfinite(r[y].iloc[0]):
            ts.append((n, float(r[y].iloc[0])))
    if not ts:
        return "（這個資料集沒有這種幀）"
    rows = []
    bases = {n: interp(a[a.method == "fixed_best"], x, y, t) for n, t in ts}
    for m in present(a, SEG_METHODS):
        s = a[a.method == m]
        row = {"方法": LABEL[m]}
        for n, t in ts:
            row[f"{anchor} N={n}：{t:.3f}"] = ratio_cell(interp(s, x, y, t), bases[n])
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def tbl_knockout(a, sfx, ts):
    rows = []
    bases = {t: interp(a[a.method == "fixed_best"], "call_rate", f"mean_iou{sfx}", t) for t in ts}
    for m in present(a, ["fixed_best", "frame_diff"] + KO + STAR):
        row = {"方法": LABEL[m]}
        for t in ts:
            row[f"{t}"] = ratio_cell(interp(a[a.method == m], "call_rate", f"mean_iou{sfx}", t), bases[t])
        rows.append(row)
    return md_table(pd.DataFrame(rows))


MARGINALS = {
    "census 框邊比對（C）": [("fixed_skip_E", "C+P"), ("O+P", "C+O+P"), ("D", "C+D"), ("O+D", "C+O+D"),
                          ("D*", "C+D*"), ("O+D*", "C+O+D*"), ("O+D*", "C+O+D")],
    "沒臉時全畫面差分（D 取代 P）": [("fixed_skip_E", "D"), ("O+P", "O+D"), ("C+P", "C+D"), ("C+O+P", "C+O+D"),
                              ("fixed_skip_E", "D*"), ("C+O+P", "C+O+D*")],
    "框外粗略差分（O）": [("fixed_skip_E", "O+P"), ("D", "O+D"), ("C+P", "C+O+P"), ("C+D", "C+O+D"),
                     ("D*", "O+D*"), ("C+D*", "C+O+D*")],
}


def _cr(a, m, sfx, t):
    r = interp(a[a.method == m], "call_rate", f"mean_iou{sfx}", t)
    return None if r is None else r["x"]


def tbl_marginal(a, sfx, ts):
    """每個元件「打開 ÷ 關掉」的 call_rate 比（相同整體 mean_iou）；< 1 = 這個元件有省到。"""
    rows = []
    for comp, pairs in MARGINALS.items():
        for off, on in pairs:
            if len(present(a, [off, on])) < 2:
                continue
            row = {"元件": comp, "其他元件（關 → 開）": f"{off.replace('fixed_skip_E', 'P')} → {on}"}
            for t in ts:
                c0, c1 = _cr(a, off, sfx, t), _cr(a, on, sfx, t)
                row[f"{t}"] = "–" if c0 is None or c1 is None else f"×{c1 / c0:.2f}"
            rows.append(row)
    return md_table(pd.DataFrame(rows))


# ---------- 穩健性：bootstrap、交叉驗證、逐影片配對 ----------

BOOT_PAIRS = [("fixed_skip_E", "C+P"), ("O+D*", "C+O+D"), ("O+D*", "C+O+D*"), ("D*", "C+D*"), ("fixed_best", "C+O+D"),
              ("fixed_best", "O+D*")]


def _mats(d, m, sfx, vids):
    x = d[d.method == m]
    cols = ["n_calls", "n_frames", f"iou_sum{sfx}", f"n_iou{sfx}"]
    pv = x.pivot_table(index="params", columns="video", values=cols, aggfunc="sum").fillna(0.0)
    return [pv[c].reindex(columns=vids, fill_value=0.0).to_numpy(float) for c in cols]


def _cr_from(mats, w, t):
    nc, nf, iu, ni = (m @ w for m in mats)
    with np.errstate(invalid="ignore", divide="ignore"):
        cr, iou = nc / nf, iu / ni
    ok = np.isfinite(cr) & np.isfinite(iou)
    cr, iou = cr[ok], iou[ok]
    pm = pareto_mask(cr, iou)
    o = np.argsort(cr[pm])
    fx, fy = cr[pm][o], iou[pm][o]
    if len(fy) == 0 or fy.max() < t:
        return np.nan
    i = int(np.argmax(fy >= t))
    if i == 0:
        return fx[0]
    w_ = (t - fy[i - 1]) / max(fy[i] - fy[i - 1], 1e-12)
    return float(np.exp(np.log(fx[i - 1]) + w_ * (np.log(fx[i]) - np.log(fx[i - 1]))))


def tbl_bootstrap(d, sfx, ts, n_boot=1000, seed=0):
    """依影片重抽（cluster bootstrap）：「打開 ÷ 關掉」的 call_rate 比的 95% 信賴區間（每次重抽都重新取前緣、內插）。"""
    have = set(d.method.unique())
    pairs = [(a, b) for a, b in BOOT_PAIRS if a in have and b in have]
    vids = sorted(d.video.unique())
    V = len(vids)
    mats = {m: _mats(d, m, sfx, vids) for m in {x for pr in pairs for x in pr}}
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, V, V), minlength=V).astype(float) for _ in range(n_boot)])
    ones = np.ones(V)
    rows = []
    for off, on in pairs:
        row = {"比較（關 → 開）": f"{LABEL[off]} → {LABEL[on]}"}
        for t in ts:
            c0, c1 = _cr_from(mats[off], ones, t), _cr_from(mats[on], ones, t)
            if not (np.isfinite(c0) and np.isfinite(c1)):
                row[f"{t}"] = "–"
                continue
            r = np.array([_cr_from(mats[on], w, t) / _cr_from(mats[off], w, t) for w in W])
            r = r[np.isfinite(r)]
            lo, hi = np.percentile(r, [2.5, 97.5]) if len(r) > 0.9 * n_boot else (np.nan, np.nan)
            row[f"{t}"] = f"×{c1 / c0:.2f}（{lo:.2f}–{hi:.2f}）" if np.isfinite(lo) else f"×{c1 / c0:.2f}（重抽常達不到）"
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def _subjects(cfg, ds, videos: pd.Series) -> pd.Series:
    rx = cfg["datasets"][ds].get("subject_regex")
    return videos.str.extract(rx)[0] if rx else videos.str.split("_").str[0]


def tbl_cv(cfg, ds, d, sfx, t, methods=("fixed_best", "frame_diff", "D*", "O+D", "O+D*", "C+P", "C+O+D", "C+O+D*"),
           n_folds=2):
    methods = present(d, methods)
    d = d.copy()
    d["subject"] = _subjects(cfg, ds, d.video)
    subj = sorted(d.subject.unique())
    fold = {s: i % n_folds for i, s in enumerate(subj)}
    d["fold"] = d.subject.map(fold)
    rows = []
    for m in methods:
        dm = d[d.method == m]
        held, chosen = [], []
        for f in range(n_folds):
            tr = agg(dm[dm.fold != f])
            ok = tr[tr[f"mean_iou{sfx}"] >= t]
            if ok.empty:
                held = None
                break
            p = ok.sort_values("call_rate").iloc[0].params
            chosen.append(p)
            held.append(dm[(dm.fold == f) & (dm.params == p)])
        if held is None:
            rows.append({"方法": LABEL[m], "留出 call_rate": "訓練折達不到", f"留出 mean_iou{sfx}": "–", "各折參數": "–"})
            continue
        h = agg(pd.concat(held).assign(params="cv")).iloc[0]
        rows.append({"方法": LABEL[m], "留出 call_rate": f"{h.call_rate:.4f}", f"留出 mean_iou{sfx}": f"{h[f'mean_iou{sfx}']:.4f}",
                     "各折參數": "<br>".join(chosen)})
    return md_table(pd.DataFrame(rows)), len(subj)


def _param(params: str, key: str):
    for kv in params.split(","):
        k, _, v = kv.partition("=")
        if k == key:
            return v
    return None


def paired(d, a, sfx, t, method, base, same_keys=()):
    """method 取整體前緣上達標且最省的那組參數；base 取同樣條件下的參數，固定 same_keys（例如 g、pix），
    只讓 N 變動，成為每支影片上的一條曲線。逐影片比較：method 的 mean_iou − base 曲線在相同 call_rate 的 mean_iou。"""
    from scipy.stats import wilcoxon

    rm = interp(a[a.method == method], "call_rate", f"mean_iou{sfx}", t)
    rb = interp(a[a.method == base], "call_rate", f"mean_iou{sfx}", t)
    if rm is None or rb is None:
        return None
    pv = per_video(d)
    c = pv[(pv.method == method) & (pv.params == rm["params"])].set_index("video")
    fam = pv[pv.method == base]
    for k in same_keys:
        v = _param(rb["params"], k)
        fam = fam[fam.params.map(lambda p, k=k: _param(p, k)) == v]
    diffs = []
    y = f"mean_iou{sfx}"
    for v, row in c.iterrows():
        if not np.isfinite(row[y]):
            continue
        fv = fam[(fam.video == v)].dropna(subset=[y]).sort_values("call_rate")
        if len(fv) < 2:
            continue
        xs = np.log(fv.call_rate.to_numpy())
        xc = math.log(row.call_rate)
        if xc < xs[0] or xc > xs[-1]:
            continue
        diffs.append(row[y] - float(np.interp(xc, xs, fv[y].to_numpy())))
    diffs = np.array(diffs)
    if len(diffs) == 0:
        return None
    p = wilcoxon(diffs).pvalue if np.any(diffs != 0) else 1.0
    return {"方法參數": f"{method}: {rm['params']}", "對照曲線": f"{base}" + (f"（{rb['params']} 固定 {'、'.join(same_keys)}，N 變動）" if same_keys else ""),
            "影片數": f"{len(diffs)}/{c.shape[0]}", "較好": int((diffs > 0).sum()), "中位數差": f"{np.median(diffs):+.4f}",
            "p（Wilcoxon）": f"{p:.1e}"}


PAIRS = [("C+P", "fixed_skip_E", ()), ("C+O+D", "O+D", ("g", "pix")), ("C+O+D", "O+D*", ("g", "pix", "Ne")),
         ("C+O+D*", "O+D*", ("g", "pix", "Ne")), ("C+D*", "D*", ("g", "pix", "Ne"))]


def tbl_paired(d, a, sfx, t):
    rows = [r for m, b, k in PAIRS if len(present(a, [m, b])) == 2 and (r := paired(d, a, sfx, t, m, b, k)) is not None]
    return md_table(pd.DataFrame(rows)) if rows else "（達不到目標，無法配對）"


# ---------- 圖 ----------

def plot(dd, keys, out_png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plots import AXIS, INK, INK2, MUTED, SURFACE, _style

    _style()
    meths = present(dd[keys[0][0]], ["fixed_best", "frame_diff", "D*", "O+D*", "C+P", "C+O+D"])
    short = {"fixed_best": "fixed_best", "frame_diff": "frame_diff", "D*": "D*：固定間隔＋沒臉差分", "O+D*": "O+D*：B 拿掉 census",
             "C+P": "census A", "C+O+D": "census B"}
    C_FACE, C_EMPTY, C_OTHER = "#2a78d6", MUTED, "#e1e0d9"
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.4), sharey=True)
    for ax, (ds, sfx) in zip(np.atleast_1d(axes), keys):
        a, t = dd[ds], PRIMARY[(ds, sfx)]
        ys = np.arange(len(meths))[::-1]
        xmax = 0
        for y, m in zip(ys, meths):
            r = decompose(a, m, sfx, t)
            if r is None:
                ax.text(0.002, y, "達不到", va="center", fontsize=7.5, color=MUTED)
                continue
            f, e, o = 100 * r["face"], 100 * r["empty"], 100 * r["other"]
            ax.barh(y, f, color=C_FACE, height=0.62, edgecolor=SURFACE, lw=1.5)
            ax.barh(y, e, left=f, color=C_EMPTY, height=0.62, edgecolor=SURFACE, lw=1.5)
            if o > 0.05:
                ax.barh(y, o, left=f + e, color=C_OTHER, height=0.62, edgecolor=SURFACE, lw=1.5, hatch="///")
            ax.text(f + e + o + 0.3, y, f"{r['flag']}{f + e + o:.1f}", va="center", fontsize=7.5, color=INK2)
            xmax = max(xmax, f + e + o)
        ax.set_xlim(0, xmax * 1.22)
        ax.set_axisbelow(True)
        ax.set_yticks(ys)
        ax.set_yticklabels([short[m] for m in meths])
        ax.set_title(f"{DS_LABEL[ds]}（參考 = {REF_LABEL[sfx]}，目標 {t}）", loc="left", fontsize=9)
        ax.set_xlabel("每 100 幀的偵測器呼叫")
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=AXIS, lw=0.8)
    from matplotlib.patches import Patch

    handles = [Patch(color=C_FACE, label="有臉幀上的呼叫"), Patch(color=C_EMPTY, label="沒臉幀上的呼叫"),
               Patch(facecolor=C_OTHER, hatch="///", edgecolor=SURFACE, label="不評估幀上的呼叫（只有人工標註）")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, labelcolor=INK, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("相同整體 mean_iou 下，偵測器呼叫花在哪裡（原始幀率；「≤」= 最省的設定就已超過目標）", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- 主程式 ----------

def main(cfg, datasets):
    res_dir = resolve_path(cfg["paths"]["results_dir"])
    raw, dd = {}, {}
    for ds in datasets:
        raw[ds] = load(cfg, ds)
        dd[ds] = agg(raw[ds])
        print("loaded", ds, len(raw[ds]), flush=True)
    keys = [k for k in TARGETS if k[0] in dd and f"n_iou{k[1]}" in dd[k[0]].columns]
    L = ["# census gate 的貢獻拆解：有臉 / 沒臉片段、元件剔除（自動產生）", "",
         "原始幀率。片段依參考答案分：有臉幀 = 參考答案至少一張臉，沒臉幀 = 0 張；人工標註當參考時，「不評估」幀不屬於任一片段。",
         "元件：C = 框邊 census 比對；O = 框外粗略差分；沒臉時 P = 每 5 幀輪詢、D = 全畫面粗略差分（加 N 上限）。",
         "census A = C+P，census B = C+O+D。census 關掉的組合，N 用 fixed_skip 的細網格（2–120），g、pix 用 frame_diff 與 census_gate 網格的聯集。",
         "",
         "## 0. 幀的組成", "", tbl_composition(dd, keys), ""]
    L += ["## 1. 相同整體 mean_iou 下，呼叫花在哪裡（主要目標）", "",
          "「有臉幀上的呼叫」+「沒臉幀上的呼叫」(+「不評估幀」) = call_rate × 100（每 100 幀的呼叫次數）。",
          "比值與呼叫數沿各方法的整體 Pareto 前緣內插（call_rate 取 log 線性，拆分的比例用同一權重線性內插再等比例縮放到總數）。",
          "「省下的來自有臉幀」= 有臉幀上少掉的呼叫 ÷ 總共少掉的呼叫。", ""]
    for ds, sfx in keys:
        t = PRIMARY[(ds, sfx)]
        L += [f"### {DS_LABEL[ds]}，參考 = {REF_LABEL[sfx]}，目標 mean_iou{sfx} = {t}", "", tbl_decompose(dd[ds], sfx, t), ""]
    L += ["### 各目標：相對 fixed_best 少掉的呼叫（每 100 幀，有臉 / 沒臉；負值 = 比 fixed_best 多）", ""]
    for ds, sfx in keys:
        L += [f"**{DS_LABEL[ds]}，參考 = {REF_LABEL[sfx]}**", "", tbl_decompose_all_targets(dd[ds], sfx, TARGETS[(ds, sfx)]), ""]
    L += ["## 2. 只看有臉幀：相同有臉幀 IoU 下，有臉幀上的 call_rate", "",
          "每個方法只用有臉幀的 (呼叫率, IoU) 取前緣；目標 = fixed_skip 在 N=3/5/10/30 時有臉幀的 IoU。括號 = ÷ fixed_best。", ""]
    for ds, sfx in keys:
        L += [f"### {DS_LABEL[ds]}，參考 = {REF_LABEL[sfx]}", "", tbl_segment_iso(dd[ds], sfx, "face"), ""]
    L += ["## 3. 只看沒臉幀：相同「沒有殘留框」比例下，沒臉幀上的 call_rate", "",
          "目標 = fixed_skip_E 在 N=5/10/30 時沒臉幀上「輸出也沒有框」的比例。", ""]
    for ds, sfx in keys:
        L += [f"### {DS_LABEL[ds]}，參考 = {REF_LABEL[sfx]}", "", tbl_segment_iso(dd[ds], sfx, "empty"), ""]
    L += ["## 4. 元件剔除：相同整體 mean_iou 下的 call_rate（括號 = ÷ fixed_best）", ""]
    for ds, sfx in keys:
        L += [f"### {DS_LABEL[ds]}，參考 = {REF_LABEL[sfx]}", "", tbl_knockout(dd[ds], sfx, TARGETS[(ds, sfx)]), "",
              "各元件的邊際效果（打開 ÷ 關掉，相同整體 mean_iou；< 1 = 這個元件省到呼叫）：", "",
              tbl_marginal(dd[ds], sfx, TARGETS[(ds, sfx)]), ""]
    L += ["## 5. 依影片重抽的 95% 信賴區間（1000 次 cluster bootstrap）", "",
          "每格：全部影片的比值（括號 = 重抽 95% 區間）。區間整段 < 1 = 打開的那個版本確定比較省；跨過 1 = 分不出來。", ""]
    for ds, sfx in keys:
        L += [f"### {DS_LABEL[ds]}，參考 = {REF_LABEL[sfx]}", "", tbl_bootstrap(raw[ds], sfx, TARGETS[(ds, sfx)]), ""]
        print("bootstrap", ds, sfx, flush=True)
    L += ["## 6. 穩健性（主要目標）", "",
          "交叉驗證：依受試者／場地分 2 折，在訓練折挑「整體 mean_iou ≥ 目標且 call_rate 最低」的參數，在留出折評估。",
          "逐影片配對：方法用整體前緣上達標且最省的參數；對照組用同樣方式挑的 (g, pix)，只讓 N 變動，形成每支影片上的曲線，"
          "在相同 call_rate 內插 mean_iou，看方法比曲線高或低。", ""]
    for ds, sfx in keys:
        t = PRIMARY[(ds, sfx)]
        cv, ns = tbl_cv(cfg, ds, raw[ds], sfx, t)
        L += [f"### {DS_LABEL[ds]}，參考 = {REF_LABEL[sfx]}，目標 {t}", "", f"交叉驗證（{ns} 個受試者／場地分 2 折）：", "", cv, "",
              "逐影片配對：", "", tbl_paired(raw[ds], dd[ds], sfx, t), ""]
    plot_keys = [k for k in [("chokepoint", ""), ("chokepoint", "_gt"), ("ami", ""), ("vw300", "_gt")] if k in keys]
    plot(dd, plot_keys, res_dir / "segment_split.png")
    out = res_dir / "SEGMENT_SPLIT_TABLES.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("wrote", out, flush=True)
    return 0
