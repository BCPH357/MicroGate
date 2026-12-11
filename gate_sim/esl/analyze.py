"""步驟 2–3 的分析：只在訓練折挑參數，報留出折。

挑參數規則（每個方法、每折各自挑）：
  訓練折上品質 ≥ 目標（加限制的版本另外要求設定的結構上限 ≤ 29 幀，見 struct_max_gap；R = 30）的設定中，
  選呼叫率最低的；同呼叫率選品質較高的；再相同選 cfg_id 較小的。沒有設定達標 = 這個目標下該方法「達不到」。
  品質：以偵測器為參考 = F1（一致性與反向一致性的調和平均）；以人工標註為參考 = F1@0.5。
  目標：以偵測器為參考 = 固定值；以人工標註為參考 = 訓練折上每幀都跑的 F1 減 drop。
留出折：兩折各自用另一折挑出的設定，計數加總後算（每支影片恰好當一次留出）。

用法：
  python -m gate_sim.esl.analyze -c configs/base.yaml -c configs/esl.yaml bases   # 給 census v2 的 C+D* 基底
  python -m gate_sim.esl.analyze -c configs/base.yaml -c configs/esl.yaml final   # 主表、Pareto、敏感度、消融
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, resolve_path
from .folds import assign_folds
from .sweep import COLS, PARTS, config_table, part_path

METHODS = ["fixed_best", "frame_diff", "statues", "frame_diff_T", "statues_T", "orb_ncc", "kalman", "D*", "O+D*", "census_A",
           "C+D*", "census_B", "census_v2"]
MAIN_METHODS = ["fixed_best", "frame_diff", "statues", "orb_ncc", "kalman", "D*", "census_A", "census_B", "census_v2"]
# 主結果（加限制）用 frame_diff / Statues 的逾時版；補充（不加限制）用原版
TIMEOUT_VARIANT = {"frame_diff": "frame_diff_T", "statues": "statues_T"}


def main_methods(cname: str) -> list:
    return [TIMEOUT_VARIANT.get(m, m) for m in MAIN_METHODS] if cname == "cap30" else list(MAIN_METHODS)


LABEL = {"fixed_best": "fixed (best of fixed_skip / fixed_skip_E)", "fixed_skip": "fixed_skip（純定期）", "frame_diff": "frame_diff", "statues": "Statues-style",
         "frame_diff_T": "frame_diff + 逾時 N", "statues_T": "Statues-style + 逾時 N",
         "orb_ncc": "orb_ncc", "kalman": "kalman", "D*": "D*", "O+D*": "O+D*", "census_A": "census A",
         "C+D*": "C+D*", "census_B": "census B", "census_v2": "census v2"}
CONSTRAINTS = {"cap30": True, "free": False}
V2_OFFSET = 10_000_000
STRUCT_MAX_GAP = 29          # 加限制：N ≤ 30 且 Ne ≤ 30 → 最長連續不呼叫 ≤ 29（Dat 2026 的 R-refresh，R = 30）

# 「距上次呼叫滿 N 幀就強制呼叫」的方法；有臉用 N、沒臉用 Ne 的方法
_N_ONLY = ("fixed_skip", "frame_diff_T", "statues_T")
_N_NE = ("fixed_skip_E", "D*", "O+D*", "census_A", "C+D*", "census_B", "census_v2", "kalman", "orb_ncc")


def struct_max_gap(rows: pd.DataFrame) -> np.ndarray:
    """每個設定在結構上保證的最長連續不呼叫（幀），和資料無關。

    所有方法都在距上次呼叫滿 N 幀（有臉）或 Ne 幀（沒臉）時強制呼叫，所以最長不呼叫 ≤ max(N, Ne) − 1；
    every_frame = 0；frame_diff、statues 原版沒有強制呼叫 = inf。
    """
    m = rows.method.to_numpy()
    N = rows.N.to_numpy(float)
    Ne = rows.Ne.to_numpy(float) if "Ne" in rows else np.full(len(rows), np.nan)
    out = np.full(len(rows), np.inf)
    out[m == "every_frame"] = 0
    a = np.isin(m, _N_ONLY)
    out[a] = N[a] - 1
    b = np.isin(m, _N_NE)
    out[b] = np.fmax(N[b], Ne[b]) - 1
    known = np.isin(m, ("every_frame", "frame_diff", "statues") + _N_ONLY + _N_NE)
    if not known.all() or np.isnan(out).any():
        raise ValueError(f"struct_max_gap: 未知方法或缺 N/Ne：{sorted(set(m[~known | np.isnan(out)]))}")
    return out


def esl_out(cfg) -> Path:
    return resolve_path(cfg["paths"]["results_dir"])


def v2_dir(cfg) -> Path:
    return esl_out(cfg) / "v2"


class Data:
    """一個資料集：每折的計數加總（最長不呼叫取最大），以及需要時逐影片讀出指定設定。"""

    def __init__(self, cfg, ds, with_v2=True):
        self.cfg, self.ds = cfg, ds
        self.configs = config_table(cfg)
        folds = assign_folds(cfg, ds)
        self.videos = sorted(folds)
        self.fold = np.array([folds[v] for v in self.videos])
        self.v2 = None
        p = v2_dir(cfg) / f"{ds}_configs.csv"
        if with_v2 and p.exists():
            self.v2 = pd.read_csv(p)
        first = self._video(self.videos[0])
        self.cols = list(first[1])
        self.refs = [r for r in ("det", "gt") if f"{r}_tp" in self.cols]
        self.ig = self.cols.index("max_gap")
        self.bound = struct_max_gap(self.rows())     # 列順序 = S 的第二維
        n = len(self.rows())
        self.S = np.zeros((2, n, len(self.cols)))
        self.still = {}
        for i, v in enumerate(self.videos):
            M, _, still = self._video(v)
            f = self.fold[i]
            g = self.S[f, :, self.ig].copy()
            self.S[f] += M
            self.S[f, :, self.ig] = np.maximum(g, M[:, self.ig])
            self.still[v] = still
        self._pv = {}

    def rows(self) -> pd.DataFrame:
        """所有設定（v2 的 cfg_id 從 V2_OFFSET 開始）；列順序 = S 的第二維。"""
        if self.v2 is None:
            return self.configs
        return pd.concat([self.configs, self.v2], ignore_index=True)

    def _video(self, v):
        mats, cols, still = [], None, None
        n_main = len(self.configs)
        M = None
        for part in PARTS:
            z = np.load(part_path(self.cfg, self.ds, v, part))
            cols = [str(c) for c in z["cols"]]
            if M is None:
                M = np.full((n_main, len(cols)), np.nan)
            M[z["cfg_id"]] = z["M"]
            still = float(z["still"])
        mats.append(M)
        if self.v2 is not None:
            z = np.load(v2_dir(self.cfg) / self.ds / f"{v}.npz")
            Mv = np.full((len(self.v2), len(cols)), np.nan)
            Mv[z["cfg_id"] - V2_OFFSET] = z["M"]
            mats.append(Mv)
        return np.concatenate(mats), cols, still

    def idx(self, cfg_ids):
        cfg_ids = np.asarray(cfg_ids)
        return np.where(cfg_ids >= V2_OFFSET, cfg_ids - V2_OFFSET + len(self.configs), cfg_ids)

    def per_video(self, cfg_ids) -> np.ndarray:
        """[V, len(cfg_ids), cols]。"""
        need = [c for c in set(int(x) for x in cfg_ids) if c not in self._pv]
        if need:
            rows = self.idx(need)
            got = np.stack([self._video(v)[0][rows] for v in self.videos], 1)    # [len(need), V, cols]
            for c, arr in zip(need, got):
                self._pv[c] = arr
        return np.stack([self._pv[int(c)] for c in cfg_ids], 1)

    def candidates(self, method) -> np.ndarray:
        r = self.rows()
        if method == "fixed_best":
            return r.cfg_id[r.method.isin(["fixed_skip", "fixed_skip_E"])].to_numpy()
        return r.cfg_id[r.method == method].to_numpy()


# ---------- 指標 ----------
def metrics(X: np.ndarray, cols, ref) -> dict:
    g = lambda f: X[..., cols.index(f"{ref}_{f}")]  # noqa: E731
    tp, fp, fn = g("tp"), g("fp"), g("fn")
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"call_rate": X[..., cols.index("n_calls")] / X[..., cols.index("T")],
                "f1": 2 * tp / (2 * tp + fp + fn), "consistency": tp / (tp + fp), "reverse": tp / (tp + fn),
                "mean_iou": g("iou_score") / g("iou_cnt"), "stale": g("stale") / g("nf"),
                "max_gap": X[..., cols.index("max_gap")], "content_rate": X[..., cols.index("n_content")] / X[..., cols.index("T")]}


def target_value(d: Data, ref, kind, val, train_fold) -> float:
    if kind == "det":
        return float(val)
    ef = metrics(d.S[train_fold, d.idx([0])[0]], d.cols, ref)["f1"]
    return float(ef - val)


def select(d: Data, method, ref, train_fold, q_target, constrained, cand=None):
    ids = d.candidates(method) if cand is None else np.asarray(cand)
    if len(ids) == 0:
        return None
    m = metrics(d.S[train_fold, d.idx(ids)], d.cols, ref)
    ok = np.nan_to_num(m["f1"], nan=-1) >= q_target - 1e-12
    if constrained:
        ok &= d.bound[d.idx(ids)] <= int(d.cfg["esl"].get("max_gap", STRUCT_MAX_GAP))
    if not ok.any():
        return None
    i = np.lexsort((ids[ok], -m["f1"][ok], m["call_rate"][ok]))[0]
    return int(ids[ok][i])


def heldout(d: Data, sel: dict) -> np.ndarray | None:
    """sel = {test_fold: cfg_id}；回傳兩折留出加總後的計數列。"""
    if any(sel.get(f) is None for f in (0, 1)):
        return None
    X = d.S[0, d.idx([sel[0]])[0]] + d.S[1, d.idx([sel[1]])[0]]
    X[d.ig] = max(d.S[0, d.idx([sel[0]])[0], d.ig], d.S[1, d.idx([sel[1]])[0], d.ig])
    return X


def targets(cfg, ref, pareto=False):
    t = cfg["esl"]["pareto" if pareto else "targets"]
    if ref == "det":
        return [("det", float(x)) for x in t["det"]]
    return [("gt_drop", float(x)) for x in t["gt_drop"]]


def v2_candidates(d: Data, base_id) -> np.ndarray:
    if d.v2 is None:
        return np.zeros(0, np.int64)
    return d.v2.cfg_id[d.v2.base_id == base_id].to_numpy()


def select_method(d: Data, method, ref, kind, val, constrained):
    """回傳 {test_fold: cfg_id 或 None}，以及每折的目標值。"""
    sel, tv = {}, {}
    for f in (0, 1):
        tr = 1 - f
        q = target_value(d, ref, kind, val, tr)
        tv[f] = q
        if method == "census_v2":
            base = select(d, "C+D*", ref, tr, q, constrained)
            sel[f] = None if base is None else select(d, "census_v2", ref, tr, q, constrained, cand=v2_candidates(d, base))
        else:
            sel[f] = select(d, method, ref, tr, q, constrained)
    return sel, tv


def describe(d: Data, cfg_id) -> str:
    if cfg_id is None:
        return ""
    r = d.rows().iloc[d.idx([cfg_id])[0]]
    keys = [c for c in COLS[1:] + ["base_id"] if c in r.index and not pd.isna(r[c])]
    return f"{r.method}(" + ", ".join(f"{k}={_fmt(r[k])}" for k in keys) + ")"


def _fmt(x):
    return f"{int(x)}" if float(x).is_integer() else f"{x:g}"


# ---------- bases：census v2 的 C+D* 基底 ----------
def cmd_bases(cfg):
    out = {}
    for ds in cfg["esl"]["datasets"]:
        d = Data(cfg, ds, with_v2=False)
        bases = set()
        for ref in d.refs:
            for kind, val in sorted(set(targets(cfg, ref)) | set(targets(cfg, ref, pareto=True))):
                for cname, con in CONSTRAINTS.items():
                    for f in (0, 1):
                        b = select(d, "C+D*", ref, 1 - f, target_value(d, ref, kind, val, 1 - f), con)
                        if b is not None:
                            bases.add(b)
        out[ds] = sorted(bases)
        print(f"[{ds}] {len(out[ds])} C+D* bases for census v2", flush=True)
    p = v2_dir(cfg)
    p.mkdir(parents=True, exist_ok=True)
    (p / "bases.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------- final ----------
def main_tables(cfg, d: Data, rows_out: list):
    for ref in d.refs:
        for pareto in (False, True):
            for kind, val in targets(cfg, ref, pareto):
                for cname, con in CONSTRAINTS.items():
                    for mth in METHODS:
                        sel, tv = select_method(d, mth, ref, kind, val, con)
                        X = heldout(d, sel)
                        row = {"dataset": d.ds, "ref": ref, "constraint": cname, "set": "pareto" if pareto else "main",
                               "target_kind": kind, "target": val, "target_f0": tv[0], "target_f1": tv[1], "method": mth,
                               "cfg_f0": sel[0], "cfg_f1": sel[1], "desc_f0": describe(d, sel[0]),
                               "desc_f1": describe(d, sel[1]), "reached": X is not None}
                        for f in (0, 1):
                            if sel[f] is not None:
                                tm = metrics(d.S[1 - f, d.idx([sel[f]])[0]], d.cols, ref)
                                row[f"train{1 - f}_call_rate"] = tm["call_rate"]
                                row[f"train{1 - f}_f1"] = tm["f1"]
                        if X is not None:
                            m = metrics(X, d.cols, ref)
                            row.update({f"ho_{k}": float(v) for k, v in m.items()})
                            for r2 in d.refs:                      # 另一種參考答案下的留出品質（同一組設定）
                                if r2 != ref:
                                    m2 = metrics(X, d.cols, r2)
                                    row.update({f"ho_{r2}_{k}": float(m2[k]) for k in ("f1", "consistency", "reverse", "mean_iou", "stale")})
                        rows_out.append(row)


def every_frame_rows(cfg, d: Data, rows_out):
    X = d.S[0, 0] + d.S[1, 0]
    for ref in d.refs:
        m = metrics(X, d.cols, ref)
        rows_out.append({"dataset": d.ds, "ref": ref, **{f"all_{k}": float(v) for k, v in m.items()},
                         "train0_f1": float(metrics(d.S[0, 0], d.cols, ref)["f1"]),
                         "train1_f1": float(metrics(d.S[1, 0], d.cols, ref)["f1"]),
                         "videos_f0": int((d.fold == 0).sum()), "videos_f1": int((d.fold == 1).sum()),
                         "frames_f0": float(d.S[0, 0, d.cols.index("T")]), "frames_f1": float(d.S[1, 0, d.cols.index("T")])})


def sensitivity(cfg, d: Data, rows_out):
    """C+D* 在主要目標（加限制）挑出的設定附近，K、d、r、N 各自變動時的留出呼叫率與 F1。"""
    r = d.configs
    cd = r[r.method == "C+D*"]
    key = {tuple(x): int(i) for x, i in zip(cd[["K", "r", "d", "N", "band", "Ne", "g", "pix"]].to_numpy(), cd.cfg_id)}
    grid = cfg["methods"]["census_gate"]
    for ref in d.refs:
        kind, val = ("det", cfg["esl"]["targets"]["primary_det"]) if ref == "det" else ("gt_drop", cfg["esl"]["targets"]["primary_gt_drop"])
        sel, _ = select_method(d, "C+D*", ref, kind, val, True)
        if sel[0] is None or sel[1] is None:
            continue
        base = {f: r.iloc[sel[f]][["K", "r", "d", "N", "band", "Ne", "g", "pix"]].to_dict() for f in (0, 1)}
        for p in ("K", "d", "r", "N"):
            for x in grid[p]:
                ids = {}
                for f in (0, 1):
                    b = dict(base[f])
                    b[p] = x
                    ids[f] = key[tuple(float(b[k]) for k in ("K", "r", "d", "N", "band", "Ne", "g", "pix"))]
                X = heldout(d, ids)
                m = metrics(X, d.cols, ref)
                rows_out.append({"dataset": d.ds, "ref": ref, "param": p, "value": x,
                                 "is_selected_f0": float(base[0][p]) == float(x), "is_selected_f1": float(base[1][p]) == float(x),
                                 "ho_call_rate": float(m["call_rate"]), "ho_f1": float(m["f1"]), "ho_max_gap": float(m["max_gap"]),
                                 "cfg_f0": ids[0], "cfg_f1": ids[1]})


ABLATIONS = [("C+D*", "D*"), ("census_B", "O+D*"), ("census_v2", "D*")]
# P2：C+D* vs 定期呼叫。Dat 2026：不看內容的策略裡，定期呼叫最佳。fixed_skip = 純定期；fixed_best = fixed_skip / fixed_skip_E 取較好者。
# 用另一個亂數種子（cmd_final 的 rng_periodic），上面三組比較的 bootstrap 結果和加入前逐位元相同。
ABLATIONS_PERIODIC = [("C+D*", "fixed_skip"), ("C+D*", "fixed_best")]


def ablation(cfg, d: Data, rows_out, n_boot, rng, pairs=ABLATIONS):
    plan = []
    for ref in d.refs:
        for kind, val in targets(cfg, ref):
            for cname, con in CONSTRAINTS.items():
                for a, b in pairs:
                    plan.append((ref, kind, val, cname, a, b, select_method(d, a, ref, kind, val, con)[0],
                                 select_method(d, b, ref, kind, val, con)[0]))
    need = {x for p in plan for x in (p[6][0], p[6][1], p[7][0], p[7][1]) if x is not None}
    if need:
        d.per_video(sorted(need))                                  # 一次讀完所有影片
    for ref, kind, val, cname, a, b, sa, sb in plan:
        row = {"dataset": d.ds, "ref": ref, "constraint": cname, "target_kind": kind, "target": val,
               "method": a, "baseline": b, "cfg_a": [sa[0], sa[1]], "cfg_b": [sb[0], sb[1]]}
        if any(x is None for x in (sa[0], sa[1], sb[0], sb[1])):
            row["reached"] = False
            rows_out.append(row)
            continue
        ids = [sa[0], sa[1], sb[0], sb[1]]
        P = d.per_video(ids)                                   # [V, 4, cols]
        # 每支影片用它當留出時（測試折 = 該影片的折）挑出的設定
        fa = np.where(d.fold[:, None] == 0, P[:, 0], P[:, 1])  # [V, cols]
        fb = np.where(d.fold[:, None] == 0, P[:, 2], P[:, 3])
        V = len(d.videos)
        idx = rng.integers(0, V, (n_boot, V))
        ic = d.cols.index("n_calls")

        def stats(ix):
            A, B = fa[ix].sum(-2), fb[ix].sum(-2)
            ma, mb = metrics(A, d.cols, ref), metrics(B, d.cols, ref)
            return A[..., ic] / B[..., ic], ma["f1"], mb["f1"], ma["f1"] - mb["f1"], ma["call_rate"], mb["call_rate"]
        full = stats(np.arange(V))
        boot = stats(idx)
        names = ["call_ratio", "f1_a", "f1_b", "f1_diff", "call_rate_a", "call_rate_b"]
        row["reached"] = True
        for nm, x, bx in zip(names, full, boot):
            row[nm] = float(x)
            row[nm + "_lo"], row[nm + "_hi"] = (float(v) for v in np.nanpercentile(bx, [2.5, 97.5]))
        rows_out.append(row)


def cmd_final(cfg):
    out = esl_out(cfg) / "step2"
    out.mkdir(parents=True, exist_ok=True)
    main_rows, ef_rows, sens_rows, abl_rows, still_rows = [], [], [], [], []
    rng = np.random.default_rng(0)
    rng_periodic = np.random.default_rng(1)
    for ds in cfg["esl"]["datasets"]:
        d = Data(cfg, ds)
        every_frame_rows(cfg, d, ef_rows)
        main_tables(cfg, d, main_rows)
        sensitivity(cfg, d, sens_rows)
        ablation(cfg, d, abl_rows, int(cfg["esl"]["bootstrap"]), rng)
        ablation(cfg, d, abl_rows, int(cfg["esl"]["bootstrap"]), rng_periodic, ABLATIONS_PERIODIC)
        still_rows += [{"dataset": ds, "video": v, "fold": int(f), "still_ratio": d.still[v]} for v, f in zip(d.videos, d.fold)]
        print(f"[{ds}] done", flush=True)
    pd.DataFrame(main_rows).to_csv(out / "heldout_all.csv", index=False)
    pd.DataFrame(ef_rows).to_csv(out / "every_frame.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(out / "sensitivity.csv", index=False)
    s3 = esl_out(cfg) / "step3"
    s3.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(abl_rows).to_csv(s3 / "ablation.csv", index=False)
    pd.DataFrame(still_rows).to_csv(out / "still_ratio_per_video.csv", index=False)
    # 延遲分析要用的設定（主要目標 × 兩種限制 × 每種參考答案，每個方法每折一個設定）
    sel = pd.DataFrame(main_rows)
    sel = sel[sel.set == "main"][["dataset", "ref", "constraint", "target_kind", "target", "method", "cfg_f0", "cfg_f1"]]
    sel.to_csv(out / "selected_main.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["bases", "final"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"bases": cmd_bases, "final": cmd_final}[args.cmd](cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
