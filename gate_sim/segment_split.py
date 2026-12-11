"""拆解 census gate 省下的呼叫來自哪裡。

(1) 片段拆分：依參考答案把每幀分成「有臉」（參考框 ≥ 1）與「沒臉」（0 張），
    分別記每個方法 × 參數在兩種幀上的呼叫次數與品質。
      有臉幀：分數 = 該幀 mean_iou 的定義（匈牙利匹配 IoU 總和 / max(輸出框數, 參考框數)）。
      沒臉幀：輸出還留著框 = 殘留框（mean_iou 把這種幀算 0 分；輸出也沒框的幀不列入 mean_iou）。
    所以整體 mean_iou = 有臉幀分數總和 / (有臉幀數 + 沒臉幀上的殘留框幀數)。
    人工標註當參考答案時只看有標註的幀（「不評估」幀的呼叫算進總數，不屬於任一片段）。

(2) 元件剔除（2×2×2）：variant B = 框邊 census（C）+ 框外粗略差分（O）+ 沒臉時全畫面粗略差分（D）。
      C+P = variant A、C+O+D = variant B、P = fixed_skip_E（沒臉每 N_empty 幀輪詢）、
      其餘 O+P、D、O+D、C+D、C+O+P 是把某些元件關掉的版本。
    census 關掉的版本，有臉時只剩 N 逾時（與框外差分），所以 N 用 fixed_skip 的細網格（2–120），
    g、pix 用 frame_diff 與 census_gate 兩邊網格的聯集：寧可讓「沒有 census」的對照組參數更多。

用法：
  python -m gate_sim.segment_split --datasets chokepoint ami vw300 --workers 12    # 模擬，寫 results/<ds>/segment_split.csv
  python -m gate_sim.segment_split --analyze                                      # 產生 results/SEGMENT_SPLIT.md
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, load_config, resolve_path
from .methods.census_gate import CensusMemo, run_census_gate
from .methods.common import DiffMemo
from .methods.simple import run_fixed_skip, run_fixed_skip_empty, run_frame_diff
from .metrics import _frame_match
from .video_io import list_videos

# 元件組合：名稱 -> (use_census, outside, empty)
COMBOS = {
    "P": (False, False, "poll"), "O+P": (False, True, "poll"), "D": (False, False, "diff"), "O+D": (False, True, "diff"),
    "C+P": (True, False, "poll"), "C+O+P": (True, True, "poll"), "C+D": (True, False, "diff"), "C+O+D": (True, True, "diff"),
}
COMBO_LABEL = {
    "P": "P：fixed_skip_E（沒臉輪詢）", "O+P": "O+P", "D": "D：固定間隔 + 沒臉時差分", "O+D": "O+D：B 拿掉 census",
    "C+P": "C+P：census A", "C+O+P": "C+O+P：B 改回輪詢", "C+D": "C+D：B 拿掉框外差分", "C+O+D": "C+O+D：census B",
}


class SegStats:
    """每個方法的模擬結果 → 依片段拆開的計數。"""

    def __init__(self, seq, mcfg):
        self.seq = seq
        self.keep, self.hit = float(mcfg["match_iou"]), float(mcfg["hit_iou"])
        T = seq.T
        self.all = np.ones(T, bool)
        self.face, self.empty = seq.ref_n > 0, seq.ref_n == 0
        self.gv = seq.gt_valid if seq.gt_valid is not None and seq.gt_valid.any() else None
        if self.gv is not None:
            self.face_gt, self.empty_gt = self.gv & (seq.gt_n > 0), self.gv & (seq.gt_n == 0)

    @staticmethod
    def _seg(sfx, called, out_n, sc, den, face, empty, valid):
        cnt = valid & (den > 0)
        return {
            f"n_eval{sfx}": int(valid.sum()), f"calls_eval{sfx}": int(called[valid].sum()),
            f"n_iou{sfx}": int(cnt.sum()), f"iou_sum{sfx}": float(sc[cnt].sum()),
            f"n_face{sfx}": int(face.sum()), f"calls_face{sfx}": int(called[face].sum()),
            f"sc_face{sfx}": float(sc[face].sum()), f"nobox_face{sfx}": int((out_n[face] == 0).sum()),
            f"n_empty{sfx}": int(empty.sum()), f"calls_empty{sfx}": int(called[empty].sum()),
            f"stale_empty{sfx}": int((out_n[empty] > 0).sum()),
        }

    def __call__(self, res) -> dict:
        s = self.seq
        out = {"n_frames": s.T, "n_calls": int(res.called.sum())}
        iou_sum, _ = _frame_match(res.out_pad, res.out_n, s.ref_pad, s.ref_n, self.keep, self.hit)
        den = np.maximum(res.out_n, s.ref_n)
        sc = np.where(den > 0, iou_sum / np.maximum(den, 1), 0.0)
        out.update(self._seg("", res.called, res.out_n, sc, den, self.face, self.empty, self.all))
        if self.gv is not None:
            v = self.gv
            ig, _ = _frame_match(res.out_pad[v], res.out_n[v], s.gt_pad[v], s.gt_n[v], self.keep, self.hit)
            dg = np.maximum(res.out_n[v], s.gt_n[v])
            sc_g, den_g = np.zeros(s.T), np.zeros(s.T, np.int64)
            sc_g[v] = np.where(dg > 0, ig / np.maximum(dg, 1), 0.0)
            den_g[v] = dg
            out.update(self._seg("_gt", res.called, res.out_n, sc_g, den_g, self.face_gt, self.empty_gt, v))
        return out


def _fmt(v):
    return f"{float(v)}" if isinstance(v, float) else f"{v}"


def run_seq(seq, cfg) -> list[dict]:
    mc = cfg["methods"]
    p = mc["census_gate"]
    st = SegStats(seq, cfg["metrics"])
    dm = DiffMemo(seq)
    rows = []

    def add(method, res, params):
        rows.append({"dataset": seq.dataset, "video": seq.video, "fps_label": seq.fps_label, "method": method,
                     "params": params, **st(res)})

    n_empty = int(p["N_empty"])
    Ns = [int(n) for n in mc["fixed_skip"]["N"]]
    for N in Ns:
        add("fixed_skip", run_fixed_skip(seq, N), f"N={N}")
        add("fixed_skip_E", run_fixed_skip_empty(seq, N, int(mc["fixed_skip_E"]["N_empty"])), f"N={N}")
    for g, pix in itertools.product(mc["frame_diff"]["g"], mc["frame_diff"]["pix"]):
        add("frame_diff", run_frame_diff(seq, dm, float(g), float(pix)), f"g={float(g)},pix={float(pix)}")

    # census 關掉的版本：N 細網格 × (g, pix) 聯集網格
    gs = sorted({float(x) for x in mc["frame_diff"]["g"]} | {float(x) for x in p["g"]})
    pixs = sorted({float(x) for x in mc["frame_diff"]["pix"]} | {float(x) for x in p["pix"]})
    for N, g, pix in itertools.product(Ns, gs, pixs):
        for combo in ("O+P", "D", "O+D"):
            _, o, e = COMBOS[combo]
            res = run_census_gate(seq, None, dm, 0, 0.5, 0, N, n_empty, "A", g, pix, use_census=False, outside=o, empty=e)
            add(combo, res, f"N={N},g={g},pix={pix}")

    # census 開著的版本：和主實驗相同的網格；C+P、C+O+D 的參數字串和 runs.csv 一致（方便逐列核對）
    k_max, n_max = max(p["K"]), max(p["N"])
    md = float(p["min_dist"])
    for band in p["band"]:
        cm = CensusMemo(seq, int(band), md, int(k_max), int(n_max) - 1)
        for K, r, d, N in itertools.product(p["K"], p["r"], p["d"], p["N"]):
            K, r, d, N, band = int(K), float(r), int(d), int(N), int(band)
            common = f"K={K},r={r},d={d},N={N},band={band},min_dist={md}"
            add("C+P", run_census_gate(seq, cm, dm, K, r, d, N, n_empty, "A"), f"variant=A,{common}")
            for g, pix in itertools.product(p["g"], p["pix"]):
                g, pix = float(g), float(pix)
                for combo in ("C+O+D", "C+D", "C+O+P"):
                    _, o, e = COMBOS[combo]
                    res = run_census_gate(seq, cm, dm, K, r, d, N, n_empty, "A", g, pix, outside=o, empty=e)
                    prm = f"variant=B,g={g},pix={pix},{common}" if combo == "C+O+D" else f"g={g},pix={pix},{common}"
                    add(combo, res, prm)
    return rows


# 第二輪：沒臉時的差分改用獨立的逾時上限 Ne（第一輪的 D 系列和有臉時共用 N）
NE_OFF = [30, 60, 120, 600]      # census 關掉的版本：有臉時 N 細網格 × 這些 Ne
NE_ON = [600]                    # census 開著的版本（B 系列）：規格網格 × Ne=600（第一輪已有 Ne = N = 10/30/60）


def run_seq_decoupled(seq, cfg) -> list[dict]:
    """方法名加「~」：D~、O+D~、C+D~、C+O+D~。分析時和第一輪同名方法（Ne = N）合併成同一族參數。"""
    mc = cfg["methods"]
    p = mc["census_gate"]
    st = SegStats(seq, cfg["metrics"])
    dm = DiffMemo(seq)
    rows = []

    def add(method, res, params):
        rows.append({"dataset": seq.dataset, "video": seq.video, "fps_label": seq.fps_label, "method": method,
                     "params": params, **st(res)})

    n_empty = int(p["N_empty"])
    Ns = [int(n) for n in mc["fixed_skip"]["N"]]
    gs = sorted({float(x) for x in mc["frame_diff"]["g"]} | {float(x) for x in p["g"]})
    pixs = sorted({float(x) for x in mc["frame_diff"]["pix"]} | {float(x) for x in p["pix"]})
    for N, ne, g, pix in itertools.product(Ns, NE_OFF, gs, pixs):
        if ne == N:
            continue                     # 和第一輪重複
        for combo in ("D", "O+D"):
            _, o, e = COMBOS[combo]
            res = run_census_gate(seq, None, dm, 0, 0.5, 0, N, n_empty, "A", g, pix, use_census=False, outside=o,
                                  empty=e, empty_timeout=ne)
            add(combo + "~", res, f"N={N},Ne={ne},g={g},pix={pix}")
    k_max, n_max = max(p["K"]), max(p["N"])
    md = float(p["min_dist"])
    for band in p["band"]:
        cm = CensusMemo(seq, int(band), md, int(k_max), int(n_max) - 1)
        for K, r, d, N in itertools.product(p["K"], p["r"], p["d"], p["N"]):
            K, r, d, N, band = int(K), float(r), int(d), int(N), int(band)
            common = f"K={K},r={r},d={d},N={N},band={band},min_dist={md}"
            for g, pix, ne in itertools.product(p["g"], p["pix"], NE_ON):
                g, pix = float(g), float(pix)
                for combo in ("C+O+D", "C+D"):
                    _, o, e = COMBOS[combo]
                    res = run_census_gate(seq, cm, dm, K, r, d, N, n_empty, "A", g, pix, outside=o, empty=e,
                                          empty_timeout=ne)
                    add(combo + "~", res, f"Ne={ne},g={g},pix={pix},{common}")
    return rows


MODES = {"base": (run_seq, "segment_split"), "decoupled": (run_seq_decoupled, "segment_split_dec")}


def seg_job(args):
    from .run import iter_seqs

    cfg, dataset, video, fps_targets = args[:4]
    fn = MODES[args[4] if len(args) > 4 else "base"][0]
    t0 = time.time()
    rows = []
    for seq in iter_seqs(cfg, dataset, video, fps_targets):
        rows.extend(fn(seq, cfg))
    return video, time.time() - t0, rows


def simulate(cfg, datasets, fps_targets, workers, limit=None, mode="base"):
    from .run import run_isolated

    stem = MODES[mode][1]

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    res_dir = resolve_path(cfg["paths"]["results_dir"])
    for ds in datasets:
        vids = [v.name for v in list_videos(cfg["datasets"][ds], PROJECT_ROOT)][:limit]
        parts = res_dir / ds / "parts" / stem
        parts.mkdir(parents=True, exist_ok=True)
        todo = [v for v in vids if not (parts / f"{v}.csv").exists()]
        print(f"[{ds}] {len(vids)} videos, {len(todo)} to run", flush=True)
        t0 = time.time()
        cnt = [0]

        def done(i, res, todo=todo, parts=parts, t0=t0, cnt=cnt):
            name, dt, rows = res
            pd.DataFrame(rows).to_csv(parts / f"{todo[i]}.csv", index=False)
            cnt[0] += 1
            print(f"  {cnt[0]}/{len(todo)} {name}: {len(rows)} rows, {dt:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

        if todo:
            run_isolated(seg_job, [(cfg, ds, v, fps_targets, mode) for v in todo], workers, done, parts / "_tmp",
                         names=todo)
        d = pd.concat([pd.read_csv(parts / f"{v}.csv", dtype={"video": str, "fps_label": str, "params": str})
                       for v in vids], ignore_index=True)
        out = res_dir / ds / (f"{stem}.csv" if limit is None else f"{stem}_partial.csv")
        d.to_csv(out, index=False)
        print(f"wrote {out} ({len(d)} rows)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--datasets", nargs="*", default=["chokepoint", "ami", "vw300"])
    ap.add_argument("--fps", nargs="*", default=["orig"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--mode", choices=list(MODES), default="base", help="decoupled = 第二輪（沒臉時獨立逾時 Ne）")
    args = ap.parse_args(argv)
    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    if args.analyze:
        from .segment_report import main as report_main

        return report_main(cfg, args.datasets)
    fps = [f if f == "orig" else float(f) for f in args.fps]
    simulate(cfg, args.datasets, fps, args.workers, args.limit, args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
