"""步驟 2 主掃描（階段 A）：每支影片 × 每個方法設定的計數，寫到 results/esl/sweep/<ds>/<video>.npz。

每列 = 一個設定（configs.csv 的 cfg_id），欄位 = 每種參考答案的 FIELDS（evaluate.py）+ n_calls、max_gap、n_content、T。
census v2 的 k/W/N_f 要先在訓練折挑出 C+D* 的參數，放在階段 C（gate_sim/esl/stage_c.py）。

用法：python -m gate_sim.esl.sweep -c configs/base.yaml -c configs/esl.yaml [--datasets ...] [--workers 12]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..boxes import pad_boxes
from ..config import PROJECT_ROOT, load_config, resolve_path
from ..methods.kalman import run_kalman
from ..methods.orb_ncc import run_orb_ncc
from ..video_io import list_videos
from .data import alt_thresholds, load_video
from .engine import Engine
from .evaluate import FIELDS, NF, RefSpec, eval_outputs

COLS = ["method", "N", "Ne", "K", "r", "d", "band", "g", "pix", "area", "thr", "kc", "W", "Nf"]
EXTRA = ["n_calls", "max_gap", "n_content", "T"]
REFS = ("det", "gt")


def config_table(cfg) -> pd.DataFrame:
    m = cfg["methods"]
    rows = [dict(method="every_frame")]
    rows += [dict(method="fixed_skip", N=int(N)) for N in m["fixed_skip"]["N"]]
    rows += [dict(method="fixed_skip_E", N=int(N), Ne=int(Ne)) for N, Ne in itertools.product(m["fixed_skip_E"]["N"], m["fixed_skip_E"]["Ne"])]
    rows += [dict(method="frame_diff", g=float(g), pix=float(p)) for g, p in itertools.product(m["frame_diff"]["g"], m["frame_diff"]["pix"])]
    rows += [dict(method="statues", pix=float(p), area=int(a)) for p, a in itertools.product(m["statues"]["pix"], m["statues"]["area"])]
    df_ = m["diff_family"]
    for name in ("D*", "O+D*"):
        rows += [dict(method=name, N=int(N), Ne=int(Ne), g=float(g), pix=float(p))
                 for N, Ne, g, p in itertools.product(df_["N"], df_["Ne"], df_["g"], df_["pix"])]
    cg = m["census_gate"]
    face = list(itertools.product(cg["K"], cg["r"], cg["d"], cg["N"], cg["band"]))
    rows += [dict(method="census_A", K=int(K), r=float(r), d=int(d), N=int(N), band=int(b), Ne=int(Ne))
             for (K, r, d, N, b), Ne in itertools.product(face, cg["Ne"])]
    for name in ("C+D*", "census_B"):
        rows += [dict(method=name, K=int(K), r=float(r), d=int(d), N=int(N), band=int(b), Ne=int(Ne), g=float(g), pix=float(p))
                 for (K, r, d, N, b), Ne, g, p in itertools.product(face, cg["Ne"], cg["g"], cg["pix"])]
    o = m["orb_ncc"]
    rows += [dict(method="orb_ncc", thr=float(t), N=int(N), Ne=int(Ne)) for t, N, Ne in itertools.product(o["ncc_thresh"], o["N"], o["Ne"])]
    k = m["kalman"]
    rows += [dict(method="kalman", thr=float(t), N=int(N), Ne=int(Ne)) for t, N, Ne in itertools.product(k["unc_thresh"], k["N"], k["Ne"])]
    # 後來加的「有逾時」版本接在最後，前面的 cfg_id 不變
    if "frame_diff_T" in m:
        rows += [dict(method="frame_diff_T", g=float(g), pix=float(p), N=int(N))
                 for g, p, N in itertools.product(m["frame_diff"]["g"], m["frame_diff"]["pix"], m["frame_diff_T"]["N"])]
    if "statues_T" in m:
        rows += [dict(method="statues_T", pix=float(p), area=int(a), N=int(N))
                 for p, a, N in itertools.product(m["statues"]["pix"], m["statues"]["area"], m["statues_T"]["N"])]
    df = pd.DataFrame(rows, columns=COLS)
    df.insert(0, "cfg_id", np.arange(len(df)))
    return df


def metric_names(refs):
    return [f"{r}_{f}" for r in refs for f in FIELDS] + EXTRA


def sweep_dir(cfg) -> Path:
    return resolve_path(cfg["paths"]["results_dir"]) / "sweep"


GATE = ("fixed_skip", "fixed_skip_E", "D*", "O+D*", "census_A", "C+D*", "census_B")


def gate_spec(eng: Engine, sub: pd.DataFrame) -> dict:
    """把同步模擬能處理的設定轉成 Engine.simulate 的輸入陣列。"""
    m = sub.method.to_numpy()
    C = len(sub)
    N = sub.N.to_numpy().astype(np.int64)
    Ne = np.where(m == "fixed_skip", N, np.nan_to_num(sub.Ne.to_numpy(), nan=1)).astype(np.int64)
    cen = np.isin(m, ("census_A", "C+D*", "census_B"))
    outside = np.isin(m, ("O+D*", "census_B"))
    emp_diff = np.isin(m, ("D*", "O+D*", "C+D*", "census_B"))

    def idx(col, values, default):
        x = sub[col].to_numpy()
        out = np.zeros(C, np.int64)
        ok = ~pd.isna(x)
        out[ok] = [values.index(type(default)(v)) for v in x[ok]]
        return out
    return dict(N=N, Ne=Ne, cen=cen, outside=outside, emp_diff=emp_diff,
                band_i=idx("band", eng.bands, 0), iK=idx("K", eng.Ks, 0), ir=idx("r", eng.rs, 0.0),
                idd=idx("d", eng.ds, 0), pix_i=idx("pix", eng.pixes, 0.0), g_i=idx("g", eng.gs, 0.0))


def run_scalar(eng: Engine, v, refs, row):
    """同步模擬以外的方法：回傳 (計數向量, n_calls, max_gap, n_content)。"""
    mth = row.method
    if mth == "every_frame":
        return eng.eval_calls(np.arange(v.T))
    if mth == "frame_diff":
        return eng.eval_calls(*eng.frame_diff_calls(float(row.g), float(row.pix)))
    if mth == "statues":
        return eng.eval_calls(*eng.statues_calls(v.statues_pix.index(int(row.pix)), int(row.area)))
    if mth == "frame_diff_T":
        return eng.eval_calls(*eng.frame_diff_calls(float(row.g), float(row.pix), N=int(row.N)))
    if mth == "statues_T":
        return eng.eval_calls(*eng.statues_calls(v.statues_pix.index(int(row.pix)), int(row.area), N=int(row.N)))
    if mth in ("orb_ncc", "kalman"):
        p = dict(v.seq.cfg["methods"][mth])
        p["N_empty"] = int(row.Ne)
        fn = run_orb_ncc if mth == "orb_ncc" else run_kalman
        res = fn(v.seq, p, float(row.thr), int(row.N))
        tot = eval_outputs(res.out_pad, res.out_n, refs, **eng.ev)
        c = np.flatnonzero(res.called).tolist() + [v.T]
        return tot, int(res.called.sum()), int((np.diff(c) - 1).max()), int((res.reason == 2).sum())
    raise ValueError(mth)


def make_refs(v):
    s = v.seq
    refs = {"det": RefSpec(s.ref_pad, s.ref_n, np.ones(v.T, bool))}
    if v.gt_pad is not None:
        refs["gt"] = RefSpec(v.gt_pad, v.gt_n, v.gt_valid, v.ign_pad, v.ign_n)
    return refs


def alt_refs(cfg, v, px: float) -> dict:
    """另一個最小評估框寬的參考答案（名稱加 @w<px>）：框寬門檻換掉，人工標註的不評估區域改用該門檻的 0d 結果。"""
    from .data import det_size, load_ignore

    w = px / det_size(cfg)
    s = v.seq
    tag = f"@w{px:g}"
    refs = {"det" + tag: RefSpec(s.ref_pad, s.ref_n, np.ones(v.T, bool), wmin=w)}
    if v.gt_pad is not None:
        ign = load_ignore(cfg, v.dataset, v.name, v.T, px=px)
        if ign is None:
            raise FileNotFoundError(f"{v.dataset}/{v.name}: 沒有 {px:g} px 的 0d 不評估區域（先跑 gt_prep -c configs/esl_w{px:g}.yaml）")
        ip, inn = pad_boxes(ign)
        refs["gt" + tag] = RefSpec(v.gt_pad, v.gt_n, v.gt_valid, ip, inn, wmin=w)
    return refs


def still_ratio(v, pix=15.0) -> float:
    """靜止幀比例：16×16 粗略差分（和前一幀比）沒有任何格子變化 > pix 的幀 / (T-1)。"""
    sm = v.seq.small
    if v.T < 2:
        return float("nan")
    ch = (np.abs(np.diff(sm, axis=0)) > pix).any((1, 2))
    return float(1.0 - ch.mean())


PARTS = {"main": ["every_frame", "fixed_skip", "fixed_skip_E", "frame_diff", "statues", "D*", "O+D*", "census_A", "C+D*",
                  "census_B", "kalman"],
         "orb": ["orb_ncc"],                       # orb_ncc 最慢，拆成獨立工作讓負載平均
         "T": ["frame_diff_T", "statues_T"]}       # 後來加的 frame_diff / Statues 逾時版


def part_path(cfg, ds, video, part, results_dir=None):
    d = sweep_dir(cfg) if results_dir is None else resolve_path(results_dir) / "sweep"
    return d / ds / f"{video}.{part}.npz"


def part_done(cfg, ds, video, part) -> bool:
    return part_path(cfg, ds, video, part).exists() and all(
        part_path(cfg, ds, video, part, a["results_dir"]).exists() for a in alt_thresholds(cfg))


def job(args):
    cfg, ds, video, part = args
    t0 = time.time()
    out = part_path(cfg, ds, video, part)
    methods = PARTS[part]
    v = load_video(cfg, ds, video)
    refs = make_refs(v)
    main_names = list(refs)
    for a in alt_thresholds(cfg):                    # 同一次模擬同時算其他門檻（每種參考答案自帶 wmin）
        refs.update(alt_refs(cfg, v, a["px"]))
    e = cfg["esl"]
    t1 = time.time()
    ev = dict(wmin=v.wmin, hit=float(e["hit_iou"]), keep=float(e["match_iou"]), ign_iou=float(e["ignore_overlap_iou"]))
    if part == "orb":                                  # orb_ncc 不需要查表
        from types import SimpleNamespace

        eng = SimpleNamespace(ev=ev)
    else:
        eng = Engine(v, cfg, refs, **ev, gate_tables=(part != "T"))
    tm = {"tables": time.time() - t1}
    table = config_table(cfg)
    table = table[table.method.isin(methods)]
    names = list(refs)
    nf = NF * len(names)
    M = np.full((len(table), nf + len(EXTRA)), np.nan, np.float64)
    gate = table.method.isin(GATE).to_numpy()
    if gate.any():
        t1 = time.time()
        acc, n_calls, max_gap, n_content = eng.simulate(**gate_spec(eng, table[gate]))
        M[gate, :nf] = acc
        M[gate, nf:] = np.stack([n_calls, max_gap, n_content, np.full(len(acc), v.T)], 1)
        tm["gate_family"] = time.time() - t1
    for i in np.flatnonzero(~gate):
        row = table.iloc[i]
        t1 = time.time()
        tot, n_calls, max_gap, n_content = run_scalar(eng, v, refs, row)
        M[i, :nf] = tot
        M[i, nf:] = (n_calls, max_gap, n_content, v.T)
        tm[row.method] = tm.get(row.method, 0.0) + time.time() - t1
    cols = metric_names(names)
    still = still_ratio(v)

    def write(path, ref_names, suffix, wmin):
        idx = [cols.index(f"{r}{suffix}_{f}") for r in ref_names for f in FIELDS] + [cols.index(x) for x in EXTRA]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, cfg_id=table.cfg_id.to_numpy(), M=M[:, idx], cols=np.array(metric_names(ref_names)),
                            refs=np.array(ref_names), still=still, wmin=wmin)
        os.replace(tmp, path)

    for a in alt_thresholds(cfg):                    # 先寫其他門檻，最後寫主門檻（主檔存在 = 這個工作完成）
        from .data import det_size

        write(part_path(cfg, ds, video, part, a["results_dir"]), main_names, f"@w{a['px']:g}", a["px"] / det_size(cfg))
    write(out, main_names, "", v.wmin)
    return video, time.time() - t0, tm


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--parts", nargs="*", default=list(PARTS))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    table = config_table(cfg)
    sd = sweep_dir(cfg)
    for d in [sd] + [resolve_path(a["results_dir"]) / "sweep" for a in alt_thresholds(cfg)]:
        d.mkdir(parents=True, exist_ok=True)
        table.to_csv(d / "configs.csv", index=False)
    print(f"{len(table)} configs: " + ", ".join(f"{k} {v}" for k, v in table.method.value_counts(sort=False).items()), flush=True)
    jobs, names, sizes = [], [], []
    for ds in args.datasets or cfg["esl"]["datasets"]:
        for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            if args.videos and src.name not in args.videos:
                continue
            meta = json.loads((resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds / src.name / "meta.json")
                              .read_text(encoding="utf-8"))
            for part in args.parts:
                if part_done(cfg, ds, src.name, part):
                    continue
                jobs.append((cfg, ds, src.name, part))
                names.append(f"{ds}/{src.name}.{part}")
                sizes.append(meta["n_frames"] * (2.0 if part == "orb" else 1.0))
    order = np.argsort(sizes)[::-1]                    # 長影片先跑
    jobs = [jobs[i] for i in order]
    names = [names[i] for i in order]
    print(f"{len(jobs)} video jobs", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from ..run import run_isolated

    t0 = time.time()
    cnt = [0]

    def done(i, res):
        cnt[0] += 1
        tm = ", ".join(f"{k} {v:.0f}s" for k, v in sorted(res[2].items(), key=lambda x: -x[1])[:5])
        print(f"  sweep {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s [{tm}] (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        run_isolated(job, jobs, args.workers, done, sd / "_tmp", names=names)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
