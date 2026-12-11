"""讀 config，建快取，跑全部影片 × 方法 × 參數，輸出 results/runs.csv。

用法：
  python -m gate_sim.run -c configs/base.yaml [--datasets mcd_rppg synthetic] [--limit 3] [--workers 20]
"""
from __future__ import annotations

import argparse
import itertools
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import read_runs
from .cache import build_cache, is_cached, load_cache
from .config import PROJECT_ROOT, load_config, resolve_path
from .methods.census_gate import CensusMemo, run_census_gate
from .methods.common import DiffMemo, make_seq
from .methods.kalman import run_kalman
from .methods.orb_ncc import run_orb_ncc
from .methods.simple import (OracleMemo, run_every_frame, run_fixed_skip, run_fixed_skip_empty, run_frame_diff,
                             run_oracle)
from .metrics import compute_metrics, gt_metrics, ref_new_face_events
from .video_io import list_videos, subsample_indices

PARAM_COLS = ["K", "r", "M", "d", "N", "band", "min_dist", "g", "pix", "thr", "variant", "persist"]


def _row(seq, method, metrics, **params):
    row = {"dataset": seq.dataset, "video": seq.video, "fps_label": seq.fps_label, "fps": seq.fps, "method": method}
    for c in PARAM_COLS:
        row[c] = params.get(c, np.nan)
    row["params"] = ",".join(f"{k}={v}" for k, v in params.items() if k != "M")
    row.update(metrics)
    return row


def run_methods_on_seq(seq, cfg, methods=None) -> list[dict]:
    mc = cfg["methods"]
    mcfg = cfg["metrics"]
    events = ref_new_face_events(seq, float(mcfg["hit_iou"]))
    dmemo = DiffMemo(seq)
    rows = []
    want = (lambda m: methods is None or m in methods)

    def add(method, res, **params):
        m = compute_metrics(seq, res, events, mcfg)
        if seq.gt_valid is not None:
            m.update(gt_metrics(seq, res, mcfg))
        rows.append(_row(seq, method, m, **params))

    if "every_frame" in mc and want("every_frame"):
        add("every_frame", run_every_frame(seq), N=1)
    if "fixed_skip" in mc and want("fixed_skip"):
        for N in mc["fixed_skip"]["N"]:
            add("fixed_skip", run_fixed_skip(seq, int(N)), N=int(N))
    if "fixed_skip_E" in mc and want("fixed_skip_E"):
        for N in mc["fixed_skip_E"]["N"]:
            add("fixed_skip_E", run_fixed_skip_empty(seq, int(N), int(mc["fixed_skip_E"]["N_empty"])), N=int(N))
    if "oracle" in mc and "lam" in mc["oracle"] and want("oracle"):
        omemo = OracleMemo(seq, float(mcfg["match_iou"]), float(mcfg["hit_iou"]), int(mc["oracle"]["max_hold"]))
        for lam in mc["oracle"]["lam"]:
            add("oracle", run_oracle(seq, omemo, float(lam)), thr=float(lam))
    if "frame_diff" in mc and want("frame_diff"):
        for g, pix in itertools.product(mc["frame_diff"]["g"], mc["frame_diff"]["pix"]):
            add("frame_diff", run_frame_diff(seq, dmemo, float(g), float(pix)), g=float(g), pix=float(pix))
    if "orb_ncc" in mc and want("orb_ncc"):
        p = mc["orb_ncc"]
        for thr, N in itertools.product(p["ncc_thresh"], p["N"]):
            add("orb_ncc", run_orb_ncc(seq, p, float(thr), int(N)), thr=float(thr), N=int(N))
    if "kalman" in mc and want("kalman"):
        p = mc["kalman"]
        for thr, N in itertools.product(p["unc_thresh"], p["N"]):
            add("kalman", run_kalman(seq, p, float(thr), int(N)), thr=float(thr), N=int(N))
    if "census_gate" in mc and want("census_gate"):
        p = mc["census_gate"]
        k_max, n_max = max(p["K"]), max(p["N"])
        for band in p["band"]:
            cmemo = CensusMemo(seq, int(band), float(p["min_dist"]), int(k_max), int(n_max) - 1)
            for K, r, d, N, c in itertools.product(p["K"], p["r"], p["d"], p["N"], p.get("persist", [1])):
                common = dict(K=int(K), r=float(r), M=math.ceil(float(r) * int(K)), d=int(d), N=int(N),
                              band=int(band), min_dist=float(p["min_dist"]))
                if int(c) != 1:
                    common["persist"] = int(c)   # 只有消融時才出現在 params，和舊結果的參數字串相容
                for variant in p["variants"]:
                    if variant == "A":
                        res = run_census_gate(seq, cmemo, dmemo, int(K), float(r), int(d), int(N), int(p["N_empty"]), "A",
                                              persist=int(c))
                        add("census_gate", res, variant="A", **common)
                    else:
                        for g, pix in itertools.product(p["g"], p["pix"]):
                            res = run_census_gate(seq, cmemo, dmemo, int(K), float(r), int(d), int(N),
                                                  int(p["N_empty"]), "B", float(g), float(pix), persist=int(c))
                            add("census_gate_B", res, variant="B", g=float(g), pix=float(pix), **common)
    return rows


def load_video(cfg, dataset, video):
    """讀偵測快取與（有的話）換算後的人工標註。回傳 (meta, gray, boxes, ignore_rects, gt)。"""
    meta, gray, boxes = load_cache(cfg, dataset, video)
    ds_cfg = cfg["datasets"][dataset]
    ignore = ds_cfg.get("diff_ignore_rects", []) or []
    gt = None
    if ds_cfg.get("gt"):
        from .cache import load_gt_cache
        from .gt import apply_calib, load_calib

        g = load_gt_cache(cfg, dataset, video)
        if g is not None:
            calib = load_calib(resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"], dataset)
            if calib is None:
                raise RuntimeError(f"{dataset}: 缺少 gt_calib.json，先跑 scripts/calibrate_gt.py")
            gt = (apply_calib(g[0], calib), g[1], g[2])
    return meta, gray, boxes, ignore, gt


def iter_seqs(cfg, dataset, video, fps_targets):
    """依 fps 目標逐一產生 SeqData（原始幀率不高於目標時略過該目標）。"""
    meta, gray, boxes, ignore, gt = load_video(cfg, dataset, video)
    for target in fps_targets:
        idx, fps = subsample_indices(meta["n_frames"], float(meta["fps"]), target)
        label = "orig" if target == "orig" else str(target)
        if target != "orig" and float(target) >= float(meta["fps"]) - 1e-6:
            continue  # 原始幀率不高於目標，不需要抽幀
        yield make_seq(cfg, dataset, video, label, fps, idx, gray, boxes, meta["det_input_bytes"], ignore, gt)


def video_job(args):
    cfg, dataset, video, fps_targets, methods = args
    t0 = time.time()
    rows = []
    for seq in iter_seqs(cfg, dataset, video, fps_targets):
        rows.extend(run_methods_on_seq(seq, cfg, methods))
    return video, time.time() - t0, rows


def _cache_job(args):
    cfg, dataset, src = args
    return build_cache(cfg, dataset, src)


def _worker_init():
    import cv2

    cv2.setNumThreads(1)   # 每個行程單執行緒；平行度交給行程數


def _isolated_entry(fn, job, out_path):
    import pickle

    _worker_init()
    res = fn(job)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(res, f)
    os.replace(tmp, out_path)


def run_isolated(fn, jobs, workers, on_done, tmp_dir: Path, max_retries=5, names=None):
    """每個 job 一個獨立行程；某個行程當掉只重跑那一個 job，不影響其他 job。"""
    import pickle

    ctx = mp.get_context("spawn")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    queue = list(range(len(jobs)))
    tries = {i: 0 for i in queue}
    running = {}
    while queue or running:
        while queue and len(running) < workers:
            i = queue.pop(0)
            path = tmp_dir / f"job{i}_try{tries[i]}.pkl"
            p = ctx.Process(target=_isolated_entry, args=(fn, jobs[i], str(path)))
            p.start()
            running[i] = (p, path)
        for i, (p, path) in list(running.items()):
            p.join(timeout=0.2)
            if p.is_alive():
                continue
            del running[i]
            if p.exitcode == 0 and path.exists():
                with open(path, "rb") as f:
                    res = pickle.load(f)
                path.unlink()
                on_done(i, res)
            else:
                tries[i] += 1
                print(f"  !! job {names[i] if names else i} exited with code {p.exitcode}; retry {tries[i]}/{max_retries}", flush=True)
                if tries[i] > max_retries:
                    raise RuntimeError(f"job {i} failed {tries[i]} times")
                queue.append(i)


def run_pool(fn, jobs, workers, on_done, max_retries=3):
    """平行跑 jobs；某個 worker 異常結束（BrokenProcessPool）時，重開行程池、重送未完成的 job。

    每個 job 用全新的行程（max_tasks_per_child=1）。全部計算是確定性的，重跑結果相同。
    """
    ctx = mp.get_context("spawn")
    pending = list(range(len(jobs)))
    tries = {i: 0 for i in pending}
    while pending:
        n = min(workers, len(pending))
        done_now = set()
        try:
            with ProcessPoolExecutor(n, mp_context=ctx, initializer=_worker_init, max_tasks_per_child=1) as ex:
                futs = {ex.submit(fn, jobs[i]): i for i in pending}
                for f in as_completed(futs):
                    i = futs[f]
                    try:
                        res = f.result()
                    except BrokenProcessPool:
                        continue
                    except Exception as e:  # noqa: BLE001
                        # 這台機器在高負載多行程下出現過直譯器層級的記憶體錯誤（例如 unknown opcode）；
                        # 計算是確定性的，重跑即可，並在 log 留紀錄
                        print(f"  !! job {i} raised {type(e).__name__}: {str(e)[:160]}", flush=True)
                        continue
                    done_now.add(i)
                    on_done(i, res)
        except BrokenProcessPool:
            pass
        pending = [i for i in pending if i not in done_now]
        if pending:
            for i in pending:
                tries[i] += 1
            bad = [i for i in pending if tries[i] > max_retries]
            if bad:
                raise RuntimeError(f"jobs failed {max_retries + 1} times: {[jobs[i][2] if len(jobs[i]) > 2 else i for i in bad]}")
            print(f"  !! worker crashed or raised; retrying {len(pending)} unfinished job(s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="每個資料集只跑前幾支影片（測試用）")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--fps", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="保留 parts/ 裡已完成的影片結果")
    ap.add_argument("--split", action="store_true", help="每個 job 只做 一支影片 × 一組方法 × 一個 fps")
    ap.add_argument("--cache-only", action="store_true", help="只建偵測快取（有人工標註的資料集接著要跑 scripts/calibrate_gt.py）")
    args = ap.parse_args(argv)

    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    workers = args.workers or int(cfg.get("workers", 4))
    datasets = args.datasets or list(cfg["datasets"].keys())
    fps_targets = args.fps or cfg["fps_targets"]
    fps_targets = [f if f == "orig" else float(f) for f in fps_targets]
    out = resolve_path(args.out or Path(cfg["paths"]["results_dir"]) / "runs.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    jobs_cache, jobs = [], []
    for ds in datasets:
        vids = list_videos(cfg["datasets"][ds], PROJECT_ROOT)
        if args.limit:
            vids = vids[: args.limit]
        print(f"[{ds}] {len(vids)} videos", flush=True)
        for v in vids:
            if not is_cached(cfg, ds, v.name):
                jobs_cache.append((cfg, ds, v))
            jobs.append((cfg, ds, v.name, fps_targets, args.methods))

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"   # spawn 出來的子行程會繼承

    if jobs_cache:
        t0 = time.time()
        print(f"building detection cache for {len(jobs_cache)} videos ...", flush=True)
        cnt = [0]

        def cache_done(i, name):
            cnt[0] += 1
            print(f"  cache {cnt[0]}/{len(jobs_cache)} {name}  ({time.time() - t0:.0f}s)", flush=True)

        run_pool(_cache_job, jobs_cache, workers, cache_done)

    if args.cache_only:
        print("cache only: done", flush=True)
        return 0

    # 每支影片的結果先寫到 parts/，中途當掉可以用 --resume 接著跑
    parts = out.parent / "parts" / out.stem
    if parts.exists() and not args.resume:
        shutil.rmtree(parts)
    parts.mkdir(parents=True, exist_ok=True)

    # --split：每個 job 只做一支影片 × 一組方法 × 一個 fps（單次執行較短，當掉時重跑代價小）
    groups = {"g0": ["every_frame", "fixed_skip", "fixed_skip_E", "oracle", "frame_diff", "kalman"], "g1": ["orb_ncc"], "g2": ["census_gate"]}

    def part_path(job):
        return parts / f"{job[1]}__{job[2]}.csv"

    def sub_path(job, g, f):
        return parts / f"{job[1]}__{job[2]}__{g}__{f}.csv"

    todo = []
    for j in jobs:
        if part_path(j).exists():
            continue
        if args.split:
            for f in j[3]:
                for g, ms in groups.items():
                    if not sub_path(j, g, f).exists():
                        todo.append(((j[0], j[1], j[2], [f], ms if j[4] is None else [m for m in ms if m in j[4]]),
                                     sub_path(j, g, f)))
        else:
            todo.append((j, part_path(j)))
    print(f"sweep: {len(todo)} jobs ({'split' if args.split else 'per video'})", flush=True)
    t0 = time.time()
    cnt = [0]

    def sweep_done(i, res):
        name, dt, rows = res
        pd.DataFrame(rows).to_csv(todo[i][1], index=False)
        cnt[0] += 1
        print(f"  sweep {cnt[0]}/{len(todo)} {todo[i][1].stem}: {len(rows)} rows, {dt:.0f}s  (elapsed {time.time() - t0:.0f}s)",
              flush=True)

    if todo:
        run_isolated(video_job, [t[0] for t in todo], workers, sweep_done, parts / "_tmp", names=[t[1].stem for t in todo])

    def read_video(j):
        if part_path(j).exists():
            return read_runs(part_path(j))
        subs = [sub_path(j, g, f) for f in j[3] for g in groups]
        d = pd.concat([read_runs(p) for p in subs if p.exists() and p.stat().st_size > 2], ignore_index=True)
        d.to_csv(part_path(j), index=False)      # 合併成一般的 per-video 檔，之後的流程不用管有沒有拆
        for p in subs:
            p.unlink(missing_ok=True)
        return d

    df = pd.concat([read_video(j) for j in jobs], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
