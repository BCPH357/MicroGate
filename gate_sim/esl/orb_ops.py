"""orb_ncc 每幀運算量紀錄（之後估 N6 成本用）。

run_orb_ncc_ops 和 gate_sim.methods.orb_ncc.run_orb_ncc 的決策與輸出逐幀相同（tests/test_esl.py 驗證），
另外每幀記：
  orb_runs / orb_kps        這一幀重跑 ORB 的次數（= 偵測呼叫時每張臉一次）、抽到的關鍵點數
  orb_mask_px / orb_roi_px  ORB 偵測遮罩（框內）像素；需要讀的區域（框外擴 edgeThreshold）像素
  tmpl_px                   建 NCC 模板時讀的框內像素（偵測呼叫幀）
  lk_pts                    LK 追蹤點數（正向；反向檢查同樣點數，所以 LK 呼叫 = 2 × 點數）
  lk_it_fwd / lk_it_bwd     抽樣幀（每 sample_every 個追蹤幀一次）上，所有點「每層迭代次數上限 m」的總和；其他幀 = -1
                            OpenCV 不回報迭代次數：對每個點找最小的 maxCount = m，使得結果和 maxCount = 20 時相同，
                            代表每一層都在 m 次內收斂（總迭代 ≤ (層數) × m）
  ncc_n / ncc_px            NCC 比對次數、比對時讀的框內像素（之後縮到 ncc_size² 再算）
逾時幀（滿 N 幀）不記追蹤的運算：實作上先檢查逾時就直接呼叫偵測器（和原本的 verify_bytes 一致）。
讀取 byte（和步驟 5 公式一致，RGB888 每像素 3 B）：
  追蹤幀 = lk_pts × lk_win² × 4（前後幀 × 正反向）× (lk_levels+1) × 3 + ncc_px × 3
  呼叫幀 = orb_roi_px × 3 + tmpl_px × 3
"""
from __future__ import annotations

import cv2
import numpy as np

from ..boxes import pad_boxes
from ..methods.common import EMPTY, INIT, TIMEOUT, VERIFY, SeqData, SimResult
from ..methods.orb_ncc import _crop_norm

OPS = ("orb_runs", "orb_kps", "orb_mask_px", "orb_roi_px", "tmpl_px", "lk_pts", "lk_it_fwd", "lk_it_bwd", "ncc_n", "ncc_px")
LK_MAXCOUNT, LK_EPS = 20, 0.03


def _lk_iters(prev, cur, p0, full, win, lv):
    """每個點的最小 maxCount m，使結果和 maxCount = 20 相同（座標差 < 1e-4 px、狀態相同）。"""
    need = np.full(len(p0), LK_MAXCOUNT, np.int32)
    todo = np.ones(len(p0), bool)
    f_pts, f_st = full
    for m in range(1, LK_MAXCOUNT):
        pm, stm, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(win, win), maxLevel=lv,
                                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, m, LK_EPS))
        same = (np.abs(pm - f_pts).reshape(-1, 2).max(1) < 1e-4) & (stm.ravel() == f_st.ravel()) & todo
        need[same] = m
        todo &= ~same
        if not todo.any():
            break
    return need


def run_orb_ncc_ops(seq: SeqData, p: dict, ncc_thresh: float, N: int, sample_every: int = 10):
    T, H, W = seq.T, seq.H, seq.W
    edge = int(p["orb_edge"])
    orb = cv2.ORB_create(nfeatures=int(p["orb_nfeatures"]), scaleFactor=float(p["orb_scale"]),
                         nlevels=int(p["orb_nlevels"]), edgeThreshold=edge,
                         patchSize=int(p["orb_patch"]), fastThreshold=int(p["orb_fast"]))
    win, lv = int(p["lk_win"]), int(p["lk_levels"])
    lk = dict(winSize=(win, win), maxLevel=lv, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, LK_MAXCOUNT, LK_EPS))
    min_pts, fb_max, size = int(p["min_points"]), float(p["fb_max_err"]), int(p["ncc_size"])
    N_empty = int(p["N_empty"])
    lk_bytes_per_pt = win * win * 2 * (lv + 1) * 2

    ops = {k: np.zeros(T, np.int32) for k in OPS}
    ops["lk_it_fwd"][:] = -1
    ops["lk_it_bwd"][:] = -1
    called = np.zeros(T, bool)
    reason = np.zeros(T, np.int8)
    vb = np.zeros(T)
    out = [None] * T
    carried = [np.zeros((0, 4), np.float32)] * T

    def init_tracks(t):
        trs = []
        for b in seq.ref_list[t]:
            bpx = seq.to_px(b)
            mask = np.zeros((H, W), np.uint8)
            x1, y1, x2, y2 = [int(round(v)) for v in bpx]
            mask[max(0, y1) : max(0, y2 + 1), max(0, x1) : max(0, x2 + 1)] = 255
            kps = orb.detect(seq.gray[t], mask)
            pts = np.array([kp.pt for kp in kps], np.float32).reshape(-1, 1, 2)
            tmpl, area = _crop_norm(seq.gray[t], bpx, size)
            trs.append({"box": bpx.copy(), "pts": pts, "tmpl": tmpl})
            ops["orb_runs"][t] += 1
            ops["orb_kps"][t] += len(kps)
            ops["orb_mask_px"][t] += int((mask > 0).sum())
            rx1, ry1 = max(0, x1 - edge), max(0, y1 - edge)
            rx2, ry2 = min(W, x2 + 1 + edge), min(H, y2 + 1 + edge)
            ops["orb_roi_px"][t] += max(0, rx2 - rx1) * max(0, ry2 - ry1)
            ops["tmpl_px"][t] += area
        return trs

    def call(t, why):
        nonlocal tracks, k
        called[t], reason[t] = True, why
        out[t] = seq.ref_list[t]
        tracks = init_tracks(t)
        k = t

    tracks, k = [], 0
    n_tracked = 0
    call(0, INIT)
    for t in range(1, T):
        if not tracks:
            if t - k >= N_empty:
                call(t, EMPTY)
            else:
                out[t] = np.zeros((0, 4), np.float32)
            continue
        prev, cur = seq.gray[t - 1], seq.gray[t]
        trig = False
        bytes_t = 0.0
        sample = n_tracked % sample_every == 0
        it_f = it_b = 0
        for tr in tracks:
            p0 = tr["pts"]
            if len(p0) < min_pts:
                trig = True
                continue
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
            if sample:
                it_f += int(_lk_iters(prev, cur, p0, (p1, st), win, lv).sum())
                it_b += int(_lk_iters(cur, prev, p1, (p0r, st2), win, lv).sum())
            ops["lk_pts"][t] += len(p0)
            fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_max)
            bytes_t += len(p0) * lk_bytes_per_pt
            a, b = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
            if len(a) < min_pts:
                tr["pts"] = b.reshape(-1, 1, 2)
                trig = True
                continue
            dx, dy = np.median(b - a, axis=0)
            s = 1.0
            if len(a) >= 2:
                i, j = np.triu_indices(len(a), 1)
                da = np.linalg.norm(a[i] - a[j], axis=1)
                db = np.linalg.norm(b[i] - b[j], axis=1)
                ok = da > 1.0
                if ok.any():
                    s = float(np.median(db[ok] / da[ok]))
            x1, y1, x2, y2 = tr["box"]
            cx, cy, w, h = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, (x2 - x1) * s, (y2 - y1) * s
            tr["box"] = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            tr["pts"] = b.reshape(-1, 1, 2)
            patch, area = _crop_norm(cur, tr["box"], size)
            bytes_t += area
            ops["ncc_n"][t] += 1
            ops["ncc_px"][t] += area
            ncc = float((patch * tr["tmpl"]).sum()) if (patch is not None and tr["tmpl"] is not None) else -1.0
            if ncc < ncc_thresh:
                trig = True
        if ops["lk_pts"][t] > 0:
            if sample:
                ops["lk_it_fwd"][t], ops["lk_it_bwd"][t] = it_f, it_b
            n_tracked += 1
        boxes_now = np.clip(np.array([seq.to_norm(tr["box"]) for tr in tracks], np.float32), 0, 1).reshape(-1, 4)
        carried[t] = boxes_now
        if t - k >= N:
            for key in ("lk_pts", "ncc_n", "ncc_px"):     # 逾時幀：實作上先看逾時就不用追蹤（和 vb 一致）
                ops[key][t] = 0
            ops["lk_it_fwd"][t] = ops["lk_it_bwd"][t] = -1
            call(t, TIMEOUT)
            continue
        vb[t] = bytes_t
        if trig:
            call(t, VERIFY)
        else:
            out[t] = boxes_now
    out_pad, out_n = pad_boxes(out)
    c_pad, c_n = pad_boxes(carried)
    return SimResult(called, reason, out_pad, out_n, c_pad, c_n, vb), ops


def frame_bytes(ops: dict, p: dict, called: np.ndarray) -> np.ndarray:
    """每幀讀取 byte（RGB888，3 B/px；和步驟 5 公式一致）。"""
    win, lv = int(p["lk_win"]), int(p["lk_levels"])
    track = ops["lk_pts"].astype(np.float64) * win * win * 4 * (lv + 1) * 3 + ops["ncc_px"] * 3.0
    det = (ops["orb_roi_px"] + ops["tmpl_px"]) * 3.0
    return track + np.where(called, det, 0.0)


# ---------- 執行：每支影片跑它當留出折時被挑出的 orb_ncc 設定 ----------
def _selected(cfg):
    import pandas as pd

    from .analyze import esl_out

    sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
    return sel[(sel.method == "orb_ncc") & sel.cfg_f0.notna() & sel.cfg_f1.notna()]


def out_dir(cfg):
    from .analyze import esl_out

    return esl_out(cfg) / "orb_ops"


def job(args):
    import os
    import time

    from .data import load_video
    from .sweep import config_table

    cfg, ds, video, cfg_ids = args
    t0 = time.time()
    v = load_video(cfg, ds, video)
    tab = config_table(cfg).set_index("cfg_id")
    rec = {k: [] for k in OPS + ("called",)}
    for cid in cfg_ids:
        r = tab.loc[cid]
        p = dict(cfg["methods"]["orb_ncc"], N_empty=int(r.Ne))
        res, ops = run_orb_ncc_ops(v.seq, p, float(r.thr), int(r.N))
        for k_ in OPS:
            rec[k_].append(ops[k_])
        rec["called"].append(res.called)
    out = out_dir(cfg) / ds / f"{video}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, cfg_id=np.array(cfg_ids), **{k_: np.stack(x) for k_, x in rec.items()})
    os.replace(tmp, out)
    return video, time.time() - t0


def summarize(cfg):
    import pandas as pd

    from .folds import assign_folds

    sel = _selected(cfg)
    p = cfg["methods"]["orb_ncc"]
    win, lv = int(p["lk_win"]), int(p["lk_levels"])
    rows = []
    for ds in cfg["esl"]["datasets"]:
        folds = assign_folds(cfg, ds)
        per = {v: np.load(out_dir(cfg) / ds / f"{v}.npz") for v in sorted(folds)}
        for r in sel[sel.dataset == ds].itertuples():
            acc = {k_: [] for k_ in OPS + ("called", "bytes")}
            for v, f in folds.items():
                z = per[v]
                i = int(np.flatnonzero(z["cfg_id"] == int(getattr(r, f"cfg_f{f}")))[0])
                for k_ in OPS + ("called",):
                    acc[k_].append(z[k_][i])
                acc["bytes"].append(frame_bytes({k_: z[k_][i] for k_ in OPS}, p, z["called"][i]))
            A = {k_: np.concatenate(x) for k_, x in acc.items()}
            called = A["called"].astype(bool)
            trk = ~called & (A["lk_pts"] > 0)
            smp = A["lk_it_fwd"] >= 0
            orb = A["orb_runs"] > 0
            b = A["bytes"]
            q = lambda x, f: float(f(x)) if len(x) else np.nan  # noqa: E731
            rows.append({
                "dataset": ds, "ref": r.ref, "constraint": r.constraint, "target": r.target, "cfg_f0": int(r.cfg_f0), "cfg_f1": int(r.cfg_f1),
                "frames": len(called), "call_rate": called.mean(), "track_frame_rate": trk.mean(),
                "orb_runs_per_call": q(A["orb_runs"][called], np.mean), "orb_kps_per_run": A["orb_kps"][orb].sum() / max(1, A["orb_runs"][orb].sum()),
                "orb_roi_px_per_run": A["orb_roi_px"][orb].sum() / max(1, A["orb_runs"][orb].sum()),
                "lk_pts_per_track_frame": q(A["lk_pts"][trk], np.mean), "lk_pts_p95": q(A["lk_pts"][trk], lambda x: np.percentile(x, 95)),
                "lk_pts_max": q(A["lk_pts"][trk], np.max),
                "lk_it_per_pt_fwd": A["lk_it_fwd"][smp].sum() / max(1, A["lk_pts"][smp].sum()),
                "lk_it_per_pt_bwd": A["lk_it_bwd"][smp].sum() / max(1, A["lk_pts"][smp].sum()),
                "lk_sampled_frames": int(smp.sum()), "lk_win": win, "lk_levels": lv + 1, "lk_maxcount": LK_MAXCOUNT,
                "ncc_per_track_frame": q(A["ncc_n"][trk], np.mean), "ncc_px_per_cmp": A["ncc_px"].sum() / max(1, A["ncc_n"].sum()),
                "ncc_size": int(p["ncc_size"]),
                "bytes_per_frame_mean": float(b.mean()), "bytes_track_frame_mean": q(b[trk], np.mean),
                "bytes_track_frame_p95": q(b[trk], lambda x: np.percentile(x, 95)), "bytes_track_frame_max": q(b[trk], np.max),
                "bytes_call_frame_mean": q(b[called], np.mean),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir(cfg) / "orb_ops_summary.csv", index=False)
    print(f"wrote {out_dir(cfg) / 'orb_ops_summary.csv'} ({len(df)} rows)", flush=True)
    return df


def main(argv=None):
    import argparse
    import json
    import os
    import time

    from ..config import PROJECT_ROOT, load_config, resolve_path
    from ..video_io import list_videos
    from .folds import assign_folds

    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "summary":
        summarize(cfg)
        return 0
    sel = _selected(cfg)
    jobs, names, sizes = [], [], []
    for ds in args.datasets or cfg["esl"]["datasets"]:
        folds = assign_folds(cfg, ds)
        s = sel[sel.dataset == ds]
        for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            f = folds[src.name]
            ids = sorted({int(x) for x in s[f"cfg_f{f}"]})
            if not ids or (out_dir(cfg) / ds / f"{src.name}.npz").exists():
                continue
            meta = json.loads((resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds / src.name / "meta.json")
                              .read_text(encoding="utf-8"))
            jobs.append((cfg, ds, src.name, ids))
            names.append(f"{ds}/{src.name}")
            sizes.append(meta["n_frames"] * len(ids))
        print(f"[{ds}] {s.shape[0]} selected rows", flush=True)
    order = np.argsort(sizes)[::-1]
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    print(f"{len(jobs)} video jobs", flush=True)
    for k_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k_] = "1"
    from ..run import run_isolated

    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  orb_ops {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        d = out_dir(cfg)
        d.mkdir(parents=True, exist_ok=True)
        run_isolated(job, jobs, args.workers, done, d / "_tmp", names=names)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
