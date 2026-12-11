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
P3 補上建金字塔與梯度（之前漏算）：
  lk_calls                  calcOpticalFlowPyrLK 呼叫次數（每張追蹤中的臉正反向各一次）
  lk_roi0_px                「只算框附近」：每張臉在第 0 層的區域 R_0 面積 × 2 張影像（前一幀、這一幀）
  lk_roi_pyr_px             「只算框附近」：第 1..lk_levels 層 R_l 面積總和 × 2 張影像（pyrDown 輸出像素）
  lk_roi_grad_px            「只算框附近」：第 0..lk_levels 層 R_l 面積總和 × 2（正向用前一幀的梯度、反向用這一幀的梯度；Scharr 輸出像素）
                            R_l = 這張臉所有追蹤點（正向前後位置 p0 ∪ p1）的外框縮到第 l 層，再外擴 lk_win//2 + 2 px
                            （+1 給雙線性內插、+1 給 3×3 Scharr），截在該層影像內。不跨幀重用（上限估計）。
  orb_pyr_px_roi            「只算框附近」：ORB 第 1..nlevels-1 層的「框外擴 edgeThreshold」區域面積總和（resize 輸出像素）
  orb_fast_px_roi           「只算框附近」：ORB 各層框內面積總和（FAST 測試的像素）
「整張畫面」版本（照 OpenCV 的做法）每次呼叫的像素數固定，在 summarize 用常數乘上 lk_calls / orb_runs（見 full_frame_px）。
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

OPS = ("orb_runs", "orb_kps", "orb_mask_px", "orb_roi_px", "tmpl_px", "lk_pts", "lk_it_fwd", "lk_it_bwd", "ncc_n", "ncc_px",
       "lk_calls", "lk_roi0_px", "lk_roi_pyr_px", "lk_roi_grad_px", "orb_pyr_px_roi", "orb_fast_px_roi")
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


def lk_level_sizes(W: int, H: int, lv: int) -> list:
    """OpenCV pyrDown 的各層大小（(w+1)/2）：[(w0,h0), …, (w_lv,h_lv)]。"""
    out = [(W, H)]
    for _ in range(lv):
        w, h = out[-1]
        out.append(((w + 1) // 2, (h + 1) // 2))
    return out


def orb_level_sizes(W: int, H: int, nlevels: int, scale: float) -> list:
    """OpenCV ORB 各層大小：cvRound(W / scale^l)。"""
    return [(int(round(W / scale ** l)), int(round(H / scale ** l))) for l in range(nlevels)]


def lk_roi_areas(pts: np.ndarray, sizes: list, win: int) -> list:
    """pts [n,2]（第 0 層座標）→ 每層 R_l 面積：外框縮到第 l 層、外擴 win//2 + 2、截在影像內。"""
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) == 0:
        return [0] * len(sizes)
    lo, hi = pts.min(0), pts.max(0)
    m = win // 2 + 2
    out = []
    for l, (w, h) in enumerate(sizes):
        s = float(1 << l)
        x0, y0 = max(0, int(np.floor(lo[0] / s)) - m), max(0, int(np.floor(lo[1] / s)) - m)
        x1, y1 = min(w - 1, int(np.ceil(hi[0] / s)) + m), min(h - 1, int(np.ceil(hi[1] / s)) + m)
        out.append(max(0, x1 - x0 + 1) * max(0, y1 - y0 + 1))
    return out


def full_frame_px(p: dict, W: int = 320, H: int = 320) -> dict:
    """「整張畫面」（照 OpenCV）的每次呼叫像素數。
    LK：每次 calcOpticalFlowPyrLK 對兩張影像各 pyrDown 出第 1..lk_levels 層，並對前一張影像的第 0..lk_levels 層算 Scharr。
    LK（整張畫面、跨幀重用）：每幀只對這一幀建一次金字塔與梯度。
    ORB：每次 detect 對整張影像 resize 出第 1..nlevels-1 層，FAST 跑在每一層整張影像上（之後才套遮罩）。"""
    lv = int(p["lk_levels"])
    ls = lk_level_sizes(W, H, lv)
    os_ = orb_level_sizes(W, H, int(p["orb_nlevels"]), float(p["orb_scale"]))
    pyr = sum(w * h for w, h in ls[1:])
    grad = sum(w * h for w, h in ls)
    return {"lk_pyr_per_call": 2 * pyr, "lk_grad_per_call": grad, "lk_pyr_per_frame_cached": pyr, "lk_grad_per_frame_cached": grad,
            "orb_pyr_per_run": sum(w * h for w, h in os_[1:]), "orb_fast_per_run": sum(w * h for w, h in os_)}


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
    lk_sizes = lk_level_sizes(W, H, lv)
    orb_sizes = orb_level_sizes(W, H, int(p["orb_nlevels"]), float(p["orb_scale"]))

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
            for l, (lw, lh) in enumerate(orb_sizes):
                sc = float(p["orb_scale"]) ** l
                bx1, by1, bx2, by2 = (int(round(v / sc)) for v in (x1, y1, x2, y2))
                fx1, fy1, fx2, fy2 = max(0, bx1), max(0, by1), min(lw, bx2 + 1), min(lh, by2 + 1)
                ops["orb_fast_px_roi"][t] += max(0, fx2 - fx1) * max(0, fy2 - fy1)
                if l > 0:
                    qx1, qy1, qx2, qy2 = max(0, bx1 - edge), max(0, by1 - edge), min(lw, bx2 + 1 + edge), min(lh, by2 + 1 + edge)
                    ops["orb_pyr_px_roi"][t] += max(0, qx2 - qx1) * max(0, qy2 - qy1)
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
            ops["lk_calls"][t] += 2
            ra = lk_roi_areas(np.concatenate([p0.reshape(-1, 2), p1.reshape(-1, 2)]).astype(np.float64), lk_sizes, win)
            ops["lk_roi0_px"][t] += 2 * ra[0]
            ops["lk_roi_pyr_px"][t] += 2 * sum(ra[1:])
            ops["lk_roi_grad_px"][t] += 2 * sum(ra)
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
            for key in ("lk_pts", "ncc_n", "ncc_px", "lk_calls", "lk_roi0_px", "lk_roi_pyr_px", "lk_roi_grad_px"):  # 逾時幀：先看逾時就不用追蹤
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
            acc = {k_: [] for k_ in OPS + ("called", "bytes", "need_pyr")}
            for v, f in folds.items():
                z = per[v]
                i = int(np.flatnonzero(z["cfg_id"] == int(getattr(r, f"cfg_f{f}")))[0])
                for k_ in OPS + ("called",):
                    acc[k_].append(z[k_][i] if k_ in z.files else np.full(len(z["called"][i]), -1, np.int32))
                acc["bytes"].append(frame_bytes({k_: z[k_][i] for k_ in OPS if k_ in z.files}, p, z["called"][i]))
                if "lk_calls" in z.files:                 # 整張畫面、跨幀重用：追蹤幀和它的前一幀都要有金字塔與梯度
                    tk = (~z["called"][i].astype(bool)) & (z["lk_pts"][i] > 0)
                    acc["need_pyr"].append(tk | np.append(tk[1:], False))
            A = {k_: np.concatenate(x) for k_, x in acc.items() if x}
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
            if acc["need_pyr"]:                           # P3：建金字塔與梯度（像素數）
                C = full_frame_px(p)
                nf = len(called)
                need = np.concatenate(acc["need_pyr"])
                runs = max(1, int(A["orb_runs"].sum()))
                rows[-1].update({
                    "lk_calls_per_track_frame": q(A["lk_calls"][trk], np.mean),
                    "lk_pyr_px_opencv_per_track_frame": q(A["lk_calls"][trk], np.mean) * C["lk_pyr_per_call"],
                    "lk_grad_px_opencv_per_track_frame": q(A["lk_calls"][trk], np.mean) * C["lk_grad_per_call"],
                    "lk_pyr_px_cached_per_frame": need.sum() * C["lk_pyr_per_frame_cached"] / nf,
                    "lk_grad_px_cached_per_frame": need.sum() * C["lk_grad_per_frame_cached"] / nf,
                    "lk_pyr_px_roi_per_track_frame": q(A["lk_roi_pyr_px"][trk], np.mean),
                    "lk_grad_px_roi_per_track_frame": q(A["lk_roi_grad_px"][trk], np.mean),
                    "lk_roi0_px_per_track_frame": q(A["lk_roi0_px"][trk], np.mean),
                    "lk_pyr_px_opencv_per_frame": A["lk_calls"].sum() * C["lk_pyr_per_call"] / nf,
                    "lk_grad_px_opencv_per_frame": A["lk_calls"].sum() * C["lk_grad_per_call"] / nf,
                    "lk_pyr_px_roi_per_frame": A["lk_roi_pyr_px"].sum() / nf,
                    "lk_grad_px_roi_per_frame": A["lk_roi_grad_px"].sum() / nf,
                    "orb_pyr_px_full_per_run": C["orb_pyr_per_run"], "orb_fast_px_full_per_run": C["orb_fast_per_run"],
                    "orb_pyr_px_roi_per_run": A["orb_pyr_px_roi"].sum() / runs, "orb_fast_px_roi_per_run": A["orb_fast_px_roi"].sum() / runs,
                    "orb_pyr_px_full_per_frame": A["orb_runs"].sum() * C["orb_pyr_per_run"] / nf,
                    "orb_fast_px_full_per_frame": A["orb_runs"].sum() * C["orb_fast_per_run"] / nf,
                    "orb_pyr_px_roi_per_frame": A["orb_pyr_px_roi"].sum() / nf, "orb_fast_px_roi_per_frame": A["orb_fast_px_roi"].sum() / nf,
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
