"""指標計算。

定義（REPORT 也會寫一次）：
  call_rate          偵測器呼叫次數 / 總幀數（含第 0 幀）。
  mean_iou           每幀：輸出框與參考框做匈牙利匹配（最大化總 IoU），只保留 IoU >= 0.3 的配對；
                     該幀分數 = 配對 IoU 總和 / max(輸出框數, 參考框數)（多的、少的都算 0）。
                     對「至少一邊有臉」的幀取平均。
  miss_rate          參考答案中「臉×幀」沒有被 IoU >= 0.5 的輸出框配上的比例（同一個匈牙利匹配）。
  new_face_latency   參考答案中的臉軌跡（相鄰幀 IoU >= 0.5 串接）在第 t0 > 0 幀新出現時，
                     輸出要過幾幀才有框與該軌跡 IoU >= 0.5；取平均與最大。軌跡結束前都沒抓到的另計數量。
  false_trigger_rate 重跑（不含第 0 幀）中，新的偵測結果與沿用的框數量相同且全部 IoU >= 0.9 的比例。
  verify_bytes       每幀驗證讀取的 byte 數（平均）。
"""
from __future__ import annotations

import numpy as np

from .boxes import hungarian, iou_matrix, iou_pairwise
from .methods.common import DIFF, VERIFY, SeqData, SimResult


def _frame_match(a_pad, a_n, b_pad, b_n, thr_keep: float, thr_hit: float):
    """逐幀匹配 a（輸出）與 b（參考）。回傳 (iou_sum_kept [T], n_hit [T])。"""
    T = len(a_n)
    iou_sum = np.zeros(T)
    n_hit = np.zeros(T, np.int64)
    simple = (a_n <= 1) & (b_n <= 1)
    both = simple & (a_n == 1) & (b_n == 1)
    if both.any():
        iou = iou_pairwise(a_pad[both, 0].astype(np.float64), b_pad[both, 0].astype(np.float64))
        iou_sum[both] = np.where(iou >= thr_keep, iou, 0.0)
        n_hit[both] = iou >= thr_hit
    for t in np.flatnonzero(~simple):
        na, nb = int(a_n[t]), int(b_n[t])
        if na == 0 or nb == 0:
            continue
        m = iou_matrix(a_pad[t, :na], b_pad[t, :nb])
        r, c = hungarian(m)
        v = m[r, c]
        iou_sum[t] = v[v >= thr_keep].sum()
        n_hit[t] = int((v >= thr_hit).sum())
    return iou_sum, n_hit


def ref_new_face_events(seq: SeqData, link_iou: float):
    """把參考框串成軌跡；回傳在 t0 > 0 新出現的軌跡：list of (t0, boxes [L,4])。"""
    tracks = []          # 每條：{"t0", "boxes": list}
    active = {}          # 當前幀 box index -> track id
    for t in range(seq.T):
        cur = seq.ref_list[t]
        new_active = {}
        if t > 0 and len(cur) and active:
            prev = seq.ref_list[t - 1]
            m = iou_matrix(prev, cur)
            r, c = hungarian(m)
            for a, b in zip(r, c):
                if m[a, b] >= link_iou and a in active:
                    tid = active[a]
                    tracks[tid]["boxes"].append(cur[b])
                    new_active[b] = tid
        for b in range(len(cur)):
            if b not in new_active:
                tracks.append({"t0": t, "boxes": [cur[b]]})
                new_active[b] = len(tracks) - 1
        active = new_active
    return [(tr["t0"], np.array(tr["boxes"])) for tr in tracks if tr["t0"] > 0]


def gt_metrics(seq: SeqData, res: SimResult, mcfg: dict) -> dict:
    """和人工標註比（只算有標註的幀）。定義同 mean_iou / miss_rate，只是參考答案換成標註框。"""
    v = seq.gt_valid
    keep, hit = float(mcfg["match_iou"]), float(mcfg["hit_iou"])
    if v is None or not v.any():
        return {}
    iou_sum, n_hit = _frame_match(res.out_pad[v], res.out_n[v], seq.gt_pad[v], seq.gt_n[v], keep, hit)
    denom = np.maximum(res.out_n[v], seq.gt_n[v])
    c = denom > 0
    n_gt = int(seq.gt_n[v].sum())
    tot = float((iou_sum[c] / denom[c]).sum())
    return {
        "n_gt_frames": int(v.sum()), "n_iou_frames_gt": int(c.sum()), "iou_sum_gt": tot,
        "mean_iou_gt": tot / c.sum() if c.any() else np.nan,
        "n_gt_faces": n_gt, "n_missed_gt": int(n_gt - n_hit.sum()),
        "miss_rate_gt": (n_gt - n_hit.sum()) / n_gt if n_gt else np.nan,
    }


def compute_metrics(seq: SeqData, res: SimResult, events, mcfg: dict) -> dict:
    T = seq.T
    keep, hit = float(mcfg["match_iou"]), float(mcfg["hit_iou"])
    iou_sum, n_hit = _frame_match(res.out_pad, res.out_n, seq.ref_pad, seq.ref_n, keep, hit)
    denom = np.maximum(res.out_n, seq.ref_n)
    counted = denom > 0
    n_iou_frames = int(counted.sum())
    iou_total = float((iou_sum[counted] / denom[counted]).sum())
    n_ref_faces = int(seq.ref_n.sum())
    n_missed = int(n_ref_faces - n_hit.sum())

    # 沒必要的重跑
    call_t = np.flatnonzero(res.called)
    call_t = call_t[call_t > 0]
    n_false = 0
    n_content, n_false_content = 0, 0
    ft = float(mcfg["false_trigger_iou"])
    for t in call_t:
        cn, rn = int(res.carried_n[t]), int(seq.ref_n[t])
        if cn != rn:
            unnecessary = False
        elif cn == 0:
            unnecessary = True
        else:
            m = iou_matrix(res.carried_pad[t, :cn], seq.ref_pad[t, :rn])
            r, c = hungarian(m)
            unnecessary = bool(len(r) == cn and (m[r, c] >= ft).all())
        n_false += unnecessary
        if res.reason[t] in (VERIFY, DIFF):
            n_content += 1
            n_false_content += unnecessary

    # 新臉延遲
    lat = []
    n_uncaught = 0
    for t0, boxes in events:
        L = len(boxes)
        ob, on = res.out_pad[t0 : t0 + L], res.out_n[t0 : t0 + L]
        ious = iou_pairwise(ob.astype(np.float64), boxes[:, None, :].astype(np.float64))  # [L, Om]
        valid = np.arange(ob.shape[1])[None, :] < on[:, None]
        ok = ((ious >= hit) & valid).any(1)
        idx = np.flatnonzero(ok)
        if len(idx):
            lat.append(int(idx[0]))
        else:
            n_uncaught += 1

    n_calls = int(res.called.sum())
    return {
        "n_frames": T,
        "n_calls": n_calls,
        "call_rate": n_calls / T,
        "n_iou_frames": n_iou_frames,
        "iou_sum": iou_total,
        "mean_iou": iou_total / n_iou_frames if n_iou_frames else np.nan,
        "n_ref_faces": n_ref_faces,
        "n_missed": n_missed,
        "miss_rate": n_missed / n_ref_faces if n_ref_faces else np.nan,
        "n_new_faces": len(events),
        "n_new_caught": len(lat),
        "n_new_uncaught": n_uncaught,
        "lat_sum": float(np.sum(lat)) if lat else 0.0,
        "new_face_latency_mean": float(np.mean(lat)) if lat else np.nan,
        "new_face_latency_max": float(np.max(lat)) if lat else np.nan,
        "n_retriggers": int(len(call_t)),
        "n_false_triggers": int(n_false),
        "false_trigger_rate": n_false / len(call_t) if len(call_t) else np.nan,
        "n_content_triggers": n_content,
        "n_false_content_triggers": n_false_content,
        "false_trigger_rate_content": n_false_content / n_content if n_content else np.nan,
        "verify_bytes": float(res.verify_bytes.mean()),
        "det_input_bytes": seq.det_input_bytes,
        "bytes_per_frame": float(res.verify_bytes.mean()) + n_calls / T * seq.det_input_bytes,
    }
