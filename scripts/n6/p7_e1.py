"""P7／E1：偵測器分段時間（計畫書第 3 節）。板上跑 AMI、300-VW 各 3 段片段的全部影格（一次燒一個資料集）。

  .venv/Scripts/python.exe scripts/n6/p7_e1.py [--datasets ami vw300]
→ results/n6/E1/<ds>_frames.csv（逐幀）、results/n6/E1_detector_stages.csv（彙總）、results/n6/E1/letterbox_cpu.csv、
  results/n6/E1/decode_check.json（板上 C 解碼 vs PC 解碼同一份 int8 輸出）
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n6_bench as B  # noqa: E402
from n6_common import OUT, compare_boxes, decode_q, flash_meta  # noqa: E402

E1 = OUT / "E1"
REC = struct.Struct("<HHIIIIii" + "i" + "f" * 40 + "f" * 10)     # e1_rec_t：dets_t = n + 10 框 + 10 分數
LB = struct.Struct("<7I4xQ")
STAGES = ["t_load", "t_a", "t_b", "t_c"]


def parse(res, data):
    assert res["rec_bytes"] == REC.size, (res["rec_bytes"], REC.size)
    rows, boxes = [], []
    for i in range(res["n_rec"]):
        v = REC.unpack_from(data, i * REC.size)
        clip, frame, tl, ta, tb, tc, ncand, rc, n = v[:9]
        bx = np.array(v[9:49], np.float32).reshape(10, 4)[:n]
        sc = np.array(v[49:59], np.float32)[:n]
        rows.append(dict(clip=clip, frame=frame, t_load=tl, t_a=ta, t_b=tb, t_c=tc, n_cand=ncand, rc=rc, n=n))
        boxes.append((bx, sc))
    off = res["n_rec"] * REC.size
    nraw = res["info"][0]
    raw = np.frombuffer(data, np.int8, nraw * 10500, off).reshape(nraw, 5, 2100)
    off = (off + nraw * 10500 + 7) // 8 * 8
    lb = [dict(zip(["src_w", "src_h", "dst_w", "dst_h", "reps", "cyc_min", "cyc_max", "cyc_sum"], LB.unpack_from(data, off + j * LB.size)))
          for j in range(res["info"][1])]
    return pd.DataFrame(rows), boxes, raw, lb


def stable_decode(q):
    """和板上 post.c 相同：同分依錨點序號（穩定排序）。"""
    from gate_sim.boxes import iou_matrix

    q = q.reshape(5, -1)
    out = (q.astype(np.float32) + np.float32(128)) * np.float32(0.00434050057083368)
    s = out[4]
    m = np.nonzero(s >= 0.5)[0]
    if not len(m):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    cx, cy, w, h = out[0, m], out[1, m], out[2, m], out[3, m]
    b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).astype(np.float64)
    sc = s[m].astype(np.float64)
    order = np.argsort(-sc, kind="stable")
    keep = []
    while order.size and len(keep) < 10:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        order = order[1:][iou_matrix(b[i: i + 1], b[order[1:]])[0] <= 0.5]
    return np.clip(b[keep], 0, 1).astype(np.float32), sc[keep].astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ami", "vw300"])
    a = ap.parse_args(argv)
    E1.mkdir(parents=True, exist_ok=True)
    B.build()
    summ, lbrows, dchk = [], [], {}
    for ds in a.datasets:
        B.flash_clips(ds)
        res, data = B.run(1, [0, 0, 1], tag=f"e1_{ds}", timeout=3600)
        df, boxes, raw, lb = parse(res, data)
        clips = flash_meta(ds)["clips"]
        df.insert(0, "dataset", ds)
        df.insert(2, "clip_name", [clips[c]["name"] for c in df["clip"]])
        hz = res["cpu_hz"]
        for s in STAGES:
            df[s + "_ms"] = df[s] / hz * 1e3
        df["t_det_ms"] = df.t_a_ms + df.t_b_ms + df.t_c_ms
        df.to_csv(E1 / f"{ds}_frames.csv", index=False)
        assert (df.rc == 0).all(), "NPU 推論回傳錯誤"
        for s in STAGES + ["t_det"]:
            x = df[s + "_ms"].to_numpy()
            summ.append(dict(dataset=ds, stage=s, frames=len(x), mean_ms=x.mean(), p50_ms=np.percentile(x, 50),
                             p95_ms=np.percentile(x, 95), max_ms=x.max(), min_ms=x.min(), std_ms=x.std()))
        for r in lb:
            lbrows.append(dict(dataset=ds, **r, mean_ms=r["cyc_sum"] / r["reps"] / hz * 1e3, min_ms=r["cyc_min"] / hz * 1e3,
                               max_ms=r["cyc_max"] / hz * 1e3))
        # 板上 C 解碼 vs PC 解碼（同一份 int8）：前 6 幀 × 3 段
        idx = [i for i, (c, f) in enumerate(zip(df["clip"], df.frame)) if f < 6]
        pairs_stable, pairs_np = [], []
        for j, i in enumerate(idx):
            bb, sb = boxes[i]
            bs, ss = stable_decode(raw[j])
            bn, sn = decode_q(raw[j])
            pairs_stable.append((bb, sb, bs, ss))
            pairs_np.append((bb, sb, bn, sn))
        exact = sum(int(len(p[0]) == len(p[2]) and np.array_equal(p[0], p[2]) and np.array_equal(p[1], p[3])) for p in pairs_stable)
        dchk[ds] = dict(frames=len(idx), exact_vs_stable_python=exact, vs_stable=compare_boxes(pairs_stable),
                        vs_numpy_default_sort=compare_boxes(pairs_np), n_cand_max=int(df.n_cand.max()), wall_s=res["wall_s"])
        print(ds, json.dumps(dchk[ds], ensure_ascii=False), flush=True)
    # 一次燒一個資料集：保留其他資料集先前的結果
    def merged(p, new):
        if p.exists():
            old = pd.read_csv(p)
            new = pd.concat([old[~old.dataset.isin(a.datasets)], new], ignore_index=True)
        return new
    merged(OUT / "E1_detector_stages.csv", pd.DataFrame(summ)).to_csv(OUT / "E1_detector_stages.csv", index=False)
    merged(E1 / "letterbox_cpu.csv", pd.DataFrame(lbrows)).to_csv(E1 / "letterbox_cpu.csv", index=False)
    pj = E1 / "decode_check.json"
    old = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
    old.update(dchk)
    pj.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(pd.DataFrame(lbrows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
