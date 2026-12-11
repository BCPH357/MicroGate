"""27 段合成片段的回歸測試（只當回歸測試，不寫進 ESL 主文）→ results/esl/regression_synthetic.md

設定：每個方法用 ChokePoint「以偵測器為參考、主要目標、加限制」第 0 折留出時挑出的設定（= 在 P2 上挑的參數），不另外調。
檢查：
  static / static_noise  有臉、畫面不動：census 類（A、C+D*、B、v2）不應因內容觸發（只有逾時）
  pan                    整張畫面平移：census 類應有內容觸發
  enter / cutin          臉從沒有到有：以每幀 YOLO 定義的進場事件，延遲 ≤ 理論上限（沒臉狀態的最長間隔 − 1）
  second                 已有一張臉時第二張臉進來：從每幀 YOLO 第一次看到 ≥ 2 張臉起，到輸出有 2 個框都對上（IoU ≥ 0.5）的幀數
用法：.venv/Scripts/python.exe scripts/esl/synthetic_regression.py -c configs/base.yaml -c configs/esl.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gate_sim.boxes import iou_matrix  # noqa: E402
from gate_sim.config import PROJECT_ROOT, load_config  # noqa: E402
from gate_sim.esl.analyze import LABEL, esl_out, v2_dir  # noqa: E402
from gate_sim.esl.data import load_video  # noqa: E402
from gate_sim.esl.engine import CONTENT  # noqa: E402
from gate_sim.esl.stage_c import (_engine, bound_of, census_tuple, dg_tuple, find_events, latencies,  # noqa: E402
                                  outputs_for, ref_faces)
from gate_sim.esl.sweep import config_table, make_refs  # noqa: E402
from gate_sim.video_io import list_videos  # noqa: E402

CENSUS = ("census_A", "C+D*", "census_B", "census_v2")


def second_latency(op, on, faces):
    n = np.array([len(f) for f in faces])
    idx = np.flatnonzero(n >= 2)
    if not len(idx):
        return None
    t = int(idx[0])
    for u in range(t, len(faces)):
        if len(faces[u]) < 2:
            continue
        o = op[u, : on[u]]
        if len(o) >= 2:
            m = iou_matrix(np.asarray(o, np.float64), np.asarray(faces[u], np.float64)) >= 0.5
            if m.any(0).sum() >= 2:
                return u - t
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
    sel = sel[(sel.dataset == "chokepoint") & (sel.ref == "det") & (sel.constraint == "cap30")
              & (np.isclose(sel.target, float(cfg["esl"]["targets"]["primary_det"])))]
    rows = pd.concat([config_table(cfg), pd.read_csv(v2_dir(cfg) / "chokepoint_configs.csv")], ignore_index=True).set_index("cfg_id")
    picks = {r.method: int(r.cfg_f0) for r in sel.itertuples() if not pd.isna(r.cfg_f0)}
    out = []
    for src in list_videos(cfg["datasets"]["synthetic"], PROJECT_ROOT):
        v = load_video(cfg, "synthetic", src.name, need_gt=False)
        refs = make_refs(v)
        eng = _engine(cfg, v, refs)
        faces, present, valid = ref_faces(v.seq.ref_pad, v.seq.ref_n, np.ones(v.T, bool), v.wmin)
        evs = find_events(present, valid, int(cfg["esl"]["event_gap"]))
        kind = src.name.split("_s")[0]
        for mth, cid in picks.items():
            r = SimpleNamespace(**rows.loc[cid].to_dict())
            op, on, calls = outputs_for(eng, v, r)
            n_content = None
            if r.method in CENSUS:                        # 內容觸發次數：重跑一次拿原因
                if r.method == "census_v2":
                    _, reasons = eng.v2_calls(int(r.N), int(r.Ne), census_tuple(eng, r), dg_tuple(eng, r),
                                              int(r.kc), int(r.W), int(r.Nf))
                else:
                    c = census_tuple(eng, r)
                    dg = None if r.method == "census_A" else dg_tuple(eng, r)
                    _, reasons = eng.calls_of(eng.nxt_gate(int(r.N), int(r.Ne), census=c,
                                                           outside=dg if r.method == "census_B" else None, empty_diff=dg))
                n_content = int(np.isin(reasons[1:], CONTENT).sum())
            lat = latencies(op, on, faces, evs, 0.5)
            b = bound_of({"method": r.method, **rows.loc[cid].to_dict()})
            rec = {"clip": src.name, "type": kind, "method": mth, "T": v.T, "calls": len(calls), "content": n_content,
                   "events": len(evs), "lat": lat, "bound": b}
            if kind == "second":
                rec["second_lat"] = second_latency(op, on, faces)
            ok = True
            if kind in ("static", "static_noise") and mth in CENSUS:
                ok = n_content == 0
            elif kind == "pan" and mth in CENSUS:
                ok = (n_content or 0) > 0
            elif kind in ("enter", "cutin"):
                ok = b is None or all(0 <= x <= b for x in lat)
            rec["pass"] = ok
            out.append(rec)
    df = pd.DataFrame(out)
    p = esl_out(cfg) / "regression_synthetic.csv"
    df.to_csv(p, index=False)
    L = ["# 合成片段回歸測試（不進主文）", "", "由 `scripts/esl/synthetic_regression.py` 產生；逐片段：`results/esl/regression_synthetic.csv`。", "",
         "設定 = ChokePoint 以偵測器為參考、主要目標、加限制時第 0 折留出用的設定：", ""]
    for mth, cid in picks.items():
        L.append(f"- {LABEL.get(mth, mth)}：cfg {cid}")
    L += ["", "| 片段類型 | 方法 | 片段數 | 通過 | 呼叫率 | 內容觸發 | 延遲（進場 / 第二張臉） | 上限 |", "|---|---|---|---|---|---|---|---|"]
    for (kind, mth), g in df.groupby(["type", "method"], sort=False):
        lat = [x for l in g.lat for x in l]
        sl = [x for x in g.get("second_lat", pd.Series(dtype=float)).dropna()] if kind == "second" else []
        L.append(f"| {kind} | {LABEL.get(mth, mth)} | {len(g)} | {int(g['pass'].sum())}/{len(g)} | {(g.calls / g['T']).mean():.3f} | "
                 f"{'—' if g.content.isna().all() else int(g.content.fillna(0).sum())} | "
                 f"{lat if lat else ''}{' / ' + str([int(x) for x in sl]) if sl else ''} | {g.bound.iloc[0] if g.bound.iloc[0] is not None else '∞'} |")
    (esl_out(cfg) / "regression_synthetic.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"pass {int(df['pass'].sum())}/{len(df)}")


if __name__ == "__main__":
    main()
