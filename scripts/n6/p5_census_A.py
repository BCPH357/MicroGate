"""P5 補充：census A（主方法）在既有 E4 重播片段上的代表性與 PC 參考序列。不重挑片段、不改原本的 P5 結果。

  .venv/Scripts/python.exe scripts/n6/p5_census_A.py
  → results/n6/P5_reference/<ds>_census_A.npz（c<j>_census_A_cfg / _called / _f1、n_clips）
    results/n6/P5_census_A.csv、P5_census_A.md

做法和 P5 相同：參數 = 16 px、加限制、偵測器 F1 ≥ 0.95，每段用片段所在影片當留出時挑出的設定；
片段「從頭開始」模擬（第一幀強制呼叫，和板上一樣）；代表性 = 3 段合併呼叫率和該資料集留出折整體呼叫率的相對誤差；
板上同款 C 策略（RGB 版 DLL）在 flash 映像的影格上跑，和 Python 從頭模擬的呼叫序列逐幀比。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "n6"))

from gate_sim.config import load_config  # noqa: E402
from gate_sim.esl.data import load_video  # noqa: E402
from gate_sim.esl.events import all_rows  # noqa: E402
from gate_sim.esl.stage_c import _engine, outputs_for  # noqa: E402
from gate_sim.esl.sweep import make_refs  # noqa: E402
from n6_common import clip_frames  # noqa: E402
from p4_gate_check import load_lib, policy_cfg, run_policy  # noqa: E402
from p5_clips import det_f1, slice_video  # noqa: E402

CFGS = ["configs/base.yaml", "configs/esl.yaml", "configs/esl_w16.yaml"]
OUT = ROOT / "results" / "n6"
M = "census_A"


def main():
    cfg = load_config([str(ROOT / c) for c in CFGS])
    clips = pd.read_csv(OUT / "P5_clips.csv")
    sel = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "selected_main.csv")
    h = pd.read_csv(ROOT / cfg["paths"]["results_dir"] / "step2" / "heldout_all.csv")
    prim = float(cfg["esl"]["targets"]["primary_det"])
    lib = load_lib("rgb")
    rows, md = [], []
    for ds, g in clips.groupby("dataset", sort=False):
        s = sel[(sel.dataset == ds) & (sel.ref == "det") & (sel.constraint == "cap30") & ((sel.target - prim).abs() < 1e-9) & (sel.method == M)].iloc[0]
        hh = h[(h.set == "main") & (h.dataset == ds) & (h.ref == "det") & (h.constraint == "cap30") & ((h.target - prim).abs() < 1e-9)]
        tgt = float(hh[hh.method == M].ho_call_rate.iloc[0])
        tgt_cd = float(hh[hh.method == "C+D*"].ho_call_rate.iloc[0])
        tab = all_rows(cfg, ds)
        ref = {"n_clips": np.array(len(g))}
        for c in g.itertuples():
            cid = int(s[f"cfg_f{int(c.fold)}"])
            r = tab.loc[cid]
            v = load_video(cfg, ds, c.video, need_gt=False)
            a, L = int(c.start), int(c.L)
            vs = slice_video(v, a, a + L)
            eng = _engine(cfg, vs, make_refs(vs))
            _, _, calls = outputs_for(eng, vs, SimpleNamespace(**r.to_dict()))
            called = np.zeros(L, bool)
            called[calls] = True
            acc, _, _, _ = eng.eval_calls(calls)
            fr = clip_frames(ds, int(c.clip))
            rp = np.ascontiguousarray(v.seq.ref_pad[a: a + L], np.float32)
            rn = np.ascontiguousarray(v.seq.ref_n[a: a + L], np.int32)
            cc, _, _, err = run_policy(lib, policy_cfg(r, cfg), np.ascontiguousarray(fr), rp, rn)
            pre = f"c{int(c.clip)}_"
            ref[pre + f"{M}_cfg"] = np.array(cid)
            ref[pre + f"{M}_called"] = called
            ref[pre + f"{M}_f1"] = np.array(det_f1(acc))
            empty_state = 0
            idx = np.flatnonzero(called)
            for t in range(1, L):
                k = idx[np.searchsorted(idx, t) - 1]
                empty_state += int(v.seq.ref_n[a + k] == 0)
            rows.append(dict(dataset=ds, clip=int(c.clip), video=c.video, start=a, L=L, fold=int(c.fold), cfg_id=cid,
                             calls=int(called.sum()), call_rate=float(called.mean()), f1=det_f1(acc),
                             empty_state_frac=empty_state / (L - 1), c_policy_mismatch=int((cc != called).sum()) + int(err)))
            print(rows[-1], flush=True)
        np.savez_compressed(OUT / "P5_reference" / f"{ds}_census_A.npz", **ref)
        q = [x for x in rows if x["dataset"] == ds]
        pooled = sum(x["calls"] for x in q) / sum(x["L"] for x in q)
        cd = g["calls_C+D*"].sum() / g.L.sum() if "calls_C+D*" in g else np.nan
        md.append(dict(dataset=ds, target=tgt, pooled=pooled, rel_err=pooled / tgt - 1, target_cdstar=tgt_cd, pooled_cdstar=cd,
                       rel_err_cdstar=cd / tgt_cd - 1, mismatch=sum(x["c_policy_mismatch"] for x in q)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "P5_census_A.csv", index=False)
    DSN = {"ami": "AMI", "vw300": "300-VW"}
    L = ["# P5 補充：census A 在 E4 重播片段上的代表性", "",
         "由 `scripts/n6/p5_census_A.py` 產生。片段不變（P5 挑的 3 段）；參數 = 16 px、加限制、偵測器 F1 ≥ 0.95，每段用片段所在影片當留出時挑出的設定。", "",
         "| 資料集 | 留出折整體呼叫率 | 3 段合併呼叫率（從頭模擬） | 相對誤差 | 對照：C+D* 相對誤差 | C 策略和 Python 不同的幀數 |", "|---|---|---|---|---|---|"]
    for x in md:
        L.append(f"| {DSN[x['dataset']]} | {100 * x['target']:.2f}% | {100 * x['pooled']:.2f}% | {100 * x['rel_err']:+.1f}% | "
                 f"{100 * x['rel_err_cdstar']:+.1f}% | {x['mismatch']} |")
    L += ["", "| 資料集 | 片段 | 設定 | 呼叫 | 呼叫率 | F1（PC） | 沒臉狀態的幀 | C 策略不同幀數 |", "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {DSN[x['dataset']]} | {x['video']}@{x['start']} | {x['cfg_id']} | {x['calls']} | {100 * x['call_rate']:.1f}% | "
                 f"{x['f1']:.3f} | {100 * x['empty_state_frac']:.1f}% | {x['c_policy_mismatch']} |")
    (OUT / "P5_census_A.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
