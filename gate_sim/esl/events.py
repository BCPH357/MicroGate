"""P2：事件層級指標（照 Dat 2026 的定義），並存下每個挑出設定的呼叫序列（P5、P11 共用）。

run      python -m gate_sim.esl.events -c configs/base.yaml -c configs/esl.yaml -c configs/esl_w16.yaml run
         → <results>/events/<ds>/<video>.npz：
             cfg_id [C]            selected_main.csv 裡這個資料集用到的所有設定（含 every_frame = 0）
             calls [C, ceil(T/8)]  呼叫序列（np.packbits，長度 T）
             present [ceil(T/8)]   每幀都跑時有 ≥ 1 張框寬 ≥ 門檻的臉（np.packbits）
summary  python -m gate_sim.esl.events -c ... summary
         → <results>/events/event_level.csv（每個方法 × 參考 × 限制 × 目標一列）、event_level_events.csv（逐事件）、
           <results>/event_level.md

定義（Dat 2026 的事件層級指標，改成人臉偵測）：
  事件     每幀都跑偵測器時，「有 ≥ 1 張框寬 ≥ 門檻的臉」的最長連續區段 [s, e)，長度 = e − s。
  偵測到   方法在 [s, e) 內至少呼叫一次偵測器。以偵測器為參考時，呼叫幀的輸出就是參考框，所以「有呼叫」=「偵測到」。
  起始延遲 第一次呼叫的幀 − s（只算偵測到的事件）。
  漏抓     事件結束前都沒有呼叫。
  Theorem 1（R = 30）：結構上限 ≤ 29（N ≤ 30 且 Ne ≤ 30）的方法，任何連續 30 幀內一定有一次呼叫，
           所以持續 ≥ 30 幀的事件一定在 29 幀內被偵測到（漏抓 0、延遲 ≤ 29）。
只做論文用的資料集（AMI、300-VW）；參數用每支影片當留出時挑出的設定（cfg_f<該影片的折>）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config, resolve_path
from ..video_io import list_videos
from .analyze import LABEL, STRUCT_MAX_GAP, esl_out, main_methods, struct_max_gap, v2_dir
from .sweep import config_table

PAPER_DATASETS = ("ami", "vw300")
R = STRUCT_MAX_GAP + 1                     # 30


def out_dir(cfg):
    return esl_out(cfg) / "events"


def all_rows(cfg, ds) -> pd.DataFrame:
    p = v2_dir(cfg) / f"{ds}_configs.csv"
    return pd.concat([config_table(cfg)] + ([pd.read_csv(p)] if p.exists() else []), ignore_index=True).set_index("cfg_id")


def selected_ids(cfg, ds) -> list:
    sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
    sel = sel[sel.dataset == ds]
    return sorted({0} | {int(x) for x in pd.concat([sel.cfg_f0, sel.cfg_f1]).dropna()})


def find_runs(present: np.ndarray) -> list:
    """present [T] bool → [(s, e)]，每個最長連續 True 區段（e 不含）。"""
    p = np.concatenate([[False], np.asarray(present, bool), [False]])
    d = np.flatnonzero(p[1:] != p[:-1])
    return list(zip(d[0::2].tolist(), d[1::2].tolist()))


def event_latencies(called: np.ndarray, events: list) -> np.ndarray:
    """每個事件的起始延遲（沒呼叫 = −1）。"""
    idx = np.flatnonzero(called)
    out = np.full(len(events), -1, np.int64)
    for i, (s, e) in enumerate(events):
        j = np.searchsorted(idx, s)
        if j < len(idx) and idx[j] < e:
            out[i] = idx[j] - s
    return out


def job(args):
    from .data import load_video
    from .stage_c import _engine, outputs_for
    from .sweep import make_refs

    cfg, ds, video, cfg_ids = args
    t0 = time.time()
    v = load_video(cfg, ds, video)
    eng = _engine(cfg, v, make_refs(v))
    rows = all_rows(cfg, ds)
    w = v.seq.ref_pad[..., 2] - v.seq.ref_pad[..., 0]
    present = ((w >= v.wmin) & (np.arange(w.shape[1])[None, :] < v.seq.ref_n[:, None])).any(1)
    calls = []
    for cid in cfg_ids:
        r = SimpleNamespace(**rows.loc[cid].to_dict())
        c = np.zeros(v.T, bool)
        c[outputs_for(eng, v, r)[2]] = True
        calls.append(np.packbits(c))
    out = out_dir(cfg) / ds / f"{video}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, cfg_id=np.array(cfg_ids), calls=np.stack(calls), present=np.packbits(present), T=v.T)
    os.replace(tmp, out)
    return video, time.time() - t0


def load_calls(cfg, ds, video):
    """回傳 (cfg_id [C], called [C, T] bool, present [T] bool)。"""
    z = np.load(out_dir(cfg) / ds / f"{video}.npz")
    T = int(z["T"])
    return z["cfg_id"], np.unpackbits(z["calls"], axis=1, count=T).astype(bool), np.unpackbits(z["present"], count=T).astype(bool)


def summarize(cfg, datasets):
    from .folds import assign_folds

    sel = pd.read_csv(esl_out(cfg) / "step2" / "selected_main.csv")
    srows, erows, checks = [], [], {}
    for ds in datasets:
        folds = assign_folds(cfg, ds)
        rows = all_rows(cfg, ds)
        bound = dict(zip(rows.index, struct_max_gap(rows.reset_index())))
        per = {v: load_calls(cfg, ds, v) for v in sorted(folds)}
        evs = {v: find_runs(per[v][2]) for v in per}
        # 檢查：存下的呼叫序列，呼叫次數和主掃描（含 census v2）逐影片、逐設定相同
        from .analyze import Data
        d = Data(cfg, ds)
        ids_all = per[d.videos[0]][0]
        P = d.per_video(ids_all)
        ic = d.cols.index("n_calls")
        n_bad = sum(int((P[i, :, ic] != per[v][1].sum(1)).sum()) for i, v in enumerate(d.videos)
                    if (per[v][0] == ids_all).all())
        n_bad += sum(1 for v in d.videos if not (per[v][0] == ids_all).all())
        checks[ds] = {"videos": len(d.videos), "configs": len(ids_all), "n_calls_mismatch": n_bad}
        print(f"[{ds}] call-count check vs sweep: {checks[ds]}", flush=True)
        del d, P
        combos = [("every_frame", "-", "-", "-", np.nan, {0: 0, 1: 0})]
        for r in sel[sel.dataset == ds].itertuples():
            if pd.isna(r.cfg_f0) or pd.isna(r.cfg_f1):
                continue
            combos.append((r.method, r.ref, r.constraint, r.target_kind, r.target, {0: int(r.cfg_f0), 1: int(r.cfg_f1)}))
        for mth, sref, con, tk, tgt, ids in combos:
            lat, dur, gaps = [], [], []
            for v, f in folds.items():
                cid, called, _ = per[v]
                c = called[int(np.flatnonzero(cid == ids[f])[0])]
                ev = evs[v]
                la = event_latencies(c, ev)
                lat.append(la)
                dur.append(np.array([e - s for s, e in ev], np.int64))
                ci = np.flatnonzero(c)
                gaps.append(int((np.diff(np.append(ci, len(c))) - 1).max()))
                for (s, e), x in zip(ev, la):
                    erows.append({"dataset": ds, "video": v, "fold": f, "sel_ref": sref, "constraint": con, "target": tgt,
                                  "method": mth, "cfg": ids[f], "start": s, "length": e - s, "latency": int(x)})
            la, du = np.concatenate(lat), np.concatenate(dur)
            ok = la >= 0
            long_ = du >= R
            q = lambda x, p: float(np.percentile(x, p)) if len(x) else np.nan  # noqa: E731
            bmax = max(bound[ids[0]], bound[ids[1]])
            srows.append({
                "dataset": ds, "sel_ref": sref, "constraint": con, "target_kind": tk, "target": tgt, "method": mth,
                "cfg_f0": ids[0], "cfg_f1": ids[1], "struct_bound": bmax, "max_gap": max(gaps),
                "n_events": len(la), "n_events_ge_R": int(long_.sum()), "frac_events_lt_R": float((~long_).mean()) if len(la) else np.nan,
                "n_missed": int((~ok).sum()), "miss_rate": float((~ok).mean()) if len(la) else np.nan,
                "n_missed_ge_R": int((~ok & long_).sum()), "n_missed_lt_R": int((~ok & ~long_).sum()),
                "lat_median": q(la[ok], 50), "lat_p95": q(la[ok], 95), "lat_max": float(la[ok].max()) if ok.any() else np.nan,
                "lat_max_ge_R": float(la[ok & long_].max()) if (ok & long_).any() else np.nan,
                "theorem1_ok": bool(np.isfinite(bmax) and bmax <= R - 1 and (~ok & long_).sum() == 0
                                    and (not (ok & long_).any() or la[ok & long_].max() <= R - 1)),
            })
    od = out_dir(cfg)
    od.mkdir(parents=True, exist_ok=True)
    S = pd.DataFrame(srows)
    S.to_csv(od / "event_level.csv", index=False)
    pd.DataFrame(erows).to_csv(od / "event_level_events.csv.gz", index=False)
    (od / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    write_md(cfg, S, datasets, checks)
    return S


def write_md(cfg, S, datasets, checks):
    DS = {"ami": "AMI", "vw300": "300-VW"}
    prim = {"det": float(cfg["esl"]["targets"]["primary_det"]), "gt": float(cfg["esl"]["targets"]["primary_gt_drop"])}
    rel = str(cfg["paths"]["results_dir"]).replace("\\", "/")
    L = ["# 事件層級指標（P2，照 Dat 2026 的定義）", "",
         f"由 `python -m gate_sim.esl.events ... summary` 產生；來源 `{rel}/events/event_level.csv`（逐事件："
         f"`{rel}/events/event_level_events.csv.gz`）。", "",
         "**定義**", "",
         f"- 事件：每幀都跑偵測器時，有 ≥ 1 張框寬 ≥ {cfg['esl'].get('wmin_px')} px 的臉的最長連續區段。",
         "- 偵測到：方法在事件期間至少呼叫一次偵測器（以偵測器為參考時，呼叫幀的輸出就是參考框）。",
         "- 起始延遲：事件開始到第一次呼叫的幀數，只算偵測到的事件。漏抓：事件結束前都沒有呼叫。",
         f"- Theorem 1（R = {R}）：結構上限 ≤ {R - 1} 的方法，持續 ≥ {R} 幀的事件一定在 {R - 1} 幀內被偵測到。"
         "「Theorem 1」欄 = 結構上限 ≤ 29、≥ 30 幀事件漏抓 0、這些事件的延遲最大 ≤ 29 三項都成立。",
         "- 參數：每支影片用它當留出時挑出的設定（和主表相同）。",
         "- 檢查：存下的呼叫序列，呼叫次數和主掃描逐影片、逐設定比對，不一致的組數："
         + "；".join(f"{DS.get(k, k)} {c['n_calls_mismatch']}（{c['videos']} 支影片 × {c['configs']} 組設定）" for k, c in checks.items())
         + "。", ""]
    for ds in datasets:
        for cname, cn in (("cap30", "加限制（結構上限 ≤ 29，主結果）"), ("free", "不加限制（補充）")):
            for ref in ("det", "gt"):
                g = S[(S.dataset == ds) & (S.constraint == cname) & (S.sel_ref == ref)
                      & ((S.target - prim[ref]).abs() < 1e-9)]
                if g.empty:
                    continue
                ef = S[(S.dataset == ds) & (S.method == "every_frame")].iloc[0]
                show = ["every_frame"] + [m for m in main_methods(cname) if m in set(g.method)] + \
                       [m for m in ("C+D*", "O+D*") if m in set(g.method) and m not in main_methods(cname)]
                tl = f"F1 ≥ {prim['det']:.2f}" if ref == "det" else f"每幀都跑 F1 − {prim['gt']:.2f}"
                L += [f"## {DS[ds]}：{cn}；參數依「{'偵測器' if ref == 'det' else '人工標註'}為參考、{tl}」挑選", "",
                      f"事件共 {int(ef.n_events)} 個，其中 ≥ {R} 幀的 {int(ef.n_events_ge_R)} 個（{1 - ef.frac_events_lt_R:.1%}）。", "",
                      "| 方法 | 結構上限 | 最長不呼叫 | 漏抓（全部） | 漏抓（≥ 30 幀） | 延遲中位數 | P95 | 最大 | ≥ 30 幀事件的最大延遲 | Theorem 1 |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
                for m in show:
                    r = ef if m == "every_frame" else g[g.method == m]
                    if m != "every_frame":
                        if r.empty:
                            L.append(f"| {LABEL.get(m, m)} | — | — | 達不到 | — | — | — | — | — | — |")
                            continue
                        r = r.iloc[0]
                    b = "∞" if not np.isfinite(r.struct_bound) else f"{int(r.struct_bound)}"
                    t1 = ("✓" if r.theorem1_ok else "✗") if np.isfinite(r.struct_bound) and r.struct_bound <= R - 1 else "不適用"
                    L.append(f"| {LABEL.get(m, m)} | {b} | {int(r.max_gap)} | {int(r.n_missed)}（{r.miss_rate:.2%}） | {int(r.n_missed_ge_R)} | "
                             f"{r.lat_median:g} | {r.lat_p95:g} | {r.lat_max:g} | {r.lat_max_ge_R:g} | {t1} |")
                L.append("")
    (esl_out(cfg) / "event_level.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {esl_out(cfg) / 'event_level.md'}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--datasets", nargs="*", default=list(PAPER_DATASETS))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "summary":
        summarize(cfg, args.datasets)
        return 0
    jobs, names, sizes = [], [], []
    for ds in args.datasets:
        ids = selected_ids(cfg, ds)
        print(f"[{ds}] {len(ids)} selected configs", flush=True)
        for src in list_videos(cfg["datasets"][ds], PROJECT_ROOT):
            if (out_dir(cfg) / ds / f"{src.name}.npz").exists():
                continue
            m = resolve_path(cfg["paths"]["cache_dir"]) / cfg["detector"]["name"] / ds / src.name / "meta.json"
            jobs.append((cfg, ds, src.name, ids))
            names.append(f"{ds}/{src.name}")
            sizes.append(json.loads(m.read_text(encoding="utf-8"))["n_frames"])
    order = np.argsort(sizes)[::-1] if jobs else []
    jobs, names = [jobs[i] for i in order], [names[i] for i in order]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from ..run import run_isolated

    t0, cnt = time.time(), [0]

    def done(i, res):
        cnt[0] += 1
        print(f"  events {cnt[0]}/{len(jobs)} {names[i]}: {res[1]:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)

    if jobs:
        out_dir(cfg).mkdir(parents=True, exist_ok=True)
        run_isolated(job, jobs, args.workers, done, out_dir(cfg) / "_tmp", names=names)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
