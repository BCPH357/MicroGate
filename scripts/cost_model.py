"""估計加速比：speedup = T_det / (call_rate × T_det + T_verify)

T_det、T_verify 由使用者在 STM32N6 上量好後填入 configs/cost.yaml（或用命令列覆蓋），預設留空。
沒填的方法不算（輸出中標為空白），不會用猜的數字。

用法：
  python scripts/cost_model.py                                   # 讀 configs/cost.yaml
  python scripts/cost_model.py --T_det 12.5 --T_verify census_gate=0.08 fixed_skip=0
  python scripts/cost_model.py --T_verify_per_byte census_gate=0.0001
輸出：results/speedup.csv（每種方法 × 參數 × fps 一列，所有影片彙總）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_sim.aggregate import aggregate, read_runs  # noqa: E402
from gate_sim.config import resolve_path  # noqa: E402


def _kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", default="configs/cost.yaml")
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--out", default="results/speedup.csv")
    ap.add_argument("--T_det", type=float, default=None, help="ms")
    ap.add_argument("--T_verify", nargs="*", help="method=ms")
    ap.add_argument("--T_verify_per_byte", nargs="*", help="method=ms_per_byte")
    args = ap.parse_args()

    cost = yaml.safe_load(resolve_path(args.cost).read_text(encoding="utf-8")) or {}
    T_det = args.T_det if args.T_det is not None else cost.get("T_det")
    tv = {k: v for k, v in (cost.get("T_verify") or {}).items() if v is not None}
    tv.update(_kv(args.T_verify))
    tvb = {k: v for k, v in (cost.get("T_verify_per_byte") or {}).items() if v is not None}
    tvb.update(_kv(args.T_verify_per_byte))

    if T_det is None:
        print("T_det 尚未填入（configs/cost.yaml 或 --T_det）。請先在 N6 上量測偵測一次的總時間（含前處理與搬移）。")
        return 2

    runs = read_runs(resolve_path(args.runs))
    runs["fps_label"] = runs["fps_label"].astype(str)
    a = aggregate(runs)

    def t_verify(row):
        m = row["method"]
        if m in tv:
            return float(tv[m])
        if m in tvb:
            return float(tvb[m]) * float(row["verify_bytes"])
        return float("nan")

    a["T_det_ms"] = float(T_det)
    a["T_verify_ms"] = a.apply(t_verify, axis=1)
    a["speedup"] = a["T_det_ms"] / (a["call_rate"] * a["T_det_ms"] + a["T_verify_ms"])
    cols = ["dataset", "fps_label", "method", "params", "call_rate", "mean_iou", "miss_rate", "verify_bytes",
            "T_det_ms", "T_verify_ms", "speedup"]
    out = resolve_path(args.out)
    a[cols].sort_values(["dataset", "fps_label", "method", "speedup"], ascending=[True, True, True, False]).to_csv(out, index=False)
    missing = sorted(set(a["method"]) - set(tv) - set(tvb))
    print(f"wrote {out}")
    if missing:
        print("以下方法沒有 T_verify，speedup 留空：", ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
