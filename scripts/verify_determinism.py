"""抽樣驗證：在單一行程裡（不平行）重算幾支影片，和 results/parts/ 裡平行跑出來的結果逐欄比對。

所有計算都是確定性的，兩者應完全相同；用來確認平行執行期間的當機沒有悄悄改到數字。
用法：python scripts/verify_determinism.py --n 6 --seed 0
"""
from __future__ import annotations

import argparse
import io
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_sim.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from gate_sim.run import video_job  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", default=None)
    ap.add_argument("--parts", default="results/parts/runs")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/VERIFY_DETERMINISM.md")
    ap.add_argument("--stems", nargs="*", default=None, help="指定要驗證的 parts 檔名（不含 .csv），不抽樣")
    args = ap.parse_args()
    cfg = load_config(args.config or [PROJECT_ROOT / "configs" / "base.yaml"])
    fps_targets = [f if f == "orig" else float(f) for f in cfg["fps_targets"]]
    parts = sorted(resolve_path(args.parts).glob("*.csv"))
    sample = random.Random(args.seed).sample(parts, min(args.n, len(parts)))
    if args.stems:
        sample = [p for p in parts if p.stem in set(args.stems)]
    lines = ["# 平行結果的確定性抽樣驗證", "",
             f"從 {len(parts)} 個已完成的影片結果中隨機抽 {len(sample)} 個（seed={args.seed}），在單一行程重算後逐欄比對。", "",
             "| 資料集 | 影片 | 列數 | 數值欄位最大絕對差 | 完全相同? | 重算秒數 |", "|---|---|---|---|---|---|"]
    all_ok = True
    for p in sample:
        ds, video = p.stem.split("__", 1)
        t0 = time.time()
        _, _, rows = video_job((cfg, ds, video, fps_targets, None))
        new = pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)))
        old = pd.read_csv(p)
        # 拆開跑（--split）的影片，列的順序和整支跑不同；依 (fps, 方法, 參數) 對齊後再比
        key = ["fps_label", "method", "params"]
        new = new.sort_values(key, kind="stable").reset_index(drop=True)
        old = old.sort_values(key, kind="stable").reset_index(drop=True)
        dup = int(old.duplicated(key).sum())
        if dup:
            print(f"warning: {dup} duplicated keys in {p.name}", flush=True)
        same_shape = new.shape == old.shape and list(new.columns) == list(old.columns)
        maxdiff = np.nan
        identical = False
        if same_shape:
            num = old.select_dtypes("number").columns
            diff = (new[num] - old[num]).abs()
            # 兩邊都是 NaN 的位置算相同
            diff = diff.where(~(new[num].isna() & old[num].isna()), 0)
            maxdiff = float(np.nanmax(diff.to_numpy())) if diff.size else 0.0
            nan_mismatch = int((new[num].isna() != old[num].isna()).to_numpy().sum())
            other = [c for c in old.columns if c not in num]
            identical = maxdiff == 0 and nan_mismatch == 0 and new[other].equals(old[other])
        all_ok &= identical
        lines.append(f"| {ds} | {video} | {len(old)} | {maxdiff} | {'是' if identical else '否'} | {time.time() - t0:.0f} |")
        print(lines[-1], flush=True)
    lines += ["", f"結論：{'全部完全相同' if all_ok else '有不一致，平行結果需要重算'}。", ""]
    out = resolve_path(args.out)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
