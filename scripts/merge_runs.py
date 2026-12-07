"""把另外跑的方法結果併進 runs.csv：先刪掉 base 裡這些方法的列，再接上 add 的列。

用法：python scripts/merge_runs.py --base results/vw300/runs.csv --add results/vw300/runs_oracle.csv --methods oracle
"""
from __future__ import annotations

import argparse

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_sim.aggregate import read_runs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    base = read_runs(args.base)
    add = read_runs(args.add)
    add = add[add.method.isin(args.methods)]
    keep = base[~base.method.isin(args.methods)]
    out = pd.concat([keep, add], ignore_index=True)
    out.to_csv(args.out or args.base, index=False)
    print(f"base {len(base)} rows -> removed {len(base) - len(keep)}, added {len(add)} -> {len(out)} rows")


if __name__ == "__main__":
    main()
