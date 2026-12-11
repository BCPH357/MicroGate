"""逐檔比對兩個結果資料夾（CSV、JSON）：完全相同 / 有差異（列出差異的列數與欄位）。

用法：python scripts/esl/compare_results.py <舊資料夾> <新資料夾> [--out 報告.md]
只比兩邊都有的 .csv / .json；圖檔不比（標題文字可能變）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cmp_csv(a: Path, b: Path) -> str:
    x, y = pd.read_csv(a), pd.read_csv(b)
    if list(x.columns) != list(y.columns):
        return f"欄位不同：舊 {len(x.columns)} 欄、新 {len(y.columns)} 欄；新增 {sorted(set(y.columns) - set(x.columns))}，少了 {sorted(set(x.columns) - set(y.columns))}"
    if len(x) != len(y):
        return f"列數不同：舊 {len(x)}、新 {len(y)}"
    diff_cols, rows = [], np.zeros(len(x), bool)
    for c in x.columns:
        u, v = x[c], y[c]
        if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
            same = (u.to_numpy(float) == v.to_numpy(float)) | (u.isna() & v.isna()).to_numpy()
        else:                                   # 兩邊都空值算相同（pandas 字串欄的 NaN 互不相等）
            same = ((u.astype(str) == v.astype(str)) | (u.isna() & v.isna())).to_numpy()
        if not same.all():
            diff_cols.append(c)
            rows |= ~same
    return "完全相同" if not diff_cols else f"有差異：{int(rows.sum())} 列，欄位 {diff_cols}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    old, new = Path(a.old), Path(a.new)
    L = [f"# 逐檔比對：`{old.as_posix()}` vs `{new.as_posix()}`", "", "| 檔案 | 結果 |", "|---|---|"]
    n_diff = 0
    for p in sorted(old.rglob("*")):
        if p.suffix not in (".csv", ".json") or not p.is_file():
            continue
        rel = p.relative_to(old)
        q = new / rel
        if not q.exists():
            res = "新資料夾沒有這個檔"
        elif p.read_bytes() == q.read_bytes():
            res = "完全相同"
        elif p.suffix == ".csv":
            res = cmp_csv(p, q)
        else:
            res = "完全相同" if json.loads(p.read_text(encoding="utf-8")) == json.loads(q.read_text(encoding="utf-8")) else "有差異"
        n_diff += res != "完全相同"
        L.append(f"| `{rel.as_posix()}` | {res} |")
    L += ["", f"**有差異的檔案數：{n_diff}**"]
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
