"""P3 驗收：orb_ops 重跑（補金字塔與梯度）後，呼叫序列與原本的運算量欄位和重跑前逐位元相同，只多新欄位。

  .venv/Scripts/python.exe scripts/n6/p3_compare.py results/esl_w16/_before_P3/orb_ops results/esl_w16/orb_ops
"""
import sys
from pathlib import Path

import numpy as np

old_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
n_files = n_bad = 0
new_keys = set()
for ds in ("ami", "vw300"):
    for p in sorted((old_dir / ds).glob("*.npz")):
        q = new_dir / ds / p.name
        a, b = np.load(p), np.load(q)
        n_files += 1
        for k in a.files:
            if not np.array_equal(a[k], b[k]):
                n_bad += 1
                print(f"DIFF {ds}/{p.name} {k}")
        new_keys |= set(b.files) - set(a.files)
print(f"files compared: {n_files}; differing arrays: {n_bad}; new arrays: {sorted(new_keys)}")
