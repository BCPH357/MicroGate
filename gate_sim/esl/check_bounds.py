"""P1：結構上限的全量檢查。

對每個資料集的每個設定（含 census v2），比較「所有影片上實測的最長連續不呼叫」和「結構上限 max(N, Ne) − 1」：
實測超過上限 = 違反（應為 0）。另列每個方法有幾個設定在加限制下可選（上限 ≤ max_gap）、實測剛好等於上限的有幾個。

用法：
  python -m gate_sim.esl.check_bounds -c configs/base.yaml -c configs/esl.yaml [-c configs/esl_w16.yaml]
輸出：<results_dir>/P1_struct_bounds.md、.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..config import load_config
from .analyze import STRUCT_MAX_GAP, Data, esl_out


def check(cfg) -> pd.DataFrame:
    cap = int(cfg["esl"].get("max_gap", STRUCT_MAX_GAP))
    rows = []
    for ds in cfg["esl"]["datasets"]:
        d = Data(cfg, ds)
        obs = np.maximum(d.S[0, :, d.ig], d.S[1, :, d.ig])       # 所有影片上的最大值
        meth = d.rows().method.to_numpy()
        for m in sorted(set(meth)):
            sel = meth == m
            b, o = d.bound[sel], obs[sel]
            fin = np.isfinite(b)
            rows.append({"dataset": ds, "method": m, "n_configs": int(sel.sum()), "n_bounded": int(fin.sum()),
                         "n_eligible_cap": int((b <= cap).sum()),
                         "violations": int((o[fin] > b[fin]).sum()),
                         "n_tight": int((o[fin] == b[fin]).sum()),
                         "max_obs_gap_eligible": float(o[b <= cap].max()) if (b <= cap).any() else np.nan,
                         "max_obs_gap_all": float(np.nanmax(o))})
        print(f"[{ds}] {len(meth)} configs checked", flush=True)
    return pd.DataFrame(rows)


def write(cfg, df: pd.DataFrame):
    cap = int(cfg["esl"].get("max_gap", STRUCT_MAX_GAP))
    out = esl_out(cfg)
    df.to_csv(out / "P1_struct_bounds.csv", index=False)
    L = ["# P1 結構上限全量檢查", "",
         f"結構上限 = max(N, Ne) − 1（frame_diff_T、statues_T、fixed_skip 只有 N；every_frame = 0；frame_diff、statues 原版沒有上限）。"
         f"加限制 = 只挑上限 ≤ {cap} 的設定（R = {cap + 1}）。實測最長不呼叫 = 該設定在資料集所有影片上的最大值。", "",
         f"**違反（實測 > 上限）總數：{int(df.violations.sum())}**；檢查的設定數：{int(df.n_configs.sum())}（含 census v2）。", "",
         "| 資料集 | 方法 | 設定數 | 有上限 | 加限制可選 | 違反 | 實測 = 上限 | 可選設定的實測最大 | 全部設定的實測最大 |",
         "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "—" if pd.isna(x) else f"{x:g}"  # noqa: E731
    for r in df.itertuples():
        L.append(f"| {r.dataset} | {r.method} | {r.n_configs} | {r.n_bounded} | {r.n_eligible_cap} | {r.violations} | {r.n_tight} | "
                 f"{fmt(r.max_obs_gap_eligible)} | {fmt(r.max_obs_gap_all)} |")
    L += ["", "來源：各資料集的掃描結果（`sweep/`、`v2/`），由 `gate_sim/esl/check_bounds.py` 產生。"]
    (out / "P1_struct_bounds.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out / 'P1_struct_bounds.md'}  violations={int(df.violations.sum())}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", action="append", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    write(cfg, check(cfg))


if __name__ == "__main__":
    main()
