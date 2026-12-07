"""把 runs.csv（每支影片一列）彙總成「每種方法 × 參數 × fps」一列，並找 Pareto 前緣。

彙總用原始計數加總再相除（等於所有影片的幀加權平均），不是對影片的比例取平均。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["dataset", "fps_label", "method", "params"]
SUM_COLS = ["n_frames", "n_calls", "n_iou_frames", "iou_sum", "n_ref_faces", "n_missed", "n_new_faces",
            "n_new_caught", "n_new_uncaught", "lat_sum", "n_retriggers", "n_false_triggers",
            "n_content_triggers", "n_false_content_triggers"]
PARAM_COLS = ["K", "r", "M", "d", "N", "band", "min_dist", "g", "pix", "thr", "variant", "persist"]

METHOD_ORDER = ["census_gate", "census_gate_B", "fixed_best", "fixed_skip", "fixed_skip_E", "frame_diff", "orb_ncc", "kalman",
                "oracle", "every_frame"]
METHOD_LABEL = {
    "census_gate": "census_gate (A)",
    "census_gate_B": "census_gate (B)",
    "fixed_skip": "fixed_skip",
    "fixed_skip_E": "fixed_skip+空畫面重試",
    "fixed_best": "固定間隔（兩種取較好）",
    "frame_diff": "frame_diff",
    "orb_ncc": "orb_ncc",
    "kalman": "kalman",
    "oracle": "oracle（上限，偷看答案）",
    "every_frame": "every_frame",
}


STR_COLS = {"dataset": str, "video": str, "fps_label": str, "method": str, "params": str, "variant": str}


def read_runs(path, **kw) -> pd.DataFrame:
    """讀 runs.csv：影片名稱、fps 標籤一律當字串（否則 300-VW 的 "001" 會被讀成整數 1）。"""
    return pd.read_csv(path, dtype=STR_COLS, low_memory=False, **kw)


GT_SUM_COLS = ["n_gt_frames", "n_iou_frames_gt", "iou_sum_gt", "n_gt_faces", "n_missed_gt"]


def single_fixed_policy(agg_one: pd.DataFrame, target: float, interp) -> str:
    """fixed_best 是兩條曲線的聯集；逐影片配對檢定時不能讓基準「每支影片各挑一種」，
    所以改用在整個資料集上、目標 mean_iou 下比較省的那一種固定排程（fixed_skip 或 fixed_skip_E）。"""
    best, best_cr = "fixed_skip_E", None
    for m in ("fixed_skip", "fixed_skip_E"):
        cr = interp(agg_one[agg_one.method == m], target)[0]
        if cr is not None and (best_cr is None or cr < best_cr):
            best, best_cr = m, cr
    return best


def add_fixed_best(df: pd.DataFrame) -> pd.DataFrame:
    """加一個虛擬方法 fixed_best = fixed_skip 與 fixed_skip_E 兩條曲線的聯集（取前緣時自然選較好的那條）。

    固定間隔排程的「最強版本」：有的資料集（偵測器常漏框）空畫面重試比較好，有的（常有人走進空畫面）不重試比較好。
    用聯集當基準，census 的比值不會因為基準選錯而變好看。
    """
    fx = df[df.method.isin(["fixed_skip", "fixed_skip_E"])].copy()
    if fx.empty:
        return df
    fx["params"] = fx.method.str.replace("fixed_skip_E", "E", regex=False).str.replace("fixed_skip", "F", regex=False)         + ":" + fx["params"].astype(str)
    fx["method"] = "fixed_best"
    return pd.concat([df, fx], ignore_index=True)


def aggregate(df: pd.DataFrame, by=None) -> pd.DataFrame:
    by = by or KEYS
    d = df.copy()
    d["vb_x_frames"] = d["verify_bytes"] * d["n_frames"]
    gt_cols = [c for c in GT_SUM_COLS if c in d.columns]
    g = d.groupby(by, dropna=False)
    s = g[SUM_COLS + gt_cols + ["vb_x_frames"]].sum(min_count=1)
    s["new_face_latency_max"] = g["new_face_latency_max"].max()
    first = g[[c for c in PARAM_COLS if c in d.columns] + ["det_input_bytes"]].first()
    a = pd.concat([first, s], axis=1).reset_index()
    a["n_videos"] = g.size().values
    a["call_rate"] = a["n_calls"] / a["n_frames"]
    a["mean_iou"] = a["iou_sum"] / a["n_iou_frames"]
    a["miss_rate"] = a["n_missed"] / a["n_ref_faces"].replace(0, np.nan)
    a["new_face_latency_mean"] = a["lat_sum"] / a["n_new_caught"].replace(0, np.nan)
    a["false_trigger_rate"] = a["n_false_triggers"] / a["n_retriggers"].replace(0, np.nan)
    a["false_trigger_rate_content"] = a["n_false_content_triggers"] / a["n_content_triggers"].replace(0, np.nan)
    a["content_trigger_share"] = a["n_content_triggers"] / a["n_retriggers"].replace(0, np.nan)
    a["verify_bytes"] = a["vb_x_frames"] / a["n_frames"]
    a["bytes_per_frame"] = a["verify_bytes"] + a["call_rate"] * a["det_input_bytes"]
    if "iou_sum_gt" in a.columns:
        a["mean_iou_gt"] = a["iou_sum_gt"] / a["n_iou_frames_gt"].replace(0, np.nan)
        a["miss_rate_gt"] = a["n_missed_gt"] / a["n_gt_faces"].replace(0, np.nan)
    return a.drop(columns=["vb_x_frames"])


def pareto_mask(x_cost: np.ndarray, y_gain: np.ndarray) -> np.ndarray:
    """x 越小越好、y 越大越好。回傳 Pareto 最佳點的布林遮罩。"""
    order = np.lexsort((-y_gain, x_cost))
    best = -np.inf
    m = np.zeros(len(x_cost), bool)
    for i in order:
        if y_gain[i] > best + 1e-12:
            m[i] = True
            best = y_gain[i]
    return m


def min_callrate_at_iou(a: pd.DataFrame, target: float) -> pd.Series | None:
    """mean_iou >= target 的設定中 call_rate 最低的一列。"""
    ok = a[a["mean_iou"] >= target]
    if ok.empty:
        return None
    return ok.sort_values(["call_rate", "mean_iou"], ascending=[True, False]).iloc[0]
