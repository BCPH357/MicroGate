"""2 折交叉驗證的分折（ESL）。

  AMI         依會議（subject_regex，同一場會議的 4 支在同一折）；會議依名稱排序後交替分到 0、1 折
  ChokePoint  依門口：P1 = 第 0 折、P2 = 第 1 折
  300-VW      依影片，依官方類別（configs/groups/vw300.json：train / test_cat1 / test_cat2 / test_cat3）分層：
              每個類別內影片依名稱排序後交替分到 0、1 折。300-VW 沒有受試者編號，同一個人可能出現在兩折。
"""
from __future__ import annotations

import json
import re

from ..config import PROJECT_ROOT, resolve_path
from ..video_io import list_videos


def assign_folds(cfg, ds) -> dict:
    vids = sorted(v.name for v in list_videos(cfg["datasets"][ds], PROJECT_ROOT))
    spec = cfg["esl"]["folds"][ds]
    if spec["by"] == "subject_regex":
        rx = re.compile(cfg["datasets"][ds]["subject_regex"])
        groups = sorted({rx.match(v).group(1) for v in vids})
        gf = {g: i % 2 for i, g in enumerate(groups)}
        return {v: gf[rx.match(v).group(1)] for v in vids}
    strata = json.loads(resolve_path(spec["strata"]).read_text(encoding="utf-8"))
    out = {}
    for cat in sorted(set(strata[v] for v in vids)):
        for i, v in enumerate(sorted(v for v in vids if strata[v] == cat)):
            out[v] = i % 2
    return out
