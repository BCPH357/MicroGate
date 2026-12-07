"""讀取並合併 YAML 設定。多個 -c 檔案依序深度合併，後面的覆蓋前面的。"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(paths) -> dict:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    cfg: dict = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


def resolve_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def census_res(cfg) -> tuple[int, int]:
    r = cfg["preprocess"].get("census_res")
    if r is None:
        r = cfg["detector"]["input_size"]
    return int(r[0]), int(r[1])
