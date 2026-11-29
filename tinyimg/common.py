import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import copy
import random

import numpy as np
import torch
import yaml


def _parse_value(v: str):
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg


def merged(cfg: dict, **sections) -> dict:
    """Deep-copy cfg and update nested sections, e.g. merged(cfg, opt={'amp': 'none'})."""
    out = copy.deepcopy(cfg)
    for sec, upd in sections.items():
        out.setdefault(sec, {}).update(upd)
    return out


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_dtype(name: str):
    return {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[name]
