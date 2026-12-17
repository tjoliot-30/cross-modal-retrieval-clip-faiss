"""Small helpers: seeding, config loading, timing, JSON/CSV IO."""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:  # pragma: no cover
        pass


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in ("data_dir", "results_dir", "figures_dir"):
        p = Path(cfg[k])
        cfg[k] = p if p.is_absolute() else ROOT / p
        cfg[k].mkdir(parents=True, exist_ok=True)
    return cfg


@contextmanager
def timer(name: str, store: dict | None = None):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    print(f"[time] {name}: {dt:.1f}s", flush=True)
    if store is not None:
        store[name] = dt


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
