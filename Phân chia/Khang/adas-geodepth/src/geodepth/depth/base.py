from __future__ import annotations

from typing import Protocol

import numpy as np

REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


class DistanceMethod(Protocol):
    name: str

    def fit(self, rows: list[dict]) -> None: ...

    def predict(self, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]: ...

    def state(self) -> dict: ...


def build_method(cfg: dict):
    import geodepth.depth  # noqa: F401  (registers built-in methods)

    params = {k: v for k, v in cfg.items() if k != "method"}
    if cfg["method"] not in REGISTRY:
        raise KeyError(f"unknown method {cfg['method']!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[cfg["method"]](**params)


def learnable_rows(rows: list[dict], field: str, split: str) -> list[dict]:
    """Rows a learned method may train on: the given split, evaluation population (vehicles), positive GT."""
    return [r for r in rows if r.get(field) == split and r.get("eval_vehicle", True) and r.get("gt_nearest_m", 0) > 0]
