# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/lstr.py
"""Run-local configuration helpers for the official LSTR CULane implementation."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re
from typing import Any, Mapping


LSTR_OFFICIAL_REPOSITORY = "https://github.com/liuruijin17/LSTR"
LSTR_OFFICIAL_REVISION = "80874dbbc5d72d14e395b3a6dcc2b648b498acfe"
LSTR_PAPER_URL = "https://arxiv.org/abs/2011.04233"

_CHECKPOINT = re.compile(r"^LSTR_CULANE_(\d+)\.pkl$")


def build_lstr_culane_config(
    base_config: Mapping[str, Any],
    *,
    canonical_root: Path,
    run_root: Path,
    train_samples: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Build an isolated screening config without using CULane test for tuning."""

    for name, value in {
        "train_samples": train_samples,
        "epochs": epochs,
        "batch_size": batch_size,
    }.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    canonical_root = canonical_root.resolve()
    if not (canonical_root / "CULane" / "list").is_dir():
        raise ValueError("canonical_root must contain CULane/list")

    config = deepcopy(dict(base_config))
    if not isinstance(config.get("system"), dict) or not isinstance(config.get("db"), dict):
        raise ValueError("base LSTR config must contain system and db objects")
    steps_per_epoch = math.ceil(train_samples / batch_size)
    system = config["system"]
    system.update(
        {
            "snapshot_name": "LSTR_CULANE",
            "train_split": "train",
            "val_split": "val",
            "test_split": "test",
            "batch_size": batch_size,
            "chunk_sizes": [batch_size],
            "max_iter": steps_per_epoch * epochs,
            "stepsize": steps_per_epoch * max(1, math.floor(epochs * 0.8)),
            "snapshot": steps_per_epoch,
            "val_iter": steps_per_epoch,
            "display": min(100, max(10, steps_per_epoch // 50)),
            "prefetch_size": 5,
            "data_dir": str(canonical_root),
            "cache_dir": str((run_root / "cache").resolve()),
            "result_dir": str((run_root / "results").resolve()),
            "seed": seed,
        }
    )
    return config


def discover_latest_lstr_checkpoint(run_root: Path) -> tuple[int, Path] | None:
    checkpoint_dir = run_root / "cache" / "nnet" / "LSTR_CULANE"
    candidates: list[tuple[int, Path]] = []
    if checkpoint_dir.is_dir():
        for path in checkpoint_dir.iterdir():
            match = _CHECKPOINT.match(path.name)
            if path.is_file() and match:
                candidates.append((int(match.group(1)), path))
    return max(candidates, key=lambda item: item[0]) if candidates else None
