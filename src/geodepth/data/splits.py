from __future__ import annotations

import random
from collections import Counter
from pathlib import Path


def day_split(rows, *, seed: int = 17, holdout_fraction: float = 0.1) -> dict[str, tuple[str, str]]:
    """Leak-free split by recording setup: frames sharing a calibration belong to one group (= one recording day).

    Largest group -> train (+ random holdout), second -> val, rest -> test. Returns sample_id -> (split, group).
    """
    frame_key: dict[str, tuple[str, float]] = {}
    for r in rows:
        frame_key.setdefault(r["sample_id"], (r["calib_key"], float(r["fx"])))
    sizes = Counter(k for k, _ in frame_key.values())
    ordered = sorted(sizes, key=lambda k: (-sizes[k], k))
    fx_of = {k: fx for k, fx in frame_key.values()}
    group = {k: f"g{i}_fx{fx_of[k]:.2f}" for i, k in enumerate(ordered)}
    train_ids = sorted(s for s, (k, _) in frame_key.items() if k == ordered[0])
    holdout = set(random.Random(seed).sample(train_ids, k=int(len(train_ids) * holdout_fraction)))
    out = {}
    for sid, (k, _) in frame_key.items():
        if k == ordered[0]:
            split = "holdout" if sid in holdout else "train"
        elif len(ordered) > 1 and k == ordered[1]:
            split = "val"
        else:
            split = "test"
        out[sid] = (split, group[k])
    return out


def read_id_list(path: str | Path) -> set[str]:
    return {line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()}


def paper_split(train_ids: set[str], val_ids: set[str]) -> dict[str, str]:
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"paper split overlaps on {len(overlap)} ids")
    return {**{s: "train" for s in train_ids}, **{s: "val" for s in val_ids}}


def paper_split_with_holdout(train_ids: set[str], val_ids: set[str], *, seed: int = 17,
                             holdout_fraction: float = 0.1) -> dict[str, str]:
    """Paper split (Chen et al. 3DOP 3712/3769) plus a holdout carved from train for early stopping."""
    out = paper_split(train_ids, val_ids)
    ordered = sorted(train_ids)
    for sid in random.Random(seed).sample(ordered, k=int(len(ordered) * holdout_fraction)):
        out[sid] = "holdout"
    return out
