"""JSONL / gzip IO helpers shared by replay and FA."""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def jl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" or p.name.endswith(".jsonl.gz") else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def find_stem(run_dir: str | Path, stem: str) -> Path | None:
    """Prefer nonzero files; if both .jsonl and .jsonl.gz exist, pick larger."""
    d = Path(run_dir)
    candidates = [
        d / "parallel" / f"{stem}.jsonl",
        d / "parallel" / f"{stem}.jsonl.gz",
        d / "runtime" / "parallel" / f"{stem}.jsonl",
        d / "runtime" / "parallel" / f"{stem}.jsonl.gz",
        d / f"{stem}.jsonl",
        d / f"{stem}.jsonl.gz",
    ]
    existing = [c for c in candidates if c.exists()]
    nonzero = [c for c in existing if c.stat().st_size > 0]
    pool = nonzero or existing
    if not pool:
        return None
    # Prefer larger file among survivors (covers empty stub vs gz content).
    return max(pool, key=lambda p: p.stat().st_size)


def frames_by_episode(cap_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in jl(Path(cap_dir) / "frames.jsonl"):
        out[row["episode"]].append(row)
    return {k: sorted(v, key=lambda r: r["t_s"]) for k, v in out.items()}


def gt_ttc(row: dict[str, Any], closing_min: float = 0.3) -> float:
    import math

    if row.get("gt_gap_m") is None or row.get("lead_speed_mps") is None:
        return math.inf
    closing = float(row["gt_speed_mps"]) - float(row["lead_speed_mps"])
    return float(row["gt_gap_m"]) / closing if closing > closing_min else math.inf
