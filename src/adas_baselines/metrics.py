"""Small deterministic metric helpers for frame artifact summaries."""

from __future__ import annotations

from collections.abc import Iterable
from statistics import fmean
from typing import Any

from .contracts import FrameRecord


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize_records(records: Iterable[FrameRecord]) -> dict[str, Any]:
    items = list(records)
    if any(not isinstance(record, FrameRecord) for record in items):
        raise TypeError("records must contain FrameRecord values")
    ttc = [record.risk.ttc_seconds for record in items if record.risk is not None and record.risk.ttc_seconds is not None]
    total_ms = [record.timing.total_ms for record in items]
    fps = [record.timing.fps for record in items if record.timing.fps is not None]
    peak_vram = [record.timing.peak_vram_mb for record in items if record.timing.peak_vram_mb is not None]
    levels: dict[str, int] = {}
    for record in items:
        if record.risk is not None:
            levels[record.risk.level] = levels.get(record.risk.level, 0) + 1
    return {
        "frame_count": len(items),
        "detection_count": sum(len(record.detections) for record in items),
        "risk_levels": dict(sorted(levels.items())),
        "ttc": {
            "count": len(ttc),
            "min_seconds": min(ttc) if ttc else None,
            "mean_seconds": fmean(ttc) if ttc else None,
        },
        "timing": {
            "mean_total_ms": fmean(total_ms) if total_ms else None,
            "p95_total_ms": _percentile(total_ms, 0.95),
            "max_total_ms": max(total_ms) if total_ms else None,
            "mean_fps": fmean(fps) if fps else None,
            "peak_vram_mb": max(peak_vram) if peak_vram else None,
        },
    }
