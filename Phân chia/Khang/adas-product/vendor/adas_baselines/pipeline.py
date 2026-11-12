# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/pipeline.py
"""Contract-based integration pipeline for deterministic video replay.

DO NOT EDIT in an individual track. Track-specific code must adapt its output to
this integration boundary instead of changing the boundary locally.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .adapters import BaseAdapter
from .contracts import FrameRecord, Timing


class IntegratedPipeline:
    """Run independent track adapters and merge their canonical frame outputs."""

    def __init__(self, adapters: Sequence[BaseAdapter]) -> None:
        if not adapters or any(not isinstance(adapter, BaseAdapter) for adapter in adapters):
            raise TypeError("adapters must be a non-empty sequence of BaseAdapter values")
        self.adapters = tuple(adapters)
        self._loaded = False

    def load(self) -> IntegratedPipeline:
        if self._loaded:
            return self
        loaded: list[BaseAdapter] = []
        try:
            for adapter in self.adapters:
                adapter.load()
                loaded.append(adapter)
        except BaseException:
            for adapter in reversed(loaded):
                adapter.close()
            raise
        self._loaded = True
        return self

    def process(self, frame: Any, *, frame_id: str, timestamp_seconds: float) -> FrameRecord:
        if not self._loaded:
            raise RuntimeError("pipeline must be loaded before processing frames")
        records = [
            adapter.predict(frame, frame_id=frame_id, timestamp_seconds=timestamp_seconds)
            for adapter in self.adapters
        ]
        return merge_frame_records(records)

    def close(self) -> None:
        for adapter in reversed(self.adapters):
            adapter.close()
        self._loaded = False

    def __enter__(self) -> IntegratedPipeline:
        return self.load()

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> None:
        self.close()


def merge_frame_records(records: Sequence[FrameRecord]) -> FrameRecord:
    """Merge non-overlapping track outputs for one frame and sum sequential latency."""
    if not records or any(not isinstance(record, FrameRecord) for record in records):
        raise TypeError("records must be a non-empty sequence of FrameRecord values")
    frame_id = records[0].frame_id
    timestamp = records[0].timestamp_seconds
    if any(record.frame_id != frame_id or record.timestamp_seconds != timestamp for record in records[1:]):
        raise ValueError("all track records must identify the same frame and timestamp")

    def unique(field: str):
        values = [getattr(record, field) for record in records if getattr(record, field) is not None]
        if len(values) > 1:
            raise ValueError(f"multiple adapters produced conflicting {field} output")
        return values[0] if values else None

    preprocess_ms = sum(record.timing.preprocess_ms for record in records)
    inference_ms = sum(record.timing.inference_ms for record in records)
    postprocess_ms = sum(record.timing.postprocess_ms for record in records)
    total_ms = preprocess_ms + inference_ms + postprocess_ms
    peak_values = [record.timing.peak_vram_mb for record in records if record.timing.peak_vram_mb is not None]
    timing = Timing(
        preprocess_ms,
        inference_ms,
        postprocess_ms,
        total_ms,
        fps=None if total_ms == 0 else 1000.0 / total_ms,
        peak_vram_mb=max(peak_values) if peak_values else None,
    )
    return FrameRecord(
        frame_id=frame_id,
        timestamp_seconds=timestamp,
        lanes=unique("lanes"),
        detections=tuple(detection for record in records for detection in record.detections),
        depth=unique("depth"),
        risk=unique("risk"),
        timing=timing,
    )
