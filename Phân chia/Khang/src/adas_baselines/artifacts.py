"""Writers for the common JSONL, summary JSON, and flat CSV artifacts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from collections.abc import Iterable

from .contracts import FrameRecord
from .metrics import summarize_records


@dataclass(frozen=True, slots=True)
class ArtifactPaths:
    frames_jsonl: Path
    summary_json: Path
    frames_csv: Path


class ArtifactWriter:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def write(self, records: Iterable[FrameRecord]) -> ArtifactPaths:
        items = list(records)
        if any(not isinstance(record, FrameRecord) for record in items):
            raise TypeError("records must contain FrameRecord values")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        paths = ArtifactPaths(
            self.output_dir / "frames.jsonl",
            self.output_dir / "summary.json",
            self.output_dir / "frames.csv",
        )
        with paths.frames_jsonl.open("w", encoding="utf-8", newline="\n") as stream:
            for record in items:
                stream.write(json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        paths.summary_json.write_text(
            json.dumps(summarize_records(items), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self._write_csv(paths.frames_csv, items)
        return paths

    @staticmethod
    def _write_csv(path: Path, records: list[FrameRecord]) -> None:
        fieldnames = [
            "frame_id", "timestamp_seconds", "detection_count", "lane_confidence",
            "risk_level", "risk_score", "ttc_seconds", "depth_path", "preprocess_ms",
            "inference_ms", "postprocess_ms", "total_ms", "fps", "peak_vram_mb",
        ]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for record in records:
                writer.writerow({
                    "frame_id": record.frame_id,
                    "timestamp_seconds": record.timestamp_seconds,
                    "detection_count": len(record.detections),
                    "lane_confidence": "" if record.lanes is None or record.lanes.confidence is None else record.lanes.confidence,
                    "risk_level": "" if record.risk is None else record.risk.level,
                    "risk_score": "" if record.risk is None else record.risk.score,
                    "ttc_seconds": "" if record.risk is None or record.risk.ttc_seconds is None else record.risk.ttc_seconds,
                    "depth_path": "" if record.depth is None else record.depth.path,
                    "preprocess_ms": record.timing.preprocess_ms,
                    "inference_ms": record.timing.inference_ms,
                    "postprocess_ms": record.timing.postprocess_ms,
                    "total_ms": record.timing.total_ms,
                    "fps": "" if record.timing.fps is None else record.timing.fps,
                    "peak_vram_mb": "" if record.timing.peak_vram_mb is None else record.timing.peak_vram_mb,
                })
