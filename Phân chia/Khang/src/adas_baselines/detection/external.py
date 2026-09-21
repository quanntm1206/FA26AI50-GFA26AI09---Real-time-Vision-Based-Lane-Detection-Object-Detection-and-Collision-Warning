"""Lazy, local-only adapters for optional Ultralytics detection and ByteTrack."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
import math
from pathlib import Path
from typing import Any

from adas_baselines.adapters import BaseAdapter
from adas_baselines.contracts import BBox, Detection, FrameRecord
from adas_baselines.detection.config import APPROVED_SMALL_CHECKPOINTS


ULTRALYTICS_CHECKPOINTS = APPROVED_SMALL_CHECKPOINTS


class ExternalDependencyError(RuntimeError):
    """Raised when an explicitly requested optional backend is unavailable."""


class LocalWeightsError(ValueError):
    """Raised instead of allowing a backend to download missing weights."""


def _tolist(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _track_id(value: Any) -> str | None:
    if value is None:
        return None
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return str(value)


def _normalize_results(results: Any, *, include_track_ids: bool) -> tuple[Detection, ...]:
    normalized: list[Detection] = []
    for result in results or ():
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        coordinates = _tolist(getattr(boxes, "xyxy", None))
        confidences = _tolist(getattr(boxes, "conf", None))
        class_ids = _tolist(getattr(boxes, "cls", None))
        ids = _tolist(getattr(boxes, "id", None)) if include_track_ids else []
        names = getattr(result, "names", {})
        for index, (xyxy, confidence, class_id) in enumerate(zip(coordinates, confidences, class_ids, strict=True)):
            numeric_class_id = int(class_id)
            label = names.get(numeric_class_id, str(numeric_class_id)) if isinstance(names, dict) else names[numeric_class_id]
            track_id = _track_id(ids[index]) if index < len(ids) else None
            normalized.append(
                Detection(
                    str(label),
                    float(confidence),
                    BBox(*(float(coordinate) for coordinate in xyxy)),
                    track_id=track_id,
                    class_id=numeric_class_id,
                )
            )
    return tuple(normalized)


class UltralyticsDetectorAdapter(BaseAdapter):
    """Ultralytics inference adapter that never resolves a remote checkpoint."""

    name = "ultralytics-detection"

    def __init__(
        self,
        weights_path: str | Path,
        *,
        imgsz: int = 640,
        confidence: float = 0.25,
        device: str | None = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__()
        if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
            raise ValueError("imgsz must be a positive integer")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0 <= float(confidence) <= 1
        ):
            raise ValueError("confidence must be between 0 and 1")
        self.weights_path = Path(weights_path)
        self.imgsz = imgsz
        self.confidence = float(confidence)
        self.device = device
        self._model_factory = model_factory
        self._model: Any = None

    def _load(self) -> None:
        if not self.weights_path.is_file():
            raise LocalWeightsError(
                f"local weights not found: {self.weights_path}; download weights explicitly before loading"
            )
        factory = self._model_factory
        if factory is None:
            try:
                factory = import_module("ultralytics").YOLO
            except (ImportError, AttributeError) as error:
                raise ExternalDependencyError(
                    "ultralytics is optional; install envs/detection.yml to enable this adapter"
                ) from error
        self._model = factory(str(self.weights_path.resolve()))

    def _inference_kwargs(self, frame: Any) -> dict[str, Any]:
        kwargs = {"source": frame, "imgsz": self.imgsz, "conf": self.confidence, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device
        return kwargs

    def _predict(self, frame: Any, *, frame_id: str, timestamp_seconds: float) -> FrameRecord:
        results = self._model.predict(**self._inference_kwargs(frame))
        return FrameRecord(frame_id, timestamp_seconds, detections=_normalize_results(results, include_track_ids=False))

    def _evaluate(self, records: Sequence[FrameRecord]) -> dict[str, Any]:
        return {
            "frames": len(records),
            "detections": sum(len(record.detections) for record in records),
        }

    def _close(self) -> None:
        self._model = None


class UltralyticsByteTrackAdapter(UltralyticsDetectorAdapter):
    """Optional Ultralytics ByteTrack adapter with canonical Detection output."""

    name = "ultralytics-bytetrack"

    def _predict(self, frame: Any, *, frame_id: str, timestamp_seconds: float) -> FrameRecord:
        kwargs = self._inference_kwargs(frame)
        kwargs.update({"tracker": "bytetrack.yaml", "persist": True})
        results = self._model.track(**kwargs)
        return FrameRecord(frame_id, timestamp_seconds, detections=_normalize_results(results, include_track_ids=True))

    def track(self, frame: Any, *, frame_id: str, timestamp_seconds: float) -> tuple[Detection, ...]:
        return self.predict(frame, frame_id=frame_id, timestamp_seconds=timestamp_seconds).detections
