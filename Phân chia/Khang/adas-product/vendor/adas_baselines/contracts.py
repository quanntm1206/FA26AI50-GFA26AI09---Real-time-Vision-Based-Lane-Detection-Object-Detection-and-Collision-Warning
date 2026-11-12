# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/contracts.py
"""Versioned data contracts shared by all tracks.

DO NOT EDIT in an individual track. A contract change requires whole-team review,
a version decision, and the same update in all three assignment bundles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
from pathlib import PurePosixPath
from typing import Any, Mapping

CONTRACT_VERSION = "1.0"


class ValidationError(ValueError):
    """Raised when serialized or in-memory contract data is invalid."""


def _number(value: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise ValidationError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValidationError(f"{name} must be <= {maximum}")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{name} must be a non-negative integer")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    return value


def _dict(data: Any, allowed: set[str], required: set[str], kind: str) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValidationError(f"{kind} must be an object")
    non_string_keys = [key for key in data if not isinstance(key, str)]
    if non_string_keys:
        raise ValidationError(f"{kind} keys must be strings")
    unknown = set(data) - allowed
    missing = required - set(data)
    if unknown or missing:
        details = []
        if unknown:
            details.append(f"unknown fields: {', '.join(sorted(unknown))}")
        if missing:
            details.append(f"missing fields: {', '.join(sorted(missing))}")
        raise ValidationError(f"invalid {kind}: {'; '.join(details)}")
    return dict(data)


def _list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValidationError(f"{name} must be an array")
    return value


def _json_native(value: Any, path: str = "metadata") -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValidationError(f"{path} numbers must be finite")
        return value
    if type(value) is list:
        return [_json_native(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if type(value) is dict:
        if any(not isinstance(key, str) for key in value):
            raise ValidationError(f"{path} object keys must be strings")
        return {key: _json_native(item, f"{path}.{key}") for key, item in value.items()}
    raise ValidationError(f"{path} must contain only JSON-native values")


def _sha256(value: Any, name: str = "sha256") -> str:
    text = _text(value, name).lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValidationError(f"{name} must be a 64-character hexadecimal SHA-256")
    return text


def _relative_path(value: Any, name: str) -> str:
    path = _text(value, name).replace("\\", "/")
    parsed = PurePosixPath(path)
    has_windows_drive = bool(parsed.parts and parsed.parts[0].endswith(":"))
    if parsed.is_absolute() or has_windows_drive or ".." in parsed.parts:
        raise ValidationError(f"{name} must be a safe relative path")
    return path


def _timestamp(value: Any, name: str) -> datetime:
    text = _text(value, name)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValidationError(f"{name} must be an ISO 8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValidationError(f"{name} must include a timezone")
    return parsed


class Contract:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LanePoint(Contract):
    x: float
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _number(self.x, "x", minimum=0, maximum=1))
        object.__setattr__(self, "y", _number(self.y, "y", minimum=0, maximum=1))

    @classmethod
    def from_dict(cls, data: Any) -> LanePoint:
        values = _dict(data, {"x", "y"}, {"x", "y"}, "lane point")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class BBox(Contract):
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self) -> None:
        for name in ("xmin", "ymin", "xmax", "ymax"):
            object.__setattr__(self, name, _number(getattr(self, name), name, minimum=0))
        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValidationError("bbox must satisfy xmin < xmax and ymin < ymax")

    @classmethod
    def from_dict(cls, data: Any) -> BBox:
        fields = {"xmin", "ymin", "xmax", "ymax"}
        return cls(**_dict(data, fields, fields, "bbox"))


@dataclass(frozen=True, slots=True)
class LanePolyline(Contract):
    role: str
    points: tuple[LanePoint, ...]
    confidence: float

    def __post_init__(self) -> None:
        if self.role not in {"left", "right", "other"}:
            raise ValidationError("lane role must be 'left', 'right', or 'other'")
        if not isinstance(self.points, (tuple, list)) or len(self.points) < 2:
            raise ValidationError("lane polyline must contain at least two points")
        if any(not isinstance(point, LanePoint) for point in self.points):
            raise ValidationError("lane polyline points must contain LanePoint values")
        object.__setattr__(self, "points", tuple(self.points))
        object.__setattr__(self, "confidence", _number(self.confidence, "confidence", minimum=0, maximum=1))

    @classmethod
    def from_dict(cls, data: Any) -> LanePolyline:
        values = _dict(data, {"role", "points", "confidence"}, {"role", "points", "confidence"}, "lane polyline")
        values["points"] = tuple(LanePoint.from_dict(point) for point in _list(values["points"], "points"))
        return cls(**values)


@dataclass(frozen=True, slots=True)
class LaneEstimate(Contract):
    left: tuple[LanePoint, ...] = ()
    right: tuple[LanePoint, ...] = ()
    confidence: float | None = None
    polylines: tuple[LanePolyline, ...] = ()

    def __post_init__(self) -> None:
        for name in ("left", "right"):
            points = getattr(self, name)
            if not isinstance(points, (tuple, list)) or any(not isinstance(point, LanePoint) for point in points):
                raise ValidationError(f"{name} must contain lane points")
            object.__setattr__(self, name, tuple(points))
        if self.confidence is not None:
            object.__setattr__(self, "confidence", _number(self.confidence, "confidence", minimum=0, maximum=1))
        if not isinstance(self.polylines, (tuple, list)) or any(
            not isinstance(polyline, LanePolyline) for polyline in self.polylines
        ):
            raise ValidationError("polylines must contain LanePolyline values")
        polylines = tuple(self.polylines)
        if not polylines:
            legacy_confidence = 1.0 if self.confidence is None else self.confidence
            polylines = tuple(
                LanePolyline(role, points, legacy_confidence)
                for role, points in (("left", self.left), ("right", self.right))
                if len(points) >= 2
            )
        else:
            if not self.left:
                left = next((polyline.points for polyline in polylines if polyline.role == "left"), ())
                object.__setattr__(self, "left", left)
            if not self.right:
                right = next((polyline.points for polyline in polylines if polyline.role == "right"), ())
                object.__setattr__(self, "right", right)
            if self.confidence is None:
                object.__setattr__(self, "confidence", sum(item.confidence for item in polylines) / len(polylines))
        object.__setattr__(self, "polylines", polylines)

    @classmethod
    def from_dict(cls, data: Any) -> LaneEstimate:
        values = _dict(data, {"left", "right", "confidence", "polylines"}, set(), "lane estimate")
        return cls(
            left=tuple(LanePoint.from_dict(point) for point in _list(values.get("left", []), "left")),
            right=tuple(LanePoint.from_dict(point) for point in _list(values.get("right", []), "right")),
            confidence=values.get("confidence"),
            polylines=tuple(
                LanePolyline.from_dict(polyline)
                for polyline in _list(values.get("polylines", []), "polylines")
            ),
        )


@dataclass(frozen=True, slots=True)
class Detection(Contract):
    label: str
    confidence: float
    bbox: BBox
    track_id: str | None = None
    class_id: int | None = None

    def __post_init__(self) -> None:
        _text(self.label, "label")
        object.__setattr__(self, "confidence", _number(self.confidence, "confidence", minimum=0, maximum=1))
        if not isinstance(self.bbox, BBox):
            raise ValidationError("bbox must be a BBox")
        if self.track_id is not None:
            _text(self.track_id, "track_id")
        if self.class_id is not None:
            object.__setattr__(self, "class_id", _non_negative_int(self.class_id, "class_id"))

    @classmethod
    def from_dict(cls, data: Any) -> Detection:
        values = _dict(data, {"label", "confidence", "bbox", "track_id", "class_id"}, {"label", "confidence", "bbox"}, "detection")
        values["bbox"] = BBox.from_dict(values["bbox"])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class DepthArtifact(Contract):
    path: str
    format: str
    width: int
    height: int
    sha256: str
    dtype: str | None = None
    units: str | None = None
    scale_type: str | None = None
    valid_ratio: float | None = None
    uncertainty: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _relative_path(self.path, "path"))
        _text(self.format, "format")
        _positive_int(self.width, "width")
        _positive_int(self.height, "height")
        object.__setattr__(self, "sha256", _sha256(self.sha256))
        if self.dtype is not None:
            _text(self.dtype, "dtype")
        if self.units is not None:
            _text(self.units, "units")
        if self.scale_type is not None and self.scale_type not in {"metric", "relative"}:
            raise ValidationError("scale_type must be 'metric' or 'relative'")
        if self.valid_ratio is not None:
            object.__setattr__(self, "valid_ratio", _number(self.valid_ratio, "valid_ratio", minimum=0, maximum=1))
        if self.uncertainty is not None:
            object.__setattr__(self, "uncertainty", _number(self.uncertainty, "uncertainty", minimum=0))

    @classmethod
    def from_dict(cls, data: Any) -> DepthArtifact:
        allowed = {
            "path", "format", "width", "height", "sha256", "dtype", "units",
            "scale_type", "valid_ratio", "uncertainty",
        }
        required = {"path", "format", "width", "height", "sha256"}
        return cls(**_dict(data, allowed, required, "depth artifact"))


@dataclass(frozen=True, slots=True)
class RiskAssessment(Contract):
    level: str
    score: float
    ttc_seconds: float | None = None
    distance_m: float | None = None
    relative_speed_mps: float | None = None
    in_ego_path: bool | None = None
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.level, "level")
        object.__setattr__(self, "score", _number(self.score, "score", minimum=0, maximum=1))
        if self.ttc_seconds is not None:
            object.__setattr__(self, "ttc_seconds", _number(self.ttc_seconds, "ttc_seconds", minimum=0))
        if self.distance_m is not None:
            distance = _number(self.distance_m, "distance_m", minimum=0)
            if distance == 0:
                raise ValidationError("distance_m must be > 0")
            object.__setattr__(self, "distance_m", distance)
        if self.relative_speed_mps is not None:
            object.__setattr__(self, "relative_speed_mps", _number(self.relative_speed_mps, "relative_speed_mps"))
        if self.in_ego_path is not None and type(self.in_ego_path) is not bool:
            raise ValidationError("in_ego_path must be a boolean or null")
        if not isinstance(self.reason_codes, (tuple, list)):
            raise ValidationError("reason_codes must be an array")
        reasons = tuple(_text(reason, "reason code") for reason in self.reason_codes)
        object.__setattr__(self, "reason_codes", reasons)

    @classmethod
    def from_dict(cls, data: Any) -> RiskAssessment:
        allowed = {
            "level", "score", "ttc_seconds", "distance_m", "relative_speed_mps",
            "in_ego_path", "reason_codes",
        }
        values = _dict(data, allowed, {"level", "score"}, "risk assessment")
        if "reason_codes" in values:
            values["reason_codes"] = tuple(_list(values["reason_codes"], "reason_codes"))
        return cls(**values)


@dataclass(frozen=True, slots=True)
class Timing(Contract):
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float | None = None
    fps: float | None = None
    peak_vram_mb: float | None = None

    def __post_init__(self) -> None:
        for name in ("preprocess_ms", "inference_ms", "postprocess_ms"):
            object.__setattr__(self, name, _number(getattr(self, name), name, minimum=0))
        total = self.preprocess_ms + self.inference_ms + self.postprocess_ms if self.total_ms is None else self.total_ms
        object.__setattr__(self, "total_ms", _number(total, "total_ms", minimum=0))
        if self.fps is not None:
            fps = _number(self.fps, "fps", minimum=0)
            if fps == 0:
                raise ValidationError("fps must be > 0")
            object.__setattr__(self, "fps", fps)
        if self.peak_vram_mb is not None:
            object.__setattr__(self, "peak_vram_mb", _number(self.peak_vram_mb, "peak_vram_mb", minimum=0))

    @classmethod
    def from_dict(cls, data: Any) -> Timing:
        allowed = {"preprocess_ms", "inference_ms", "postprocess_ms", "total_ms", "fps", "peak_vram_mb"}
        return cls(**_dict(data, allowed, set(), "timing"))


@dataclass(frozen=True, slots=True)
class FrameRecord(Contract):
    frame_id: str
    timestamp_seconds: float
    lanes: LaneEstimate | None = None
    detections: tuple[Detection, ...] = ()
    depth: DepthArtifact | None = None
    risk: RiskAssessment | None = None
    timing: Timing = field(default_factory=Timing)

    def __post_init__(self) -> None:
        _text(self.frame_id, "frame_id")
        object.__setattr__(self, "timestamp_seconds", _number(self.timestamp_seconds, "timestamp_seconds", minimum=0))
        if self.lanes is not None and not isinstance(self.lanes, LaneEstimate):
            raise ValidationError("lanes must be a LaneEstimate or null")
        if not isinstance(self.detections, (tuple, list)) or any(not isinstance(item, Detection) for item in self.detections):
            raise ValidationError("detections must contain Detection values")
        object.__setattr__(self, "detections", tuple(self.detections))
        if self.depth is not None and not isinstance(self.depth, DepthArtifact):
            raise ValidationError("depth must be a DepthArtifact or null")
        if self.risk is not None and not isinstance(self.risk, RiskAssessment):
            raise ValidationError("risk must be a RiskAssessment or null")
        if not isinstance(self.timing, Timing):
            raise ValidationError("timing must be a Timing")

    @classmethod
    def from_dict(cls, data: Any) -> FrameRecord:
        allowed = {"frame_id", "timestamp_seconds", "lanes", "detections", "depth", "risk", "timing"}
        values = _dict(data, allowed, {"frame_id", "timestamp_seconds"}, "frame record")
        values["lanes"] = None if values.get("lanes") is None else LaneEstimate.from_dict(values["lanes"])
        detections = _list(values.get("detections", []), "detections")
        values["detections"] = tuple(Detection.from_dict(item) for item in detections)
        values["depth"] = None if values.get("depth") is None else DepthArtifact.from_dict(values["depth"])
        values["risk"] = None if values.get("risk") is None else RiskAssessment.from_dict(values["risk"])
        values["timing"] = Timing.from_dict(values.get("timing", {}))
        return cls(**values)


@dataclass(frozen=True, slots=True)
class ExperimentContext(Contract):
    """Reproducibility metadata required for every benchmark run."""

    model_name: str
    model_variant: str
    paper_reference: str
    git_revision: str
    seed: int
    config_sha256: str
    dataset: str
    split: str
    split_manifest_sha256: str
    image_width: int
    image_height: int
    preprocessing: dict[str, Any]
    hardware: str
    environment: str
    dependency_snapshot: str
    started_at: str
    finished_at: str

    def __post_init__(self) -> None:
        for name in (
            "model_name", "model_variant", "paper_reference", "git_revision", "dataset",
            "split", "hardware", "environment", "dependency_snapshot",
        ):
            _text(getattr(self, name), name)
        object.__setattr__(self, "seed", _non_negative_int(self.seed, "seed"))
        object.__setattr__(self, "config_sha256", _sha256(self.config_sha256, "config_sha256"))
        object.__setattr__(
            self,
            "split_manifest_sha256",
            _sha256(self.split_manifest_sha256, "split_manifest_sha256"),
        )
        _positive_int(self.image_width, "image_width")
        _positive_int(self.image_height, "image_height")
        if not isinstance(self.preprocessing, dict):
            raise ValidationError("preprocessing must be an object")
        object.__setattr__(self, "preprocessing", _json_native(self.preprocessing, "preprocessing"))
        started = _timestamp(self.started_at, "started_at")
        finished = _timestamp(self.finished_at, "finished_at")
        if finished < started:
            raise ValidationError("finished_at must not be earlier than started_at")

    @classmethod
    def from_dict(cls, data: Any) -> ExperimentContext:
        fields = {
            "model_name", "model_variant", "paper_reference", "git_revision", "seed",
            "config_sha256", "dataset", "split", "split_manifest_sha256", "image_width",
            "image_height", "preprocessing", "hardware", "environment",
            "dependency_snapshot", "started_at", "finished_at",
        }
        return cls(**_dict(data, fields, fields, "experiment context"))


@dataclass(frozen=True, slots=True)
class RunManifest(Contract):
    run_id: str
    created_at: str
    adapter: str
    source: str
    artifacts: dict[str, str]
    file_hashes: dict[str, str]
    experiment: ExperimentContext
    contract_version: str = CONTRACT_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("run_id", "created_at", "adapter", "source"):
            _text(getattr(self, name), name)
        _timestamp(self.created_at, "created_at")
        if not isinstance(self.experiment, ExperimentContext):
            raise ValidationError("experiment must be an ExperimentContext")
        if self.contract_version != CONTRACT_VERSION:
            raise ValidationError(f"unsupported contract_version: {self.contract_version!r}")
        if not isinstance(self.artifacts, dict) or not all(isinstance(key, str) and isinstance(value, str) for key, value in self.artifacts.items()):
            raise ValidationError("artifacts must map strings to relative paths")
        if not isinstance(self.file_hashes, dict):
            raise ValidationError("file_hashes must be an object")
        artifacts = {_text(name, "artifact name"): _relative_path(path, f"artifacts[{name!r}]") for name, path in self.artifacts.items()}
        hashes = {
            _relative_path(path, "file hash path"): _sha256(value, f"file_hashes[{path!r}]")
            for path, value in self.file_hashes.items()
        }
        unhashed = sorted(set(artifacts.values()) - set(hashes))
        if unhashed:
            raise ValidationError(f"artifacts missing file hashes: {', '.join(unhashed)}")
        object.__setattr__(self, "artifacts", artifacts)
        object.__setattr__(self, "file_hashes", hashes)
        if not isinstance(self.metadata, dict):
            raise ValidationError("metadata must be an object")
        object.__setattr__(self, "metadata", _json_native(self.metadata))

    @classmethod
    def from_dict(cls, data: Any) -> RunManifest:
        experiment_fields = {
            "model_name", "model_variant", "paper_reference", "git_revision", "seed",
            "config_sha256", "dataset", "split", "split_manifest_sha256", "image_width",
            "image_height", "preprocessing", "hardware", "environment",
            "dependency_snapshot", "started_at", "finished_at",
        }
        common = {
            "run_id", "created_at", "adapter", "source", "artifacts", "file_hashes",
            "contract_version", "metadata",
        }
        values = _dict(
            data,
            common | {"experiment"} | experiment_fields,
            {"run_id", "created_at", "adapter", "source", "artifacts", "file_hashes", "contract_version"},
            "run manifest",
        )
        flat_fields = experiment_fields & set(values)
        if "experiment" in values and flat_fields:
            raise ValidationError("experiment must be provided either nested or as explicit fields, not both")
        if "experiment" in values:
            values["experiment"] = ExperimentContext.from_dict(values["experiment"])
        else:
            missing = experiment_fields - flat_fields
            if missing:
                raise ValidationError(f"invalid run manifest: missing experiment fields: {', '.join(sorted(missing))}")
            values["experiment"] = ExperimentContext.from_dict(
                {name: values.pop(name) for name in experiment_fields}
            )
        return cls(**values)
