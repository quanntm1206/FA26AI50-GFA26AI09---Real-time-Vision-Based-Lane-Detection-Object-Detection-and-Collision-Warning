"""Public-ground-truth TTC protocol for experimental fly-looming research.

The module deliberately keeps the experimental method outside ``TTC_METHODS``.
Oracle derivatives may use symmetric ground-truth context, while every baseline
prediction is restricted to observations available at or before the frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .ttc import DistanceObservation, TTC_METHODS, estimate_ttc


@dataclass(frozen=True, slots=True)
class PublicTtcProtocol:
    protocol_version: str
    dt_seconds: float
    research_dev_sequences: tuple[str, ...]
    sealed_validation_sequences: tuple[str, ...]
    official_sources: tuple[str, ...]
    config: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class PublicTtcSample:
    sequence_id: str
    frame_index: int
    track_id: str
    object_type: str
    distance_m: float
    oracle_ttc_seconds: float
    angular_expansion_rate: float | None
    looming_score: float
    confidence: float
    observation_reason: str
    baseline_ttc_seconds: Mapping[str, float | None]
    history_first_frame: int
    history_last_frame: int
    oracle_first_frame: int
    oracle_last_frame: int

    def __post_init__(self) -> None:
        if not self.sequence_id or not self.track_id or not self.object_type:
            raise ValueError("sequence_id, track_id, and object_type are required")
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        for name in ("distance_m", "oracle_ttc_seconds"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.angular_expansion_rate is not None and not math.isfinite(
            float(self.angular_expansion_rate)
        ):
            raise ValueError("angular_expansion_rate must be finite or null")
        for name in ("looming_score", "confidence"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
        if set(self.baseline_ttc_seconds) != set(TTC_METHODS):
            raise ValueError("baseline_ttc_seconds must contain every locked TTC method")
        if self.history_last_frame != self.frame_index:
            raise ValueError("baseline history must end at the current frame")
        if self.oracle_first_frame > self.frame_index or self.oracle_last_frame < self.frame_index:
            raise ValueError("oracle window must surround the current frame")


@dataclass(frozen=True, slots=True)
class TtcCalibration:
    transform: str
    coefficients: tuple[float, ...]
    ridge: float
    fitted_count: int
    fitted_sequence_count: int


def load_public_ttc_protocol(path: str | Path) -> PublicTtcProtocol:
    config_path = Path(path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("schema") != "fly_looming_public_ttc_experiment":
        raise ValueError("unsupported public TTC protocol schema")
    dataset = _mapping(raw.get("dataset"), "dataset")
    protocol_version = str(raw.get("protocol_version", ""))
    if protocol_version != "v6":
        raise ValueError("public TTC protocol must be v6")
    dt_seconds = _positive_float(dataset.get("dt_seconds"), "dataset.dt_seconds")
    dev = _sequence_ids(dataset.get("research_dev_sequences"), "research_dev_sequences")
    validation = _sequence_ids(
        dataset.get("sealed_validation_sequences"), "sealed_validation_sequences"
    )
    if set(dev) & set(validation):
        raise ValueError("research_dev and sealed_validation sequences must be disjoint")
    sources = tuple(str(item) for item in dataset.get("official_sources", ()))
    if len(sources) != 3 or any(not item.startswith("https://") for item in sources):
        raise ValueError("three official HTTPS sources are required")
    if raw.get("experimental_method_id") in TTC_METHODS:
        raise ValueError("experimental looming TTC must remain outside TTC_METHODS")
    return PublicTtcProtocol(
        protocol_version=protocol_version,
        dt_seconds=dt_seconds,
        research_dev_sequences=dev,
        sealed_validation_sequences=validation,
        official_sources=sources,
        config=raw,
    )


def parse_kitti_tracking_label_line(
    line: str, *, sequence_id: str
) -> dict[str, Any] | None:
    """Parse one official KITTI tracking label row into protocol fields."""
    fields = line.split()
    if len(fields) != 17:
        raise ValueError("KITTI tracking label rows must contain 17 fields")
    object_type = fields[2]
    if object_type == "DontCare":
        return None
    left, top, right, bottom = (float(value) for value in fields[6:10])
    return {
        "sequence_id": str(sequence_id),
        "frame_index": int(fields[0]),
        "track_id": fields[1],
        "object_type": object_type,
        "truncation": float(fields[3]),
        "occlusion": int(fields[4]),
        "bbox": [left, top, right, bottom],
        "bbox_height_px": bottom - top,
        "lateral_m": float(fields[13]),
        "distance_m": float(fields[15]),
    }


def build_oracle_samples(
    rows: Sequence[Mapping[str, Any]],
    *,
    dt_seconds: float,
    oracle_half_window: int,
    baseline_history_frames: int,
    maximum_ttc_seconds: float,
    ego_path_half_width_m: float,
    closing_epsilon_mps: float = 0.05,
) -> tuple[PublicTtcSample, ...]:
    """Build finite oracle samples without leaking future frames to baselines."""
    dt = _positive_float(dt_seconds, "dt_seconds")
    if type(oracle_half_window) is not int or oracle_half_window < 1:
        raise ValueError("oracle_half_window must be a positive integer")
    if type(baseline_history_frames) is not int or baseline_history_frames < 2:
        raise ValueError("baseline_history_frames must be at least two")
    maximum_ttc = _positive_float(maximum_ttc_seconds, "maximum_ttc_seconds")
    half_width = _positive_float(ego_path_half_width_m, "ego_path_half_width_m")
    closing_epsilon = float(closing_epsilon_mps)
    if not math.isfinite(closing_epsilon) or closing_epsilon < 0:
        raise ValueError("closing_epsilon_mps must be finite and non-negative")

    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        sequence_id = str(row["sequence_id"])
        track_id = str(row["track_id"])
        grouped.setdefault((sequence_id, track_id), []).append(row)

    samples: list[PublicTtcSample] = []
    for (sequence_id, track_id), track_rows in sorted(grouped.items()):
        ordered = sorted(track_rows, key=lambda item: int(item["frame_index"]))
        by_frame = {int(item["frame_index"]): item for item in ordered}
        for current in ordered:
            frame_index = int(current["frame_index"])
            before_index = frame_index - oracle_half_window
            after_index = frame_index + oracle_half_window
            before = by_frame.get(before_index)
            after = by_frame.get(after_index)
            if before is None or after is None:
                continue
            distance = _finite_float(current.get("distance_m"), "distance_m")
            lateral = _finite_float(current.get("lateral_m", 0.0), "lateral_m")
            if distance <= 0 or abs(lateral) > half_width:
                continue
            before_distance = _finite_float(before.get("distance_m"), "distance_m")
            after_distance = _finite_float(after.get("distance_m"), "distance_m")
            elapsed = (after_index - before_index) * dt
            closing_speed = -(after_distance - before_distance) / elapsed
            if closing_speed <= closing_epsilon:
                continue
            oracle_ttc = distance / closing_speed
            if not math.isfinite(oracle_ttc) or not 0 < oracle_ttc <= maximum_ttc:
                continue

            history = [
                item
                for item in ordered
                if int(item["frame_index"]) <= frame_index
            ][-baseline_history_frames:]
            if len(history) < 2:
                continue
            if any(
                int(right["frame_index"]) != int(left["frame_index"]) + 1
                for left, right in zip(history, history[1:])
            ):
                continue
            observations = tuple(
                DistanceObservation(
                    timestamp_seconds=int(item["frame_index"]) * dt,
                    distance_m=_positive_float(item.get("distance_m"), "distance_m"),
                )
                for item in history
            )
            baseline_predictions: dict[str, float | None] = {}
            for method in TTC_METHODS:
                estimate = estimate_ttc(
                    observations,
                    method=method,
                    closing_epsilon_mps=closing_epsilon,
                )
                baseline_predictions[method] = estimate.ttc_seconds

            rate_raw = current.get("angular_expansion_rate")
            rate = None if rate_raw is None else _finite_float(rate_raw, "angular_expansion_rate")
            samples.append(
                PublicTtcSample(
                    sequence_id=sequence_id,
                    frame_index=frame_index,
                    track_id=track_id,
                    object_type=str(current.get("object_type", "Unknown")),
                    distance_m=distance,
                    oracle_ttc_seconds=oracle_ttc,
                    angular_expansion_rate=rate,
                    looming_score=_bounded_float(current.get("looming_score", 0.0), "looming_score"),
                    confidence=_bounded_float(current.get("confidence", 0.0), "confidence"),
                    observation_reason=str(current.get("observation_reason", "unknown")),
                    baseline_ttc_seconds=baseline_predictions,
                    history_first_frame=int(history[0]["frame_index"]),
                    history_last_frame=frame_index,
                    oracle_first_frame=before_index,
                    oracle_last_frame=after_index,
                )
            )
    return tuple(samples)


def fit_calibration(
    samples: Sequence[PublicTtcSample],
    *,
    transform: str = "inverse_rate_linear",
    ridge: float = 1e-6,
) -> TtcCalibration:
    if not math.isfinite(float(ridge)) or ridge < 0:
        raise ValueError("ridge must be finite and non-negative")
    design: list[tuple[float, ...]] = []
    targets: list[float] = []
    sequences: set[str] = set()
    for sample in samples:
        features = _calibration_features(transform, sample)
        if features is None:
            continue
        design.append(features)
        targets.append(sample.oracle_ttc_seconds)
        sequences.add(sample.sequence_id)
    if len(design) < 2:
        raise ValueError("at least two finite calibration samples are required")
    coefficients = _ridge_least_squares(design, targets, float(ridge))
    return TtcCalibration(
        transform=transform,
        coefficients=coefficients,
        ridge=float(ridge),
        fitted_count=len(design),
        fitted_sequence_count=len(sequences),
    )


def predict_calibrated_ttc(
    calibration: TtcCalibration, sample: PublicTtcSample
) -> float | None:
    features = _calibration_features(calibration.transform, sample)
    if features is None:
        return None
    value = sum(weight * feature for weight, feature in zip(calibration.coefficients, features, strict=True))
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def evaluate_ttc_predictions(
    samples: Sequence[PublicTtcSample], predictions: Sequence[float | None]
) -> dict[str, Any]:
    if len(samples) != len(predictions):
        raise ValueError("samples and predictions must have identical lengths")
    finite: list[tuple[PublicTtcSample, float]] = []
    for sample, prediction in zip(samples, predictions, strict=True):
        if prediction is None:
            continue
        value = float(prediction)
        if not math.isfinite(value) or value <= 0:
            continue
        finite.append((sample, value))
    errors = [value - sample.oracle_ttc_seconds for sample, value in finite]
    count = len(finite)
    total = len(samples)
    mae = None if not errors else sum(abs(error) for error in errors) / count
    rmse = None if not errors else math.sqrt(sum(error * error for error in errors) / count)
    per_sequence: dict[str, dict[str, float | int | None]] = {}
    for sequence_id in sorted({sample.sequence_id for sample in samples}):
        indices = [index for index, sample in enumerate(samples) if sample.sequence_id == sequence_id]
        subset_samples = [samples[index] for index in indices]
        subset_predictions = [predictions[index] for index in indices]
        subset_finite = [
            (sample, float(prediction))
            for sample, prediction in zip(subset_samples, subset_predictions, strict=True)
            if prediction is not None and math.isfinite(float(prediction)) and float(prediction) > 0
        ]
        subset_errors = [prediction - sample.oracle_ttc_seconds for sample, prediction in subset_finite]
        per_sequence[sequence_id] = {
            "count": len(subset_samples),
            "finite_count": len(subset_finite),
            "coverage": len(subset_finite) / len(subset_samples) if subset_samples else 0.0,
            "mae_seconds": (
                sum(abs(error) for error in subset_errors) / len(subset_errors)
                if subset_errors
                else None
            ),
            "rmse_seconds": (
                math.sqrt(sum(error * error for error in subset_errors) / len(subset_errors))
                if subset_errors
                else None
            ),
        }
    return {
        "count": total,
        "finite_count": count,
        "coverage": count / total if total else 0.0,
        "mae_seconds": mae,
        "rmse_seconds": rmse,
        "bias_seconds": sum(errors) / count if errors else None,
        "per_sequence": per_sequence,
    }


def _calibration_features(
    transform: str, sample: PublicTtcSample
) -> tuple[float, ...] | None:
    rate = sample.angular_expansion_rate
    if rate is None or not math.isfinite(rate) or rate <= 1e-9:
        return None
    inverse_rate = 1.0 / rate
    if not math.isfinite(inverse_rate):
        return None
    if transform == "inverse_rate_linear":
        return (inverse_rate, 1.0)
    if transform == "inverse_rate_zero_intercept":
        return (inverse_rate,)
    if transform == "log_inverse_rate_linear":
        return (math.log1p(inverse_rate), 1.0)
    raise ValueError(f"unsupported calibration transform: {transform}")


def _ridge_least_squares(
    design: Sequence[Sequence[float]], targets: Sequence[float], ridge: float
) -> tuple[float, ...]:
    width = len(design[0])
    if any(len(row) != width for row in design):
        raise ValueError("calibration design rows must have identical width")
    matrix = [
        [
            sum(row[left] * row[right] for row in design)
            + (ridge if left == right and right < width - 1 else 0.0)
            for right in range(width)
        ]
        for left in range(width)
    ]
    vector = [
        sum(row[column] * target for row, target in zip(design, targets, strict=True))
        for column in range(width)
    ]
    return tuple(_solve_linear_system(matrix, vector))


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [vector[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) <= 1e-15:
            raise ValueError("calibration design is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column], strict=True)
            ]
    return [augmented[row][-1] for row in range(size)]


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _sequence_ids(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    result = tuple(str(item) for item in value)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate sequence IDs")
    return result


def _finite_float(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _bounded_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")
    return number


__all__ = [
    "PublicTtcProtocol",
    "PublicTtcSample",
    "TtcCalibration",
    "build_oracle_samples",
    "evaluate_ttc_predictions",
    "fit_calibration",
    "load_public_ttc_protocol",
    "parse_kitti_tracking_label_line",
    "predict_calibrated_ttc",
]
