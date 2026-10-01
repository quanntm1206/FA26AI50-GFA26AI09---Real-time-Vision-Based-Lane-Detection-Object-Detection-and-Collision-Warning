from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from adas_baselines.lane.intrusion import VehicleProfile
from adas_baselines.lane.position import estimate_lane_position


class EgoPathAnalysisError(ValueError):
    """Raised when QU-09 inputs violate the frozen validation protocol."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def parse_culane_prediction_text(text: str) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Parse the official CULane line format without changing its coordinates."""

    lanes: list[tuple[tuple[float, float], ...]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) % 2:
            raise EgoPathAnalysisError(
                f"prediction line {line_number} must contain an even number of coordinates"
            )
        if len(tokens) < 4:
            raise EgoPathAnalysisError(
                f"prediction line {line_number} must contain at least two points"
            )
        try:
            numbers = [float(token) for token in tokens]
        except ValueError as exc:
            raise EgoPathAnalysisError(
                f"prediction line {line_number} contains a non-numeric coordinate"
            ) from exc
        if not all(math.isfinite(value) for value in numbers):
            raise EgoPathAnalysisError(
                f"prediction line {line_number} contains a non-finite coordinate"
            )
        lanes.append(tuple(zip(numbers[0::2], numbers[1::2], strict=True)))
    return tuple(lanes)


def _x_at_y(points: Sequence[tuple[float, float]], target_y: float) -> float | None:
    ordered = sorted(points, key=lambda point: point[1])
    for x, y in ordered:
        if math.isclose(y, target_y, abs_tol=1e-9):
            return x
    for first, second in zip(ordered, ordered[1:]):
        x1, y1 = first
        x2, y2 = second
        if y1 <= target_y <= y2 and not math.isclose(y1, y2, abs_tol=1e-9):
            ratio = (target_y - y1) / (y2 - y1)
            return x1 + ratio * (x2 - x1)
    return None


def _select_ego_boundaries(
    lanes: Sequence[Sequence[tuple[float, float]]],
    *,
    image_width: int,
    reference_y: float,
) -> tuple[float | None, float | None]:
    center_x = image_width / 2.0
    reference_x = [
        value
        for lane in lanes
        if (value := _x_at_y(lane, reference_y)) is not None
    ]
    left = max((x for x in reference_x if x < center_x), default=None)
    right = min((x for x in reference_x if x > center_x), default=None)
    return left, right


def _prediction_path(predictions_root: Path, image_path: str) -> Path:
    relative = Path(image_path.strip().lstrip("/\\"))
    return predictions_root / relative.with_suffix(".lines.txt")


def _frame_number(image_path: str) -> int | None:
    try:
        return int(Path(image_path).stem)
    except ValueError:
        return None


def analyze_culane_validation_predictions(
    *,
    image_list_path: Path | str,
    predictions_root: Path | str,
    image_width: int,
    image_height: int,
    reference_y_ratio: float = 0.95,
    expected_count: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Measure image-space ego-boundary behavior on frozen CULane predictions."""

    image_list_path = Path(image_list_path)
    predictions_root = Path(predictions_root)
    if image_width <= 0 or image_height <= 0:
        raise EgoPathAnalysisError("image dimensions must be positive")
    if not 0.0 < reference_y_ratio < 1.0:
        raise EgoPathAnalysisError("reference_y_ratio must be between zero and one")
    if not image_list_path.is_file():
        raise EgoPathAnalysisError(f"image list does not exist: {image_list_path}")
    if not predictions_root.is_dir():
        raise EgoPathAnalysisError(f"predictions root does not exist: {predictions_root}")

    image_paths = [
        line.strip().split()[0]
        for line in image_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if expected_count is None:
        expected_count = len(image_paths)
    if expected_count < 0:
        raise EgoPathAnalysisError("expected_count must be non-negative")

    reference_y = (image_height - 1) * reference_y_ratio
    records: list[dict[str, Any]] = []
    prediction_files_parsed = 0
    out_of_bounds_points = 0
    total_points = 0

    for index, image_path in enumerate(image_paths):
        prediction_path = _prediction_path(predictions_root, image_path)
        sequence_id = Path(image_path).parent.as_posix()
        record: dict[str, Any] = {
            "index": index,
            "image_path": image_path,
            "sequence_id": sequence_id,
            "frame_number": _frame_number(image_path),
            "prediction_path": str(prediction_path),
            "prediction_sha256": None,
            "lane_count": 0,
            "left_x_px": None,
            "right_x_px": None,
            "availability": "NO_BOUNDARY",
            "downstream_state": "UNKNOWN",
            "reason_codes": [],
            "frame_gap": None,
            "left_delta_px": None,
            "right_delta_px": None,
        }
        if not prediction_path.is_file():
            record["reason_codes"] = ["PREDICTION_FILE_MISSING"]
            records.append(record)
            continue
        record["prediction_sha256"] = _sha256(prediction_path)
        try:
            lanes = parse_culane_prediction_text(prediction_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, EgoPathAnalysisError):
            record["reason_codes"] = ["PREDICTION_PARSE_ERROR"]
            records.append(record)
            continue
        prediction_files_parsed += 1
        record["lane_count"] = len(lanes)
        for lane in lanes:
            for x, y in lane:
                total_points += 1
                if x < 0.0 or x >= image_width or y < 0.0 or y >= image_height:
                    out_of_bounds_points += 1
        left_x, right_x = _select_ego_boundaries(
            lanes,
            image_width=image_width,
            reference_y=reference_y,
        )
        record["left_x_px"] = left_x
        record["right_x_px"] = right_x
        reasons: list[str] = []
        if left_x is None:
            reasons.append("LEFT_BOUNDARY_UNAVAILABLE")
        if right_x is None:
            reasons.append("RIGHT_BOUNDARY_UNAVAILABLE")
        if left_x is None and right_x is None:
            reasons.append("LANE_BOUNDARIES_UNAVAILABLE")
        available_count = int(left_x is not None) + int(right_x is not None)
        record["availability"] = (
            "BOTH_BOUNDARIES" if available_count == 2 else
            "ONE_BOUNDARY" if available_count == 1 else
            "NO_BOUNDARY"
        )
        record["downstream_state"] = "VALID" if available_count else "UNKNOWN"
        record["reason_codes"] = reasons
        records.append(record)

    adjacent_pairs = 0
    left_available_in_both = 0
    right_available_in_both = 0
    both_boundaries_available_in_both = 0
    downstream_valid_in_both = 0
    unknown_in_either = 0
    left_jitter: list[float] = []
    right_jitter: list[float] = []
    previous_by_sequence: dict[str, dict[str, Any]] = {}
    for record in records:
        previous = previous_by_sequence.get(record["sequence_id"])
        if previous is not None:
            adjacent_pairs += 1
            previous_frame = previous["frame_number"]
            current_frame = record["frame_number"]
            if previous_frame is not None and current_frame is not None:
                record["frame_gap"] = current_frame - previous_frame
            if previous["left_x_px"] is not None and record["left_x_px"] is not None:
                left_available_in_both += 1
                delta = abs(record["left_x_px"] - previous["left_x_px"])
                record["left_delta_px"] = delta
                left_jitter.append(delta)
            if previous["right_x_px"] is not None and record["right_x_px"] is not None:
                right_available_in_both += 1
                delta = abs(record["right_x_px"] - previous["right_x_px"])
                record["right_delta_px"] = delta
                right_jitter.append(delta)
            if previous["availability"] == "BOTH_BOUNDARIES" and record["availability"] == "BOTH_BOUNDARIES":
                both_boundaries_available_in_both += 1
            if previous["downstream_state"] == "VALID" and record["downstream_state"] == "VALID":
                downstream_valid_in_both += 1
            if previous["downstream_state"] == "UNKNOWN" or record["downstream_state"] == "UNKNOWN":
                unknown_in_either += 1
        previous_by_sequence[record["sequence_id"]] = record

    both_count = sum(record["availability"] == "BOTH_BOUNDARIES" for record in records)
    one_count = sum(record["availability"] == "ONE_BOUNDARY" for record in records)
    none_count = sum(record["availability"] == "NO_BOUNDARY" for record in records)
    valid_count = sum(record["downstream_state"] == "VALID" for record in records)
    unknown_count = len(records) - valid_count
    reason_counts = Counter(
        reason
        for record in records
        for reason in record["reason_codes"]
    )
    summary = {
        "claim_scope": "structural_downstream_proxy",
        "metric_accuracy_claimed": False,
        "split": "validation",
        "test_used_for_analysis": False,
        "image_width": image_width,
        "image_height": image_height,
        "reference_y_ratio": reference_y_ratio,
        "reference_y_px": reference_y,
        "image_list_count": len(image_paths),
        "image_list_sha256": _sha256(image_list_path),
        "coverage": {
            "expected": expected_count,
            "observed": prediction_files_parsed,
            "rate": _rate(prediction_files_parsed, expected_count),
        },
        "availability": {
            "both_count": both_count,
            "both_rate": _rate(both_count, len(records)),
            "one_count": one_count,
            "one_rate": _rate(one_count, len(records)),
            "none_count": none_count,
            "none_rate": _rate(none_count, len(records)),
        },
        "downstream": {
            "valid_count": valid_count,
            "valid_rate": _rate(valid_count, len(records)),
            "unknown_count": unknown_count,
            "unknown_rate": _rate(unknown_count, len(records)),
        },
        "continuity": {
            "adjacent_pairs": adjacent_pairs,
            "left_available_in_both_count": left_available_in_both,
            "left_available_in_both_rate": _rate(left_available_in_both, adjacent_pairs),
            "right_available_in_both_count": right_available_in_both,
            "right_available_in_both_rate": _rate(right_available_in_both, adjacent_pairs),
            "both_boundaries_available_in_both_count": both_boundaries_available_in_both,
            "both_boundaries_available_in_both_rate": _rate(
                both_boundaries_available_in_both, adjacent_pairs
            ),
            "downstream_valid_in_both_count": downstream_valid_in_both,
            "downstream_valid_in_both_rate": _rate(downstream_valid_in_both, adjacent_pairs),
            "unknown_in_either_count": unknown_in_either,
            "unknown_in_either_rate": _rate(unknown_in_either, adjacent_pairs),
        },
        "jitter_px": {
            "left": _distribution(left_jitter),
            "right": _distribution(right_jitter),
        },
        "jitter_normalized_width": {
            "left": _distribution([value / image_width for value in left_jitter]),
            "right": _distribution([value / image_width for value in right_jitter]),
        },
        "coordinate_restoration": {
            "coordinate_space": "original_culane_image_pixels",
            "total_points": total_points,
            "out_of_bounds_points": out_of_bounds_points,
            "in_bounds_rate": _rate(total_points - out_of_bounds_points, total_points),
        },
        "reason_code_counts": dict(sorted(reason_counts.items())),
    }
    return records, summary


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_frame_csv(path: Path, records: Iterable[dict[str, Any]]) -> None:
    rows = list(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["index", "image_path"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in rows:
            row = dict(record)
            row["reason_codes"] = "|".join(record["reason_codes"])
            writer.writerow(row)


def _verify_file_hash(path_value: str, expected_sha256: str, label: str) -> Path:
    path = Path(path_value)
    if not path.is_file():
        raise EgoPathAnalysisError(f"{label} does not exist: {path}")
    actual = _sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise EgoPathAnalysisError(
            f"{label} hash mismatch: expected {expected_sha256}, observed {actual}"
        )
    return path


def _calibration_fail_closed_fixture() -> dict[str, Any]:
    vehicle = VehicleProfile(
        vehicle_profile_id="qu09-contract-fixture",
        vehicle_width_m=1.8,
        vehicle_length_m=4.4,
        camera_lateral_offset_m=0.0,
        front_axle_offset_m=1.2,
        ego_footprint_polygon_m=((2.2, 0.9), (2.2, -0.9), (-2.2, -0.9), (-2.2, 0.9)),
    )
    estimate = estimate_lane_position(
        left_boundary_ground_points_m=((0.0, 1.75, 0.0), (10.0, 1.75, 0.0)),
        right_boundary_ground_points_m=((0.0, -1.75, 0.0), (10.0, -1.75, 0.0)),
        vehicle_profile=vehicle,
        calibration_valid=False,
        road_plane_confidence=1.0,
        uncertainty_m=0.01,
        lateral_velocity_mps=0.0,
        timestamp_ns=1,
    )
    return {
        "fixture_type": "synthetic_contract_check",
        "calibration_valid": False,
        "state": estimate.state,
        "reason_codes": list(estimate.reason_codes),
        "metric_fields_are_null": all(
            value is None
            for value in (
                estimate.lane_width_m,
                estimate.center_offset_m,
                estimate.left_clearance_m,
                estimate.right_clearance_m,
                estimate.correction_to_center_m,
            )
        ),
    }


def write_qu09_report(
    *,
    comparison_path: Path | str,
    output_root: Path | str,
    model_ids: Sequence[str] = ("clrnet-r18", "laneatt-r18"),
    image_width: int = 1640,
    image_height: int = 590,
    reference_y_ratio: float = 0.95,
    expected_count: int = 9675,
    required_seeds: Sequence[int] | None = None,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write QU-09 evidence from validation predictions referenced by Review 1."""

    comparison_path = Path(comparison_path)
    output_root = Path(output_root)
    if not comparison_path.is_file():
        raise EgoPathAnalysisError(f"comparison file does not exist: {comparison_path}")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if comparison.get("selection_split") != "validation" or comparison.get("test_used_for_selection") is not False:
        raise EgoPathAnalysisError("QU-09 is validation-only; test evidence cannot be analyzed")
    confirmation_runs = comparison.get("confirmation_runs")
    if not isinstance(confirmation_runs, list):
        raise EgoPathAnalysisError("comparison confirmation_runs must be an array")

    selected = [run for run in confirmation_runs if run.get("model_id") in set(model_ids)]
    if not selected:
        raise EgoPathAnalysisError("no requested confirmation runs were found")
    selected.sort(key=lambda run: (str(run.get("model_id")), int(run.get("seed", -1))))

    run_reports: list[dict[str, Any]] = []
    for run in selected:
        if run.get("split") != "validation" or run.get("selection_split") != "validation":
            raise EgoPathAnalysisError(f"run {run.get('run_id')} is not validation evidence")
        if run.get("test_used_for_selection") is not False or run.get("evidence_pass") is not True:
            raise EgoPathAnalysisError(f"run {run.get('run_id')} is not frozen validation evidence")
        run_id = str(run["run_id"])
        checkpoint = _verify_file_hash(
            str(run["checkpoint"]), str(run["checkpoint_sha256"]), f"{run_id} checkpoint"
        )
        config = _verify_file_hash(
            str(run["config"]), str(run["config_sha256"]), f"{run_id} config"
        )
        evaluator_output = Path(str(run["raw_evaluator_output"]))
        if not evaluator_output.is_file():
            raise EgoPathAnalysisError(f"{run_id} evaluator output does not exist: {evaluator_output}")
        validation_root = evaluator_output.parent.parent
        image_list = validation_root / "val_images.txt"
        predictions_root = validation_root / "predictions"
        records, summary = analyze_culane_validation_predictions(
            image_list_path=image_list,
            predictions_root=predictions_root,
            image_width=image_width,
            image_height=image_height,
            reference_y_ratio=reference_y_ratio,
            expected_count=expected_count,
        )
        run_output = output_root / "runs" / run_id
        _write_frame_csv(run_output / "ego_path_frames.csv", records)
        _write_json(run_output / "ego_path_summary.json", summary)
        run_reports.append(
            {
                "run_id": run_id,
                "model_id": run["model_id"],
                "display_name": run.get("display_name"),
                "seed": run["seed"],
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": run["checkpoint_sha256"],
                "config": str(config),
                "config_sha256": run["config_sha256"],
                "code_revision": run.get("code_revision"),
                "validation_root": str(validation_root),
                "raw_evaluator_output": str(evaluator_output),
                "raw_evaluator_sha256": _sha256(evaluator_output),
                "summary": summary,
                "artifacts": {
                    "frame_csv": str(run_output / "ego_path_frames.csv"),
                    "summary_json": str(run_output / "ego_path_summary.json"),
                },
            }
        )

    required_seed_set = set(required_seeds or ())
    model_seed_checks = {
        model_id: sorted(
            int(report["seed"])
            for report in run_reports
            if report["model_id"] == model_id
        )
        for model_id in model_ids
    }
    coverage_complete = all(
        report["summary"]["coverage"]["observed"] == expected_count
        and report["summary"]["image_list_count"] == expected_count
        for report in run_reports
    )
    models_present = all(model_seed_checks.get(model_id) for model_id in model_ids)
    seeds_complete = not required_seed_set or all(
        set(model_seed_checks.get(model_id, ())) == required_seed_set
        for model_id in model_ids
    )
    calibration_fixture = _calibration_fail_closed_fixture()
    completion_checks = {
        "validation_only": True,
        "models_present": models_present,
        "required_seeds_present": seeds_complete,
        "full_prediction_coverage": coverage_complete,
        "invalid_calibration_fails_closed": (
            calibration_fixture["state"] == "UNKNOWN"
            and calibration_fixture["reason_codes"] == ["CALIBRATION_UNAVAILABLE"]
            and calibration_fixture["metric_fields_are_null"]
        ),
    }
    report = {
        "schema": "qu09-ego-path-validation-v1",
        "status": "complete" if all(completion_checks.values()) else "incomplete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "structural_downstream_proxy",
        "metric_accuracy_claimed": False,
        "selection_split": "validation",
        "test_used_for_analysis": False,
        "command": list(command or ()),
        "comparison_path": str(comparison_path),
        "comparison_sha256": _sha256(comparison_path),
        "protocol": {
            "image_width": image_width,
            "image_height": image_height,
            "coordinate_space": "original_culane_image_pixels",
            "reference_y_ratio": reference_y_ratio,
            "expected_count_per_run": expected_count,
            "ego_boundary_rule": "nearest lane on each side of image center at reference_y",
            "continuity_rule": "adjacent validation samples within the same source sequence",
            "jitter_rule": "absolute reference-x delta where the same side is available in both samples",
            "one_boundary_policy": "VALID partial downstream geometry; center and lane-width metrics unavailable",
            "no_boundary_policy": "UNKNOWN",
        },
        "completion_checks": completion_checks,
        "model_seeds": model_seed_checks,
        "calibration_fail_closed_fixture": calibration_fixture,
        "runs": run_reports,
    }
    _write_json(output_root / "qu09_ego_path_report.json", report)

    aggregate_fields = [
        "model_id", "run_id", "seed", "coverage_rate", "both_rate", "one_rate", "none_rate",
        "valid_rate", "unknown_rate", "left_continuity_rate", "right_continuity_rate",
        "left_jitter_p50_px", "left_jitter_p95_px", "right_jitter_p50_px", "right_jitter_p95_px",
    ]
    with (output_root / "qu09_ego_path_runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate_fields)
        writer.writeheader()
        for item in run_reports:
            summary = item["summary"]
            writer.writerow(
                {
                    "model_id": item["model_id"],
                    "run_id": item["run_id"],
                    "seed": item["seed"],
                    "coverage_rate": summary["coverage"]["rate"],
                    "both_rate": summary["availability"]["both_rate"],
                    "one_rate": summary["availability"]["one_rate"],
                    "none_rate": summary["availability"]["none_rate"],
                    "valid_rate": summary["downstream"]["valid_rate"],
                    "unknown_rate": summary["downstream"]["unknown_rate"],
                    "left_continuity_rate": summary["continuity"]["left_available_in_both_rate"],
                    "right_continuity_rate": summary["continuity"]["right_available_in_both_rate"],
                    "left_jitter_p50_px": summary["jitter_px"]["left"]["p50"],
                    "left_jitter_p95_px": summary["jitter_px"]["left"]["p95"],
                    "right_jitter_p50_px": summary["jitter_px"]["right"]["p50"],
                    "right_jitter_p95_px": summary["jitter_px"]["right"]["p95"],
                }
            )
    return report


__all__ = [
    "EgoPathAnalysisError",
    "analyze_culane_validation_predictions",
    "parse_culane_prediction_text",
    "write_qu09_report",
]
