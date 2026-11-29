from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from adas_baselines.lane.intrusion import CameraProfile, project_image_points_to_ground


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _resolve_report_path(value: str) -> Path:
    path = Path(value)
    if path.exists():
        return path.resolve()
    match = re.fullmatch(r"/mnt/([a-zA-Z])/(.+)", value)
    if match and sys.platform == "win32":
        candidate = Path(f"{match.group(1).upper()}:/{match.group(2)}")
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(value)


def _parse_prediction(path: Path) -> list[list[tuple[float, float]]]:
    lanes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        values = [float(value) for value in line.split()]
        if not values:
            continue
        if len(values) % 2:
            raise ValueError(f"prediction line {line_number} has an odd coordinate count: {path}")
        points = list(zip(values[0::2], values[1::2], strict=True))
        if len(points) >= 2:
            lanes.append(points)
    return lanes


def _x_at_y(points: Sequence[tuple[float, float]], target_y: float) -> float | None:
    ordered = sorted(points, key=lambda point: point[1])
    for first, second in zip(ordered, ordered[1:]):
        x1, y1 = first
        x2, y2 = second
        if y1 <= target_y <= y2 and y2 != y1:
            ratio = (target_y - y1) / (y2 - y1)
            return x1 + ratio * (x2 - x1)
    return None


def _select_ego_lanes(
    lanes: Sequence[Sequence[tuple[float, float]]],
    *,
    image_width: int,
    reference_y: float,
) -> tuple[Sequence[tuple[float, float]] | None, Sequence[tuple[float, float]] | None]:
    center = image_width / 2.0
    located = [(lane, x) for lane in lanes if (x := _x_at_y(lane, reference_y)) is not None]
    left = max((item for item in located if item[1] < center), key=lambda item: item[1], default=None)
    right = min((item for item in located if item[1] > center), key=lambda item: item[1], default=None)
    return (left[0] if left else None, right[0] if right else None)


def _project_lane(
    lane: Sequence[tuple[float, float]] | None,
    profile: CameraProfile,
) -> list[list[float]]:
    if lane is None:
        return []
    below_horizon = [(x, y) for x, y in lane if y > profile.cy + 1.0]
    if len(below_horizon) < 2:
        return []
    projected = project_image_points_to_ground(below_horizon, profile)
    return [list(point) for point in sorted(projected, key=lambda point: point[0])]


def _same_sequence_records(records: Sequence[str], max_frames: int) -> list[str]:
    for start, record in enumerate(records):
        parent = Path(record.lstrip("/\\")).parent
        selected = []
        for candidate in records[start:]:
            relative = Path(candidate.lstrip("/\\"))
            if relative.parent != parent:
                break
            selected.append(candidate)
            if len(selected) == max_frames:
                return selected
    raise ValueError(f"no validation sequence contains {max_frames} records")


def _camera_profile(payload: dict[str, Any]) -> CameraProfile:
    return CameraProfile(
        camera_id=str(payload["camera_id"]),
        image_width=int(payload["image_width"]),
        image_height=int(payload["image_height"]),
        fx=float(payload["fx"]),
        fy=float(payload["fy"]),
        cx=float(payload["cx"]),
        cy=float(payload["cy"]),
        distortion_coefficients=tuple(payload.get("distortion_coefficients", [])),
        camera_height_m=float(payload["camera_height_m"]),
        camera_pitch_deg=float(payload["camera_pitch_deg"]),
        camera_yaw_deg=float(payload["camera_yaw_deg"]),
        camera_roll_deg=float(payload["camera_roll_deg"]),
        camera_offset_from_vehicle_center_m=float(payload.get("camera_offset_from_vehicle_center_m", 0.0)),
        calibration_method=str(payload["calibration_method"]),
        calibration_error=float(payload["calibration_error"]),
    )


def build_fixture(
    *,
    validation_report: Path,
    culane_root: Path,
    projection_profile: Path,
    max_frames: int,
) -> dict[str, Any]:
    if max_frames < 2:
        raise ValueError("max_frames must be at least two")
    validation = _read_json(validation_report)
    if validation.get("status") != "pass":
        raise ValueError("validation report must have status=pass")
    if validation.get("selection_split") != "validation" or validation.get("test_used_for_selection") is not False:
        raise ValueError("recorded replay source must be validation-only evidence")
    predictions_root = _resolve_report_path(str(validation["predictions_root"]))
    split_list = _resolve_report_path(str(validation["split_list"]))
    records = [line.strip().split()[0] for line in split_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = _same_sequence_records(records, max_frames)

    profile_payload = _read_json(projection_profile)
    if profile_payload.get("schema") != "quan-recorded-replay-projection-v1":
        raise ValueError("unsupported replay projection profile")
    if profile_payload.get("kind") not in {"software_fixture", "dataset_calibration", "measured_device_calibration"}:
        raise ValueError("projection profile kind is invalid")
    profile = _camera_profile(profile_payload)
    reference_y = (profile.image_height - 1) * 0.90

    frames = []
    source_frames = []
    lane_predictions = []
    for index, record in enumerate(selected):
        relative = Path(record.lstrip("/\\"))
        image_path = (culane_root / relative).resolve()
        prediction_path = (predictions_root / relative.with_suffix(".lines.txt")).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if not prediction_path.is_file():
            raise FileNotFoundError(prediction_path)
        lanes = _parse_prediction(prediction_path)
        left, right = _select_ego_lanes(lanes, image_width=profile.image_width, reference_y=reference_y)
        image_evidence = {"path": str(image_path), "sha256": _sha256(image_path)}
        prediction_evidence = {"path": str(prediction_path), "sha256": _sha256(prediction_path)}
        source_frames.append(image_evidence)
        lane_predictions.append(prediction_evidence)
        frames.append(
            {
                "frame_id": relative.with_suffix("").as_posix(),
                "timestamp_ns": index * 100_000_000,
                "timestamp_source": "synthetic_monotonic_10hz_for_replay_only",
                "calibration_valid": True,
                "road_plane_confidence": 0.75,
                "uncertainty_m": 0.05,
                "lateral_velocity_mps": None,
                "left_boundary_ground_points_m": _project_lane(left, profile),
                "right_boundary_ground_points_m": _project_lane(right, profile),
                "tracks": [],
                "source_image": image_evidence,
                "lane_prediction": prediction_evidence,
            }
        )

    return {
        "schema": "quan-step-c-replay-fixture-v1",
        "evidence_domain": "recorded_replay",
        "provenance": {
            "validation_report": {"path": str(validation_report.resolve()), "sha256": _sha256(validation_report)},
            "source_frames": source_frames,
            "lane_predictions": lane_predictions,
            "projection_profile": {
                "kind": profile_payload["kind"],
                "path": str(projection_profile.resolve()),
                "sha256": _sha256(projection_profile),
            },
            "model_id": validation.get("model_id"),
            "run_id": validation.get("run_id"),
            "onnx_sha256": validation.get("onnx_sha256"),
            "split": "validation",
            "test_used_for_selection": False,
            "claim_scope": "recorded_lane_predictions_with_software_projection_no_metric_accuracy_claim",
        },
        "vehicle_profile": {
            "vehicle_profile_id": "recorded-replay-passenger-car-fixture",
            "vehicle_width_m": 1.8,
            "vehicle_length_m": 4.4,
            "camera_lateral_offset_m": 0.0,
            "front_axle_offset_m": 1.2,
            "ego_footprint_polygon_m": [[2.2, 0.9], [2.2, -0.9], [-2.2, -0.9], [-2.2, 0.9]],
        },
        "frames": frames,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a provenance-complete Step C replay from frozen CULane validation predictions.")
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--culane-root", type=Path, required=True)
    parser.add_argument("--projection-profile", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    fixture = build_fixture(
        validation_report=args.validation_report,
        culane_root=args.culane_root,
        projection_profile=args.projection_profile,
        max_frames=args.max_frames,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "pass", "frames": len(fixture["frames"]), "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
