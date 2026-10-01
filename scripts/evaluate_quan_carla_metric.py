"""Evaluate frozen CARLA raw captures; never tune on this evaluation split.

Run in the existing WSL lane environment. Oracle uses projected OpenDRIVE
geometry; predicted modes use frozen ONNX exports and official decoders.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.intrusion import CameraProfile, LaneIntrusionError, VehicleProfile, project_image_points_to_ground
from adas_baselines.lane.position import LanePositionError, estimate_lane_position


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def windows_to_wsl(path: str) -> Path:
    if len(path) >= 3 and path[1:3] == ":\\":
        return Path("/mnt") / path[0].lower() / path[3:].replace("\\", "/")
    return Path(path)


def project_world_to_pixel(world: Sequence[float], inverse: Sequence[Sequence[float]],
                           fx: float, fy: float, cx: float, cy: float) -> tuple[float, float] | None:
    vector = (*world, 1.0)
    forward, right, up = (sum(inverse[i][j] * vector[j] for j in range(4)) for i in range(3))
    if forward <= 1e-6:
        return None
    return cx + fx * right / forward, cy - fy * up / forward


def ground_from_pixels(pixels: Sequence[Sequence[float]], profile: CameraProfile,
                       *, in_image_only: bool, max_x_m: float) -> list[tuple[float, float, float]]:
    output = []
    for point in pixels:
        u, v = float(point[0]), float(point[1])
        if not math.isfinite(u) or not math.isfinite(v):
            continue
        if in_image_only and not (0 <= u < profile.image_width and 0 <= v < profile.image_height):
            continue
        try:
            ground = project_image_points_to_ground(((u, v),), profile)[0]
        except LaneIntrusionError:
            continue
        if 0 <= ground[0] <= max_x_m:
            output.append(ground)
    return output


def choose_ego_boundaries(lanes: Sequence[Sequence[Sequence[float]]], profile: CameraProfile,
                          min_width_m: float, max_width_m: float, max_x_m: float
                          ) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Choose adjacent ground-space lanes near ego; never inspect GT side labels."""
    candidates = []
    for lane in lanes:
        ground = ground_from_pixels(lane, profile, in_image_only=True, max_x_m=max_x_m)
        near = [point[1] for point in ground if 2 <= point[0] <= 15]
        if len(ground) >= 2 and near:
            candidates.append((statistics.median(near), ground))
    pairs = []
    for i, (y_a, a) in enumerate(candidates):
        for y_b, b in candidates[i + 1:]:
            width = abs(y_a - y_b)
            if min_width_m <= width <= max_width_m:
                left, right = (a, b) if y_a > y_b else (b, a)
                # Prefer a corridor containing ego, but allow legitimate crossings.
                midpoint = (y_a + y_b) / 2
                pairs.append((abs(midpoint), abs(width - 3.5), left, right))
    if pairs:
        _, _, left, right = min(pairs, key=lambda item: item[:2])
        return left, right
    if not candidates:
        return [], []
    y, ground = min(candidates, key=lambda item: abs(item[0]))
    return (ground, []) if y >= 0 else ([], ground)


def vehicle_profile(record: dict[str, Any]) -> VehicleProfile:
    bbox = record["vehicle_bbox"]
    return VehicleProfile(
        "carla-audi-a2-frozen", 2 * bbox["extent"][1], 2 * bbox["extent"][0],
        0.0, bbox["extent"][0], tuple(tuple(point) for point in record["ego_footprint_vehicle_m"]),
    )


def estimate(record: dict[str, Any], left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
             ) -> dict[str, Any]:
    velocity = 0.4 if record["side"] == "left" else -0.4
    result = estimate_lane_position(
        left_boundary_ground_points_m=left, right_boundary_ground_points_m=right,
        vehicle_profile=vehicle_profile(record), calibration_valid=True, road_plane_confidence=1.0,
        uncertainty_m=None, lateral_velocity_mps=velocity,
        timestamp_ns=round(record["timestamp_seconds"] * 1e9),
    )
    return result.to_dict()


def signed_intrusion(estimate_dict: dict[str, Any], side: str) -> float | None:
    clearance = estimate_dict.get(f"{side}_clearance_m")
    return -clearance if clearance is not None else None


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    return sorted(values)[math.ceil(fraction * len(values)) - 1] if values else None


def metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    errors = []
    correction_errors = []
    tlc_errors = []
    direction = []
    tp = fp = fn = unknown_positive_fn = 0
    unknown = invalid = 0
    for row in rows:
        truth, pred = row["ground_truth"], row["estimate"]
        t = signed_intrusion(truth, row["side"])
        p = signed_intrusion(pred, row["side"])
        if t is None:
            invalid += 1
            continue
        if p is None:
            unknown += 1
            if t >= 0.05:
                fn += 1
                unknown_positive_fn += 1
            continue
        errors.append(p - t)
        actual_cross = t >= 0.05
        predicted_cross = p >= 0.05
        tp += actual_cross and predicted_cross
        fp += not actual_cross and predicted_cross
        fn += actual_cross and not predicted_cross
        if truth.get("correction_to_center_m") is not None and pred.get("correction_to_center_m") is not None:
            tc = truth["correction_to_center_m"]
            pc = pred["correction_to_center_m"]
            correction_errors.append(abs(pc - tc))
            if abs(tc) >= 0.05:
                direction.append((pc > 0) == (tc > 0))
        if truth.get("time_to_lane_crossing_s") is not None and pred.get("time_to_lane_crossing_s") is not None:
            tlc_errors.append(abs(pred["time_to_lane_crossing_s"] - truth["time_to_lane_crossing_s"]))
    absolute = [abs(error) for error in errors]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {
        "samples": len(rows), "valid_intrusion": len(errors), "unknown": unknown, "invalid_ground_truth": invalid,
        "unknown_rate": unknown / len(rows) if rows else None,
        "intrusion_mae_m": statistics.mean(absolute) if absolute else None,
        "intrusion_rmse_m": math.sqrt(statistics.mean([value * value for value in errors])) if errors else None,
        "intrusion_p95_abs_m": _percentile(absolute, 0.95),
        "crossing_tp": tp, "crossing_fp": fp, "crossing_fn": fn,
        "crossing_unknown_positive_fn": unknown_positive_fn,
        "crossing_f1_policy": "coverage_adjusted; abstained true crossings count as false negatives",
        "crossing_precision": precision, "crossing_recall": recall, "crossing_f1": f1,
        "center_correction_mae_m": statistics.mean(correction_errors) if correction_errors else None,
        "correction_direction_accuracy": statistics.mean(direction) if direction else None,
        "tlc_mae_s": statistics.mean(tlc_errors) if tlc_errors else None,
        "conditional_metric_scope": "valid_predictions_only; unknown rate always reported separately",
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort
    from scripts.export_quan_lane_onnx import _load_clrnet, _load_laneatt, _preprocess_image

    run_root = args.run_root.resolve()
    manifest = load(run_root / "manifest.json")
    scenario = load(run_root / "manifests/scenarios.json")
    evaluator_cfg = load(run_root / "config/evaluator.json")
    camera_cfg = load(run_root / "config/camera.json")
    if sha256(run_root / "manifests/scenarios.json") != manifest["scenario_manifest_sha256"]:
        raise RuntimeError("scenario manifest hash changed")
    if sha256(run_root / "config/camera.json") != manifest["calibration_hash"]:
        raise RuntimeError("camera profile hash changed")
    if evaluator_cfg["test_tuning_allowed"] is not False:
        raise RuntimeError("evaluation config allows test tuning")
    profile = CameraProfile(
        "carla-front-frozen", camera_cfg["image_width"], camera_cfg["image_height"],
        camera_cfg["fx_px"], camera_cfg["fy_px"], camera_cfg["cx_px"], camera_cfg["cy_px"],
        tuple(camera_cfg["distortion"]), camera_cfg["mount_z_m"],
        -camera_cfg["mount_pitch_deg_carla"], camera_cfg["mount_yaw_deg"], camera_cfg["mount_roll_deg"],
        camera_cfg["mount_x_m"], "CARLA_frozen_camera_transform", 0.0,
    )
    model_name = {"clrnet": "clrnet-r18", "laneatt": "laneatt-r18"}.get(args.mode)
    session = decode = metadata = None
    export_report = None
    if model_name:
        selected = manifest["models"][model_name]
        onnx_path = windows_to_wsl(selected["onnx"])
        if sha256(onnx_path) != selected["onnx_sha256"]:
            raise RuntimeError(f"frozen ONNX hash mismatch: {model_name}")
        deployment = load(args.deployment_manifest)
        role = selected["role"]
        export_report = load(windows_to_wsl(deployment["roles"][role]["export_report"]))
        checkpoint = Path(export_report["checkpoint"])
        config = Path(export_report["config"])
        if sha256(checkpoint) != selected["checkpoint_sha256"] or sha256(config) != selected["config_sha256"]:
            raise RuntimeError(f"frozen source model/config hash mismatch: {model_name}")
        if args.mode == "clrnet":
            model, _, _, decode, metadata = _load_clrnet(ROOT, args.data_root, checkpoint, config)
        else:
            model, _, _, decode, metadata = _load_laneatt(ROOT, checkpoint, config)
        del model
        if args.provider not in ort.get_available_providers():
            raise RuntimeError(f"requested ONNX provider unavailable: {args.provider}")
        session = ort.InferenceSession(str(onnx_path), providers=[args.provider, "CPUExecutionProvider"])
        if session.get_providers()[0] != args.provider:
            raise RuntimeError("ONNX runtime provider silently fell back")
    records = sorted((run_root / "ground_truth/records").glob("*.json"))
    if len(records) != scenario["sample_count_expected"]:
        raise RuntimeError(f"raw capture coverage {len(records)}/{scenario['sample_count_expected']}")
    output_root = run_root / "predictions" / args.mode
    rows = []
    timing = []
    for index, path in enumerate(records, 1):
        record = load(path)
        sample_id = record["sample_id"]
        output_path = output_root / f"{sample_id}.json"
        if output_path.exists():
            row = load(output_path)
        else:
            left_true = [(p[0], -p[1], p[2]) for p in record["left_boundary_vehicle_points_m"]]
            right_true = [(p[0], -p[1], p[2]) for p in record["right_boundary_vehicle_points_m"]]
            ground_truth = estimate(record, left_true, right_true)
            started = time.perf_counter()
            if args.mode == "oracle":
                inverse = record["camera_inverse_matrix"]
                def project(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
                    return [pixel for point in points if (pixel := project_world_to_pixel(
                        point, inverse, profile.fx, profile.fy, profile.cx, profile.cy)) is not None]
                pixel_lanes = [project(record["left_boundary_world_points_m"]),
                               project(record["right_boundary_world_points_m"])]
                left = ground_from_pixels(pixel_lanes[0], profile, in_image_only=False,
                                          max_x_m=evaluator_cfg["max_ground_x_m"])
                right = ground_from_pixels(pixel_lanes[1], profile, in_image_only=False,
                                           max_x_m=evaluator_cfg["max_ground_x_m"])
            else:
                image_path = run_root / "ground_truth/images" / f"{sample_id}.png"
                if sha256(image_path) != record["image_sha256"]:
                    raise RuntimeError(f"captured image hash mismatch: {sample_id}")
                tensor = _preprocess_image(args.mode, image_path, metadata)
                outputs = session.run(None, {session.get_inputs()[0].name: tensor})
                pixel_lanes = decode(outputs)
                left, right = choose_ego_boundaries(pixel_lanes, profile,
                    evaluator_cfg["min_pair_width_m"], evaluator_cfg["max_pair_width_m"],
                    evaluator_cfg["max_ground_x_m"])
            try:
                prediction = estimate(record, left, right)
            except (LanePositionError, LaneIntrusionError) as error:
                prediction = estimate(record, [], [])
                prediction["reason_codes"] = [*prediction["reason_codes"], "INVALID_GEOMETRY"]
                prediction["diagnostic_error"] = type(error).__name__ + ": " + str(error)
            elapsed_ms = (time.perf_counter() - started) * 1000
            row = {"sample_id": sample_id, "mode": args.mode, "scenario": record["scenario"],
                   "side": record["side"], "target_offset_cm": record["target_offset_cm"],
                   "actual_frame_offset_cm": record["actual_frame_offset_cm"],
                   "episode": record["episode"], "frame_index": record["frame_index"],
                   "image_sha256": record["image_sha256"], "ground_truth": ground_truth,
                   "estimate": prediction, "pixel_lanes": [
                       [[float(p[0]), float(p[1])] for p in lane] for lane in pixel_lanes],
                   "left_ground_points_m": left, "right_ground_points_m": right,
                   "timing_ms": elapsed_ms, "reason_codes": prediction.get("reason_codes", [])}
            save_new(output_path, row)
        rows.append(row)
        timing.append(row["timing_ms"])
        if index % 100 == 0 or index == len(records):
            print(f"{args.mode}: {index}/{len(records)}", flush=True)
    groups = defaultdict(list)
    for row in rows:
        groups["overall"].append(row)
        groups["scenario:" + row["scenario"]].append(row)
        groups["side:" + row["side"]].append(row)
        groups["offset_magnitude_cm:" + str(abs(row["target_offset_cm"]))].append(row)
    result = {"mode": args.mode, "status": "evaluated", "sample_count": len(rows),
              "scenario_manifest_sha256": manifest["scenario_manifest_sha256"],
              "evaluator_config_sha256": sha256(run_root / "config/evaluator.json"),
              "metrics": {name: metrics(group) for name, group in sorted(groups.items())},
              "timing_ms": {"median": statistics.median(timing), "p95": _percentile(timing, 0.95)},
              "provider": session.get_providers()[0] if session is not None else None,
              "model_hash": manifest["models"][model_name]["onnx_sha256"] if model_name else None,
              "claim_scope": "CARLA simulator quantitative only; not A73 centimetre accuracy"}
    save_new(run_root / "metrics" / f"{args.mode}{args.metrics_suffix}.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("oracle", "clrnet", "laneatt"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/e/Đồ án/data"))
    parser.add_argument("--deployment-manifest", type=Path,
                        default=Path("/mnt/e/FA26AI71_Quan/artifacts/lane/step_b/20260928/deployment_manifest.json"))
    parser.add_argument("--provider", default="CUDAExecutionProvider")
    parser.add_argument("--metrics-suffix", default="")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"mode": args.mode, "status": result["status"], "overall": result["metrics"]["overall"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
