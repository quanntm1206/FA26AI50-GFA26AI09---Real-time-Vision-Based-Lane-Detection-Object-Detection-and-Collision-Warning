from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from adas_baselines.lane.calibration_quality import (
    CalibrationQualityError,
    assess_capture_diversity,
    describe_capture,
    split_calibration_holdout,
    summarize_reprojection_errors,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile_checksum(payload: dict[str, Any]) -> str:
    try:
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"profile payload is not canonical JSON: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


def reprojection_rmse_px(observed: np.ndarray, projected: np.ndarray) -> float:
    observed_xy = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    projected_xy = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
    if observed_xy.shape != projected_xy.shape or not observed_xy.size:
        raise ValueError("observed and projected points must have the same non-empty shape")
    squared_distance = np.sum(np.square(observed_xy - projected_xy), axis=1)
    return float(np.sqrt(np.mean(squared_distance)))


def build_profile(
    *,
    camera_id: str,
    image_width: int,
    image_height: int,
    camera_matrix: Sequence[Sequence[float]],
    distortion: Sequence[float],
    camera_height_m: float,
    camera_pitch_deg: float,
    camera_roll_deg: float,
    camera_yaw_deg: float,
    camera_offset_m: float,
    rotation_degrees: int,
    stabilization_mode: str,
    crop: tuple[int, int, int, int],
    reprojection_error_px: float,
    method: str,
) -> dict[str, Any]:
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("camera_matrix must be 3x3")
    left, top, right, bottom = crop
    payload = {
        "calibration_profile_id": f"{camera_id}-{image_width}x{image_height}-{method}",
        "camera_id": camera_id,
        "image_width": image_width,
        "image_height": image_height,
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]),
        "cy": float(matrix[1, 2]),
        "distortion_coefficients": [float(value) for value in distortion],
        "camera_height_m": float(camera_height_m),
        "camera_pitch_deg": float(camera_pitch_deg),
        "camera_roll_deg": float(camera_roll_deg),
        "camera_yaw_deg": float(camera_yaw_deg),
        "camera_offset_from_vehicle_center_m": float(camera_offset_m),
        "analysis_rotation_degrees": rotation_degrees,
        "stabilization_mode": stabilization_mode,
        "crop_left": left,
        "crop_top": top,
        "crop_right": right,
        "crop_bottom": bottom,
        "calibration_method": method,
        "reprojection_error_px": float(reprojection_error_px),
    }
    payload["checksum_sha256"] = profile_checksum(payload)
    return payload


def calibrate(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = getattr(args, "protocol", None)
    protocol = None
    protocol_sha256 = None
    if protocol_path is not None:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if protocol.get("schema") != "quan-a73-calibration-protocol-v1":
            raise ValueError("unsupported calibration protocol schema")
        protocol_sha256 = _sha256(protocol_path)
    images = sorted(path for pattern in ("*.jpg", "*.jpeg", "*.png") for path in args.images.glob(pattern))
    if not images:
        raise FileNotFoundError(f"no calibration images in {args.images}")
    object_template = np.zeros((args.rows * args.columns, 3), dtype=np.float32)
    object_template[:, :2] = np.mgrid[0 : args.columns, 0 : args.rows].T.reshape(-1, 2)
    object_template *= args.square_size_m
    valid_records = []
    image_size = None
    evidence = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            evidence.append({"path": str(image_path.resolve()), "sha256": _sha256(image_path), "detected": False, "reason": "decode_failed"})
            continue
        observed_size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = observed_size
        if observed_size != image_size:
            raise ValueError(f"mixed image sizes: {observed_size} vs {image_size}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, (args.columns, args.rows))
        image_sha256 = _sha256(image_path)
        evidence_record = {"path": str(image_path.resolve()), "sha256": image_sha256, "detected": bool(found)}
        evidence.append(evidence_record)
        if found:
            record = {
                "path": str(image_path.resolve()),
                "sha256": image_sha256,
                "object_points": object_template.copy(),
                "image_points": corners.astype(np.float32),
            }
            if protocol is not None:
                descriptor = describe_capture(
                    corners,
                    image_size=observed_size,
                    columns=args.columns,
                    rows=args.rows,
                    thresholds=protocol["capture_diversity"],
                )
                record["capture_descriptor"] = descriptor
                evidence_record["capture_descriptor"] = descriptor
            valid_records.append(record)
    if len(valid_records) < args.minimum_views:
        raise RuntimeError(f"checkerboard coverage insufficient: {len(valid_records)}/{args.minimum_views} views")
    assert image_size is not None

    diversity_report = None
    holdout_records: list[dict[str, Any]] = []
    calibration_records = valid_records
    if protocol is not None:
        diversity_report = assess_capture_diversity(
            [record["capture_descriptor"] for record in valid_records],
            protocol["capture_diversity"],
        )
        if diversity_report["status"] != "pass":
            raise RuntimeError(f"checkerboard capture diversity insufficient: {diversity_report['missing_bins']}")
        split = protocol["split"]
        try:
            calibration_records, holdout_records = split_calibration_holdout(
                valid_records,
                holdout_fraction=float(split["holdout_fraction"]),
                minimum_calibration_views=int(split["minimum_calibration_views"]),
                minimum_holdout_views=int(split["minimum_holdout_views"]),
            )
        except CalibrationQualityError as exc:
            raise RuntimeError(f"checkerboard calibration/holdout coverage insufficient: {exc}") from exc

    object_points = [record["object_points"] for record in calibration_records]
    image_points = [record["image_points"] for record in calibration_records]
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    calibration_errors = []
    for record, rotation, translation in zip(
        calibration_records,
        rotations,
        translations,
        strict=True,
    ):
        projected, _ = cv2.projectPoints(
            record["object_points"], rotation, translation, matrix, distortion
        )
        calibration_errors.append(
            {"path": record["path"], "error_px": reprojection_rmse_px(record["image_points"], projected)}
        )

    holdout_errors = []
    for record in holdout_records:
        solved, rotation, translation = cv2.solvePnP(
            record["object_points"],
            record["image_points"],
            matrix,
            distortion,
        )
        if not solved:
            raise RuntimeError(f"failed to estimate held-out checkerboard pose: {record['path']}")
        projected, _ = cv2.projectPoints(
            record["object_points"], rotation, translation, matrix, distortion
        )
        holdout_errors.append(
            {"path": record["path"], "error_px": reprojection_rmse_px(record["image_points"], projected)}
        )

    if protocol is None:
        quality_target_px = min(0.5, args.max_reprojection_error_px)
        hard_gate_px = args.max_reprojection_error_px
        outlier_threshold_px = args.max_reprojection_error_px
    else:
        reprojection_protocol = protocol["reprojection"]
        quality_target_px = float(reprojection_protocol["quality_target_px"])
        hard_gate_px = min(float(reprojection_protocol["hard_gate_px"]), args.max_reprojection_error_px)
        outlier_threshold_px = float(reprojection_protocol["per_view_outlier_threshold_px"])
    calibration_summary = summarize_reprojection_errors(
        calibration_errors,
        quality_target_px=quality_target_px,
        hard_gate_px=hard_gate_px,
        outlier_threshold_px=outlier_threshold_px,
    )
    holdout_summary = (
        summarize_reprojection_errors(
            holdout_errors,
            quality_target_px=quality_target_px,
            hard_gate_px=hard_gate_px,
            outlier_threshold_px=outlier_threshold_px,
        )
        if holdout_errors
        else None
    )
    reprojection = float(calibration_summary["mean_px"])
    failed_summaries = [
        name
        for name, summary in (("calibration", calibration_summary), ("holdout", holdout_summary))
        if summary is not None and not summary["hard_gate_pass"]
    ]
    if failed_summaries:
        raise RuntimeError(
            f"reprojection hard gate {hard_gate_px:.4f}px failed for {', '.join(failed_summaries)}"
        )
    method = f"opencv_checkerboard_{args.columns}x{args.rows}_{len(object_points)}_views"
    crop = (
        args.crop_left,
        args.crop_top,
        args.crop_right if args.crop_right is not None else image_size[0],
        args.crop_bottom if args.crop_bottom is not None else image_size[1],
    )
    profile = build_profile(
        camera_id=args.camera_id,
        image_width=image_size[0],
        image_height=image_size[1],
        camera_matrix=matrix,
        distortion=distortion.reshape(-1).tolist(),
        camera_height_m=args.camera_height_m,
        camera_pitch_deg=args.camera_pitch_deg,
        camera_roll_deg=args.camera_roll_deg,
        camera_yaw_deg=args.camera_yaw_deg,
        camera_offset_m=args.camera_offset_m,
        rotation_degrees=args.rotation_degrees,
        stabilization_mode=args.stabilization_mode,
        crop=crop,
        reprojection_error_px=reprojection,
        method=method,
    )
    target_valid_views = int(protocol["capture"]["target_valid_views"]) if protocol is not None else args.minimum_views
    report_status = (
        protocol["capture"]["below_target_status"]
        if protocol is not None and len(valid_records) < target_valid_views
        else "pass"
    )
    per_view = [record["error_px"] for record in calibration_errors]
    detailed_per_view = [
        {**record, "subset": "calibration", "is_outlier": record in calibration_summary["outliers"]}
        for record in calibration_errors
    ]
    if holdout_summary is not None:
        detailed_per_view.extend(
            {**record, "subset": "holdout", "is_outlier": record in holdout_summary["outliers"]}
            for record in holdout_errors
        )
    report = {
        "schema": "quan-a73-camera-calibration-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": report_status,
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "checkerboard": {"columns": args.columns, "rows": args.rows, "square_size_m": args.square_size_m},
        "images_total": len(images),
        "views_used": len(object_points),
        "valid_views_total": len(valid_records),
        "holdout_views": len(holdout_records),
        "target_valid_views": target_valid_views,
        "opencv_rms": float(rms),
        "mean_reprojection_error_px": reprojection,
        "per_view_reprojection_error_px": per_view,
        "per_view_reprojection": detailed_per_view,
        "reprojection_quality": {
            "calibration": calibration_summary,
            "holdout": holdout_summary,
            "physical_accuracy_claimed": False,
        },
        "capture_diversity": diversity_report,
        "split": {
            "method": "sha256_rank_v1" if protocol is not None else "none",
            "calibration_sha256": [record["sha256"] for record in calibration_records],
            "holdout_sha256": [record["sha256"] for record in holdout_records],
        },
        "protocol": str(protocol_path.resolve()) if protocol_path is not None else None,
        "protocol_sha256": protocol_sha256,
        "camera_matrix": matrix.tolist(),
        "distortion_coefficients": distortion.reshape(-1).tolist(),
        "source_images": evidence,
        "profile_checksum_sha256": profile["checksum_sha256"],
    }
    return profile, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a measured Samsung A73 checkerboard calibration profile.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--columns", type=int, required=True, help="checkerboard inner-corner columns")
    parser.add_argument("--rows", type=int, required=True, help="checkerboard inner-corner rows")
    parser.add_argument("--square-size-m", type=float, required=True)
    parser.add_argument("--minimum-views", type=int, default=8)
    parser.add_argument("--max-reprojection-error-px", type=float, default=1.0)
    parser.add_argument(
        "--protocol",
        type=Path,
        help="optional frozen protocol enabling diversity checks and held-out reprojection",
    )
    parser.add_argument("--camera-id", required=True)
    parser.add_argument("--camera-height-m", type=float, required=True)
    parser.add_argument("--camera-pitch-deg", type=float, required=True)
    parser.add_argument("--camera-roll-deg", type=float, required=True)
    parser.add_argument("--camera-yaw-deg", type=float, default=0.0)
    parser.add_argument("--camera-offset-m", type=float, default=0.0)
    parser.add_argument("--rotation-degrees", type=int, choices=(0, 90, 180, 270), required=True)
    parser.add_argument("--stabilization-mode", default="OFF")
    parser.add_argument("--crop-left", type=int, default=0)
    parser.add_argument("--crop-top", type=int, default=0)
    parser.add_argument("--crop-right", type=int)
    parser.add_argument("--crop-bottom", type=int)
    parser.add_argument("--profile-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile, report = calibrate(args)
    args.profile_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.profile_output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report["profile"] = str(args.profile_output.resolve())
    report["profile_sha256"] = _sha256(args.profile_output)
    args.report_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"status": report["status"], "profile": str(args.profile_output), "report": str(args.report_output)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
