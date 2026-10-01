"""Fail-closed provenance check for paired Town04 RGB/RoadLine/depth capture.

Passing means simulator-diagnostic integrity only, never independent physical GT.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.capture_quan_carla_roadline_dynamic import summarize_mask_depth


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_capture(report_path: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("schema") != "quan-carla-roadline-depth-dynamic-v1"
            or report.get("status") != "CAPTURE_COMPLETE"):
        raise RuntimeError("dynamic capture schema/status mismatch")
    if report.get("map") != "Carla/Maps/Town04_Opt":
        raise RuntimeError("development map only; sealed holdout forbidden")
    if report.get("carla_version") != "0.9.16":
        raise RuntimeError("CARLA version mismatch")
    if report.get("warning_enabled") is not False:
        raise RuntimeError("warnings must be disabled")
    tag = report.get("semantic_tag", {})
    if tag.get("value") != 24 or tag.get("name") != "RoadLine":
        raise RuntimeError("RoadLine tag mismatch")
    camera = report.get("camera", {})
    width, height = camera.get("width"), camera.get("height")
    if not (isinstance(width, int) and isinstance(height, int)
            and width > 0 and height > 0 and isinstance(camera.get("fov_deg"), (int, float))
            and 0 < camera["fov_deg"] < 180):
        raise RuntimeError("camera contract invalid")
    rows = report.get("rows", [])
    if not rows or len(rows) != report.get("frame_count"):
        raise RuntimeError("frame count mismatch")
    seen_ids = set()
    previous_frame = previous_time = -1
    bytes_used = roadline_frames = 0
    for index, row in enumerate(rows):
        sample = row.get("sample_id")
        if not isinstance(sample, str) or sample in seen_ids or row.get("frame_index") != index:
            raise RuntimeError("sample identity/sequence mismatch")
        seen_ids.add(sample)
        frame, timestamp = row.get("carla_frame"), row.get("timestamp_ns")
        if (not isinstance(frame, int) or not isinstance(timestamp, int)
                or frame <= previous_frame or timestamp <= previous_time):
            raise RuntimeError("frame/timestamp monotonicity mismatch")
        previous_frame, previous_time = frame, timestamp
        inverse = np.asarray(row.get("camera_inverse_matrix"), dtype=float)
        if inverse.shape != (4, 4) or not np.isfinite(inverse).all():
            raise RuntimeError("camera transform invalid")
        expected_names = {sample + suffix for suffix in
                          ("_rgb.png", "_roadline_mask.png", "_depth.npz")}
        files = row.get("files", {})
        if not isinstance(files, dict) or set(files) != expected_names:
            raise RuntimeError("paired file identity mismatch")
        for name, expected_hash in files.items():
            if Path(name).name != name or not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise RuntimeError("unsafe file/hash identity")
            path = report_path.parent / name
            if not path.is_file() or sha(path) != expected_hash:
                raise RuntimeError(f"file hash mismatch: {name}")
            bytes_used += path.stat().st_size
        rgb_path = report_path.parent / (sample + "_rgb.png")
        mask_path = report_path.parent / (sample + "_roadline_mask.png")
        depth_path = report_path.parent / (sample + "_depth.npz")
        with Image.open(rgb_path) as image:
            if image.size != (width, height) or image.mode != "RGB":
                raise RuntimeError("RGB image contract mismatch")
        with Image.open(mask_path) as image:
            if image.size != (width, height):
                raise RuntimeError("mask dimension mismatch")
            mask_raw = np.asarray(image)
        if not np.isin(mask_raw, (0, 255)).all():
            raise RuntimeError("mask values must be binary")
        with np.load(depth_path, allow_pickle=False) as bundle:
            if set(bundle.files) != {"depth_m"}:
                raise RuntimeError("depth bundle contract mismatch")
            depth = bundle["depth_m"]
        if depth.shape != (height, width) or not np.issubdtype(depth.dtype, np.floating):
            raise RuntimeError("depth array contract mismatch")
        summary = summarize_mask_depth(mask_raw == 255, depth)
        for key, actual in summary.items():
            declared = row.get(key)
            if actual is None:
                if declared is not None:
                    raise RuntimeError(f"summary mismatch: {key}")
            elif not isinstance(declared, (int, float)) or not math.isclose(
                    float(actual), float(declared), rel_tol=1e-6, abs_tol=1e-6):
                raise RuntimeError(f"summary mismatch: {key}")
        roadline_frames += int(summary["roadline_pixels"] > 0)
    if bytes_used != report.get("image_bytes"):
        raise RuntimeError("image byte count mismatch")
    return {
        "schema": "quan-carla-roadline-depth-validation-v1",
        "status": "READY_FOR_SIMULATOR_DIAGNOSTIC",
        "claim_scope": "paired CARLA paint sensor integrity only",
        "physical_ground_truth": False,
        "independent_road_ground_truth": False,
        "same_simulator_renderer": True,
        "camera_pose_gate": "RGB pose recorded; per-sensor pose parity not independently measured",
        "source_report_path": str(report_path),
        "source_report_sha256": sha(report_path),
        "frame_count": len(rows), "roadline_frames": roadline_frames,
        "verified_file_count": len(rows) * 3,
        "verified_image_bytes": bytes_used,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = validate_capture(args.report)
    if args.output_dir.exists():
        raise RuntimeError("output dir exists; use a new run_id")
    args.output_dir.mkdir(parents=True)
    result["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    (args.output_dir / "validation_manifest.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "verified_file_count": result["verified_file_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
