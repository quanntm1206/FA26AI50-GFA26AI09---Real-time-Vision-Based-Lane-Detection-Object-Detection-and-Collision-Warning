"""Frozen CLRNet RGB-only inference on the Town04 paired-sensor development run.

Semantic/depth/map/pose fields are never passed to the model or ego-pair
selector. This remains a CARLA software diagnostic, not a safety release.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.intrusion import CameraProfile
from scripts.evaluate_quan_carla_metric import choose_ego_boundaries, windows_to_wsl
from scripts.validate_quan_carla_roadline_dynamic import sha


def select_rgb_records(capture: dict, capture_root: Path) -> list[dict]:
    if (capture.get("schema") != "quan-carla-roadline-depth-dynamic-v1"
            or capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("map") != "Carla/Maps/Town04_Opt"
            or capture.get("warning_enabled") is not False):
        raise RuntimeError("Town04 development RGB capture contract mismatch")
    rows = capture.get("rows", [])
    if not rows or len(rows) != capture.get("frame_count"):
        raise RuntimeError("RGB capture count mismatch")
    selected = []
    for index, row in enumerate(rows):
        sample = row.get("sample_id")
        name = sample + "_rgb.png" if isinstance(sample, str) else ""
        digest = row.get("files", {}).get(name)
        if (not sample or row.get("frame_index") != index or not isinstance(digest, str)
                or len(digest) != 64 or not isinstance(row.get("timestamp_ns"), int)):
            raise RuntimeError("RGB source identity/hash mismatch")
        selected.append({"sample_id": sample, "frame_index": index,
                         "timestamp_ns": row["timestamp_ns"],
                         "image_path": capture_root / name,
                         "image_sha256": digest})
    if len({row["sample_id"] for row in selected}) != len(selected):
        raise RuntimeError("RGB duplicate sample ID")
    return selected


def infer(capture_report_path: Path, validation_manifest_path: Path,
          source_manifest_path: Path, deployment_manifest_path: Path,
          data_root: Path, output_dir: Path) -> dict:
    import onnxruntime as ort
    from scripts.export_quan_lane_onnx import _load_clrnet, _preprocess_image

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_manifest_path.read_text(encoding="utf-8"))
    if (validation.get("status") != "READY_FOR_SIMULATOR_DIAGNOSTIC"
            or validation.get("source_report_sha256") != sha(capture_report_path)
            or validation.get("physical_ground_truth") is not False):
        raise RuntimeError("capture validation binding/scope mismatch")
    rows = select_rgb_records(capture, capture_report_path.parent)
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    model = source["models"]["clrnet-r18"]
    deployment = json.loads(deployment_manifest_path.read_text(encoding="utf-8"))
    role = deployment["roles"]["desktop_accuracy"]
    export_path = windows_to_wsl(role["export_report"])
    if sha(export_path) != role["export_report_sha256"]:
        raise RuntimeError("frozen export report hash mismatch")
    export = json.loads(export_path.read_text(encoding="utf-8"))
    checkpoint, config = Path(export["checkpoint"]), Path(export["config"])
    onnx = windows_to_wsl(model["onnx"])
    for path, expected in ((checkpoint, model["checkpoint_sha256"]),
                           (config, model["config_sha256"]),
                           (onnx, model["onnx_sha256"])):
        if sha(path) != expected:
            raise RuntimeError(f"frozen CLRNet file hash mismatch: {path}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider unavailable; CPU fallback forbidden")
    for row in rows:
        if not row["image_path"].is_file() or sha(row["image_path"]) != row["image_sha256"]:
            raise RuntimeError(f"RGB image hash mismatch: {row['sample_id']}")
    loaded, _, _, decode, metadata = _load_clrnet(ROOT, data_root, checkpoint, config)
    del loaded
    session = ort.InferenceSession(str(onnx), providers=[
        "CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX provider fell back from CUDA")
    camera = capture["camera"]
    focal = camera["width"] / (2 * math.tan(math.radians(camera["fov_deg"]) / 2))
    profile = CameraProfile(
        "carla-dynamic-fixed-mount", camera["width"], camera["height"],
        focal, focal, camera["width"] / 2, camera["height"] / 2,
        (0, 0, 0, 0, 0), camera["mount_z_m"],
        -camera["mount_pitch_deg"], 0.0, 0.0, camera["mount_x_m"],
        "CARLA_frozen_fixed_mount", 0.0,
    )
    output_dir.mkdir(parents=True)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir()
    prediction_paths = []
    started = time.monotonic()
    try:
        for row in rows:
            tensor = _preprocess_image("clrnet", row["image_path"], metadata)
            outputs = session.run(None, {session.get_inputs()[0].name: tensor})
            pixel_lanes = decode(outputs)
            left, right = choose_ego_boundaries(pixel_lanes, profile, 2.0, 5.0, 30.0)
            destination = predictions_dir / (row["sample_id"] + ".json")
            result = {"schema": "quan-rgb-only-clrnet-prediction-v1",
                      "sample_id": row["sample_id"],
                      "frame_index": row["frame_index"],
                      "timestamp_ns": row["timestamp_ns"],
                      "image_sha256": row["image_sha256"],
                      "model_sha256": model["onnx_sha256"],
                      "pixel_lanes": [[[float(v) for v in point[:2]] for point in lane]
                                      for lane in pixel_lanes],
                      "left_ground_points_m": left,
                      "right_ground_points_m": right}
            with destination.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, allow_nan=False)
                stream.write("\n")
            prediction_paths.append(destination)
        listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in prediction_paths
        ).encode("utf-8")).hexdigest()
        manifest = {
            "schema": "quan-rgb-only-clrnet-dynamic-inference-v1",
            "status": "PREDICTION_COMPLETE",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "claim_scope": "Town04 development RGB-only frozen CLRNet; no road/safety accuracy",
            "capture_report_path": str(capture_report_path),
            "capture_report_sha256": sha(capture_report_path),
            "validation_manifest_sha256": sha(validation_manifest_path),
            "source_manifest_sha256": sha(source_manifest_path),
            "deployment_manifest_sha256": sha(deployment_manifest_path),
            "model_sha256": model["onnx_sha256"],
            "model_checkpoint_sha256": model["checkpoint_sha256"],
            "prediction_count": len(prediction_paths),
            "prediction_listing_sha256": listing,
            "provider": session.get_providers()[0],
            "camera_profile_assumption": "fixed mount; per-frame pitch/roll not corrected",
            "predictor_inputs": ["RGB", "frozen_model", "fixed_camera_profile"],
            "predictor_excluded_inputs": ["CARLA map", "CARLA pose", "semantic RoadLine",
                                          "CARLA depth", "marking metadata"],
            "elapsed_seconds": time.monotonic() - started,
            "warning_enabled": False,
        }
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return manifest
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps({
            "status": "INCOMPLETE", "error_type": type(error).__name__,
            "error": str(error), "predictions_saved": len(prediction_paths)},
            indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--deployment-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = infer(args.capture_report, args.validation_manifest,
                     args.source_manifest, args.deployment_manifest,
                     args.data_root, args.output_dir)
    print(json.dumps({"status": manifest["status"],
                      "prediction_count": manifest["prediction_count"],
                      "provider": manifest["provider"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
