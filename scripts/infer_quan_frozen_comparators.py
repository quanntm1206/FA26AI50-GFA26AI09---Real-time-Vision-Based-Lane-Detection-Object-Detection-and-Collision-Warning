"""RGB-only frozen LaneATT/UFLD ONNX inference on Town04 development.

Decoder and preprocessing are the already-validated CULane export adapters.
This script does not read CARLA semantic, pose, map or depth. It is diagnostic,
not an APK metric/alert pipeline.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from scripts.export_quan_lane_onnx import _load_laneatt, _load_ufld, _preprocess_image
from scripts.infer_quan_rgb_dynamic import select_rgb_records
from scripts.evaluate_quan_carla_metric import windows_to_wsl
from scripts.validate_quan_carla_roadline_dynamic import sha


MODEL_ROLES = {"laneatt": "laneatt-r18", "ufld": "ufld-r18"}
ROOT = Path(__file__).resolve().parents[1]


def inspect_pixel_lanes(lanes: list, *, width: int, height: int) -> dict:
    if width <= 0 or height <= 0 or not isinstance(lanes, list):
        raise ValueError("invalid pixel lane inspection input")
    total = invalid = 0
    for lane in lanes:
        if not isinstance(lane, (list, tuple)):
            raise ValueError("invalid pixel lane")
        for point in lane:
            if (not isinstance(point, (list, tuple)) or len(point) < 2
                    or not all(isinstance(value, (int, float)) and math.isfinite(value)
                               for value in point[:2])):
                raise ValueError("nonfinite or invalid pixel lane point")
            total += 1
            if not (0 <= point[0] < width and 0 <= point[1] < height):
                invalid += 1
    return {"status": "IN_BOUNDS" if invalid == 0 else "OUT_OF_BOUNDS",
            "point_count": total, "invalid_point_count": invalid}


def infer(model_name: str, capture_report_path: Path, p0_manifest_path: Path,
          output_dir: Path) -> dict:
    import onnxruntime as ort

    if model_name not in MODEL_ROLES:
        raise ValueError("model must be laneatt or ufld")
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(p0_manifest_path.read_text(encoding="utf-8-sig"))
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-lane-p0-frozen-comparator-lock-v1"
            or protocol.get("status") != "SOURCE_LOCKED"
            or protocol.get("development_capture_sha256") != sha(capture_report_path)):
        raise RuntimeError("P0 source/protocol mismatch")
    records = select_rgb_records(capture, capture_report_path.parent)
    if len(records) != protocol["protocol"]["frames"]:
        raise RuntimeError("Town04 capture frame count mismatch")
    source = protocol["models"][MODEL_ROLES[model_name]]
    if not source["ready"]:
        raise RuntimeError("frozen comparator not source-ready")
    paths = {}
    for kind, item in source["checks"].items():
        path = windows_to_wsl(item["path"])
        if sha(path) != item["expected_sha256"]:
            raise RuntimeError(f"frozen {model_name} {kind} hash mismatch")
        paths[kind] = path
    export_report = json.loads(paths["export_report"].read_text(encoding="utf-8"))
    if (export_report.get("status") not in ("COMPLETE", "EXPORT_COMPLETE", "PASS")
            and not export_report.get("parity")):
        raise RuntimeError("frozen export report has no parity evidence")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider unavailable; CPU fallback forbidden")
    for row in records:
        if sha(row["image_path"]) != row["image_sha256"]:
            raise RuntimeError(f"RGB image hash mismatch: {row['sample_id']}")
    loader = _load_laneatt if model_name == "laneatt" else _load_ufld
    loaded, _, _, decode, metadata = loader(ROOT, paths["checkpoint"], paths["config"])
    del loaded
    session = ort.InferenceSession(str(paths["onnx"]), providers=[
        "CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX execution fell back from CUDA")
    output_dir.mkdir(parents=True)
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir()
    output_paths = []
    invalid_frames = 0
    try:
        for row in records:
            tensor = _preprocess_image(model_name, row["image_path"], metadata)
            outputs = session.run(None, {session.get_inputs()[0].name: tensor})
            lanes = decode(outputs)
            pixel_lanes = [[[float(value) for value in point[:2]] for point in lane]
                           for lane in lanes]
            coordinate = inspect_pixel_lanes(
                pixel_lanes, width=capture["camera"]["width"],
                height=capture["camera"]["height"])
            invalid_frames += coordinate["status"] != "IN_BOUNDS"
            prediction = {"schema": "quan-rgb-only-frozen-comparator-v1",
                          "model": MODEL_ROLES[model_name], "sample_id": row["sample_id"],
                          "frame_index": row["frame_index"],
                          "timestamp_ns": row["timestamp_ns"],
                          "image_sha256": row["image_sha256"],
                          "model_sha256": source["checks"]["onnx"]["expected_sha256"],
                          "pixel_lanes": pixel_lanes,
                          "coordinate_check": coordinate,
                          "lane_identity": "unknown", "numeric_ready": False,
                          "warning_enabled": False}
            path = prediction_dir / (row["sample_id"] + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(prediction, stream, allow_nan=False)
                stream.write("\n")
            output_paths.append(path)
        listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in output_paths
        ).encode()).hexdigest()
        summary = {"schema": "quan-rgb-only-frozen-comparator-manifest-v1",
                   "status": "PREDICTION_COMPLETE" if invalid_frames == 0 else "COORDINATE_INCOMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "model": MODEL_ROLES[model_name],
                   "claim_scope": "Town04 RGB-only frozen model; no road/physical/legal accuracy",
                   "capture_report_sha256": sha(capture_report_path),
                   "p0_manifest_sha256": sha(p0_manifest_path),
                   "onnx_sha256": source["checks"]["onnx"]["expected_sha256"],
                   "checkpoint_sha256": source["checks"]["checkpoint"]["expected_sha256"],
                   "config_sha256": source["checks"]["config"]["expected_sha256"],
                   "export_report_sha256": source["checks"]["export_report"]["expected_sha256"],
                   "script_sha256": sha(Path(__file__)),
                   "preprocess_decoder_contract": metadata,
                   "frame_count": len(output_paths),
                   "invalid_coordinate_frames": invalid_frames,
                   "prediction_listing_sha256": listing,
                   "provider": session.get_providers()[0],
                   "predictor_inputs": ["RGB", "frozen_model"],
                   "predictor_excluded_inputs": ["CARLA map", "CARLA pose",
                                                 "semantic RoadLine", "CARLA depth",
                                                 "marking metadata"],
                   "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error_type": type(error).__name__,
             "error": str(error), "predictions_saved": len(output_paths)}, indent=2)
             + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_ROLES), required=True)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--p0-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = infer(args.model, args.capture_report, args.p0_manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "model": result["model"],
                      "frame_count": result["frame_count"],
                      "invalid_coordinate_frames": result["invalid_coordinate_frames"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
