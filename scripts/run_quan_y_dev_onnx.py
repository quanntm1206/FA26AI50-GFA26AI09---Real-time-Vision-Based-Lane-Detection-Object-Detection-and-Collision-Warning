"""Y1 frozen ONNX lane proposals on two preregistered CARLA development episodes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scripts.export_quan_lane_onnx import (
    _load_clrnet, _load_laneatt, _load_ufld, _preprocess_image, _sha256, linux_path,
)
from scripts.quan_x_ego_selector import coordinates_in_original_image
from scripts.quan_y_laneatt_coordinates import filter_official_writer_points


def validate_capture_scope(capture: dict, source: dict) -> None:
    if (capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("map") != "Carla/Maps/" + source["map"]
            or capture.get("route", {}).get("road_id") != source["road_id"]
            or capture.get("frame_count") != source["frames"]):
        raise ValueError("Y development capture scope mismatch")


def run(protocol_path: Path, source_id: str, model_id: str,
        project_root: Path, data_root: Path, output_dir: Path) -> dict:
    import onnxruntime as ort

    if os.name != "posix" or output_dir.exists():
        raise RuntimeError("Y requires WSL/Linux and a new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-y0-proposal-recall-protocol-v1"
            or protocol.get("status") != "PRE_REGISTERED_BEFORE_Y_INFERENCE"
            or protocol.get("warning_enabled") is not False
            or source_id not in protocol["development_sources"]
            or model_id not in protocol["models"]):
        raise RuntimeError("Y0 protocol/source/model mismatch")
    inventory_path = linux_path(protocol["model_inventory"]["path"])
    if _sha256(inventory_path) != protocol["model_inventory"]["sha256"]:
        raise RuntimeError("Y0 inventory hash mismatch")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    source = protocol["development_sources"][source_id]
    capture_path = linux_path(source["capture"]["path"])
    if _sha256(capture_path) != source["capture"]["sha256"]:
        raise RuntimeError("Y0 capture hash mismatch")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    validate_capture_scope(capture, source)
    info = next(x for x in inventory["models"] if x["model"] == model_id)
    export_path = linux_path(info["export_report"]["path"])
    validation_path = linux_path(info["validation_report"]["path"])
    if (_sha256(export_path) != info["export_report"]["sha256"]
            or _sha256(validation_path) != info["validation_report"]["sha256"]):
        raise RuntimeError("Y frozen model report hash mismatch")
    export = json.loads(export_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (export.get("status") != "success" or validation.get("status") != "pass"
            or validation["coverage"]["observed"] != 9675
            or validation["f1_delta_gate"]["pass"] is not True):
        raise RuntimeError("frozen CULane ONNX validation failed")
    onnx_path = Path(export["export"]["onnx_path"])
    checkpoint = Path(export["checkpoint"])
    config = Path(export["config"])
    for path, expected in ((onnx_path, export["export"]["onnx_sha256"]),
                           (checkpoint, export["checkpoint_sha256"]),
                           (config, export["config_sha256"])):
        if _sha256(path) != expected:
            raise RuntimeError("Y frozen ONNX/checkpoint/config hash mismatch")
    if model_id == "clrnet":
        loaded, _, _, decode, metadata = _load_clrnet(
            project_root, data_root, checkpoint, config)
    elif model_id == "ufld":
        loaded, _, _, decode, metadata = _load_ufld(project_root, checkpoint, config)
    else:
        loaded, _, _, decode, metadata = _load_laneatt(project_root, checkpoint, config)
    del loaded
    if metadata != export["preprocess_decoder_contract"]:
        raise RuntimeError("Y preprocess/decoder metadata drift")
    if model_id == "laneatt":
        policy = protocol["laneatt_coordinate_policy"]["source"]
        if _sha256(linux_path(policy["path"])) != policy["sha256"]:
            raise RuntimeError("official LaneATT writer source drift")
    session = ort.InferenceSession(str(onnx_path), providers=[
        "CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDAExecutionProvider not active")
    output_dir.mkdir(parents=True)
    paths = []
    invalid_frames = []
    empty_frames = []
    dropped_points_total = 0
    try:
        for index, frame in enumerate(capture["rows"]):
            sample = frame["sample_id"]
            rgb_path = capture_path.parent / (sample + "_rgb.png")
            if (frame["frame_index"] != index
                    or _sha256(rgb_path) != frame["files"][rgb_path.name]):
                raise RuntimeError("Y RGB/frame hash mismatch")
            tensor = _preprocess_image(model_id, rgb_path, metadata)
            lanes = decode(session.run(None, {session.get_inputs()[0].name: tensor}))
            candidates = []
            invalid_lanes = []
            dropped = 0
            for lane_index, lane in enumerate(lanes):
                points = np.asarray(lane, dtype=np.float64)
                if points.ndim != 2 or points.shape[1] != 2:
                    invalid_lanes.append({"lane_index": lane_index, "reason": "INVALID_SHAPE"})
                    continue
                if model_id == "laneatt":
                    points, count = filter_official_writer_points(
                        points, width=1640, height=590)
                    dropped += count
                if len(points) < 2:
                    continue
                if not coordinates_in_original_image(points, 1640, 590):
                    invalid_lanes.append({"lane_index": lane_index,
                                          "reason": "OUT_OF_IMAGE_OR_NONFINITE"})
                    continue
                candidates.append({"pixel_points": points.tolist(),
                                   "lane_identity": "unknown", "legal_style": "unknown"})
            if invalid_lanes:
                invalid_frames.append(index)
                candidates = []  # fail closed for the entire frame
            if not candidates:
                empty_frames.append(index)
            dropped_points_total += dropped
            record = {"schema": "quan-y1-frozen-onnx-development-record-v1",
                      "source": source_id, "model": model_id,
                      "sample_id": sample, "frame_index": index,
                      "timestamp_ns": frame["timestamp_ns"],
                      "source_rgb_sha256": _sha256(rgb_path),
                      "coordinate_status": "INVALID_ABSTAIN" if invalid_lanes else "VALID",
                      "invalid_lanes": invalid_lanes,
                      "laneatt_official_writer_dropped_points": dropped,
                      "candidate_count": len(candidates), "candidates": candidates,
                      "numeric_ready": False, "warning_enabled": False}
            path = output_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        report = {"schema": "quan-y1-frozen-onnx-development-v1",
                  "status": "DEVELOPMENT_PREDICTION_COMPLETE" if not invalid_frames else
                            "INCOMPLETE_COORDINATE_CONTRACT",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "claim_scope": "previously seen CARLA development; not independent confirmation",
                  "source": source_id, "model": model_id,
                  "protocol_sha256": _sha256(protocol_path),
                  "capture_sha256": _sha256(capture_path),
                  "export_report_sha256": _sha256(export_path),
                  "validation_report_sha256": _sha256(validation_path),
                  "script_sha256": _sha256(Path(__file__)),
                  "record_total": len(paths), "invalid_frame_indices": invalid_frames,
                  "empty_frame_indices": empty_frames,
                  "laneatt_official_writer_dropped_points_total": dropped_points_total,
                  "prediction_listing_sha256": hashlib.sha256("".join(
                      p.name + ":" + _sha256(p) + "\n" for p in paths
                  ).encode()).hexdigest(),
                  "provider": session.get_providers(),
                  "preprocess_decoder_contract": metadata,
                  "predictor_inputs": ["RGB"],
                  "predictor_excluded_inputs": ["map", "semantic", "pose", "depth", "legal labels"],
                  "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(json.dumps(
            report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(exc), "records_saved": len(paths)},
            indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source", choices=("Town04_road5", "Town05_road19"), required=True)
    parser.add_argument("--model", choices=("clrnet", "ufld", "laneatt"), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol, args.source, args.model, args.project_root,
                 args.data_root, args.output_dir)
    print(json.dumps({k: result[k] for k in (
        "status", "source", "model", "record_total", "invalid_frame_indices",
        "empty_frame_indices", "laneatt_official_writer_dropped_points_total")}))
    return 0 if result["status"] == "DEVELOPMENT_PREDICTION_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
