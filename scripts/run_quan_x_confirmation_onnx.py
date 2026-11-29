"""X3 frozen CLRNet ONNX inference on preregistered Town05 route9 RGB."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scripts.export_quan_lane_onnx import (
    _load_clrnet, _load_laneatt, _preprocess_image, _sha256, linux_path,
)
from scripts.quan_x_ego_selector import coordinates_in_original_image


def run(source_lock_path: Path, project_root: Path, data_root: Path,
        output_dir: Path) -> dict:
    import onnxruntime as ort

    if os.name != "posix" or output_dir.exists():
        raise RuntimeError("new run_id in WSL/Linux required")
    lock = json.loads(source_lock_path.read_text(encoding="utf-8"))
    if (lock.get("schema") != "quan-x3-inference-source-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_CONFIRMATION_INFERENCE"
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("X3 inference source lock mismatch")
    for name, item in lock["sources"].items():
        if _sha256(linux_path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"X3 source hash mismatch: {name}")
    model = "clrnet"
    protocol_path = linux_path(lock["sources"]["protocol"]["path"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-x0-clrnet-ego-selector-protocol-v1"
            or protocol.get("status") != "PRE_REGISTERED_CLARIFIED_BEFORE_X_INFERENCE"
            or protocol.get("warning_enabled") is not False):
        raise RuntimeError("X0b protocol/model mismatch")
    for name, item in protocol["sources"].items():
        if _sha256(linux_path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"X0b source hash mismatch: {name}")
    selection_path = linux_path(lock["sources"]["selection"]["path"])
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("selected_rule") != "nearest_center":
        raise RuntimeError("X2 selected rule drift")
    capture_path = linux_path(lock["sources"]["capture"]["path"])
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    plan = protocol["unseen_confirmation"]
    if (capture.get("status") != "CAPTURE_COMPLETE" or capture.get("frame_count") != 30
            or capture.get("map") != "Carla/Maps/" + plan["map"]
            or capture.get("route") != {"road_id": plan["road_id"],
                                        "lane_id": plan["lane_id"],
                                        "station_m": plan["station_m"]}
            or capture.get("seed") != plan["seed"]
            or capture.get("weather") != plan["weather"]
            or capture.get("image_bytes") > plan["max_new_image_bytes"]
            or capture.get("elapsed_seconds") > plan["max_elapsed_seconds"]):
        raise RuntimeError("X3 confirmation capture scope mismatch")
    export_path = linux_path(protocol["sources"][model + "_export"]["path"])
    validation_path = linux_path(protocol["sources"][model + "_validation"]["path"])
    export = json.loads(export_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (export.get("status") != "success" or export.get("model") != model
            or validation.get("status") != "pass"
            or validation.get("coverage", {}).get("observed") != 9675
            or validation.get("f1_delta_gate", {}).get("pass") is not True):
        raise RuntimeError("frozen ONNX validation contract failed")
    onnx_path = Path(export["export"]["onnx_path"])
    checkpoint = Path(export["checkpoint"])
    config = Path(export["config"])
    for path, expected in ((onnx_path, export["export"]["onnx_sha256"]),
                           (checkpoint, export["checkpoint_sha256"]),
                           (config, export["config_sha256"])):
        if _sha256(path) != expected:
            raise RuntimeError("frozen model hash mismatch")
    if model == "clrnet":
        loaded, _, _, decode, metadata = _load_clrnet(
            project_root, data_root, checkpoint, config)
    else:
        loaded, _, _, decode, metadata = _load_laneatt(project_root, checkpoint, config)
    del loaded
    if metadata != export["preprocess_decoder_contract"]:
        raise RuntimeError("preprocess/decoder contract drift")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("validated CUDAExecutionProvider unavailable")
    session = ort.InferenceSession(str(onnx_path), providers=[
        "CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider did not activate")
    output_dir.mkdir(parents=True)
    paths = []
    invalid_frames = []
    try:
        for index, frame in enumerate(capture["rows"]):
            sample = frame["sample_id"]
            rgb_path = capture_path.parent / (sample + "_rgb.png")
            if frame["frame_index"] != index or _sha256(rgb_path) != frame["files"][rgb_path.name]:
                raise RuntimeError("X development RGB/frame hash mismatch")
            tensor = _preprocess_image(model, rgb_path, metadata)
            outputs = session.run(None, {session.get_inputs()[0].name: tensor})
            lanes = decode(outputs)
            candidates = []
            invalid = []
            for lane_index, lane in enumerate(lanes):
                points = np.asarray(lane, dtype=np.float64)
                if not coordinates_in_original_image(points, 1640, 590):
                    invalid.append({"lane_index": lane_index, "point_count": len(points),
                                    "min_x": float(np.min(points[:, 0])) if len(points) else None,
                                    "max_x": float(np.max(points[:, 0])) if len(points) else None,
                                    "min_y": float(np.min(points[:, 1])) if len(points) else None,
                                    "max_y": float(np.max(points[:, 1])) if len(points) else None})
                    continue
                candidates.append({"pixel_points": points.tolist(),
                                   "lane_identity": "unknown", "legal_style": "unknown"})
            if invalid:
                invalid_frames.append(index)
            record = {"schema": "quan-x3-frozen-onnx-confirmation-record-v1",
                      "model": model, "sample_id": sample, "frame_index": index,
                      "timestamp_ns": frame["timestamp_ns"],
                      "source_rgb_sha256": _sha256(rgb_path),
                      "coordinates_status": "INVALID_OUTPUT_ABSTAIN" if invalid else "VALID",
                      "invalid_lanes": invalid,
                      "candidate_count": len(candidates), "candidates": candidates,
                      "numeric_ready": False, "warning_enabled": False}
            path = output_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        report = {"schema": "quan-x3-frozen-onnx-confirmation-v1",
                  "status": "COORDINATE_CONTRACT_FAIL" if invalid_frames else
                            "CONFIRMATION_PREDICTION_COMPLETE",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "claim_scope": "one Town05 road9 CARLA episode; not real-road GT",
                  "model": model, "protocol_sha256": _sha256(protocol_path),
                  "source_lock_sha256": _sha256(source_lock_path),
                  "selection_sha256": _sha256(selection_path),
                  "export_report_sha256": _sha256(export_path),
                  "validation_report_sha256": _sha256(validation_path),
                  "capture_sha256": _sha256(capture_path),
                  "script_sha256": _sha256(Path(__file__)),
                  "record_total": len(paths), "invalid_frame_indices": invalid_frames,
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
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source_lock, args.project_root, args.data_root,
                 args.output_dir)
    print(json.dumps({k: result[k] for k in (
        "status", "model", "record_total", "invalid_frame_indices")}))
    return 0 if result["status"] == "CONFIRMATION_PREDICTION_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
