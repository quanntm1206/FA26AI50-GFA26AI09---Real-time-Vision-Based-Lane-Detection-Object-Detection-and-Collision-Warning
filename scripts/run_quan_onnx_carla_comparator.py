"""Frozen ONNX lane comparator on CARLA RGB; Linux/WSL, no oracle inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from scripts.export_quan_lane_onnx import (
    _load_clrnet, _load_laneatt, _preprocess_image, _sha256,
)


def run(export_path: Path, validation_path: Path, capture_path: Path,
        project_root: Path, data_root: Path, output_dir: Path) -> dict:
    import onnxruntime as ort

    if os.name != "posix":
        raise RuntimeError("frozen decoder requires validated WSL/Linux environment")
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    export = json.loads(export_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    model = export.get("model")
    if (model not in ("clrnet", "laneatt") or export.get("status") != "success"
            or validation.get("status") != "pass"
            or validation["coverage"]["observed"] != 9675
            or not validation["f1_delta_gate"]["pass"]
            or capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("frame_count") != 30
            or capture.get("map") != "Carla/Maps/Town05_Opt"
            or capture.get("route", {}).get("road_id") != 37
            or capture.get("seed") != 317
            or capture.get("weather") != "SoftRainSunset"):
        raise RuntimeError("frozen ONNX/CARLA source scope mismatch")
    onnx_path = Path(export["export"]["onnx_path"])
    checkpoint = Path(export["checkpoint"])
    config = Path(export["config"])
    if (not onnx_path.is_file() or _sha256(onnx_path) != export["export"]["onnx_sha256"]
            or _sha256(checkpoint) != export["checkpoint_sha256"]
            or _sha256(config) != export["config_sha256"]):
        raise RuntimeError("frozen model source hash mismatch")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("validated CUDA provider unavailable")
    if model == "clrnet":
        loaded, _, _, decode, metadata = _load_clrnet(
            project_root, data_root, checkpoint, config)
    else:
        loaded, _, _, decode, metadata = _load_laneatt(
            project_root, checkpoint, config)
    del loaded
    if metadata != export["preprocess_decoder_contract"]:
        raise RuntimeError("preprocess/decoder metadata drift")
    session = ort.InferenceSession(str(onnx_path), providers=[
        "CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider did not activate")
    output_dir.mkdir(parents=True)
    paths = []
    try:
        for index, frame in enumerate(capture["rows"]):
            sample = frame["sample_id"]
            rgb_path = capture_path.parent / (sample + "_rgb.png")
            if (frame["frame_index"] != index
                    or _sha256(rgb_path) != frame["files"][rgb_path.name]):
                raise RuntimeError("RGB/frame source hash mismatch")
            with Image.open(rgb_path) as image:
                width, height = image.size
            tensor = _preprocess_image(model, rgb_path, metadata)
            outputs = session.run(None, {session.get_inputs()[0].name: tensor})
            lanes = decode(outputs)
            candidates = []
            for lane in lanes:
                points = np.asarray(lane, dtype=np.float64)
                if (points.ndim != 2 or points.shape[1] != 2
                        or not np.isfinite(points).all()):
                    raise RuntimeError("non-finite/invalid frozen decoder output")
                if len(points) < 2:
                    continue
                if ((points[:, 0] < -1).any() or (points[:, 0] > width).any()
                        or (points[:, 1] < -1).any() or (points[:, 1] > height).any()):
                    raise RuntimeError("decoder output outside original-image coordinate bounds")
                candidates.append({"pixel_points": points.tolist(),
                                   "lane_identity": "unknown", "legal_style": "unknown"})
            record = {"schema": "quan-w2-frozen-onnx-carla-prediction-v1",
                      "model": model, "sample_id": sample, "frame_index": index,
                      "timestamp_ns": frame["timestamp_ns"],
                      "source_rgb_sha256": _sha256(rgb_path),
                      "candidate_count": len(candidates), "candidates": candidates,
                      "selected_indices": list(range(len(candidates))),
                      "numeric_ready": False, "warning_enabled": False}
            path = output_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        report = {"schema": "quan-w2-frozen-onnx-carla-inference-v1",
                  "status": "CARLA_RGB_PREDICTION_COMPLETE",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "claim_scope": "one Town05 CARLA route37 episode, not real-road GT",
                  "model": model,
                  "export_report_sha256": _sha256(export_path),
                  "validation_report_sha256": _sha256(validation_path),
                  "capture_sha256": _sha256(capture_path),
                  "script_sha256": _sha256(Path(__file__)),
                  "prediction_record_total": len(paths),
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
    for name in ("export-report", "validation-report", "capture-report",
                 "project-root", "data-root", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.export_report, args.validation_report, args.capture_report,
                 args.project_root, args.data_root, args.output_dir)
    print(json.dumps({"status": result["status"], "model": result["model"],
                      "prediction_record_total": result["prediction_record_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
