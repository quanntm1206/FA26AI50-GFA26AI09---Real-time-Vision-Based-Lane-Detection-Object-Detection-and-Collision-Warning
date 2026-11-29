"""One-shot RGB-only W3 holdout inference: frozen HSV vs frozen contrast16."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.associate_quan_rgb_proposals import CausalRgbSelector
from scripts.filter_quan_rgb_road_context import calibrate_road_context, score_candidate_context
from scripts.infer_quan_rgb_paint_candidates import extract_candidates
from scripts.infer_quan_rgb_relative_contrast import extract_relative_candidates
from scripts.validate_quan_carla_roadline_dynamic import sha


METHODS = ("frozen_hsv", "contrast16")


def run(lock_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    if (lock.get("schema") != "quan-w3-inference-source-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_UNSEEN_INFERENCE"
            or lock.get("methods") != list(METHODS)
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("W3 source lock mismatch")
    for name in ("protocol", "selection", "capture"):
        item = lock[name]
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"W3 {name} hash mismatch")
    protocol = json.loads(Path(lock["protocol"]["path"]).read_text(encoding="utf-8"))
    selection = json.loads(Path(lock["selection"]["path"]).read_text(encoding="utf-8"))
    capture_path = Path(lock["capture"]["path"])
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    planned = protocol["unseen_confirmation"]
    if (selection.get("selected_variant") != "contrast16"
            or capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("route") != {"road_id": planned["road_id"],
                                        "lane_id": planned["lane_id"],
                                        "station_m": planned["station_m"]}
            or capture.get("seed") != planned["seed"]
            or capture.get("weather") != planned["weather"]
            or capture.get("frame_count") != planned["frames"]
            or capture.get("image_bytes") > planned["max_new_image_bytes"]
            or capture.get("elapsed_seconds") > planned["max_elapsed_seconds"]):
        raise RuntimeError("W3 capture differs from preregistration")
    output_dir.mkdir(parents=True)
    paths = []
    combinations = []
    try:
        for method in METHODS:
            directory = output_dir / method
            directory.mkdir()
            selector = CausalRgbSelector()
            context_thresholds = None
            method_paths = []
            for index, frame in enumerate(capture["rows"]):
                sample = frame["sample_id"]
                image_name = sample + "_rgb.png"
                image_path = capture_path.parent / image_name
                if frame["frame_index"] != index or sha(image_path) != frame["files"][image_name]:
                    raise RuntimeError("W3 RGB source/frame hash mismatch")
                rgb = np.asarray(Image.open(image_path).convert("RGB"))
                if context_thresholds is None:
                    context_thresholds = calibrate_road_context(rgb)
                bgr = rgb[:, :, ::-1].copy()
                candidates = (extract_candidates(bgr) if method == "frozen_hsv"
                              else extract_relative_candidates(bgr, threshold=16))
                scores = [score_candidate_context(rgb, c, context_thresholds)
                          for c in candidates]
                accepted = [i for i, score in enumerate(scores) if score["accepted"]]
                result = selector.select([candidates[i] for i in accepted],
                                         timestamp_ns=frame["timestamp_ns"],
                                         image_width=rgb.shape[1])
                record = {"schema": "quan-w3-rgb-confirmation-prediction-v1",
                          "method": method, "sample_id": sample, "frame_index": index,
                          "timestamp_ns": frame["timestamp_ns"],
                          "source_rgb_sha256": sha(image_path),
                          "rgb_raw_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                          "candidate_count": len(candidates), "candidates": candidates,
                          "no_pruning_indices": list(range(len(candidates))),
                          "context_selected_indices": sorted(accepted[i] for i in
                                                             result["selected_indices"]),
                          "context_scores": scores,
                          "context_reason_codes": result["reason_codes"],
                          "numeric_ready": False, "warning_enabled": False}
                path = directory / (sample + ".json")
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(record, stream, allow_nan=False)
                    stream.write("\n")
                paths.append(path)
                method_paths.append(path)
            combinations.append({"method": method, "frame_count": len(method_paths),
                                 "rgb_calibration": context_thresholds,
                                 "prediction_listing_sha256": hashlib.sha256("".join(
                                     p.name + ":" + sha(p) + "\n" for p in method_paths
                                 ).encode()).hexdigest()})
        report = {"schema": "quan-w3-rgb-confirmation-inference-v1",
                  "status": "UNSEEN_ROUTE_PREDICTION_COMPLETE",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "claim_scope": "one CARLA Town05 route37 seed317 episode; no real-road GT",
                  "source_lock_sha256": sha(lock_path), "script_sha256": sha(Path(__file__)),
                  "prediction_record_total": len(paths), "combinations": combinations,
                  "predictor_inputs": ["RGB", "causal timestamps"],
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
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source_lock, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "prediction_record_total": result["prediction_record_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
