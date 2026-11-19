"""W1 preregistered RGB-only local-contrast development inference."""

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
from scripts.infer_quan_rgb_relative_contrast import extract_relative_candidates
from scripts.run_quan_rgb_stress import apply_transform
from scripts.validate_quan_carla_roadline_dynamic import sha


CONDITIONS = ("ClearNoon_original", "gamma_power_1p4_dark",
              "gamma_power_0p7_bright", "sat_half")


def run(protocol_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    if (protocol.get("schema") != "quan-w0-relative-contrast-protocol-v1"
            or protocol.get("status") != "PRE_REGISTERED_BEFORE_W1_W3_INFERENCE"
            or protocol.get("warning_enabled") is not False
            or protocol["development"]["conditions"] != list(CONDITIONS)):
        raise RuntimeError("W0 protocol mismatch")
    source = protocol["development"]
    capture_path = Path(source["capture_report"])
    if sha(capture_path) != source["capture_sha256"]:
        raise RuntimeError("W0 development capture hash mismatch")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if (capture.get("status") != "CAPTURE_COMPLETE" or capture.get("frame_count") != 30
            or capture.get("map") != "Carla/Maps/Town04_Opt"):
        raise RuntimeError("development source scope mismatch")
    variants = protocol["candidate_method"]["variants"]
    if [(v["id"], v["min_positive_contrast"]) for v in variants] != [
            ("contrast8", 8), ("contrast12", 12), ("contrast16", 16)]:
        raise RuntimeError("relative-contrast variants changed")
    output_dir.mkdir(parents=True)
    combinations = []
    all_paths = []
    try:
        for condition in CONDITIONS:
            for variant in variants:
                directory = output_dir / condition / variant["id"]
                directory.mkdir(parents=True)
                selector = CausalRgbSelector()
                threshold_context = None
                paths = []
                for index, frame in enumerate(capture["rows"]):
                    sample = frame["sample_id"]
                    image_name = sample + "_rgb.png"
                    rgb_path = capture_path.parent / image_name
                    if (frame["frame_index"] != index
                            or sha(rgb_path) != frame["files"][image_name]):
                        raise RuntimeError("RGB source/frame mismatch")
                    original = np.asarray(Image.open(rgb_path).convert("RGB"))
                    rgb = original if condition == "ClearNoon_original" else apply_transform(
                        original, condition)
                    if threshold_context is None:
                        threshold_context = calibrate_road_context(rgb)
                    candidates = extract_relative_candidates(
                        rgb[:, :, ::-1].copy(), threshold=variant["min_positive_contrast"])
                    scores = [score_candidate_context(rgb, c, threshold_context)
                              for c in candidates]
                    accepted = [i for i, score in enumerate(scores) if score["accepted"]]
                    selected = selector.select([candidates[i] for i in accepted],
                                               timestamp_ns=frame["timestamp_ns"],
                                               image_width=rgb.shape[1])
                    record = {"schema": "quan-w1-local-contrast-prediction-v1",
                              "sample_id": sample, "frame_index": index,
                              "timestamp_ns": frame["timestamp_ns"],
                              "condition": condition, "variant": variant["id"],
                              "source_rgb_sha256": sha(rgb_path),
                              "transformed_rgb_raw_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                              "candidate_count": len(candidates), "candidates": candidates,
                              "no_pruning_indices": list(range(len(candidates))),
                              "context_selected_indices": sorted(accepted[i] for i in
                                                                 selected["selected_indices"]),
                              "context_scores": scores,
                              "context_reason_codes": selected["reason_codes"],
                              "numeric_ready": False, "warning_enabled": False}
                    path = directory / (sample + ".json")
                    with path.open("x", encoding="utf-8") as stream:
                        json.dump(record, stream, allow_nan=False)
                        stream.write("\n")
                    paths.append(path)
                    all_paths.append(path)
                combinations.append({"condition": condition, "variant": variant["id"],
                                     "frame_count": len(paths),
                                     "rgb_calibration": threshold_context,
                                     "prediction_listing_sha256": hashlib.sha256("".join(
                                         p.name + ":" + sha(p) + "\n" for p in paths
                                     ).encode()).hexdigest()})
        report = {"schema": "quan-w1-local-contrast-inference-v1",
                  "status": "DEVELOPMENT_PREDICTION_COMPLETE",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "claim_scope": "previously seen Town04 development only; not unseen confirmation",
                  "protocol_sha256": sha(protocol_path), "script_sha256": sha(Path(__file__)),
                  "prediction_record_total": len(all_paths), "combinations": combinations,
                  "predictor_inputs": ["RGB", "causal timestamps"],
                  "predictor_excluded_inputs": ["CARLA map", "semantic", "pose", "depth", "legal labels"],
                  "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(exc), "records_saved": len(all_paths)},
            indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "prediction_record_total": result["prediction_record_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
