"""R1: deterministic RGB-only nearest-center proposal pruning on Town04 dev.

No CARLA oracle input, no forced left/right straddling, no metric warning.
The heuristic is research-only and preserves the original candidate records.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from scripts.infer_quan_rgb_dynamic import select_rgb_records
from scripts.validate_quan_carla_roadline_dynamic import sha


def select_candidates(candidates: list[dict], *, image_width: int,
                      maximum_candidates: int = 2) -> dict:
    if (not isinstance(candidates, list) or not isinstance(image_width, int)
            or image_width <= 0 or maximum_candidates != 2):
        raise ValueError("invalid candidate selection contract")
    center = image_width / 2
    for candidate in candidates:
        anchor = candidate.get("anchor_x_px")
        length = candidate.get("total_segment_length_px")
        if (not isinstance(anchor, (int, float)) or isinstance(anchor, bool)
                or not math.isfinite(anchor) or not 0 <= anchor < image_width):
            raise ValueError("invalid anchor")
        if (not isinstance(length, (int, float)) or isinstance(length, bool)
                or not math.isfinite(length) or length <= 0):
            raise ValueError("invalid segment length")
        if candidate.get("lane_identity") != "unknown":
            raise ValueError("candidate contains non-RGB lane identity")
    ranked = sorted(range(len(candidates)), key=lambda index: (
        abs(candidates[index]["anchor_x_px"] - center),
        -candidates[index]["total_segment_length_px"], index))
    selected = sorted(ranked[:maximum_candidates])
    rejected = sorted(set(range(len(candidates))) - set(selected))
    count = len(selected)
    reasons = ([] if count == 2 else
               ["ONE_BOUNDARY_ONLY", "IDENTITY_UNKNOWN"] if count == 1 else
               ["NO_BOUNDARY", "IDENTITY_UNKNOWN"])
    return {"selected_indices": selected, "rejected_indices": rejected,
            "reason_codes": reasons, "lane_identity": "unknown",
            "numeric_ready": False}


def prune(r0_manifest_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use a new run_id")
    protocol = json.loads(r0_manifest_path.read_text(encoding="utf-8-sig"))
    if (protocol.get("schema") != "quan-lane-r0-rgb-proposal-pruning-lock-v1"
            or protocol.get("status") != "SOURCE_AND_PROTOCOL_LOCKED"
            or protocol.get("warning_enabled") is not False):
        raise RuntimeError("R0 source/protocol lock invalid")
    classical_manifest_path = Path(protocol["sources"]["classical_manifest"]["path"])
    capture_report_path = Path(protocol["sources"]["capture"]["path"])
    for key, path in (("classical_manifest", classical_manifest_path),
                      ("capture", capture_report_path)):
        if sha(path) != protocol["sources"][key]["sha256"]:
            raise RuntimeError(f"R0 source hash mismatch: {key}")
    classical = json.loads(classical_manifest_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    if (classical.get("schema") != "quan-rgb-only-paint-inference-manifest-v1"
            or classical.get("status") != "PREDICTION_COMPLETE"
            or classical.get("capture_report_sha256") != sha(capture_report_path)
            or classical.get("warning_enabled") is not False
            or "semantic RoadLine" not in classical.get("predictor_excluded_inputs", [])):
        raise RuntimeError("frozen RGB classical source scope mismatch")
    frames = select_rgb_records(capture, capture_report_path.parent)
    if len(frames) != 30:
        raise RuntimeError("R0 frame count mismatch")
    source_dir = classical_manifest_path.parent / "predictions"
    source_paths = sorted(source_dir.glob("*.json"))
    if {path.name for path in source_paths} != {row["sample_id"] + ".json" for row in frames}:
        raise RuntimeError("source prediction coverage mismatch")
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in source_paths
    ).encode()).hexdigest()
    if listing != classical["prediction_listing_sha256"]:
        raise RuntimeError("frozen RGB prediction hash mismatch")
    by_id = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in source_paths}
    output_dir.mkdir(parents=True)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir()
    paths = []
    try:
        for frame in frames:
            sample = frame["sample_id"]
            source = by_id[sample]
            if (source.get("sample_id") != sample
                    or source.get("frame_index") != frame["frame_index"]
                    or source.get("timestamp_ns") != frame["timestamp_ns"]
                    or source.get("image_sha256") != frame["image_sha256"]
                    or source.get("warning_enabled") is not False):
                raise RuntimeError(f"classical frame/source mismatch: {sample}")
            candidates = source["candidates"]
            selected = select_candidates(candidates, image_width=capture["camera"]["width"])
            record = {"schema": "quan-rgb-only-pruned-paint-candidates-v1",
                      "sample_id": sample, "frame_index": frame["frame_index"],
                      "timestamp_ns": frame["timestamp_ns"],
                      "image_sha256": frame["image_sha256"],
                      "source_prediction_sha256": sha(source_dir / (sample + ".json")),
                      "original_candidate_count": len(candidates),
                      "selected_candidate_count": len(selected["selected_indices"]),
                      "selected_original_indices": selected["selected_indices"],
                      "rejected_original_indices": selected["rejected_indices"],
                      "candidates": [candidates[index] for index in selected["selected_indices"]],
                      "reason_codes": selected["reason_codes"],
                      "lane_identity": "unknown", "numeric_ready": False,
                      "warning_enabled": False}
            path = predictions_dir / (sample + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        output_listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in paths
        ).encode()).hexdigest()
        summary = {"schema": "quan-rgb-only-pruned-paint-inference-manifest-v1",
                   "status": "PREDICTION_COMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "claim_scope": "Town04 RGB-only proposal pruning; no simulator/physical/legal ground truth",
                   "r0_manifest_sha256": sha(r0_manifest_path),
                   "capture_report_sha256": sha(capture_report_path),
                   "source_classical_manifest_sha256": sha(classical_manifest_path),
                   "source_prediction_listing_sha256": listing,
                   "prediction_listing_sha256": output_listing,
                   "script_sha256": sha(Path(__file__)),
                   "frame_count": len(paths),
                   "selected_candidate_total": sum(
                       len(json.loads(path.read_text(encoding="utf-8"))["candidates"])
                       for path in paths),
                   "predictor_inputs": ["RGB-only frozen classical proposal geometry"],
                   "predictor_excluded_inputs": ["CARLA map", "CARLA pose",
                                                 "semantic RoadLine", "CARLA depth",
                                                 "marking metadata", "posthoc evaluator side labels"],
                   "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(error),
             "predictions_saved": len(paths)}, indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r0-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prune(args.r0_manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "selected_candidate_total": result["selected_candidate_total"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
