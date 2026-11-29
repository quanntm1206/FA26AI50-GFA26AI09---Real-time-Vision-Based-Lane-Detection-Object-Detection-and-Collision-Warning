"""Paired simulator-only paint audit of frozen LaneATT/UFLD on Town04 RGB.

Reuses the M2 side-conditioned pixel assessor. Map/semantic data are evaluator
inputs only and cannot become predictor-side lane identity or physical GT.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.analyze_quan_paint_components import assign_components
from scripts.evaluate_quan_rgb_paint_candidates import classify_paint_alignment, _load_listing
from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


def side_coverage_decision(*, coverage: float, frozen_coverage: float,
                           min_coverage: float, min_gain: float) -> dict:
    if not all(0 <= value <= 1 for value in (
            coverage, frozen_coverage, min_coverage, min_gain)):
        raise ValueError("coverage/gate out of range")
    passed = coverage >= min_coverage and coverage - frozen_coverage >= min_gain
    return {"development_side_coverage_pass": passed,
            "full_candidate_gate_status": (
                "INCOMPLETE_FALSE_GUARDRAIL_REFERENCE" if passed else
                "FAIL_LOW_SIDE_COVERAGE"),
            "warning_enabled": False}


def evaluate(capture_report_path: Path, map_summary_path: Path,
             component_summary_path: Path, m2_summary_path: Path,
             p0_manifest_path: Path, laneatt_manifest_path: Path,
             ufld_manifest_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    validated = validate_capture(capture_report_path)
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    map_summary = json.loads(map_summary_path.read_text(encoding="utf-8"))
    components = json.loads(component_summary_path.read_text(encoding="utf-8"))
    previous = json.loads(m2_summary_path.read_text(encoding="utf-8"))
    protocol = json.loads(p0_manifest_path.read_text(encoding="utf-8-sig"))
    capture_sha = sha(capture_report_path)
    if (validated.get("status") != "READY_FOR_SIMULATOR_DIAGNOSTIC"
            or capture.get("map") != "Carla/Maps/Town04_Opt"
            or protocol.get("status") != "SOURCE_LOCKED"
            or protocol.get("development_capture_sha256") != capture_sha
            or map_summary.get("capture_report_sha256") != capture_sha
            or components.get("map_summary_sha256") != sha(map_summary_path)
            or components.get("capture_report_sha256") != capture_sha
            or previous.get("schema") != "quan-rgb-paint-side-conditioned-evaluation-v1"
            or previous.get("capture_report_sha256") != capture_sha
            or previous.get("map_summary_sha256") != sha(map_summary_path)
            or previous.get("component_summary_sha256") != sha(component_summary_path)):
        raise RuntimeError("P0/M2 source binding mismatch")
    map_records_path = Path(map_summary["records_path"])
    if sha(map_records_path) != map_summary["records_sha256"]:
        raise RuntimeError("map-paint record hash mismatch")
    grouped = defaultdict(lambda: {"left": [], "right": []})
    for line in map_records_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            grouped[row["sample_id"]][row["side"]].append(row)
    expected = {row["sample_id"] + ".json" for row in capture["rows"]}
    model_paths = {"laneatt-r18": laneatt_manifest_path,
                   "ufld-r18": ufld_manifest_path}
    manifests, predictions = {}, {}
    for name, path in model_paths.items():
        manifest, rows = _load_listing(
            path, schema="quan-rgb-only-frozen-comparator-manifest-v1",
            capture_sha=capture_sha, expected_names=expected)
        if (manifest.get("model") != name
                or manifest.get("p0_manifest_sha256") != sha(p0_manifest_path)
                or manifest.get("invalid_coordinate_frames") != 0
                or manifest.get("onnx_sha256")
                != protocol["models"][name]["checks"]["onnx"]["expected_sha256"]):
            raise RuntimeError(f"frozen comparator provenance/coordinate mismatch: {name}")
        manifests[name], predictions[name] = manifest, rows
    lock = protocol["protocol"]
    output = []
    for source in capture["rows"]:
        sample = source["sample_id"]
        mask_path = capture_report_path.parent / (sample + "_roadline_mask.png")
        if sha(mask_path) != source["files"][mask_path.name]:
            raise RuntimeError(f"semantic mask hash mismatch: {sample}")
        mask = cv2.imdecode(np.fromfile(str(mask_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (capture["camera"]["height"], capture["camera"]["width"]):
            raise RuntimeError(f"semantic mask shape mismatch: {sample}")
        curves = {}
        for side in ("left", "right"):
            ordered = sorted(grouped[sample][side], key=lambda row: row["map_forward_distance_m"])
            if len(ordered) != len(map_summary["sample_distances_m"]):
                raise RuntimeError(f"map point count mismatch: {sample} {side}")
            curves[side] = [tuple(row["projected_pixel"]) for row in ordered
                            if row["projected_pixel"] is not None]
        assigned = assign_components(mask == 255, curves["left"], curves["right"],
                                     max_distance_px=components["parameters"]["max_component_to_map_distance_px"],
                                     margin_px=components["parameters"]["side_margin_px"])
        record = {"sample_id": sample, "frame_index": source["frame_index"],
                  "visible_assigned_sides": [side for side in ("left", "right")
                                             if assigned[side + "_pixels"] > 0],
                  "methods": {}}
        for name in model_paths:
            prediction = predictions[name][sample]
            if (prediction.get("sample_id") != sample
                    or prediction.get("frame_index") != source["frame_index"]
                    or prediction.get("timestamp_ns") != source["timestamp_ns"]
                    or prediction.get("image_sha256") != source["files"][sample + "_rgb.png"]
                    or prediction.get("model") != name
                    or prediction.get("coordinate_check", {}).get("status") != "IN_BOUNDS"):
                raise RuntimeError(f"prediction/source mismatch: {name} {sample}")
            assessments = [classify_paint_alignment(
                lane, assigned["left_mask"], assigned["right_mask"],
                max_distance_px=lock["matched_paint_distance_px_max"],
                min_points=lock["min_valid_points_per_candidate"],
                min_fraction=lock["min_aligned_fraction_per_candidate"])
                for lane in prediction["pixel_lanes"]]
            matched = {assessment["matched_side"] for assessment in assessments} - {"unknown"}
            record["methods"][name] = {
                "candidate_count": len(prediction["pixel_lanes"]),
                "matched_sides": sorted(matched),
                "unmatched_candidate_count": sum(assessment["matched_side"] == "unknown"
                                                 for assessment in assessments),
                "assessments": assessments,
            }
        output.append(record)
    output_dir.mkdir(parents=True)
    records = output_dir / "paired_alignment_records.jsonl"
    with records.open("x", encoding="utf-8") as stream:
        for row in output:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    baseline_coverage = previous["method_metrics"]["frozen_clrnet"]["two_matched_side_frame_coverage"]
    results = {}
    for name in model_paths:
        counts = Counter(side for row in output for side in row["methods"][name]["matched_sides"])
        both = sum(len(row["methods"][name]["matched_sides"]) == 2 for row in output)
        coverage = both / len(output)
        results[name] = {"matched_side_frame_counts": dict(counts),
                         "two_matched_side_frames": both,
                         "two_matched_side_frame_coverage": coverage,
                         "any_candidate_frames": sum(row["methods"][name]["candidate_count"] > 0
                                                     for row in output),
                         "unmatched_candidate_frames_proxy_not_ground_truth_fp": sum(
                             row["methods"][name]["unmatched_candidate_count"] > 0
                             for row in output),
                         **side_coverage_decision(
                             coverage=coverage, frozen_coverage=baseline_coverage,
                             min_coverage=lock["two_side_coverage_gate"],
                             min_gain=lock["minimum_absolute_gain_over_clrnet"])}
    summary = {
        "schema": "quan-frozen-comparator-side-conditioned-evaluation-v1",
        "status": "DEVELOPMENT_SIMULATOR_DIAGNOSTIC_ONLY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "Town04 map-conditioned CARLA paint; not road/physical/legal GT",
        "frame_count": len(output),
        "baseline_frozen_clrnet": previous["method_metrics"]["frozen_clrnet"],
        "baseline_rgb_classical": previous["method_metrics"]["rgb_classical"],
        "models": results,
        "capture_report_sha256": capture_sha,
        "map_summary_sha256": sha(map_summary_path),
        "component_summary_sha256": sha(component_summary_path),
        "m2_summary_sha256": sha(m2_summary_path),
        "p0_manifest_sha256": sha(p0_manifest_path),
        "inference_manifest_sha256": {name: sha(path) for name, path in model_paths.items()},
        "script_sha256": sha(Path(__file__)),
        "records_path": str(records), "records_sha256": sha(records),
        "false_guardrail_gate_status": "NOT_EVALUATED_NO_INDEPENDENT_REFERENCE",
        "physical_ground_truth": False, "metric_intrusion_gate_evaluated": False,
        "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture-report", "map-summary", "component-summary",
                 "m2-summary", "p0-manifest", "laneatt-manifest",
                 "ufld-manifest", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.capture_report, args.map_summary, args.component_summary,
                      args.m2_summary, args.p0_manifest, args.laneatt_manifest,
                      args.ufld_manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "models": result["models"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
