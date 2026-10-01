"""Q1/Q2: re-score frozen RGB outputs on paint-visible CARLA rows only.

This is a simulator evaluator. Map/semantic/depth never enter predictors.
Post-hoc side matches do not establish independent road or physical GT.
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
from scripts.evaluate_quan_rgb_paint_candidates import _load_listing
from scripts.evaluate_quan_visible_paint import classify_side
from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


PREDICTORS = {
    "clrnet-r18": ("frozen_manifest", "quan-rgb-only-clrnet-dynamic-inference-v1"),
    "rgb-classical": ("classical_manifest", "quan-rgb-only-paint-inference-manifest-v1"),
    "laneatt-r18": ("laneatt_manifest", "quan-rgb-only-frozen-comparator-manifest-v1"),
    "ufld-r18": ("ufld_manifest", "quan-rgb-only-frozen-comparator-manifest-v1"),
}


def _load_locked_sources(q0_manifest_path: Path) -> tuple[dict, dict[str, Path]]:
    q0 = json.loads(q0_manifest_path.read_text(encoding="utf-8-sig"))
    if (q0.get("schema") != "quan-lane-q0-visible-paint-protocol-v1"
            or q0.get("status") != "SOURCE_AND_METRIC_PROTOCOL_LOCKED"
            or q0.get("development") != "Town04 right__cross 30 frames"):
        raise RuntimeError("Q0 protocol/source lock invalid")
    paths = {}
    for name, item in q0["sources"].items():
        path = Path(item["path"])
        if sha(path) != item["sha256"]:
            raise RuntimeError(f"Q0 source hash mismatch: {name}")
        paths[name] = path
    if q0.get("warning_enabled") is not False:
        raise RuntimeError("Q0 warning gate invalid")
    return q0, paths


def _prediction_lanes(model: str, prediction: dict, source: dict) -> list:
    sample = source["sample_id"]
    if (prediction.get("sample_id") != sample
            or prediction.get("frame_index") != source["frame_index"]
            or prediction.get("timestamp_ns") != source["timestamp_ns"]
            or prediction.get("image_sha256") != source["files"][sample + "_rgb.png"]
            or prediction.get("warning_enabled", False) is not False):
        raise RuntimeError(f"RGB prediction/source mismatch: {model} {sample}")
    if model == "rgb-classical":
        lanes = [candidate["pixel_points"] for candidate in prediction["candidates"]]
        if any(candidate.get("lane_identity") != "unknown"
               for candidate in prediction["candidates"]):
            raise RuntimeError("classical predictor claimed oracle lane identity")
    else:
        lanes = prediction["pixel_lanes"]
    if model in ("laneatt-r18", "ufld-r18"):
        if (prediction.get("model") != model
                or prediction.get("lane_identity") != "unknown"
                or prediction.get("coordinate_check", {}).get("status") != "IN_BOUNDS"):
            raise RuntimeError(f"frozen comparator identity/coordinate contract mismatch: {model}")
    return lanes


def evaluate(q0_manifest_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    q0, source_paths = _load_locked_sources(q0_manifest_path)
    capture_path = source_paths["capture"]
    validated = validate_capture(capture_path)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    map_summary = json.loads(source_paths["map_summary"].read_text(encoding="utf-8"))
    components = json.loads(source_paths["component_summary"].read_text(encoding="utf-8"))
    if (validated.get("status") != "READY_FOR_SIMULATOR_DIAGNOSTIC"
            or capture.get("map") != "Carla/Maps/Town04_Opt"
            or capture.get("frame_count") != 30
            or map_summary.get("capture_report_sha256") != sha(capture_path)
            or components.get("map_summary_sha256") != sha(source_paths["map_summary"])
            or components.get("capture_report_sha256") != sha(capture_path)):
        raise RuntimeError("Town04 paired source binding mismatch")
    map_records_path = Path(map_summary["records_path"])
    if sha(map_records_path) != map_summary["records_sha256"]:
        raise RuntimeError("map-paint raw record hash mismatch")
    by_sample = defaultdict(lambda: {"left": [], "right": []})
    for line in map_records_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            by_sample[item["sample_id"]][item["side"]].append(item)
    expected = {row["sample_id"] + ".json" for row in capture["rows"]}
    predictions = {}
    manifests = {}
    for name, (key, schema) in PREDICTORS.items():
        manifest, records = _load_listing(source_paths[key], schema=schema,
                                          capture_sha=sha(capture_path),
                                          expected_names=expected)
        if manifest.get("warning_enabled") is not False:
            raise RuntimeError(f"predictor manifest warning gate mismatch: {name}")
        if name in ("laneatt-r18", "ufld-r18") and (
                manifest.get("model") != name
                or manifest.get("invalid_coordinate_frames") != 0):
            raise RuntimeError(f"comparator source mismatch: {name}")
        predictions[name], manifests[name] = records, manifest
    gate = q0["metric"]
    kwargs = {"max_distance_px": gate["row_distance_px_max"],
              "min_visible_overlap_rows": gate["min_visible_overlap_rows"],
              "min_paint_row_recall": gate["min_paint_row_recall"],
              "min_conditional_alignment": gate["min_conditional_alignment"]}
    output_rows = []
    for source in capture["rows"]:
        sample = source["sample_id"]
        mask_path = capture_path.parent / (sample + "_roadline_mask.png")
        if sha(mask_path) != source["files"][mask_path.name]:
            raise RuntimeError(f"RoadLine mask hash mismatch: {sample}")
        mask = cv2.imdecode(np.fromfile(str(mask_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (capture["camera"]["height"], capture["camera"]["width"]):
            raise RuntimeError(f"RoadLine mask dimensions mismatch: {sample}")
        curves = {}
        for side in ("left", "right"):
            ordered = sorted(by_sample[sample][side], key=lambda item: item["map_forward_distance_m"])
            if len(ordered) != len(map_summary["sample_distances_m"]):
                raise RuntimeError(f"map point coverage mismatch: {sample} {side}")
            curves[side] = [tuple(item["projected_pixel"]) for item in ordered
                            if item["projected_pixel"] is not None]
        assigned = assign_components(
            mask == 255, curves["left"], curves["right"],
            max_distance_px=components["parameters"]["max_component_to_map_distance_px"],
            margin_px=components["parameters"]["side_margin_px"])
        left_mask, right_mask = assigned["left_mask"], assigned["right_mask"]
        record = {"sample_id": sample, "frame_index": source["frame_index"],
                  "timestamp_ns": source["timestamp_ns"],
                  "paint_visible_rows": {
                      "left": int(np.count_nonzero(np.any(left_mask, axis=1))),
                      "right": int(np.count_nonzero(np.any(right_mask, axis=1)))},
                  "methods": {}}
        for name in PREDICTORS:
            lanes = _prediction_lanes(name, predictions[name][sample], source)
            assessments = [classify_side(lane, left_mask, right_mask, **kwargs)
                           for lane in lanes]
            sides = sorted({item["matched_side"] for item in assessments} - {"unknown"})
            # Shift is a diagnostic negative control, not a training input.
            shifted_assessments = []
            for lane in lanes:
                if lane and all(float(point[0]) + 100 < mask.shape[1] for point in lane):
                    shifted = [[float(point[0]) + 100, float(point[1])] for point in lane]
                    shifted_assessments.append(classify_side(
                        shifted, left_mask, right_mask, **kwargs)["matched_side"])
            record["methods"][name] = {
                "candidate_count": len(lanes), "matched_sides": sides,
                "ambiguous_candidate_count": sum(
                    item["reason_code"] == "AMBIGUOUS_BOTH_SIDES" for item in assessments),
                "unknown_candidate_count": sum(
                    item["matched_side"] == "unknown" for item in assessments),
                "shifted_valid_candidate_count": len(shifted_assessments),
                "shifted_match_count": sum(side != "unknown" for side in shifted_assessments),
                "assessments": assessments,
            }
        output_rows.append(record)
    output_dir.mkdir(parents=True)
    record_path = output_dir / "visible_paint_records.jsonl"
    with record_path.open("x", encoding="utf-8") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    method_summaries = {}
    for name in PREDICTORS:
        side_counts = Counter(side for row in output_rows
                              for side in row["methods"][name]["matched_sides"])
        both = sum(len(row["methods"][name]["matched_sides"]) == 2
                   for row in output_rows)
        method_summaries[name] = {
            "matched_side_frame_counts": dict(side_counts),
            "two_matched_side_frames": both,
            "two_matched_side_coverage_all_frames": both / len(output_rows),
            "any_candidate_frames": sum(row["methods"][name]["candidate_count"] > 0
                                        for row in output_rows),
            "ambiguous_candidate_total": sum(row["methods"][name]["ambiguous_candidate_count"]
                                             for row in output_rows),
            "unknown_candidate_total": sum(row["methods"][name]["unknown_candidate_count"]
                                           for row in output_rows),
            "shifted_valid_candidate_total": sum(row["methods"][name]["shifted_valid_candidate_count"]
                                                 for row in output_rows),
            "shifted_match_total": sum(row["methods"][name]["shifted_match_count"]
                                       for row in output_rows),
        }
    frozen = method_summaries["clrnet-r18"]["two_matched_side_coverage_all_frames"]
    for metrics in method_summaries.values():
        metrics["side_coverage_gain_over_frozen"] = (
            metrics["two_matched_side_coverage_all_frames"] - frozen)
        metrics["predeclared_side_coverage_gate_pass"] = (
            metrics["two_matched_side_coverage_all_frames"]
            >= gate["min_all_frame_two_side_coverage"]
            and metrics["side_coverage_gain_over_frozen"]
            >= gate["min_absolute_gain_over_frozen_clrnet"])
    summary = {
        "schema": "quan-lane-q-visible-paint-audit-v1",
        "status": "DEVELOPMENT_SIMULATOR_DIAGNOSTIC_ONLY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "Town04 30-frame map-conditioned CARLA paint diagnostic, not physical/road/legal GT",
        "frame_count": len(output_rows),
        "q0_manifest_sha256": sha(q0_manifest_path),
        "source_manifest_sha256": {name: sha(source_paths[key])
                                   for name, (key, _) in PREDICTORS.items()},
        "script_sha256": sha(Path(__file__)),
        "metric_protocol": gate,
        "method_summaries": method_summaries,
        "paint_visible_side_frames": {side: sum(row["paint_visible_rows"][side] > 0
                                               for row in output_rows)
                                      for side in ("left", "right")},
        "records_path": str(record_path), "records_sha256": sha(record_path),
        "predictor_identity_inferred": False,
        "physical_ground_truth": False, "legal_ground_truth": False,
        "metric_intrusion_gate_evaluated": False,
        "false_guardrail_gate_status": "NOT_EVALUATED_NO_INDEPENDENT_REFERENCE",
        "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q0-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.q0_manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "method_summaries": result["method_summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
