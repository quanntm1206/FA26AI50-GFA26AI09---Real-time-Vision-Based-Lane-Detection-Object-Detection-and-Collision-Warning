"""Town04 simulator-only side-conditioned paint audit for two RGB predictors.

Map curves and semantic RoadLine enter this evaluator *after* prediction only.
No map/pose/depth/semantic field may enter the RGB candidate generators.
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
from scripts.validate_quan_carla_roadline_dynamic import sha, validate_capture


def classify_paint_alignment(points: list, left_mask: np.ndarray,
                             right_mask: np.ndarray, *, max_distance_px: float,
                             min_points: int, min_fraction: float) -> dict:
    if (left_mask.shape != right_mask.shape or left_mask.ndim != 2
            or not 0 <= min_fraction <= 1 or min_points <= 0 or max_distance_px <= 0):
        raise ValueError("invalid side paint assessment")
    if len(points) < min_points:
        return {"matched_side": "unknown", "reason_code": "TOO_FEW_POINTS",
                "left_fraction": None, "right_fraction": None,
                "physical_ground_truth": False}
    array = np.asarray(points, dtype=float)
    if (array.ndim != 2 or array.shape[1] < 2 or not np.isfinite(array).all()):
        raise ValueError("invalid pixel points")
    xy = np.rint(array[:, :2]).astype(np.int32)
    h, w = left_mask.shape
    if np.any(xy[:, 0] < 0) or np.any(xy[:, 0] >= w) or np.any(xy[:, 1] < 0) or np.any(xy[:, 1] >= h):
        raise ValueError("candidate point outside source image")
    fractions = []
    for mask in (left_mask, right_mask):
        if not np.any(mask):
            fractions.append(0.0)
            continue
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        fractions.append(float(np.mean(distance[xy[:, 1], xy[:, 0]] <= max_distance_px)))
    left, right = fractions
    if left >= min_fraction and left > right + 0.1:
        side, reason = "left", None
    elif right >= min_fraction and right > left + 0.1:
        side, reason = "right", None
    else:
        side, reason = "unknown", "PAINT_SIDE_AMBIGUOUS_OR_UNALIGNED"
    return {"matched_side": side, "reason_code": reason,
            "left_fraction": left, "right_fraction": right,
            "physical_ground_truth": False}


def _load_listing(manifest_path: Path, *, schema: str, capture_sha: str,
                  expected_names: set[str]) -> tuple[dict, dict[str, dict]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema") != schema or manifest.get("status") != "PREDICTION_COMPLETE"
            or manifest.get("capture_report_sha256") != capture_sha
            or "semantic RoadLine" not in manifest.get("predictor_excluded_inputs", [])):
        raise RuntimeError("RGB inference binding/scope mismatch")
    paths = sorted((manifest_path.parent / "predictions").glob("*.json"))
    if {path.name for path in paths} != expected_names:
        raise RuntimeError("RGB prediction count/identity mismatch")
    import hashlib

    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in paths
    ).encode()).hexdigest()
    if listing != manifest.get("prediction_listing_sha256"):
        raise RuntimeError("RGB prediction listing hash mismatch")
    return manifest, {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in paths}


def evaluate(capture_report_path: Path, map_summary_path: Path,
             component_summary_path: Path, frozen_manifest_path: Path,
             classical_manifest_path: Path, m0_manifest_path: Path,
             output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use a new run_id")
    validated = validate_capture(capture_report_path)
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    map_summary = json.loads(map_summary_path.read_text(encoding="utf-8"))
    components = json.loads(component_summary_path.read_text(encoding="utf-8"))
    protocol = json.loads(m0_manifest_path.read_text(encoding="utf-8-sig"))
    capture_sha = sha(capture_report_path)
    if (validated["status"] != "READY_FOR_SIMULATOR_DIAGNOSTIC"
            or capture.get("map") != "Carla/Maps/Town04_Opt"
            or map_summary.get("capture_report_sha256") != capture_sha
            or components.get("map_summary_sha256") != sha(map_summary_path)
            or components.get("capture_report_sha256") != capture_sha
            or protocol["sources"]["capture"]["sha256"] != capture_sha
            or protocol["sources"]["frozen_inference"]["sha256"] != sha(frozen_manifest_path)
            or protocol["sources"]["map_components"]["sha256"] != sha(component_summary_path)):
        raise RuntimeError("Town04 source/protocol binding mismatch")
    map_records_path = Path(map_summary["records_path"])
    if sha(map_records_path) != map_summary["records_sha256"]:
        raise RuntimeError("map-paint records hash mismatch")
    grouped = defaultdict(lambda: {"left": [], "right": []})
    for line in map_records_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            grouped[row["sample_id"]][row["side"]].append(row)
    expected = {row["sample_id"] + ".json" for row in capture["rows"]}
    frozen, frozen_rows = _load_listing(
        frozen_manifest_path, schema="quan-rgb-only-clrnet-dynamic-inference-v1",
        capture_sha=capture_sha, expected_names=expected)
    classical, classical_rows = _load_listing(
        classical_manifest_path, schema="quan-rgb-only-paint-inference-manifest-v1",
        capture_sha=capture_sha, expected_names=expected)
    if classical.get("m0_manifest_sha256") != sha(m0_manifest_path):
        raise RuntimeError("classical protocol hash mismatch")
    gate = protocol["predeclared_gate"]
    output = []
    for source in capture["rows"]:
        sample = source["sample_id"]
        mask_path = capture_report_path.parent / (sample + "_roadline_mask.png")
        if sha(mask_path) != source["files"][mask_path.name]:
            raise RuntimeError(f"mask source hash mismatch: {sample}")
        mask = cv2.imdecode(np.fromfile(str(mask_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (capture["camera"]["height"], capture["camera"]["width"]):
            raise RuntimeError(f"mask shape mismatch: {sample}")
        curves = {}
        for side in ("left", "right"):
            ordered = sorted(grouped[sample][side], key=lambda item: item["map_forward_distance_m"])
            if len(ordered) != len(map_summary["sample_distances_m"]):
                raise RuntimeError(f"map curve record count mismatch: {sample} {side}")
            curves[side] = [tuple(item["projected_pixel"]) for item in ordered
                            if item["projected_pixel"] is not None]
        assigned = assign_components(mask == 255, curves["left"], curves["right"],
                                     max_distance_px=components["parameters"]["max_component_to_map_distance_px"],
                                     margin_px=components["parameters"]["side_margin_px"])
        record = {"sample_id": sample, "frame_index": source["frame_index"],
                  "visible_assigned_sides": [side for side in ("left", "right")
                                             if assigned[side + "_pixels"] > 0],
                  "methods": {}}
        for name, prediction in (("frozen_clrnet", frozen_rows[sample]),
                                 ("rgb_classical", classical_rows[sample])):
            if (prediction.get("sample_id") != sample
                    or prediction.get("frame_index") != source["frame_index"]
                    or prediction.get("timestamp_ns") != source["timestamp_ns"]
                    or prediction.get("image_sha256") != source["files"][sample + "_rgb.png"]):
                raise RuntimeError(f"prediction frame/source mismatch: {name} {sample}")
            lanes = (prediction["pixel_lanes"] if name == "frozen_clrnet" else
                     [item["pixel_points"] for item in prediction["candidates"]])
            assessments = [classify_paint_alignment(
                lane, assigned["left_mask"], assigned["right_mask"],
                max_distance_px=gate["matched_paint_distance_px_max"],
                min_points=gate["min_valid_points_per_candidate"],
                min_fraction=gate["min_aligned_fraction_per_candidate"])
                for lane in lanes]
            matched = {item["matched_side"] for item in assessments}
            record["methods"][name] = {
                "candidate_count": len(lanes),
                "matched_sides": sorted(matched - {"unknown"}),
                "unmatched_candidate_count": sum(item["matched_side"] == "unknown"
                                                 for item in assessments),
                "assessments": assessments,
            }
        output.append(record)
    output_dir.mkdir(parents=True)
    records = output_dir / "paired_alignment_records.jsonl"
    with records.open("x", encoding="utf-8") as stream:
        for row in output:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    methods = {}
    for name in ("frozen_clrnet", "rgb_classical"):
        matched_counts = Counter()
        for row in output:
            for side in row["methods"][name]["matched_sides"]:
                matched_counts[side] += 1
        both = sum(len(row["methods"][name]["matched_sides"]) == 2 for row in output)
        unmatched_frames = sum(row["methods"][name]["unmatched_candidate_count"] > 0
                               for row in output)
        methods[name] = {
            "matched_side_frame_counts": dict(matched_counts),
            "two_matched_side_frames": both,
            "two_matched_side_frame_coverage": both / len(output),
            "unmatched_candidate_frames_proxy_not_ground_truth_fp": unmatched_frames,
            "any_candidate_frames": sum(row["methods"][name]["candidate_count"] > 0
                                        for row in output),
        }
    gain = (methods["rgb_classical"]["two_matched_side_frame_coverage"]
            - methods["frozen_clrnet"]["two_matched_side_frame_coverage"])
    classical_stats = methods["rgb_classical"]
    # An unmatched proposal is not necessarily a guardrail: it can be a paint
    # component omitted by the map-conditioned CARLA oracle. Never relabel it
    # as a false positive simply to populate the predeclared gate.
    two_side_pass = (gain >= gate["minimum_absolute_two_side_frame_gain"]
                     and classical_stats["two_matched_side_frame_coverage"]
                     >= gate["minimum_two_identity_frame_coverage"])
    false_guardrail_status = "NOT_EVALUATED_NO_GUARDRAIL_REFERENCE"
    gate_pass = False  # both clauses must be evaluated; one is unavailable
    summary = {
        "schema": "quan-rgb-paint-side-conditioned-evaluation-v1",
        "status": "DEVELOPMENT_CANDIDATE_GATE_INCOMPLETE" if two_side_pass else "DEVELOPMENT_CANDIDATE_GATE_FAIL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "CARLA Town04 map-conditioned paint diagnostic; NOT independent road GT",
        "frame_count": len(output), "method_metrics": methods,
        "two_side_coverage_gain": gain,
        "visible_assigned_side_frame_counts": {side: sum(side in row["visible_assigned_sides"]
                                                   for row in output) for side in ("left", "right")},
        "gate_pass": gate_pass, "two_side_gate_pass": two_side_pass,
        "false_guardrail_gate_status": false_guardrail_status,
        "gate": gate,
        "capture_report_sha256": capture_sha,
        "m0_manifest_sha256": sha(m0_manifest_path),
        "map_summary_sha256": sha(map_summary_path),
        "component_summary_sha256": sha(component_summary_path),
        "frozen_manifest_sha256": sha(frozen_manifest_path),
        "classical_manifest_sha256": sha(classical_manifest_path),
        "script_sha256": sha(Path(__file__)),
        "records_path": str(records), "records_sha256": sha(records),
        "physical_ground_truth": False, "legal_ground_truth": False,
        "metric_intrusion_gate_evaluated": False, "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--map-summary", type=Path, required=True)
    parser.add_argument("--component-summary", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--classical-manifest", type=Path, required=True)
    parser.add_argument("--m0-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.capture_report, args.map_summary, args.component_summary,
                      args.frozen_manifest, args.classical_manifest, args.m0_manifest,
                      args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"],
                      "method_metrics": result["method_metrics"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
