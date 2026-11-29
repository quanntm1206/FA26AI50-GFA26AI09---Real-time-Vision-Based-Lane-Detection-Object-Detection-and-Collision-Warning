"""R2: compare RGB-only pruning using the *same frozen* Q2 assessments.

Selection is indexed into Q2's original candidate order; no new oracle
threshold/evaluator run is used to favor this candidate. This remains CARLA
simulator paint diagnostic, not false-positive or physical/legal ground truth.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def compare_selection(assessments: list[dict], selected_indices: list[int]) -> dict:
    if (not isinstance(assessments, list) or not isinstance(selected_indices, list)
            or len(selected_indices) != len(set(selected_indices))
            or any(not isinstance(index, int) or isinstance(index, bool)
                   or index < 0 or index >= len(assessments) for index in selected_indices)):
        raise ValueError("invalid selection indices")
    for assessment in assessments:
        if assessment.get("matched_side") not in ("left", "right", "unknown"):
            raise ValueError("invalid frozen assessment")
    original = {item["matched_side"] for item in assessments} - {"unknown"}
    selected = {assessments[index]["matched_side"] for index in selected_indices} - {"unknown"}
    original_unknown = sum(item["matched_side"] == "unknown" for item in assessments)
    selected_unknown = sum(assessments[index]["matched_side"] == "unknown"
                           for index in selected_indices)
    return {"original_sides": sorted(original), "selected_sides": sorted(selected),
            "lost_sides": sorted(original - selected),
            "original_unknown_count": original_unknown,
            "selected_unknown_count": selected_unknown,
            "removed_unknown_count": original_unknown - selected_unknown}


def compare(r0_manifest_path: Path, r1_manifest_path: Path,
            output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(r0_manifest_path.read_text(encoding="utf-8-sig"))
    inference = json.loads(r1_manifest_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-lane-r0-rgb-proposal-pruning-lock-v1"
            or protocol.get("status") != "SOURCE_AND_PROTOCOL_LOCKED"
            or inference.get("schema") != "quan-rgb-only-pruned-paint-inference-manifest-v1"
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("r0_manifest_sha256") != sha(r0_manifest_path)
            or inference.get("warning_enabled") is not False):
        raise RuntimeError("R0/R1 source binding mismatch")
    q2_path = Path(protocol["sources"]["q2"]["path"])
    classical_manifest_path = Path(protocol["sources"]["classical_manifest"]["path"])
    for key, path in (("q2", q2_path), ("classical_manifest", classical_manifest_path)):
        if sha(path) != protocol["sources"][key]["sha256"]:
            raise RuntimeError(f"R0 source hash mismatch: {key}")
    q2 = json.loads(q2_path.read_text(encoding="utf-8"))
    if (q2.get("schema") != "quan-lane-q-visible-paint-audit-v1"
            or q2.get("frame_count") != 30
            or q2.get("warning_enabled") is not False):
        raise RuntimeError("frozen Q2 evaluator scope mismatch")
    q2_records_path = Path(q2["records_path"])
    if sha(q2_records_path) != q2["records_sha256"]:
        raise RuntimeError("frozen Q2 raw record hash mismatch")
    source_records = [json.loads(line) for line in q2_records_path.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(source_records) != 30:
        raise RuntimeError("Q2 raw frame count mismatch")
    classical_manifest = json.loads(classical_manifest_path.read_text(encoding="utf-8"))
    source_dir = classical_manifest_path.parent / "predictions"
    pruned_dir = r1_manifest_path.parent / "predictions"
    classical_paths = sorted(source_dir.glob("*.json"))
    pruned_paths = sorted(pruned_dir.glob("*.json"))
    expected = {row["sample_id"] + ".json" for row in source_records}
    if ({path.name for path in classical_paths} != expected
            or {path.name for path in pruned_paths} != expected):
        raise RuntimeError("proposal prediction coverage mismatch")
    for paths, expected_listing in ((classical_paths, classical_manifest["prediction_listing_sha256"]),
                                    (pruned_paths, inference["prediction_listing_sha256"])):
        listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in paths
        ).encode()).hexdigest()
        if listing != expected_listing:
            raise RuntimeError("proposal prediction listing hash mismatch")
    classical = {path.stem: json.loads(path.read_text(encoding="utf-8"))
                 for path in classical_paths}
    pruned = {path.stem: json.loads(path.read_text(encoding="utf-8"))
              for path in pruned_paths}
    output_rows = []
    for original in source_records:
        sample = original["sample_id"]
        source = classical[sample]
        selected = pruned[sample]
        if (selected.get("sample_id") != sample
                or selected.get("frame_index") != original["frame_index"]
                or selected.get("timestamp_ns") != original["timestamp_ns"]
                or selected.get("image_sha256") != source["image_sha256"]
                or selected.get("source_prediction_sha256")
                != sha(source_dir / (sample + ".json"))
                or selected.get("warning_enabled") is not False
                or selected.get("lane_identity") != "unknown"):
            raise RuntimeError(f"pruned/source frame mismatch: {sample}")
        original_candidates = source["candidates"]
        selected_indices = selected["selected_original_indices"]
        if (len(original_candidates) != len(original["methods"]["rgb-classical"]["assessments"])
                or selected["candidates"] != [original_candidates[index]
                                             for index in selected_indices]):
            raise RuntimeError(f"pruned candidate order/content mismatch: {sample}")
        comparison = compare_selection(
            original["methods"]["rgb-classical"]["assessments"], selected_indices)
        output_rows.append({"sample_id": sample,
                            "frame_index": original["frame_index"],
                            "timestamp_ns": original["timestamp_ns"],
                            "selected_original_indices": selected_indices,
                            "rejected_original_indices": selected["rejected_original_indices"],
                            **comparison})
    if [row["frame_index"] for row in output_rows] != list(range(30)):
        raise RuntimeError("R2 frame ordering mismatch")
    gate = protocol["gate"]
    original_both = sum(len(row["original_sides"]) == 2 for row in output_rows)
    selected_both = sum(len(row["selected_sides"]) == 2 for row in output_rows)
    lost_side_frames = sum(bool(row["lost_sides"]) for row in output_rows)
    unknown_after = sum(row["selected_unknown_count"] for row in output_rows)
    removed_unknown = sum(row["removed_unknown_count"] for row in output_rows)
    base_shift = q2["method_summaries"]["rgb-classical"]["shifted_match_total"]
    # The selected set is a strict subset of original proposals. If original
    # shifted control matched zero, its subset cannot acquire a shifted match.
    diagnostic_pass = (selected_both >= gate["minimum_two_side_frames"]
                       and lost_side_frames <= gate["maximum_lost_existing_side_frames"]
                       and unknown_after <= gate["maximum_unknown_proposals"]
                       and base_shift <= gate["shifted_negative_control_matches_max"])
    output_dir.mkdir(parents=True)
    records = output_dir / "paired_pruning_records.jsonl"
    with records.open("x", encoding="utf-8") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {
        "schema": "quan-lane-r2-rgb-pruning-comparison-v1",
        "status": "DEVELOPMENT_DIAGNOSTIC_GATE_PASS" if diagnostic_pass else
                  "DEVELOPMENT_DIAGNOSTIC_GATE_FAIL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "Town04 Q2 same frozen map-conditioned CARLA paint assessments; not false-positive/physical/legal GT",
        "frame_count": len(output_rows),
        "r0_manifest_sha256": sha(r0_manifest_path),
        "r1_manifest_sha256": sha(r1_manifest_path),
        "q2_summary_sha256": sha(q2_path),
        "q2_records_sha256": sha(q2_records_path),
        "script_sha256": sha(Path(__file__)),
        "original_two_side_frames": original_both,
        "pruned_two_side_frames": selected_both,
        "lost_existing_side_frames": lost_side_frames,
        "unknown_proposals_after": unknown_after,
        "removed_unknown_proposals": removed_unknown,
        "shifted_control_original_matches": base_shift,
        "shifted_control_subset_upper_bound": base_shift,
        "diagnostic_gate": gate,
        "diagnostic_gate_pass": diagnostic_pass,
        "full_candidate_gate_status": "INCOMPLETE_NO_INDEPENDENT_FALSE_PROPOSAL_REFERENCE",
        "records_path": str(records), "records_sha256": sha(records),
        "physical_ground_truth": False, "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r0-manifest", type=Path, required=True)
    parser.add_argument("--r1-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.r0_manifest, args.r1_manifest, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "original_two_side_frames": result["original_two_side_frames"],
                      "pruned_two_side_frames": result["pruned_two_side_frames"],
                      "removed_unknown_proposals": result["removed_unknown_proposals"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
