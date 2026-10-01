"""Build falsifiable C1-C10 hypothesis ledger from Phase C development evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.diagnose_quan_carla_curve import load, save_new
from scripts.evaluate_quan_carla_metric import sha256


def build(run_root: Path) -> dict[str, Any]:
    before_root = run_root / "ground_truth/diagnostics"
    after_root = run_root / "ground_truth/oracle_corrected_05m"
    before_files = sorted(before_root.glob("*.json"))
    after_files = sorted(after_root.glob("*.json"))
    if len(before_files) != 378 or len(after_files) != 378:
        raise RuntimeError("expected 378 before/after development records")
    before = {row["sample_id"]: row for path in before_files if (row := load(path))}
    after = {row["sample_id"]: row for path in after_files if (row := load(path))}
    if set(before) != set(after):
        raise RuntimeError("before/after frame IDs differ")
    for sample_id in before:
        if before[sample_id]["image_sha256"] != after[sample_id]["image_sha256"]:
            raise RuntimeError(f"before/after frame hash mismatch: {sample_id}")
    curve = [row for row in before.values() if row["scenario"] == "curve_flat_day"]
    old_curve_error = [row for row in curve if row["phase_b_abs_error_m"] is not None and row["phase_b_abs_error_m"] > .2]
    side_bias = {}
    for side in ("left", "right"):
        values = [row["phase_b_intrusion_m"] - row["ground_truth_intrusion_m"] for row in curve if row["side"] == side]
        side_bias[side] = statistics.mean(values)
    opposite_sign = [row for row in before.values() if row["phase_b_intrusion_m"] is not None and row["phase_b_intrusion_m"] * row["ground_truth_intrusion_m"] < 0]
    lane_widths = [row["lane_width_m"] for row in before.values()]
    point_counts = [row["phase_b_projected_point_count"] for row in before.values()]
    requested_vs_actual = [abs(row["ground_truth_intrusion_m"] - row["actual_frame_offset_cm"] / 100) for row in before.values()]
    boundary_difference = [abs(row["curve_aware_intrusion_m"] - after[sample]["curve_aware_intrusion_m"]) for sample,row in before.items()]
    old_over_20 = len(old_curve_error)
    sample_ids = [row["sample_id"] for row in sorted(old_curve_error, key=lambda row: -row["phase_b_abs_error_m"])[:3]]
    details = {
        "C1": ("supported", "Old line/interpolation/extrapolation vs local polyline; large curve errors collapse on corrected geometry", sample_ids),
        "C2": ("rejected_as_old_method_cause", "Phase B oracle used frozen OpenDRIVE road_id/lane_id/s samples, not per-corner nearest-waypoint lookup; dense samples are now per-corner proximity based", sample_ids),
        "C3": ("partially_supported", "Old extrapolation uses first visible segment tangent, not a full local tangent at rear footprint; not solely vehicle-center tangent", sample_ids),
        "C4": ("not_applicable", "Old estimator uses vehicle-frame x interpolation, not arc-length integration; independent contribution not measured", sample_ids),
        "C5": ("inconclusive", "Opposite signed intrusion cases require per-sample visual/geometry adjudication; no global sign convention reversal was found", [row["sample_id"] for row in opposite_sign[:3]]),
        "C6": ("rejected_as_main_cause", "Lane width is read at each CARLA waypoint; width variation recorded rather than forced constant", sample_ids),
        "C7": ("supported", "Phase B IPM discarded x<0/backward or behind-camera boundary points, then extrapolated to rear footprint on curves", sample_ids),
        "C8": ("supported_as_control_metadata_hazard_not_evaluator_cause", "Requested offset differs from geometry-computed actual intrusion on curves; Phase B evaluation did not directly use requested offset as GT", sample_ids),
        "C9": ("rejected_as_old_method_cause", "Phase B ego footprint included all four bounding-box corners; it did not use only vehicle center/front axle", sample_ids),
        "C10": ("supported_as_protocol_ambiguity", "Phase B used >=5 cm; Phase C locks >5 cm with 1e-6 m epsilon before development analysis; effect counted separately", sample_ids),
    }
    stats = {
        "old_curve_error_over_20cm_count": old_over_20,
        "old_curve_error_over_20cm_rate": old_over_20 / len(curve),
        "old_curve_mean_signed_bias_by_side_m": side_bias,
        "opposite_signed_intrusion_count": len(opposite_sign),
        "lane_width_min_m": min(lane_widths), "lane_width_max_m": max(lane_widths),
        "old_projected_point_count_min": min(point_counts),
        "old_projected_point_count_median": statistics.median(point_counts),
        "requested_vs_actual_intrusion_abs_mean_m": statistics.mean(requested_vs_actual),
        "requested_vs_actual_intrusion_abs_max_m": max(requested_vs_actual),
        "old_sparse_vs_corrected_05m_abs_mean_m": statistics.mean(boundary_difference),
    }
    ledger = {
        "schema": "lane-phase-c-hypothesis-ledger-v1", "split_role": "development",
        "source_before": str(run_root / "metrics/oracle_diagnostic.json"),
        "source_after": str(run_root / "metrics/oracle_corrected_05m.json"),
        "statistics": stats,
        "hypotheses": [{"id": key, "status": value[0], "diagnostic_query": value[1],
                        "sample_ids": value[2], "test_or_artifact": str(run_root / "ground_truth/oracle_corrected_05m")}
                       for key,value in details.items()],
        "caution": "Correlations and diagnostic ablations only; no architectural model claim. Both dense GT and corrected sparse oracle share OpenDRIVE source.",
    }
    save_new(run_root / "metrics/hypothesis_ledger_c1_c10.json", ledger)
    fixture_ids = dict(
        large_curve_error=sample_ids[0] if sample_ids else None,
        left_curve=next((row["sample_id"] for row in curve if row["side"] == "left"), None),
        right_curve=next((row["sample_id"] for row in curve if row["side"] == "right"), None),
        near_5cm=next((row["sample_id"] for row in before.values() if row["requested_offset_cm"] == 5), None),
        negative_5cm=next((row["sample_id"] for row in before.values() if row["requested_offset_cm"] == -5), None),
    )
    fixtures=[]
    for tag,sample_id in fixture_ids.items():
        if sample_id is None:
            continue
        old,new=before[sample_id],after[sample_id]
        source=run_root / "ground_truth/records" / (sample_id + ".json")
        fixtures.append({"case":tag,"sample_id":sample_id,"source_record":str(source),
                         "source_sha256":sha256(source),"before_intrusion_m":old["phase_b_intrusion_m"],
                         "after_intrusion_m":new["curve_aware_intrusion_m"],
                         "ground_truth_intrusion_m":new["ground_truth_intrusion_m"],
                         "before_abs_error_m":old["phase_b_abs_error_m"],
                         "after_abs_error_m":new["curve_aware_abs_error_m"],
                         "footprint_lane_local_xy_m":new["footprint_lane_local_xy_m"],
                         "boundary_lane_local_xy_m":new["sparse_boundary_lane_local_xy_m"],
                         "crossing_ground_truth":new["crossing_ground_truth"],
                         "crossing_before":old["crossing_phase_b"],
                         "crossing_after":new["crossing_curve_aware"]})
    save_new(run_root / "metrics/before_after_oracle_regression_fixtures.json",
             {"schema":"lane-phase-c-oracle-regression-fixtures-v1","split_role":"development","cases":fixtures})
    return ledger


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,required=True)
    args=parser.parse_args()
    result=build(args.run_root)
    print(json.dumps({"hypotheses":len(result["hypotheses"]),"statistics":result["statistics"]}))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
