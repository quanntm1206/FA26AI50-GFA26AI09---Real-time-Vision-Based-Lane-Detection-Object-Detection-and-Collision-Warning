"""Pre-register curve/dashed decoder ablation before new CARLA capture."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


ROUTES = {
    "validation": [
        ("Town04_Opt", 18, 918, "SoftRainSunset"),
        ("Town05_Opt", 45, 945, "ClearNoon"),
    ],
    "label_quality_fallback_only": [
        ("Town05_Opt", 30, 930, "ClearNoon"),
    ],
    "confirmation": [
        ("Town05_Opt", 42, 1042, "SoftRainSunset"),
    ],
}


def lock(z_decision_path: Path, curvature_path: Path, selection_path: Path,
         output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("AA protocol exists")
    z = json.loads(z_decision_path.read_text(encoding="utf-8"))
    curvature = json.loads(curvature_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (z.get("status") != "NO_GO_DEVELOPMENT"
            or curvature.get("status") != "METADATA_ONLY_NOT_RENDER_VERIFIED"
            or selection.get("status") != "VALIDATION_SELECTED_CHECKPOINT_FROZEN"
            or selection["selection"]["epoch"] != 6
            or selection["selection"]["threshold"] != 0.7
            or selection["selection"]["checkpoint_sha256"] != z["model"][
                "checkpoint_sha256"]):
        raise RuntimeError("AA frozen-source mismatch")
    planned = {}
    for split, rows in ROUTES.items():
        planned[split] = []
        for map_name, road_id, seed, weather in rows:
            route = next((r for r in curvature["maps"][map_name]["candidates"]
                          if r["road_id"] == road_id), None)
            if route is None:
                raise RuntimeError(f"AA route missing: {map_name}/{road_id}")
            planned[split].append({"map": map_name, "road_id": road_id,
                                   "lane_id": -1, "station_m": route["station_m"],
                                   "seed": seed, "weather": weather,
                                   "side": "right", "maneuver": "cross",
                                   "frames": 30,
                                   "turn_total_abs_deg_metadata":
                                       route["turn_total_abs_deg"],
                                   "marking_metadata_not_visible_gt": {
                                       "left": route["left_marking"],
                                       "right": route["right_marking"]},
                                   "render_verified": False})
    output = {"schema": "quan-aa0-curve-decoder-protocol-v1",
              "status": "PRE_REGISTERED_BEFORE_NEW_CAPTURE_OR_DECODER_SCORING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "sources": {"z_decision": {"path": str(z_decision_path),
                                          "sha256": sha(z_decision_path)},
                          "curvature_inventory": {"path": str(curvature_path),
                                                  "sha256": sha(curvature_path)},
                          "selection": {"path": str(selection_path),
                                        "sha256": sha(selection_path)},
                          "decoder_v2": {"path": str(Path(__file__).with_name(
                              "quan_z_roadline_decoder_v2.py")),
                                         "sha256": sha(Path(__file__).with_name(
                                             "quan_z_roadline_decoder_v2.py"))}},
              "historical_diagnostic_not_for_tuning": [
                  "Town04 road5", "Town05 road19", "Town04 road8", "Town05 road38"],
              "routes": planned,
              "quality_gate_before_decoder_scoring": {
                  "capture_complete_frames": 30,
                  "min_both_visible_reference_frames": 25,
                  "min_assigned_pixel_fraction": 0.60,
                  "rgb_mask_tag_hash_registration_required": True,
                  "fallback_only_if_Town05_road45_label_quality_fails": True},
              "candidate_methods": ["frozen_v2", "graph_dash_link", "spline_visible_fit"],
              "search_space": {
                  "graph_gap_rows": [120, 180, 240],
                  "graph_curvature_penalty": [0.5, 1.0],
                  "spline_degree": [2, 3],
                  "max_parameter_combinations_total": 12,
                  "validation_only_selection": True},
              "gate_before_confirmation": {
                  "min_two_side_frames_each_validation_episode": 25,
                  "reference_ready_frames_each": 30,
                  "shifted_match_total_max": 0,
                  "unknown_candidates_not_worse_than_frozen_v2_each": True,
                  "p95_total_latency_ms_max": 33.3},
              "budget": {"max_all_new_capture_bytes": 500_000_000,
                         "max_elapsed_seconds": 1800,
                         "per_capture_bytes": 150_000_000,
                         "per_capture_seconds": 300,
                         "max_attempts_including_fallback_and_confirmation": 4},
              "predictor_inputs": ["frozen RGB probability mask"],
              "predictor_excluded_inputs": ["map", "semantic", "pose", "depth", "legal labels"],
              "warning_enabled": False,
              "claim_scope": "CARLA simulator decoder diagnostic only"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("z-decision", "curvature", "selection", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = lock(args.z_decision, args.curvature, args.selection, args.output)
    print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
