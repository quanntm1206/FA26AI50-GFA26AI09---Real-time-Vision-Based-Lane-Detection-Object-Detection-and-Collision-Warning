"""Pre-register bounded simulator-only RGB RoadLine segmentation pilot."""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


ROUTES = {
    "train": [
        ("Town04_Opt", 1, 601, "ClearNoon"),
        ("Town04_Opt", 6, 606, "SoftRainSunset"),
        ("Town04_Opt", 25, 625, "ClearNoon"),
        ("Town05_Opt", 5, 705, "SoftRainSunset"),
    ],
    "validation": [
        ("Town04_Opt", 8, 808, "SoftRainSunset"),
        ("Town05_Opt", 24, 824, "ClearNoon"),
    ],
    "fallback_train_order": [
        ("Town04_Opt", 17, 617, "ClearNoon"),
        ("Town05_Opt", 6, 706, "SoftRainSunset"),
    ],
}


def lock(z0_path: Path, route_inventory_path: Path, y_decision_path: Path,
         output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("Z1 protocol already exists")
    z0 = json.loads(z0_path.read_text(encoding="utf-8"))
    inventory = json.loads(route_inventory_path.read_text(encoding="utf-8"))
    y = json.loads(y_decision_path.read_text(encoding="utf-8"))
    if (z0.get("status") != "SOURCE_REGISTRATION_VERIFIED_TAXONOMY_PENDING"
            or z0.get("training_allowed") is not False
            or inventory.get("status") != "METADATA_ONLY_NOT_RENDER_VERIFIED"
            or y.get("status") != "NO_GO_DEVELOPMENT"):
        raise RuntimeError("Z1 prerequisite status mismatch")
    planned = {}
    for split, rows in ROUTES.items():
        planned[split] = []
        for map_name, road_id, seed, weather in rows:
            match = next((item for item in inventory["maps"][map_name]["candidates"]
                          if item["road_id"] == road_id), None)
            if match is None:
                raise RuntimeError(f"missing OpenDRIVE route: {map_name}/{road_id}")
            planned[split].append({"map": map_name, "road_id": road_id,
                                   "lane_id": -1, "station_m": match["station_m"],
                                   "seed": seed, "weather": weather,
                                   "sides": ["left", "right"],
                                   "maneuver": "cross", "frames_per_side": 30,
                                   "route_metadata_not_visible_gt": {
                                       "left": match["left_marking"],
                                       "right": match["right_marking"]}})
    output = {"schema": "quan-z1-rgb-roadline-pilot-protocol-v1",
              "status": "PRE_REGISTERED_BEFORE_NEW_CAPTURE_OR_TRAINING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "sources": {"z0": {"path": str(z0_path), "sha256": sha(z0_path)},
                          "route_inventory": {"path": str(route_inventory_path),
                                              "sha256": sha(route_inventory_path)},
                          "y_decision": {"path": str(y_decision_path),
                                         "sha256": sha(y_decision_path)}},
              "label_contract": {
                  "target": "binary visible CARLA RoadLine semantic pixels",
                  "not_target": ["ego-side class", "road-edge-vs-divider",
                                 "legal style/color", "physical metres"],
                  "unknown_component_pixels": "not a training class; all RoadLine pixels are binary positives",
                  "semantic_mask_only_training_and_evaluator": True,
                  "predictor_inputs": ["RGB"],
                  "claim_scope": "CARLA-only proposal pilot; no real-road transfer claim"},
              "routes": planned,
              "quality_gate_before_training": {
                  "capture_status": "CAPTURE_COMPLETE",
                  "min_frames_with_both_reference_paint_per_episode": 25,
                  "min_assigned_pixel_fraction_per_episode": 0.60,
                  "rgb_mask_tag_hash_and_frame_registration": True,
                  "all_sides_and_routes_must_pass": True,
                  "fallback_only_for_failed_train_route": True,
                  "fallback_order_locked": True},
              "training_plan": {"architecture": "small U-Net from scratch",
                                "input_width": 800, "input_height": 288,
                                "seed": 17, "max_epochs": 20, "batch_size": 8,
                                "loss": "BCE plus soft Dice",
                                "checkpoint_selection": "validation per-side proposal recall then false-candidate count",
                                "validation_split_unit": "route, not frame",
                                "new_run_id_on_retry": True},
              "development_gate": {
                  "sources": ["Town04_road5", "Town05_road19"],
                  "min_two_side_frames_each": 25,
                  "reference_ready_each": 30,
                  "shifted_match_total_max": 0,
                  "unknown_candidates_not_worse_than_best_frozen_each": {
                      "Town04_road5": 20, "Town05_road19": 32}},
              "confirmation_if_eligible": {
                  "map": "Town05_Opt", "road_id": 20, "lane_id": -1,
                  "station_m": 15.0, "seed": 577, "weather": "SoftRainSunset",
                  "side": "right", "maneuver": "cross", "frames": 30,
                  "max_new_image_bytes": 500_000_000,
                  "max_elapsed_seconds": 1200,
                  "run_exactly_once": True},
              "budget": {"max_all_new_capture_bytes": 2_000_000_000,
                         "max_gpu_and_carla_seconds": 7200,
                         "max_capture_attempts": 16,
                         "per_capture_max_bytes": 150_000_000,
                         "per_capture_max_seconds": 300},
              "forbidden": ["Town10HD tuning", "CULane test selection",
                            "map/semantic/pose/depth as predictor inputs",
                            "APK numeric/audio/haptic/legal warnings",
                            "model selection on confirmation"]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z0", type=Path, required=True)
    parser.add_argument("--route-inventory", type=Path, required=True)
    parser.add_argument("--y-decision", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = lock(args.z0, args.route_inventory, args.y_decision, args.output)
    print(json.dumps({"status": result["status"], "sha256": sha(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
