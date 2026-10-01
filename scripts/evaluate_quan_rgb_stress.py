"""U1 evaluator-only side/scene audit of frozen synthetic photometric stress.

Map, pose, RoadLine and semantic tags are read *after* RGB predictions.
Results are simulator/synthetic stress diagnostics, never real-road accuracy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.analyze_quan_paint_components import assign_components
from scripts.audit_quan_semantic_proposals import vote_tags
from scripts.capture_quan_carla_metric import boundary_world_points
from scripts.compare_quan_carla_paint_map import SAMPLE_DISTANCES_M, camera_intrinsics
from scripts.evaluate_quan_carla_metric import project_world_to_pixel
from scripts.evaluate_quan_town05_ego_side import assess_methods
from scripts.run_quan_rgb_stress import apply_transform
from scripts.validate_quan_carla_roadline_dynamic import sha


METHOD_KEYS = {"no_pruning": "no_pruning_indices",
               "r1b": "baseline_selected_indices",
               "s0b": "context_selected_indices"}


def summarize_condition_rows(rows: list[dict], method: str) -> dict:
    counts = Counter()
    for row in rows:
        for index in row["methods"][method]["selected_original_indices"]:
            counts[row["candidate_votes"][index]["dominant_name"]] += 1
    return {"two_matched_side_frames": sum(len(row["methods"][method]["matched_sides"]) == 2
                                           for row in rows),
            "matched_left_frames": sum("left" in row["methods"][method]["matched_sides"]
                                       for row in rows),
            "matched_right_frames": sum("right" in row["methods"][method]["matched_sides"]
                                        for row in rows),
            "unknown_candidate_total": sum(row["methods"][method]["unknown_candidate_count"]
                                           for row in rows),
            "duplicate_side_candidate_total": sum(
                row["methods"][method]["duplicate_side_candidate_count"] for row in rows),
            "shifted_match_total": sum(row["methods"][method]["shifted_match_count"]
                                       for row in rows),
            "selected_RoadLine": counts["RoadLine"],
            "selected_Terrain": counts["Terrain"],
            "selected_other": sum(count for name, count in counts.items()
                                  if name not in ("RoadLine", "Terrain")),
            "selected_candidate_total": sum(counts.values())}


def _masks(carla, road_map, capture: dict, frame: dict, mask: np.ndarray,
           *, component: dict) -> dict:
    cam = capture["camera"]
    fx, fy, cx, cy = camera_intrinsics(cam["width"], cam["height"], cam["fov_deg"])
    reference = road_map.get_waypoint_xodr(capture["route"]["road_id"],
                                           capture["route"]["lane_id"],
                                           frame["reference_s_m"])
    if reference is None:
        raise RuntimeError("map reference unavailable")
    curves = {}
    for side in ("left", "right"):
        points = boundary_world_points(carla, road_map, reference, side,
                                       distances=SAMPLE_DISTANCES_M)
        curve = []
        for point in points:
            pixel = project_world_to_pixel([point.x, point.y, point.z],
                                           frame["camera_inverse_matrix"],
                                           fx, fy, cx, cy)
            if pixel is not None and (0 <= pixel[0] < cam["width"]
                                      and 0 <= pixel[1] < cam["height"]):
                curve.append(tuple(pixel))
        curves[side] = curve
    assigned = assign_components(mask, curves["left"], curves["right"],
                                 max_distance_px=component["max_component_to_map_distance_px"],
                                 margin_px=component["side_margin_px"])
    if (assigned["left_pixels"] + assigned["right_pixels"]
            + assigned["unknown_pixels"] != int(mask.sum())):
        raise RuntimeError("component accounting mismatch")
    return assigned


def evaluate(source_lock_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    lock = json.loads(source_lock_path.read_text(encoding="utf-8"))
    if (lock.get("schema") != "quan-u0c-stress-evaluator-sources-v1"
            or lock.get("status") != "EVALUATOR_SOURCES_LOCKED_BEFORE_SCORING"
            or lock.get("evaluator_only") is not True
            or lock.get("warning_enabled") is not False):
        raise RuntimeError("U0c evaluator source lock invalid")
    for name, item in lock.items():
        if isinstance(item, dict) and "path" in item and sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"U0c source hash mismatch: {name}")
    protocol = json.loads(Path(lock["u0b"]["path"]).read_text(encoding="utf-8"))
    inference_path = Path(lock["u1_inference"]["path"])
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    if (inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("protocol_sha256") != sha(Path(lock["u0b"]["path"]))
            or inference.get("prediction_record_total") != 180):
        raise RuntimeError("U1 prediction scope mismatch")
    q0 = json.loads(Path(lock["q0"]["path"]).read_text(encoding="utf-8"))
    component_summary = json.loads(Path(lock["q0_components"]["path"]).read_text(
        encoding="utf-8"))
    thresholds = {"row_distance_px_max": q0["metric"]["row_distance_px_max"],
                  "min_visible_overlap_rows": q0["metric"]["min_visible_overlap_rows"],
                  "min_paint_row_recall": q0["metric"]["min_paint_row_recall"],
                  "min_conditional_alignment": q0["metric"]["min_conditional_alignment"]}
    component = component_summary["parameters"]
    all_rows = []
    combination_summaries = []
    for source_name, source_item in protocol["source_conditions"].items():
        capture_path = Path(source_item["path"])
        if sha(capture_path) != source_item["sha256"]:
            raise RuntimeError("stress capture hash mismatch")
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        map_name = capture["map"].split("/")[-1]
        xodr = Path(lock[map_name.split("_")[0] + "_OpenDRIVE"]["path"])
        road_map = carla.Map(map_name, xodr.read_text(encoding="utf-8"))
        if road_map.name != map_name or capture["frame_count"] != 30:
            raise RuntimeError("stress map/frame scope mismatch")
        semantic_path = (Path(lock["Town04_full_semantic"]["path"])
                         if map_name == "Town04_Opt" else capture_path)
        semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
        if len(semantic["rows"]) != 30:
            raise RuntimeError("semantic frame count mismatch")
        reference = {}
        for frame, semantic_frame in zip(capture["rows"], semantic["rows"]):
            sample = frame["sample_id"]
            if sample != semantic_frame["sample_id"]:
                raise RuntimeError("semantic sample registration mismatch")
            mask_name = sample + "_roadline_mask.png"
            mask_path = capture_path.parent / mask_name
            semantic_mask_path = semantic_path.parent / mask_name
            tags_name = sample + "_semantic_tags.png"
            tags_path = semantic_path.parent / tags_name
            if (sha(mask_path) != frame["files"][mask_name]
                    or sha(semantic_mask_path) != semantic_frame["files"][mask_name]
                    or sha(mask_path) != sha(semantic_mask_path)
                    or sha(tags_path) != semantic_frame["files"][tags_name]):
                raise RuntimeError("semantic/mask registration hash mismatch")
            mask = np.array(Image.open(mask_path).convert("L")) == 255
            tags = np.array(Image.open(tags_path), dtype=np.uint8)
            assigned = _masks(carla, road_map, capture, frame, mask,
                              component=component)
            reference[sample] = {"left_mask": assigned["left_mask"],
                                 "right_mask": assigned["right_mask"],
                                 "tags": tags,
                                 "reference_ready": (assigned["left_pixels"] > 0
                                                     and assigned["right_pixels"] > 0),
                                 "mask_sha256": sha(mask_path),
                                 "tags_sha256": sha(tags_path)}
        for combo in (item for item in inference["combinations"]
                      if item["source"] == source_name):
            condition = combo["condition"]
            pred_dir = inference_path.parent / source_name / condition
            paths = sorted(pred_dir.glob("*.json"))
            listing = hashlib.sha256("".join(
                path.name + ":" + sha(path) + "\n" for path in paths
            ).encode()).hexdigest()
            if len(paths) != 30 or listing != combo["prediction_listing_sha256"]:
                raise RuntimeError("stress prediction listing mismatch")
            rows = []
            for frame in capture["rows"]:
                sample = frame["sample_id"]
                prediction_path = pred_dir / (sample + ".json")
                prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
                image_path = capture_path.parent / (sample + "_rgb.png")
                rgb_hash = sha(image_path)
                if (rgb_hash != frame["files"][image_path.name]
                        or prediction["source_rgb_sha256"] != rgb_hash
                        or prediction["timestamp_ns"] != frame["timestamp_ns"]
                        or prediction["condition"] != condition
                        or prediction["warning_enabled"] is not False):
                    raise RuntimeError("stress RGB prediction source mismatch")
                rgb = np.array(Image.open(image_path).convert("RGB"))
                transformed = apply_transform(rgb, condition)
                if hashlib.sha256(transformed.tobytes()).hexdigest() != prediction[
                        "transformed_rgb_raw_sha256"]:
                    raise RuntimeError("stress transform hash mismatch")
                ref = reference[sample]
                votes = [vote_tags(ref["tags"], candidate["pixel_points"])
                         for candidate in prediction["candidates"]]
                methods = assess_methods(
                    prediction["candidates"],
                    {name: prediction[key] for name, key in METHOD_KEYS.items()},
                    ref["left_mask"], ref["right_mask"], thresholds=thresholds)
                rows.append({"source": source_name, "condition": condition,
                             "sample_id": sample, "frame_index": frame["frame_index"],
                             "source_rgb_sha256": rgb_hash,
                             "transformed_rgb_raw_sha256": prediction[
                                 "transformed_rgb_raw_sha256"],
                             "prediction_sha256": sha(prediction_path),
                             "roadline_mask_sha256": ref["mask_sha256"],
                             "semantic_tags_sha256": ref["tags_sha256"],
                             "reference_ready": ref["reference_ready"],
                             "candidate_votes": votes, "methods": methods})
            if [row["frame_index"] for row in rows] != list(range(30)):
                raise RuntimeError("stress frame order mismatch")
            combination_summaries.append({"source": source_name, "condition": condition,
                                          "frame_count": len(rows),
                                          "reference_ready_frames": sum(
                                              row["reference_ready"] for row in rows),
                                          "methods": {name: summarize_condition_rows(rows, name)
                                                      for name in METHOD_KEYS}})
            all_rows.extend(rows)
    output_dir.mkdir(parents=True)
    records_path = output_dir / "stress_eval_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    gate = protocol["simulator_diagnostic_gate"]
    pass_gate = all(item["methods"]["s0b"]["two_matched_side_frames"]
                    >= gate["synthetic_two_side_frames_min_each"]
                    and item["methods"]["s0b"]["shifted_match_total"]
                    <= gate["shifted_match_total_max"]
                    for item in combination_summaries)
    summary = {"schema": "quan-u1-synthetic-stress-eval-v1",
               "status": "SYNTHETIC_DIAGNOSTIC_GATE_PASS" if pass_gate else
                         "SYNTHETIC_DIAGNOSTIC_GATE_FAIL",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "claim_scope": "synthetic photometric stress on frozen CARLA images; not CARLA weather/real-road GT",
               "record_total": len(all_rows), "combinations": combination_summaries,
               "synthetic_gate": gate, "synthetic_gate_pass": pass_gate,
               "records_path": str(records_path), "records_sha256": sha(records_path),
               "source_lock_sha256": sha(source_lock_path),
               "inference_sha256": sha(inference_path),
               "script_sha256": sha(Path(__file__)),
               "predictor_used_oracle": False, "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.source_lock, args.output_dir)
    print(json.dumps({"status": result["status"], "record_total": result["record_total"],
                      "synthetic_gate_pass": result["synthetic_gate_pass"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
