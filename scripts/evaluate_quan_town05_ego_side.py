"""T1/T2 evaluator-only Town05 visible-paint ego-side diagnostic.

This reads CARLA map/pose/RoadLine only after frozen RGB predictions. It is
not an APK predictor, real-road GT, physical calibration, or legal warning.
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
from scripts.capture_quan_carla_metric import boundary_world_points
from scripts.compare_quan_carla_paint_map import (SAMPLE_DISTANCES_M,
                                                   camera_intrinsics)
from scripts.evaluate_quan_carla_metric import project_world_to_pixel
from scripts.evaluate_quan_visible_paint import classify_side
from scripts.validate_quan_carla_roadline_dynamic import sha


METHOD_KEYS = {"no_pruning": "no_pruning_indices",
               "r1b": "baseline_selected_indices",
               "s0b": "context_selected_indices"}


def assess_methods(candidates: list[dict], indices_by_method: dict[str, list[int]],
                   left_mask: np.ndarray, right_mask: np.ndarray,
                   *, thresholds: dict) -> dict:
    kwargs = {"max_distance_px": thresholds["row_distance_px_max"],
              "min_visible_overlap_rows": thresholds["min_visible_overlap_rows"],
              "min_paint_row_recall": thresholds["min_paint_row_recall"],
              "min_conditional_alignment": thresholds["min_conditional_alignment"]}
    result = {}
    for name, indices in indices_by_method.items():
        if (len(indices) != len(set(indices))
                or any(not isinstance(index, int) or isinstance(index, bool)
                       or index < 0 or index >= len(candidates) for index in indices)):
            raise ValueError("invalid frozen candidate index")
        assessments = [classify_side(candidates[index]["pixel_points"],
                                     left_mask, right_mask, **kwargs)
                       for index in indices]
        sides = sorted({item["matched_side"] for item in assessments} - {"unknown"})
        side_counts = Counter(item["matched_side"] for item in assessments
                              if item["matched_side"] != "unknown")
        shifted = []
        for index in indices:
            points = candidates[index]["pixel_points"]
            if points and all(float(point[0]) + 100 < left_mask.shape[1]
                              for point in points):
                displaced = [[float(point[0]) + 100, float(point[1])]
                             for point in points]
                shifted.append(classify_side(displaced, left_mask, right_mask,
                                             **kwargs)["matched_side"])
        result[name] = {"candidate_count": len(indices),
                        "selected_original_indices": indices,
                        "matched_sides": sides,
                        "unknown_candidate_count": sum(item["matched_side"] == "unknown"
                                                       for item in assessments),
                        "ambiguous_candidate_count": sum(item["reason_code"] ==
                                                         "AMBIGUOUS_BOTH_SIDES"
                                                         for item in assessments),
                        "duplicate_side_candidate_count": sum(max(0, count - 1)
                                                              for count in side_counts.values()),
                        "shifted_valid_candidate_count": len(shifted),
                        "shifted_match_count": sum(side != "unknown" for side in shifted),
                        "assessments": assessments}
    return result


def evaluate(protocol_path: Path, output_dir: Path) -> dict:
    import carla

    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-lane-t0-town05-visible-paint-side-protocol-v1"
            or protocol.get("status") != "SOURCE_AND_EVALUATOR_LOCKED"
            or protocol.get("town10hd_sealed") is not True
            or protocol.get("new_capture_allowed") is not False
            or protocol.get("warning_enabled") is not False):
        raise RuntimeError("T0b protocol invalid")
    for key, item in protocol["sources"].items():
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"T0b source hash mismatch: {key}")
    component = protocol["component_association"]
    if sha(Path(component["source_path"])) != component["source_sha256"]:
        raise RuntimeError("Q0 component parameter source hash mismatch")
    map_source = protocol["map_source"]
    xodr_path = Path(map_source["xodr_path"])
    if (map_source.get("mode") != "offline_carla.Map"
            or sha(xodr_path) != map_source["xodr_sha256"]
            or sha(Path(map_source["wheel_path"])) != map_source["wheel_sha256"]):
        raise RuntimeError("Town05 offline map/wheel hash mismatch")
    q0 = json.loads(Path(protocol["sources"]["q0"]["path"]).read_text(
        encoding="utf-8"))
    thresholds = protocol["thresholds_from_q0"]
    if any(q0["metric"][key] != value for key, value in thresholds.items()):
        raise RuntimeError("Q0 metric threshold changed")
    capture_path = Path(protocol["sources"]["s4_capture"]["path"])
    inference_path = Path(protocol["sources"]["s4_rgb_inference"]["path"])
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    if (capture.get("schema") != "quan-carla-roadline-depth-dynamic-v2"
            or capture.get("status") != "CAPTURE_COMPLETE"
            or capture.get("map") != "Carla/Maps/Town05_Opt"
            or capture.get("frame_count") != 30
            or inference.get("status") != "PREDICTION_COMPLETE"
            or inference.get("capture_sha256") != sha(capture_path)
            or inference.get("warning_enabled") is not False):
        raise RuntimeError("Town05 capture/inference binding mismatch")
    pred_dir = inference_path.parent / "predictions"
    if {path.name for path in pred_dir.glob("*.json")} != {
            row["sample_id"] + ".json" for row in capture["rows"]}:
        raise RuntimeError("Town05 prediction coverage mismatch")
    pred_paths = sorted(pred_dir.glob("*.json"))
    listing = hashlib.sha256("".join(
        path.name + ":" + sha(path) + "\n" for path in pred_paths
    ).encode()).hexdigest()
    if listing != inference["prediction_listing_sha256"]:
        raise RuntimeError("Town05 prediction listing hash mismatch")
    road_map = carla.Map("Town05_Opt", xodr_path.read_text(encoding="utf-8"))
    if not capture["map"].endswith("/" + road_map.name):
        raise RuntimeError("CARLA evaluator OpenDRIVE map mismatch")
    cam = capture["camera"]
    fx, fy, cx, cy = camera_intrinsics(cam["width"], cam["height"], cam["fov_deg"])
    rows = []
    for frame in capture["rows"]:
        sample = frame["sample_id"]
        mask_path = capture_path.parent / (sample + "_roadline_mask.png")
        if sha(mask_path) != frame["files"][mask_path.name]:
            raise RuntimeError(f"Town05 RoadLine mask hash mismatch: {sample}")
        mask = np.array(Image.open(mask_path).convert("L")) == 255
        if mask.shape != (cam["height"], cam["width"]):
            raise RuntimeError("Town05 RoadLine mask shape mismatch")
        pred_path = pred_dir / (sample + ".json")
        prediction = json.loads(pred_path.read_text(encoding="utf-8"))
        if (prediction["sample_id"] != sample
                or prediction["frame_index"] != frame["frame_index"]
                or prediction["timestamp_ns"] != frame["timestamp_ns"]
                or prediction["image_sha256"] != frame["files"][sample + "_rgb.png"]
                or prediction["warning_enabled"] is not False):
            raise RuntimeError(f"Town05 frozen prediction/frame mismatch: {sample}")
        reference = road_map.get_waypoint_xodr(
            capture["route"]["road_id"], capture["route"]["lane_id"],
            frame["reference_s_m"])
        if reference is None:
            raise RuntimeError(f"Town05 map reference unavailable: {sample}")
        curves = {}
        for side in ("left", "right"):
            world_points = boundary_world_points(carla, road_map, reference, side,
                                                 distances=SAMPLE_DISTANCES_M)
            projected = []
            for point in world_points:
                pixel = project_world_to_pixel([point.x, point.y, point.z],
                                               frame["camera_inverse_matrix"],
                                               fx, fy, cx, cy)
                if pixel is not None and (0 <= pixel[0] < cam["width"]
                                          and 0 <= pixel[1] < cam["height"]):
                    projected.append(tuple(pixel))
            curves[side] = projected
        assigned = assign_components(
            mask, curves["left"], curves["right"],
            max_distance_px=component["max_component_to_map_distance_px"],
            margin_px=component["side_margin_px"])
        if (assigned["left_pixels"] + assigned["right_pixels"]
                + assigned["unknown_pixels"] != int(mask.sum())):
            raise RuntimeError(f"Town05 component accounting mismatch: {sample}")
        indices = {name: prediction[key] for name, key in METHOD_KEYS.items()}
        methods = assess_methods(prediction["candidates"], indices,
                                 assigned["left_mask"], assigned["right_mask"],
                                 thresholds=thresholds)
        rows.append({"sample_id": sample, "frame_index": frame["frame_index"],
                     "timestamp_ns": frame["timestamp_ns"],
                     "mask_sha256": sha(mask_path), "prediction_sha256": sha(pred_path),
                     "projected_map_point_count": {side: len(curves[side])
                                                   for side in ("left", "right")},
                     "assigned_paint_pixels": {side: assigned[side + "_pixels"]
                                               for side in ("left", "right", "unknown")},
                     "paint_visible_rows": {side: int(np.count_nonzero(np.any(
                         assigned[side + "_mask"], axis=1)))
                                            for side in ("left", "right")},
                     "methods": methods})
    if [row["frame_index"] for row in rows] != list(range(30)):
        raise RuntimeError("Town05 side audit frame order mismatch")
    output_dir.mkdir(parents=True)
    records_path = output_dir / "visible_paint_side_records.jsonl"
    with records_path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summaries = {}
    for name in METHOD_KEYS:
        summaries[name] = {
            "matched_side_frame_counts": dict(Counter(side for row in rows
                for side in row["methods"][name]["matched_sides"])),
            "two_matched_side_frames": sum(len(row["methods"][name]["matched_sides"]) == 2
                                           for row in rows),
            "unknown_candidate_total": sum(row["methods"][name]["unknown_candidate_count"]
                                           for row in rows),
            "ambiguous_candidate_total": sum(row["methods"][name]["ambiguous_candidate_count"]
                                             for row in rows),
            "duplicate_side_candidate_total": sum(
                row["methods"][name]["duplicate_side_candidate_count"] for row in rows),
            "shifted_match_total": sum(row["methods"][name]["shifted_match_count"]
                                       for row in rows)}
    summary = {"schema": "quan-lane-t-town05-visible-paint-side-audit-v1",
               "status": "SIMULATOR_DIAGNOSTIC_ONLY",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "claim_scope": "Town05 map-conditioned CARLA visible paint; not real-road/physical/legal GT",
               "frame_count": len(rows),
               "reference_ready_frames": sum(all(row["paint_visible_rows"][side] > 0
                                                 for side in ("left", "right"))
                                             for row in rows),
               "thresholds": thresholds, "component_parameters": component,
               "method_summaries": summaries,
               "records_path": str(records_path), "records_sha256": sha(records_path),
               "protocol_sha256": sha(protocol_path),
               "capture_sha256": sha(capture_path), "inference_sha256": sha(inference_path),
               "script_sha256": sha(Path(__file__)),
               "carla_python_wheel_sha256": map_source["wheel_sha256"],
               "xodr_sha256": map_source["xodr_sha256"],
               "warning_enabled": False, "physical_ground_truth": False}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.protocol, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "reference_ready_frames": result["reference_ready_frames"],
                      "method_summaries": result["method_summaries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
