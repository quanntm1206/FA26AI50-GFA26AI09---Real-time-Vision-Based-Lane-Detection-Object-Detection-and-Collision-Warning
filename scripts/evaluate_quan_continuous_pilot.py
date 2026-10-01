"""Evaluate frozen-model continuous CARLA pilot with three independent outputs.

Ground-truth future crossing and CARLA pose are excluded from lookahead/style
predictors. Pose is used only for the explicitly named numeric oracle upper bound.
No warning or legal decision is emitted.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.curve_geometry import CurveGeometryError, crossing_at_five_cm, footprint_clearance_to_boundary
from adas_baselines.lane.legal_style import TemporalStyleAggregator, classify_lane_style
from adas_baselines.lane.intrusion import CameraProfile
from scripts.evaluate_quan_carla_metric import ground_from_pixels
from scripts.evaluate_quan_phase_d_nearfield import continued_intrusion, local_fit

HORIZON_S = 2.0
MEMORY_S = 3.0
LOOKAHEAD_X_M = 10.0


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def percentile(values: list[float], q: float) -> float | None:
    return sorted(values)[math.ceil(len(values) * q) - 1] if values else None


def interpolate(points: list, x: float) -> float | None:
    xy = sorted((float(p[0]), float(p[1])) for p in points if len(p) >= 2)
    for (a, ya), (b, yb) in zip(xy, xy[1:]):
        if a <= x <= b and b > a + 1e-6:
            return ya + (x - a) * (yb - ya) / (b - a)
    return None


def local_to_world(points: list, pose: dict) -> list[tuple[float, float]]:
    px, py = pose["location"][:2]
    yaw = math.radians(pose["rotation"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    return [(px + c * p[0] + s * p[1], py + s * p[0] - c * p[1]) for p in points]


def world_to_local(points: list[tuple[float, float]], pose: dict) -> list[tuple[float, float]]:
    px, py = pose["location"][:2]
    yaw = math.radians(pose["rotation"][1])
    c, s = math.cos(yaw), math.sin(yaw)
    return [(c * (x - px) + s * (y - py), s * (x - px) - c * (y - py)) for x, y in points]


def memory_intrusion(history: list[tuple[int, list[tuple[float, float]]]],
                     timestamp_ns: int, pose: dict, footprint: list, side: str) -> float | None:
    recent = [p for stamp, points in history if 0 <= (timestamp_ns - stamp) / 1e9 <= MEMORY_S for p in points]
    local = world_to_local(recent, pose)
    bins = defaultdict(list)
    for x, y in local:
        if -5 <= x <= 30 and math.isfinite(y):
            bins[round(x / 0.25)].append(y)
    polyline = [(key * 0.25, statistics.median(values)) for key, values in sorted(bins.items())]
    if len(polyline) < 3:
        return None
    try:
        return -footprint_clearance_to_boundary(polyline, footprint, side=side)
    except CurveGeometryError:
        return None


def strict_intrusion(points: list, footprint: list, side: str) -> float | None:
    try:
        return -footprint_clearance_to_boundary(points, footprint, side=side)
    except CurveGeometryError:
        return None


def quadratic_intrusion(points: list, footprint: list, side: str) -> float | None:
    if not points:
        return None
    fit, _ = local_fit(points, min(float(p[0]) for p in footprint))
    if fit is None:
        return None
    try:
        return continued_intrusion(fit, points, footprint, side)
    except CurveGeometryError:
        return None


def profile_from_camera(camera: dict) -> CameraProfile:
    f = camera["width"] / (2 * math.tan(math.radians(camera["fov_deg"]) / 2))
    return CameraProfile("carla-pilot", camera["width"], camera["height"], f, f,
        camera["width"] / 2, camera["height"] / 2, (0, 0, 0, 0, 0),
        camera["mount_z_m"], -camera["mount_pitch_deg"], 0, 0,
        camera["mount_x_m"], "CARLA_frozen", 0.0)


def validate_inference_binding(run: Path, cap: dict, predictions: list[Path]) -> dict:
    manifest = read(run / "predictions/clrnet/inference_manifest.json")
    if manifest.get("prediction_count") != len(predictions):
        raise RuntimeError("frozen prediction count mismatch")
    camera_digest = hashlib.sha256(json.dumps(cap["camera"], sort_keys=True).encode("utf-8")).hexdigest()
    listing_digest = hashlib.sha256("".join(path.name + ":" + sha(path) + "\n" for path in predictions).encode("utf-8")).hexdigest()
    checks = {
        "capture_report_sha256": sha(run / "capture_report.json"),
        "camera_config_sha256": camera_digest,
        "prediction_listing_sha256": listing_digest,
    }
    if any(manifest.get(key) != expected for key, expected in checks.items()):
        raise RuntimeError("camera/capture/prediction provenance mismatch")
    if manifest.get("provider") != "CUDAExecutionProvider" or manifest.get("checkpoint_downloaded") is not False:
        raise RuntimeError("frozen inference provider/provenance invalid")
    return manifest


def matched_pixel_lane(pixel_lanes: list, selected: list, profile: CameraProfile) -> list | None:
    target = interpolate(selected, LOOKAHEAD_X_M)
    if target is None:
        return None
    candidates = []
    for lane in pixel_lanes:
        ground = ground_from_pixels(lane, profile, in_image_only=True, max_x_m=30)
        value = interpolate(ground, LOOKAHEAD_X_M)
        if value is not None:
            candidates.append((abs(value - target), lane))
    if not candidates:
        return None
    distance, lane = min(candidates, key=lambda p: p[0])
    return lane if distance <= 0.75 else None


def numeric_metrics(rows: list[dict], key: str) -> dict:
    scored = [r for r in rows if r["ground_truth_signed_intrusion_m"] is not None]
    valid = [(r, r["numeric"][key]) for r in scored if r["numeric"][key] is not None]
    errors = [abs(value - r["ground_truth_signed_intrusion_m"]) for r, value in valid]
    tp = fp = fn = 0
    for r in scored:
        truth = crossing_at_five_cm(r["ground_truth_signed_intrusion_m"])
        value = r["numeric"][key]
        pred = value is not None and crossing_at_five_cm(value)
        tp += int(truth and pred)
        fp += int(not truth and pred)
        fn += int(truth and not pred)
    return {"samples": len(rows), "ground_truth_valid": len(scored),
        "ground_truth_invalid": len(rows) - len(scored),
        "valid": len(valid), "coverage_on_valid_ground_truth": len(valid) / len(scored) if scored else None,
        "conditional_mae_m": statistics.mean(errors) if errors else None,
        "conditional_p95_abs_m": percentile(errors, 0.95),
        "crossing_tp": tp, "crossing_fp": fp, "crossing_fn": fn,
        "crossing_f1_all_valid_gt_frames": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def label_future_crossing(rows: list[dict]) -> None:
    # Only the first transition is an early-warning event; post-crossing frames
    # are excluded rather than treated as easy positives.
    if any(r["ground_truth_signed_intrusion_m"] is None for r in rows):
        for r in rows:
            r["early_eval"] = False
            r["early_label"] = None
            r["event_timestamp_ns"] = None
        return
    event = next((r["timestamp_ns"] for r in rows if crossing_at_five_cm(r["ground_truth_signed_intrusion_m"])), None)
    for r in rows:
        if event is None:
            r["early_label"] = False
            r["early_eval"] = True
        else:
            delta = (event - r["timestamp_ns"]) / 1e9
            r["early_eval"] = delta > 0
            r["early_label"] = 0 < delta <= HORIZON_S
        r["event_timestamp_ns"] = event


def select_threshold(rows: list[dict], score_field: str) -> dict:
    samples = [r for r in rows if r["early_eval"] and r["early_scores"][score_field] is not None]
    values = sorted({r["early_scores"][score_field] for r in samples})
    if not values:
        return {"threshold": None, "development_f1": None}
    best = None
    for threshold in values:
        tp = fp = fn = 0
        for r in rows:
            if not r["early_eval"]:
                continue
            score = r["early_scores"][score_field]
            pred = score is not None and score >= threshold
            truth = r["early_label"]
            tp += int(pred and truth)
            fp += int(pred and not truth)
            fn += int(not pred and truth)
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        candidate = (f1, -fp, threshold)
        if best is None or candidate > best[0]:
            best = (candidate, threshold)
    return {"threshold": best[1], "development_f1": best[0][0]}


def early_metrics(rows: list[dict], score_field: str, threshold: float | None) -> dict:
    relevant = [r for r in rows if r["early_eval"]]
    tp = fp = fn = 0
    leads = []
    for r in relevant:
        score = r["early_scores"][score_field]
        pred = threshold is not None and score is not None and score >= threshold
        truth = r["early_label"]
        tp += int(pred and truth)
        fp += int(pred and not truth)
        fn += int(not pred and truth)
        if pred and truth and r["event_timestamp_ns"] is not None:
            leads.append((r["event_timestamp_ns"] - r["timestamp_ns"]) / 1e9)
    return {"frames": len(relevant), "score_coverage": sum(r["early_scores"][score_field] is not None for r in relevant) / len(relevant) if relevant else None,
        "tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "false_alerts_per_episode": fp / len({r["episode_id"] for r in relevant}) if relevant else None,
        "lead_time_median_s_on_true_alerts": statistics.median(leads) if leads else None}


def camera_scan(camera: dict) -> list[dict]:
    from adas_baselines.lane.intrusion import project_image_points_to_ground
    result = []
    for down_deg in (5, 10, 15, 20):
        adjusted = {**camera, "mount_pitch_deg": -down_deg}
        p = profile_from_camera(adjusted)
        nearest = project_image_points_to_ground(((p.cx, p.image_height - 1),), p)[0][0]
        # Central ray to x=10m, relative to a camera 1.5m forward / 1.6m high.
        ground_angle = math.degrees(math.atan2(p.camera_height_m, 10.0 - p.camera_offset_from_vehicle_center_m))
        row_10m = p.cy - p.fy * math.tan(math.radians(down_deg - ground_angle))
        result.append({"pitch_down_deg": down_deg, "nearest_ground_x_m": nearest,
            "10m_pixel_row": row_10m, "clrnet_crop_top_px": 270,
            "10m_survives_clrnet_crop": row_10m >= 270})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--visual-review", type=Path)
    args = parser.parse_args()
    run, out = args.run_root.resolve(), args.out.resolve()
    if out.exists():
        raise RuntimeError("output exists; use a new run_id")
    cap = read(run / "capture_report.json")
    inventory = read(run / "route_inventory.json")
    if cap["frame_count"] != 1800 or cap["episode_count"] != 24 or cap["per_frame_set_transform"]:
        raise RuntimeError("continuous pilot capture coverage/protocol mismatch")
    review = read(args.visual_review) if args.visual_review else {"routes": {}}
    predictions = sorted(path for path in (run / "predictions/clrnet").glob("*.json")
                         if path.name != "inference_manifest.json")
    if len(predictions) != cap["frame_count"]:
        raise RuntimeError(f"frozen-model prediction coverage {len(predictions)}/{cap['frame_count']}")
    inference_manifest = validate_inference_binding(run, cap, predictions)
    profile = profile_from_camera(cap["camera"])
    by_episode = defaultdict(list)
    for path in predictions:
        pred = read(path)
        row = read(run / "records" / path.name)
        if pred["sample_id"] != row["sample_id"] or pred["timestamp_ns"] != row["timestamp_ns"] or pred["image_sha256"] != row["image_sha256"]:
            raise RuntimeError(f"prediction identity mismatch: {path.name}")
        if sha(Path(row["image_path"])) != row["image_sha256"]:
            raise RuntimeError(f"image hash mismatch: {path.name}")
        by_episode[row["episode_id"]].append((row, pred))
    outputs = []
    aggregator = TemporalStyleAggregator(window_seconds=1.0)
    for episode_id, episode in sorted(by_episode.items()):
        episode.sort(key=lambda pair: pair[0]["frame_index"])
        if len(episode) != 75 or [r["frame_index"] for r, _ in episode] != list(range(75)):
            raise RuntimeError(f"episode frame gap: {episode_id}")
        if any(a["timestamp_ns"] >= b["timestamp_ns"] for (a, _), (b, _) in zip(episode, episode[1:])):
            raise RuntimeError(f"non-monotonic timestamp: {episode_id}")
        history = []
        trends = []
        group_rows = []
        for row, pred in episode:
            side = row["side"]
            selected = [[float(p[0]), float(p[1])] for p in pred[f"{side}_ground_points_m"]]
            footprint = row["ego_footprint_vehicle_m"]
            timestamp_ns = row["timestamp_ns"]
            world_points = local_to_world(selected, row["pose_world"])
            history.append((timestamp_ns, world_points))
            history = [(t, p) for t, p in history if (timestamp_ns - t) / 1e9 <= MEMORY_S]
            numeric = {"strict_observed": strict_intrusion(selected, footprint, side),
                "quadratic_D1": quadratic_intrusion(selected, footprint, side),
                "oracle_pose_memory": memory_intrusion(history, timestamp_ns, row["pose_world"], footprint, side)}
            lookahead_y = interpolate(selected, LOOKAHEAD_X_M)
            ego_edge = max(p[1] for p in footprint) if side == "left" else min(p[1] for p in footprint)
            lookahead = ((ego_edge - lookahead_y) if side == "left" else (lookahead_y - ego_edge)) if lookahead_y is not None else None
            if lookahead is None:
                trends.clear()
            else:
                trends.append((timestamp_ns / 1e9, lookahead))
                trends = trends[-5:]
            if len(trends) >= 3 and trends[-1][0] > trends[0][0]:
                mean_t = statistics.mean(p[0] for p in trends)
                mean_y = statistics.mean(p[1] for p in trends)
                denominator = sum((t - mean_t) ** 2 for t, _ in trends)
                derivative = sum((t - mean_t) * (y - mean_y) for t, y in trends) / denominator if denominator else 0.0
                trend_score = lookahead + HORIZON_S * derivative
            else:
                trend_score = None
            lane = matched_pixel_lane(pred["pixel_lanes"], selected, profile)
            style = {"style": "unknown", "color": "unknown", "temporal_style": "unknown",
                     "multiplicity": "unknown", "ego_relation": side + "_boundary",
                     "reason_codes": ["LANE_POLYLINE_UNAVAILABLE"]}
            if lane is not None:
                image = cv2.imdecode(np.fromfile(row["image_path"], dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"image decode failed: {row['sample_id']}")
                try:
                    result = classify_lane_style(image, lane)
                    temporal = aggregator.update(episode_id + ":" + side, result, timestamp_s=timestamp_ns / 1e9)
                    style = {"style": result.style, "color": result.color,
                        "temporal_style": temporal.style, "multiplicity": "unknown",
                        "ego_relation": side + "_boundary",
                        "confidence": result.confidence, "color_confidence": result.color_confidence,
                        "reason_codes": [result.abstention_reason] if result.abstention_reason else []}
                except ValueError as error:
                    style["reason_codes"] = ["STYLE_FEATURE_INVALID", type(error).__name__]
            output = {"sample_id": row["sample_id"], "episode_id": episode_id,
                "frame_index": row["frame_index"], "timestamp_ns": timestamp_ns,
                "image_path": row["image_path"], "image_sha256": row["image_sha256"],
                "scenario": row["scenario"], "side": side, "maneuver": row["maneuver"],
                "seed": row["seed"], "ground_truth_signed_intrusion_m": row["ground_truth_signed_intrusion_m"][side],
                "marking_metadata": row["marking_metadata"][side],
                "numeric": numeric, "early_scores": {"one_frame": lookahead, "causal_trend": trend_score},
                "style_prediction": style, "legal_decision": "not_evaluated",
                "reason_codes": [] if selected else ["SELECTED_BOUNDARY_UNAVAILABLE"]}
            group_rows.append(output)
        label_future_crossing(group_rows)
        outputs.extend(group_rows)
    invalid_gt = sum(r["ground_truth_signed_intrusion_m"] is None for r in outputs)
    design = [r for r in outputs if r["seed"] == 201]
    holdout = [r for r in outputs if r["seed"] == 211]
    thresholds = {key: select_threshold(design, key) for key in ("one_frame", "causal_trend")}
    early = {key: {"development": early_metrics(design, key, thresholds[key]["threshold"]),
                   "within_scenario_holdout": early_metrics(holdout, key, thresholds[key]["threshold"]),
                   "threshold_selected_on_seed_201": thresholds[key]}
             for key in thresholds}
    numeric = {name: numeric_metrics(outputs, name) for name in
               ("strict_observed", "quadratic_D1", "oracle_pose_memory")}
    strata = {}
    for key in sorted({(r["marking_metadata"]["color"], r["marking_metadata"]["style"], r["side"]) for r in outputs}):
        subset = [r for r in outputs if (r["marking_metadata"]["color"], r["marking_metadata"]["style"], r["side"]) == key]
        strata["/".join(key)] = {"samples": len(subset), "numeric_oracle_pose_memory": numeric_metrics(subset, "oracle_pose_memory")}
    scenarios = {}
    for name in sorted({r["scenario"] for r in outputs}):
        subset = [r for r in outputs if r["scenario"] == name]
        scenarios[name] = {"samples": len(subset),
            "numeric_oracle_pose_memory": numeric_metrics(subset, "oracle_pose_memory"),
            "early_holdout": {key: early_metrics([r for r in subset if r["seed"] == 211],
                                                key, thresholds[key]["threshold"]) for key in thresholds}}
    style_reviewed = [r for r in outputs if review.get("routes", {}).get(r["scenario"] + "/" + r["side"], {}).get("status") == "route_sample_verified"]
    style_metrics = {"status": "SIMULATOR_METADATA_AGREEMENT_PROXY" if style_reviewed else "NOT_EVALUABLE_VISUAL_REVIEW_PENDING",
        "metadata_proxy_frames": len(style_reviewed), "all_frames": len(outputs),
        "metadata_is_not_human_ground_truth": True,
        "route_sample_review_is_not_framewise_review": True,
        "unknown_style_count": sum(r["style_prediction"]["style"] == "unknown" for r in outputs),
        "unknown_color_count": sum(r["style_prediction"]["color"] == "unknown" for r in outputs)}
    if style_reviewed:
        style_metrics["style_metadata_agreement_proxy"] = sum(r["style_prediction"]["style"] == r["marking_metadata"]["style"] for r in style_reviewed) / len(style_reviewed)
        style_metrics["temporal_style_metadata_agreement_proxy"] = sum(r["style_prediction"]["temporal_style"] == r["marking_metadata"]["style"] for r in style_reviewed) / len(style_reviewed)
        style_metrics["color_metadata_agreement_proxy"] = sum(r["style_prediction"]["color"] == r["marking_metadata"]["color"] for r in style_reviewed) / len(style_reviewed)
        style_metrics["by_metadata_stratum"] = {}
        for color, pattern in sorted({(r["marking_metadata"]["color"], r["marking_metadata"]["style"]) for r in style_reviewed}):
            subset = [r for r in style_reviewed if (r["marking_metadata"]["color"], r["marking_metadata"]["style"]) == (color, pattern)]
            style_metrics["by_metadata_stratum"][f"{color}/{pattern}"] = {
                "samples": len(subset),
                "h0_style_match": sum(r["style_prediction"]["style"] == pattern for r in subset),
                "h0_t_style_match": sum(r["style_prediction"]["temporal_style"] == pattern for r in subset),
                "color_match": sum(r["style_prediction"]["color"] == color for r in subset),
                "unknown_style": sum(r["style_prediction"]["style"] == "unknown" for r in subset),
            }
    joint = defaultdict(int)
    for r in style_reviewed:
        gt = r["ground_truth_signed_intrusion_m"]
        estimate = r["numeric"]["oracle_pose_memory"]
        if gt is None:
            geometry = "invalid_ground_truth"
        elif estimate is None:
            geometry = "unknown_geometry"
        else:
            geometry = "correct_crossing" if crossing_at_five_cm(gt) == crossing_at_five_cm(estimate) else "wrong_crossing"
        style = r["style_prediction"]["style"]
        semantic = "unknown_style" if style == "unknown" else "style_match" if style == r["marking_metadata"]["style"] else "style_mismatch"
        joint[f"{geometry}/{semantic}"] += 1
    gallery = []
    for category, predicate in (
        ("invalid_simulator_ground_truth", lambda r: r["ground_truth_signed_intrusion_m"] is None),
        ("numeric_false_crossing", lambda r: r["ground_truth_signed_intrusion_m"] is not None and r["numeric"]["oracle_pose_memory"] is not None and crossing_at_five_cm(r["numeric"]["oracle_pose_memory"]) and not crossing_at_five_cm(r["ground_truth_signed_intrusion_m"])),
        ("numeric_unknown", lambda r: r["numeric"]["oracle_pose_memory"] is None),
        ("style_unknown", lambda r: r["style_prediction"]["style"] == "unknown"),
        ("style_metadata_mismatch", lambda r: r["style_prediction"]["style"] not in ("unknown", r["marking_metadata"]["style"])),
        ("early_false_alert_one_frame_holdout", lambda r: r["seed"] == 211 and r["early_eval"] and not r["early_label"] and thresholds["one_frame"]["threshold"] is not None and r["early_scores"]["one_frame"] is not None and r["early_scores"]["one_frame"] >= thresholds["one_frame"]["threshold"]),
    ):
        for r in sorted((r for r in outputs if predicate(r)), key=lambda x: x["sample_id"])[:4]:
            gallery.append({"category": category, "sample_id": r["sample_id"],
                "image_path": r["image_path"], "image_sha256": r["image_sha256"],
                "caption": f"{category}; CARLA pilot diagnostic only; no legal or road claim"})
    out.mkdir(parents=True)
    with (out / "records.jsonl").open("x", encoding="utf-8") as handle:
        for r in outputs:
            handle.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    dump_new(out / "failure_gallery.json", {"selection": "first 4 sample_ids per category, deterministic", "cases": gallery})
    summary = {"schema": "carla-continuous-lane-research-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PARTIAL_GROUND_TRUTH_COVERAGE" if invalid_gt else "SIMULATOR_DIAGNOSTIC_ONLY",
        "claim_scope": "CARLA Town04 pilot; no A73/road accuracy or legal warning",
        "capture_report_sha256": sha(run / "capture_report.json"),
        "route_inventory_sha256": sha(run / "route_inventory.json"),
        "frozen_model_sha256": inference_manifest["model_sha256"],
        "inference_manifest_sha256": sha(run / "predictions/clrnet/inference_manifest.json"),
        "sample_count": len(outputs), "episode_count": len(by_episode),
        "ground_truth_invalid_frames": invalid_gt,
        "early_eval_excluded_episodes_due_to_invalid_ground_truth": len({r["episode_id"] for r in outputs if r["ground_truth_signed_intrusion_m"] is None}),
        "numeric": numeric, "early_warning": early, "style": style_metrics,
        "strata": strata, "scenarios": scenarios,
        "geometry_style_joint_counts": dict(sorted(joint.items())),
        "camera_scan": camera_scan(cap["camera"]),
        "visual_review_sha256": sha(args.visual_review) if args.visual_review else None,
        "records_sha256": sha(out / "records.jsonl"),
        "failure_gallery_sha256": sha(out / "failure_gallery.json"),
        "numeric_warning_allowed": False, "audio_warning_allowed": False,
        "haptic_warning_allowed": False, "legal_warning_allowed": False,
        "legal_decision_evaluated_frames": 0,
        "limitations": ["simulator pose is oracle upper bound, not runtime ego-motion",
                        "seed 211 changes starting station/control only; same map/routes, not independent domain",
                        "CARLA lane metadata may differ from visible paint; unreviewed strata have no style accuracy",
                        "one-frame and trend thresholds selected on seed 201 only; seed 211 is within-scenario holdout"]}
    dump_new(out / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "samples": len(outputs),
        "numeric": numeric, "early_warning": early, "style": style_metrics}))


if __name__ == "__main__":
    main()
