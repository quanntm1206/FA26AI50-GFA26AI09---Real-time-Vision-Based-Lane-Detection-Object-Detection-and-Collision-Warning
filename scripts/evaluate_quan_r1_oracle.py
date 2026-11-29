"""R1 saved-map upper bound: perfect *visible* marking through frozen camera geometry.

CARLA OpenDRIVE samples in the capture records supply the oracle marking. They
are not independent ground truth, nor are pose/map inputs available to the APK.
The original pilot and predictions remain immutable.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from adas_baselines.lane.curve_geometry import CurveGeometryError, footprint_clearance_to_boundary
from scripts.audit_quan_continuous_pilot import load_frozen_records
from scripts.evaluate_quan_carla_metric import ground_from_pixels, project_world_to_pixel
from scripts.evaluate_quan_continuous_pilot import (
    local_to_world, memory_intrusion, numeric_metrics, profile_from_camera,
    quadratic_intrusion, strict_intrusion, world_to_local,
)


METHODS = ("oracle_visible_strict", "oracle_visible_quadratic", "oracle_visible_pose_memory")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_saved_ground_truth(raw: dict, side: str) -> tuple[float | None, str | None]:
    """Recompute from serialized map points; cannot detect errors shared with the map."""
    world_xy = [point[:2] for point in raw["boundary_world_points_m"][side]]
    local = world_to_local(world_xy, raw["pose_world"])
    try:
        return -footprint_clearance_to_boundary(local, raw["ego_footprint_vehicle_m"], side=side), None
    except CurveGeometryError as error:
        return None, str(error)


def oracle_visible_ground(raw: dict, side: str, profile, *, crop_top_px: float) -> list[tuple[float, float, float]]:
    pixels = []
    for world in raw["boundary_world_points_m"][side]:
        point = project_world_to_pixel(world, raw["camera_inverse_matrix"],
                                       profile.fx, profile.fy, profile.cx, profile.cy)
        if point is not None and all(math.isfinite(v) for v in point) and point[1] >= crop_top_px:
            pixels.append(point)
    return ground_from_pixels(pixels, profile, in_image_only=True, max_x_m=30.0)


def summarize_oracle_rows(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["overall"].append(row)
        groups["scenario:" + row["scenario"]].append(row)
        groups["side:" + row["side"]].append(row)
        groups["scenario_side:" + row["scenario"] + "/" + row["side"]].append(row)
    return {key: {method: numeric_metrics(items, method) for method in METHODS}
            for key, items in sorted(groups.items())}


def evaluate_saved_map(r0_manifest: Path, capture_root: Path, output_dir: Path,
                       *, crop_top_px: float = 270.0) -> dict:
    if crop_top_px < 0:
        raise ValueError("crop_top_px must be non-negative")
    r0 = json.loads(r0_manifest.read_text(encoding="utf-8"))
    if r0.get("schema") != "quan-continuous-r0-audit-v1":
        raise RuntimeError("R0 source manifest schema mismatch")
    src = r0["sources"]
    summary_path = Path(src["summary_path"])
    records_path = Path(src["records_path"])
    if sha(summary_path) != src["summary_sha256"]:
        raise RuntimeError("frozen summary hash mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = load_frozen_records(records_path, summary)
    capture_path = capture_root / "capture_report.json"
    inference_path = capture_root / "predictions/clrnet/inference_manifest.json"
    if sha(capture_path) != src["capture_report_sha256"] or sha(inference_path) != src["inference_manifest_sha256"]:
        raise RuntimeError("frozen capture/inference hash mismatch")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    profile = profile_from_camera(capture["camera"])
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        by_episode[row["episode_id"]].append(row)
    outputs = []
    gt_replay_errors = []
    invalid_reasons: Counter[str] = Counter()
    for episode_id, episode in sorted(by_episode.items()):
        history: list[tuple[int, list[tuple[float, float]]]] = []
        for source in sorted(episode, key=lambda r: r["frame_index"]):
            raw_path = capture_root / "records" / (source["sample_id"] + ".json")
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            if any(raw[key] != source[key] for key in ("sample_id", "episode_id", "frame_index", "timestamp_ns", "image_sha256")):
                raise RuntimeError(f"raw/analysis record identity mismatch: {source['sample_id']}")
            side = source["side"]
            replay, reason = replay_saved_ground_truth(raw, side)
            truth = source["ground_truth_signed_intrusion_m"]
            if (replay is None) != (truth is None):
                raise RuntimeError(f"saved-map GT validity mismatch: {source['sample_id']}")
            if replay is None:
                invalid_reasons[reason or "unknown"] += 1
            else:
                error = abs(replay - truth)
                gt_replay_errors.append(error)
                if error > 0.001:
                    raise RuntimeError(f"saved-map GT replay >1 mm difference: {source['sample_id']}")
            ground = oracle_visible_ground(raw, side, profile, crop_top_px=crop_top_px)
            stamp = raw["timestamp_ns"]
            pose = raw["pose_world"]
            history.append((stamp, local_to_world(ground, pose)))
            history = [(t, points) for t, points in history if 0 <= (stamp - t) / 1e9 <= 3.0]
            footprint = raw["ego_footprint_vehicle_m"]
            numeric = {
                "oracle_visible_strict": strict_intrusion(ground, footprint, side),
                "oracle_visible_quadratic": quadratic_intrusion(ground, footprint, side),
                "oracle_visible_pose_memory": memory_intrusion(history, stamp, pose, footprint, side),
            }
            outputs.append({"sample_id": source["sample_id"], "episode_id": episode_id,
                            "frame_index": source["frame_index"], "scenario": source["scenario"],
                            "side": side, "maneuver": source["maneuver"], "seed": source["seed"],
                            "image_path": source["image_path"], "image_sha256": source["image_sha256"],
                            "ground_truth_signed_intrusion_m": truth,
                            "saved_map_gt_replay_m": replay, "saved_map_gt_invalid_reason": reason,
                            "oracle_visible_point_count": len(ground), "numeric": numeric})
    if len(outputs) != r0["counts"]["frames"] or len(gt_replay_errors) + sum(invalid_reasons.values()) != len(outputs):
        raise RuntimeError("R1 coverage mismatch")
    metrics = summarize_oracle_rows(outputs)
    output_dir.mkdir(parents=True, exist_ok=False)
    record_path = output_dir / "oracle_records.jsonl"
    with record_path.open("x", encoding="utf-8") as handle:
        for row in sorted(outputs, key=lambda r: r["sample_id"]):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report = {
        "schema": "quan-continuous-r1-saved-map-upper-bound-v1", "status": "simulator_diagnostic_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "same frozen CARLA map samples; not independent GT, road evidence, or runtime method",
        "r0_manifest_path": str(r0_manifest), "r0_manifest_sha256": sha(r0_manifest),
        "capture_report_sha256": sha(capture_path), "model_sha256": src["model_sha256"],
        "sample_count": len(outputs), "crop_top_px": crop_top_px,
        "gt_replay": {"valid": len(gt_replay_errors), "invalid": sum(invalid_reasons.values()),
                      "max_abs_difference_m": max(gt_replay_errors) if gt_replay_errors else None,
                      "invalid_reasons": dict(sorted(invalid_reasons.items()))},
        "metrics": metrics,
        "oracle_records_sha256": sha(record_path),
        "limitations": ["Oracle marking is projected from the same stored OpenDRIVE source as GT",
                        "Saved-map replay is a serialization/coverage check, not independent physical validation",
                        "CARLA pose is used only by oracle_visible_pose_memory; not available to APK",
                        "Perfect visible marking tests camera/geometry ceiling, not detector association",
                        "Images are not re-inferred or rehashed; original evaluator validated them at freeze time"],
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r0-manifest", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-top-px", type=float, default=270.0)
    args = parser.parse_args()
    result = evaluate_saved_map(args.r0_manifest, args.capture_root, args.output_dir,
                                crop_top_px=args.crop_top_px)
    print(json.dumps({"status": result["status"], "sample_count": result["sample_count"],
                      "gt_replay": result["gt_replay"], "oracle_metrics": result["metrics"]["overall"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
