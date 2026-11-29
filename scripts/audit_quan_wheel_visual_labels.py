"""Post-freeze CARLA geometry audit of third-view RGB-only wheel labels.

The simulator geometry here is evaluation-only and must never be fed into the
visual annotator or the in-car crossing predictor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.capture_quan_carla_metric import boundary_world_points, transform_point
from adas_baselines.lane.curve_geometry import CurveGeometryError, footprint_clearance_to_boundary


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confusion(rows: list[dict]) -> dict:
    known = [row for row in rows if row["visual_label"] != "unknown" and row["oracle"] is not None]
    tp = sum(row["visual_label"] == "crossed" and row["oracle"] for row in known)
    fp = sum(row["visual_label"] == "crossed" and not row["oracle"] for row in known)
    fn = sum(row["visual_label"] == "not_crossed" and row["oracle"] for row in known)
    tn = sum(row["visual_label"] == "not_crossed" and not row["oracle"] for row in known)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"total": len(rows), "known_comparable": len(known),
            "coverage": len(known) / len(rows) if rows else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision_on_known": precision, "recall_on_known": recall,
            "f1_on_known": f1,
            "unknown_visual": sum(row["visual_label"] == "unknown" for row in rows)}


def audit(*, capture_root: Path, freeze_path: Path, output: Path, host: str, port: int) -> dict:
    import carla

    if output.exists():
        raise FileExistsError(output)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze["status"] != "provisional_auto_visual_frozen_for_disagreement_audit_only":
        raise RuntimeError("visual labels not frozen")
    visual_path = Path(freeze["source_path"])
    if sha256(visual_path) != freeze["source_sha256"]:
        raise RuntimeError("frozen visual-label hash mismatch")
    labels = json.loads(visual_path.read_text(encoding="utf-8"))
    inventory = json.loads((capture_root / "route_inventory.json").read_text(encoding="utf-8"))
    route_by_name = {route["name"]: route for route in inventory["routes"]}
    client = carla.Client(host, port)
    client.set_timeout(90)
    road_map = client.get_world().get_map()
    if road_map.name != inventory["map"]:
        raise RuntimeError("CARLA map differs from capture")
    rows = []
    for item in labels["rows"]:
        sealed = capture_root / "sealed_oracle" / f"{item['sample_id']}.json"
        truth = json.loads(sealed.read_text(encoding="utf-8"))
        route = route_by_name[item["route"]]
        waypoint = road_map.get_waypoint_xodr(route["road_id"], route["lane_id"],
                                             truth["reference_s_m"])
        if waypoint is None:
            raise RuntimeError("frozen waypoint disappeared")
        pose = truth["vehicle_pose"]
        transform = carla.Transform(carla.Location(*pose["location"]),
                                    carla.Rotation(*pose["rotation"]))
        inverse = transform.get_inverse_matrix()
        world_points = boundary_world_points(carla, road_map, waypoint, item["side"],
                                              distances=(-4.0, -3.0, -2.0, -1.0, 0.0,
                                                         1.0, 2.0, 3.0, 4.0))
        boundary = []
        for point in world_points:
            x, y_right, _ = transform_point(inverse, point)
            boundary.append((x, -y_right))
        # Fixed Audi A2 wheel-center x/y from CARLA physics inspection;
        # these are ground-projected centers, not body bounding-box corners.
        y_left = 0.715 if item["side"] == "left" else -0.715
        wheel_points = ((1.250, y_left), (-1.256, y_left), (1.250, y_left))
        try:
            clearance = footprint_clearance_to_boundary(boundary, wheel_points,
                                                         side=item["side"])
            oracle = clearance < 0.0
            reason = None
        except CurveGeometryError as exc:
            clearance = None
            oracle = None
            reason = str(exc)
        rows.append({"sample_id": item["sample_id"], "episode_id": item["episode_id"],
                     "scenario": item["route"], "side": item["side"],
                     "maneuver": item["maneuver"], "frame_index": item["frame_index"],
                     "visual_label": item["label"], "oracle": oracle,
                     "oracle_signed_clearance_m": clearance, "oracle_reason": reason})
    overall = confusion(rows)
    by_episode = {episode: confusion([row for row in rows if row["episode_id"] == episode])
                  for episode in sorted({row["episode_id"] for row in rows})}
    report = {"schema": "carla-wheel-visual-oracle-audit-v1", "status": "audited",
              "claim_scope": "CARLA geometry of wheel centers vs OpenDRIVE lane boundary; not painted-stripe-center or road-real truth",
              "visual_labels_sha256": freeze["source_sha256"],
              "freeze_sha256": sha256(freeze_path),
              "wheel_local_centers_x_y_left_m": [[1.250, 0.715], [-1.256, 0.715],
                                                  [1.250, -0.715], [-1.256, -0.715]],
              "overall": overall, "by_episode": by_episode, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"status": report["status"], "overall": overall}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2002)
    args = parser.parse_args()
    print(json.dumps(audit(capture_root=args.capture_root, freeze_path=args.freeze,
                           output=args.output, host=args.host, port=args.port)))


if __name__ == "__main__":
    main()
