"""Offline OpenDRIVE curvature inventory for pre-registered decoder route split."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def _angle_delta(a: float, b: float) -> float:
    return (b - a + 180.0) % 360.0 - 180.0


def inventory(route_inventory_path: Path, output_path: Path) -> dict:
    import carla

    if output_path.exists():
        raise RuntimeError("AA curvature inventory exists")
    source = json.loads(route_inventory_path.read_text(encoding="utf-8"))
    if source.get("status") != "METADATA_ONLY_NOT_RENDER_VERIFIED":
        raise RuntimeError("AA route inventory source mismatch")
    maps = {}
    for map_name, item in source["maps"].items():
        xodr_path = Path(item["xodr_path"])
        if sha(xodr_path) != item["xodr_sha256"]:
            raise RuntimeError("AA OpenDRIVE hash mismatch")
        road_map = carla.Map(map_name, xodr_path.read_text(encoding="utf-8"))
        candidates = []
        for route in item["candidates"]:
            start = float(route["station_m"])
            stop = min(float(route["s_max_m"]) - 3, start + 35)
            stations = [start + 5*i for i in range(int((stop-start)//5) + 1)]
            waypoints = [road_map.get_waypoint_xodr(route["road_id"], -1, s)
                         for s in stations]
            if len(waypoints) < 5 or any(wp is None for wp in waypoints):
                continue
            yaw = [wp.transform.rotation.yaw for wp in waypoints]
            turns = [_angle_delta(a, b) for a, b in zip(yaw[:-1], yaw[1:])]
            candidates.append({"road_id": route["road_id"],
                               "station_m": start, "stations_m": stations,
                               "heading_deg": yaw,
                               "abs_heading_change_deg": abs(_angle_delta(yaw[0], yaw[-1])),
                               "turn_total_abs_deg": sum(abs(x) for x in turns),
                               "max_5m_turn_deg": max(abs(x) for x in turns),
                               "left_marking": route["left_marking"],
                               "right_marking": route["right_marking"],
                               "left_color": route["left_color"],
                               "right_color": route["right_color"],
                               "render_verified": False})
        candidates.sort(key=lambda row: (-row["turn_total_abs_deg"], row["road_id"]))
        maps[map_name] = {"xodr_path": str(xodr_path),
                          "xodr_sha256": sha(xodr_path), "candidates": candidates}
    report = {"schema": "quan-aa0-offline-curvature-inventory-v1",
              "status": "METADATA_ONLY_NOT_RENDER_VERIFIED",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_inventory_sha256": sha(route_inventory_path),
              "script_sha256": sha(Path(__file__)), "maps": maps,
              "not_ground_truth": ["visible paint", "model accuracy", "legal style"],
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.route_inventory, args.output)
    print(json.dumps({name: len(item["candidates"])
                      for name, item in result["maps"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
