"""Offline CARLA OpenDRIVE route inventory for route-level Z split design."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def inventory(xodr_paths: list[Path], output_path: Path) -> dict:
    import carla

    if output_path.exists():
        raise RuntimeError("inventory already exists")
    maps = {}
    for path in xodr_paths:
        name = path.stem
        road_map = carla.Map(name, path.read_text(encoding="utf-8"))
        grouped = defaultdict(list)
        for wp in road_map.generate_waypoints(3.0):
            if wp.lane_id == -1 and wp.lane_type == carla.LaneType.Driving:
                grouped[int(wp.road_id)].append(float(wp.s))
        candidates = []
        for road_id, stations in sorted(grouped.items()):
            if max(stations) < 35 or max(stations) - min(stations) < 25:
                continue
            station = 15.0 if min(stations) <= 15 <= max(stations) - 20 else min(stations) + 5
            wp = road_map.get_waypoint_xodr(road_id, -1, station)
            if wp is None:
                continue
            candidates.append({"road_id": road_id, "lane_id": -1,
                               "station_m": round(station, 3),
                               "s_min_m": round(min(stations), 3),
                               "s_max_m": round(max(stations), 3),
                               "left_marking": str(wp.left_lane_marking.type),
                               "right_marking": str(wp.right_lane_marking.type),
                               "left_color": str(wp.left_lane_marking.color),
                               "right_color": str(wp.right_lane_marking.color),
                               "render_verified": False})
        maps[name] = {"xodr_path": str(path), "xodr_sha256": sha(path),
                      "candidate_count": len(candidates), "candidates": candidates}
    report = {"schema": "quan-z1-offline-route-inventory-v1",
              "status": "METADATA_ONLY_NOT_RENDER_VERIFIED",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "maps": maps, "predictor_inputs": [], "warning_enabled": False,
              "claim_scope": "OpenDRIVE inventory only; not visible-paint ground truth"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xodr", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inventory(args.xodr, args.output)
    print(json.dumps({name: info["candidate_count"] for name, info in result["maps"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
