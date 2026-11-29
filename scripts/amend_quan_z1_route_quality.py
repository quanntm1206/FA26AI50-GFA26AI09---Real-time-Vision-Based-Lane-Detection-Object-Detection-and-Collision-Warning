"""One bounded route replacement after label-only Z1 quality failure."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


REPLACEMENTS = {"train": ("Town05_Opt", 5, 34, 734, "ClearNoon"),
                "validation": ("Town05_Opt", 24, 38, 838, "SoftRainSunset")}


def amend(protocol_path: Path, quality_path: Path, capture_index_path: Path,
          output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("amended protocol already exists")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    capture_index = json.loads(capture_index_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-z1-rgb-roadline-pilot-protocol-v1"
            or quality.get("status") != "INCOMPLETE_LABEL_QUALITY"
            or quality.get("protocol_sha256") != sha(protocol_path)
            or quality.get("capture_index_sha256") != sha(capture_index_path)
            or capture_index.get("status") != "CAPTURE_COMPLETE"):
        raise RuntimeError("Z1 amendment source mismatch")
    failed = {(row["key"][0], row["key"][1], row["key"][2])
              for row in quality["rows"] if not row["pass"]}
    if failed != {("train", "Town05_Opt", 5),
                  ("validation", "Town05_Opt", 24)}:
        raise RuntimeError("Z1 failed-route set differs from amendment scope")
    inventory_item = protocol["sources"]["route_inventory"]
    inventory = json.loads(Path(inventory_item["path"]).read_text(encoding="utf-8"))
    if sha(Path(inventory_item["path"])) != inventory_item["sha256"]:
        raise RuntimeError("Z1 route inventory hash drift")
    amended = json.loads(json.dumps(protocol))
    amended["schema"] = "quan-z1b-rgb-roadline-pilot-protocol-v1"
    amended["status"] = "AMENDED_AFTER_LABEL_QUALITY_ONLY_BEFORE_TRAINING"
    amended["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    amended["amendment_sources"] = {
        "original_protocol": {"path": str(protocol_path), "sha256": sha(protocol_path)},
        "label_quality": {"path": str(quality_path), "sha256": sha(quality_path)},
        "prior_capture_index": {"path": str(capture_index_path),
                                "sha256": sha(capture_index_path)}}
    amended["amendment_reason"] = (
        "Town05 roads 5/24 failed pre-registered assigned-pixel fraction 0.60; "
        "replace by distinct OpenDRIVE roads before any model training/inference; "
        "all original captures retained and excluded, thresholds unchanged")
    amended["budget"]["prior_capture_bytes"] = capture_index["image_bytes_total"]
    amended["budget"]["replacement_capture_max_bytes"] = (
        amended["budget"]["max_all_new_capture_bytes"]
        - capture_index["image_bytes_total"])
    for split, (map_name, old_road, new_road, seed, weather) in REPLACEMENTS.items():
        route = next(row for row in amended["routes"][split]
                     if row["map"] == map_name and row["road_id"] == old_road)
        inventory_route = next(row for row in inventory["maps"][map_name]["candidates"]
                               if row["road_id"] == new_road)
        route.update({"road_id": new_road, "station_m": inventory_route["station_m"],
                      "seed": seed, "weather": weather,
                      "route_metadata_not_visible_gt": {
                          "left": inventory_route["left_marking"],
                          "right": inventory_route["right_marking"]}})
    amended["replacement_capture_only"] = [
        {"split": split, "map": map_name, "road_id": new_road}
        for split, (map_name, _, new_road, _, _) in REPLACEMENTS.items()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(amended, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return amended


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "quality", "capture-index", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = amend(args.protocol, args.quality, args.capture_index, args.output)
    print(json.dumps({"status": result["status"], "sha256": sha(args.output),
                      "replacement_budget_bytes":
                      result["budget"]["replacement_capture_max_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
