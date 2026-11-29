"""Z0 source-feasibility audit before creating any synthetic training labels."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from scripts.validate_quan_carla_roadline_dynamic import sha


def audit(score_path: Path, lock_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise RuntimeError("Z0 audit exists; use new run_id")
    score = json.loads(score_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    records_path = Path(score["records_path"])
    if (score.get("schema") != "quan-y2-frozen-proposal-recall-v1"
            or score.get("records_sha256") != sha(records_path)
            or score.get("source_lock_sha256") != sha(lock_path)
            or score.get("frame_count") != 60):
        raise RuntimeError("Z0 Y2 source binding mismatch")
    rows = [json.loads(line) for line in records_path.read_text(
        encoding="utf-8").splitlines() if line]
    if len(rows) != 60:
        raise RuntimeError("Z0 raw record coverage mismatch")
    episodes = {}
    for source in ("Town04_road5", "Town05_road19"):
        capture_item = lock["development"][source]["capture"]
        semantic_item = lock["development"][source]["semantic"]
        capture_path = Path(capture_item["path"])
        semantic_path = Path(semantic_item["path"])
        if sha(capture_path) != capture_item["sha256"] or sha(semantic_path) != semantic_item["sha256"]:
            raise RuntimeError("Z0 capture/semantic hash mismatch")
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
        subset = [row for row in rows if row["source"] == source]
        if (len(subset) != 30 or len(capture["rows"]) != 30
                or len(semantic["rows"]) != 30
                or [row["sample_id"] for row in subset]
                != [row["sample_id"] for row in capture["rows"]]):
            raise RuntimeError("Z0 episode frame registration mismatch")
        for row, frame, sem in zip(subset, capture["rows"], semantic["rows"]):
            sample = row["sample_id"]
            rgb = capture_path.parent / (sample + "_rgb.png")
            mask = capture_path.parent / (sample + "_roadline_mask.png")
            tags = semantic_path.parent / (sample + "_semantic_tags.png")
            if (sha(rgb) != row["rgb_sha256"]
                    or sha(mask) != row["mask_sha256"]
                    or sha(tags) != row["tags_sha256"]
                    or sem["sample_id"] != sample
                    or sum(row["paint_pixels"].values()) != frame["roadline_pixels"]):
                raise RuntimeError("Z0 image/label registration or pixel accounting mismatch")
        deltas_ns = [capture["rows"][i+1]["timestamp_ns"]
                     - capture["rows"][i]["timestamp_ns"] for i in range(29)]
        if any(delta <= 0 for delta in deltas_ns):
            raise RuntimeError("Z0 nonmonotonic timestamps")
        pixels = {side: sum(row["paint_pixels"][side] for row in subset)
                  for side in ("left", "right", "unknown")}
        assigned = pixels["left"] + pixels["right"]
        episodes[source] = {
            "capture_sha256": sha(capture_path), "semantic_sha256": sha(semantic_path),
            "map": capture["map"], "road_id": capture["route"]["road_id"],
            "seed": capture.get("seed"), "weather": capture.get("weather"),
            "frames": 30, "reference_ready_frames": sum(r["reference_ready"] for r in subset),
            "paint_pixels_total": pixels,
            "assigned_pixel_fraction": assigned / sum(pixels.values()),
            "timestamp_delta_ms_median": statistics.median(deltas_ns) / 1e6,
            "station_m_first_last": [capture["rows"][0]["reference_s_m"],
                                     capture["rows"][-1]["reference_s_m"]],
            "scenario_counts": {scenario: sum(frame["scenario"] == scenario
                                              for frame in capture["rows"])
                                for scenario in sorted({frame["scenario"]
                                                        for frame in capture["rows"]})}}
    output = {"schema": "quan-z0-source-feasibility-v1",
              "status": "SOURCE_REGISTRATION_VERIFIED_TAXONOMY_PENDING",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "score_sha256": sha(score_path), "lock_sha256": sha(lock_path),
              "script_sha256": sha(Path(__file__)), "episodes": episodes,
              "training_allowed": False,
              "reason_codes": ["ROADLINE_SEMANTIC_MASK_DOES_NOT_IDENTIFY_EDGE_VS_DIVIDER",
                               "EGO_SIDE_MASK_IS_EVALUATOR_DERIVED_NOT_PIXEL_HUMAN_GT",
                               "ROUTE_LEVEL_TRAIN_VAL_HOLDOUT_SPLIT_NOT_LOCKED"],
              "claim_scope": "CARLA source diagnostics; no road/legal/physical GT",
              "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.score, args.lock, args.output)
    print(json.dumps({"status": result["status"], "episodes": result["episodes"],
                      "training_allowed": result["training_allowed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
