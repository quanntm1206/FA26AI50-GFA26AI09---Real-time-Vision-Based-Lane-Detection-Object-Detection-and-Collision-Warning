"""Audit pre-registered AA validation captures before decoder scoring."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_quan_rgb_stress import _masks
from scripts.validate_quan_carla_roadline_dynamic import sha


def validate(protocol_path: Path, capture_root: Path, y_lock_path: Path,
             output_path: Path) -> dict:
    import carla

    if output_path.exists():
        raise RuntimeError("AA quality output exists; use a new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    lock = json.loads(y_lock_path.read_text(encoding="utf-8"))
    if (protocol.get("schema") != "quan-aa0-curve-decoder-protocol-v1"
            or protocol.get("status") != "PRE_REGISTERED_BEFORE_NEW_CAPTURE_OR_DECODER_SCORING"
            or lock.get("schema") != "quan-y2-evaluator-source-lock-v1"
            or lock.get("status") != "LOCKED_BEFORE_SCORING"):
        raise RuntimeError("AA protocol/evaluator lock mismatch")
    for item in (*protocol["sources"].values(), *lock["files"].values()):
        if sha(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"AA locked source drift: {item['path']}")
    component = json.loads(Path(lock["files"]["q0_components"]["path"]).read_text(
        encoding="utf-8"))["parameters"]
    maps = {}
    audited_routes = [("validation", route) for route in protocol["routes"]["validation"]]
    audited_routes += [("fallback", route) for route in protocol["routes"]["label_quality_fallback_only"]
                       if (capture_root / f"fallback_{route['map'].split('_')[0]}_road{route['road_id']}"
                           / "capture_report.json").is_file()]
    for map_name in {route["map"] for _, route in audited_routes}:
        item = lock["files"][map_name.split("_")[0] + "_OpenDRIVE"]
        maps[map_name] = carla.Map(map_name, Path(item["path"]).read_text(
            encoding="utf-8"))
    rows = []
    total_bytes = 0
    for role, route in audited_routes:
        name = f"{role}_{route['map'].split('_')[0]}_road{route['road_id']}"
        report_path = capture_root / name / "capture_report.json"
        capture = json.loads(report_path.read_text(encoding="utf-8"))
        if (capture.get("schema") != "quan-carla-roadline-depth-dynamic-v2"
                or capture.get("status") != "CAPTURE_COMPLETE"
                or capture.get("frame_count") != route["frames"]
                or capture.get("map") != "Carla/Maps/" + route["map"]
                or capture.get("route", {}).get("road_id") != route["road_id"]
                or capture.get("seed") != route["seed"]
                or capture.get("weather") != route["weather"]
                or capture.get("warning_enabled") is not False):
            raise RuntimeError(f"AA capture metadata mismatch: {report_path}")
        pixels = {side: 0 for side in ("left", "right", "unknown")}
        both = 0
        counted_bytes = 0
        frame_rows = []
        for index, frame in enumerate(capture["rows"]):
            sample = frame["sample_id"]
            if frame["frame_index"] != index:
                raise RuntimeError("AA frame ordering mismatch")
            for filename, expected in frame["files"].items():
                file = report_path.parent / filename
                if sha(file) != expected:
                    raise RuntimeError(f"AA frame hash drift: {file}")
                counted_bytes += file.stat().st_size
            rgb = np.asarray(Image.open(report_path.parent / f"{sample}_rgb.png").convert("RGB"))
            binary = np.asarray(Image.open(report_path.parent / f"{sample}_roadline_mask.png"))
            tags = np.asarray(Image.open(report_path.parent / f"{sample}_semantic_tags.png"))
            if (rgb.shape != (590, 1640, 3) or binary.shape != (590, 1640)
                    or tags.shape != binary.shape or not np.isin(binary, (0, 255)).all()
                    or not np.array_equal(binary == 255, tags == 24)):
                raise RuntimeError(f"AA RGB-mask-tag registration mismatch: {sample}")
            assigned = _masks(carla, maps[route["map"]], capture, frame,
                              binary == 255, component=component)
            visible = bool(assigned["left_pixels"] and assigned["right_pixels"])
            both += int(visible)
            for side in pixels:
                pixels[side] += assigned[side + "_pixels"]
            frame_rows.append({"sample_id": sample, "frame_index": index,
                               "both_reference_visible": visible,
                               "left_pixels": assigned["left_pixels"],
                               "right_pixels": assigned["right_pixels"],
                               "unknown_pixels": assigned["unknown_pixels"]})
        if counted_bytes != capture["image_bytes"]:
            raise RuntimeError("AA capture byte accounting mismatch")
        total_bytes += counted_bytes
        fraction = ((pixels["left"] + pixels["right"]) / sum(pixels.values())
                    if sum(pixels.values()) else 0.0)
        gate = protocol["quality_gate_before_decoder_scoring"]
        passed = both >= gate["min_both_visible_reference_frames"] and fraction >= gate["min_assigned_pixel_fraction"]
        rows.append({"route": name, "role": role,
                     "capture_report_path": str(report_path),
                     "capture_report_sha256": sha(report_path),
                     "frames": capture["frame_count"], "image_bytes": counted_bytes,
                     "both_visible_frames": both, "assigned_pixel_fraction": fraction,
                     "pixels": pixels, "pass": passed, "frame_rows": frame_rows})
    if total_bytes > protocol["budget"]["max_all_new_capture_bytes"]:
        raise RuntimeError("AA cumulative capture byte cap exceeded")
    primary = rows[:len(protocol["routes"]["validation"])]
    failed_primary = [row for row in primary if not row["pass"]]
    fallback = [row for row in rows if row["role"] == "fallback"]
    fallback_allowed = (len(failed_primary) == 1 and failed_primary[0]["route"] ==
                        "validation_Town05_road45")
    ready = (all(row["pass"] for row in primary) or
             (fallback_allowed and len(fallback) == 1 and fallback[0]["pass"]
              and primary[0]["pass"]))
    if fallback and not fallback_allowed:
        raise RuntimeError("AA fallback capture not justified by primary label quality")
    result = {"schema": "quan-aa1-capture-quality-v1",
              "status": "READY_FOR_DECODER_SCORING" if ready else "INCOMPLETE_LABEL_QUALITY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": sha(protocol_path), "y_lock_sha256": sha(y_lock_path),
              "script_sha256": sha(Path(__file__)), "image_bytes_total": total_bytes,
              "rows": rows,
              "selected_validation_routes": ([primary[0]["route"], fallback[0]["route"]]
                                             if fallback_allowed and fallback and fallback[0]["pass"]
                                             else [row["route"] for row in primary if row["pass"]]),
              "claim_scope": "CARLA evaluator-only visible paint quality",
              "predictor_access_allowed": False, "warning_enabled": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--y-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.protocol, args.capture_root, args.y_lock, args.output)
    print(json.dumps({"status": result["status"], "image_bytes_total": result["image_bytes_total"],
                      "routes": [{"route": row["route"], "both_visible_frames": row["both_visible_frames"],
                                  "assigned_pixel_fraction": row["assigned_pixel_fraction"]}
                                 for row in result["rows"]]}))
    return 0 if result["status"] == "READY_FOR_DECODER_SCORING" else 2


if __name__ == "__main__":
    raise SystemExit(main())
