"""Frozen-protocol RGB-only paint proposals on Town04 development frames.

This intentionally simple comparator cannot infer legal marking semantics or
centimetre intrusion. CARLA oracle channels are never loaded by this module.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.infer_quan_rgb_dynamic import select_rgb_records
from scripts.validate_quan_carla_roadline_dynamic import sha


PROTOCOL = {
    "color_space": "OpenCV HSV",
    "white_min_value": 210,
    "white_max_saturation": 80,
    "yellow_hue_min": 15,
    "yellow_hue_max": 40,
    "yellow_min_saturation": 65,
    "yellow_min_value": 140,
    "roi_top_fraction": 270 / 590,
    "roi_left_fraction": 200 / 1640,
    "roi_right_fraction": 1550 / 1640,
    "hough_votes": 25,
    "min_line_length_px": 24,
    "max_line_gap_px": 35,
    "min_vertical_extent_px": 20,
    "min_segment_mid_y_fraction": 375 / 590,
    "anchor_y_fraction": 550 / 590,
    "anchor_cluster_gap_px": 80,
    "min_cluster_total_length_px": 250,
}


def extract_candidates(image: np.ndarray) -> list[dict]:
    """Return image-space proposals; side/identity remain unknown."""
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or min(image.shape[:2]) < 100):
        raise ValueError("expected uint8 BGR image")
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] >= PROTOCOL["white_min_value"]) & (
        hsv[:, :, 1] <= PROTOCOL["white_max_saturation"])
    yellow = ((hsv[:, :, 0] >= PROTOCOL["yellow_hue_min"])
              & (hsv[:, :, 0] <= PROTOCOL["yellow_hue_max"])
              & (hsv[:, :, 1] >= PROTOCOL["yellow_min_saturation"])
              & (hsv[:, :, 2] >= PROTOCOL["yellow_min_value"]))
    binary = (white | yellow).astype(np.uint8) * 255
    binary[:round(PROTOCOL["roi_top_fraction"] * height)] = 0
    binary[:, :round(PROTOCOL["roi_left_fraction"] * width)] = 0
    binary[:, round(PROTOCOL["roi_right_fraction"] * width):] = 0
    lines = cv2.HoughLinesP(
        binary, 1, np.pi / 180, threshold=PROTOCOL["hough_votes"],
        minLineLength=PROTOCOL["min_line_length_px"],
        maxLineGap=PROTOCOL["max_line_gap_px"])
    if lines is None:
        return []
    anchor_y = PROTOCOL["anchor_y_fraction"] * height
    segments = []
    for raw in lines.reshape(-1, 4):
        x1, y1, x2, y2 = (int(value) for value in raw)
        if abs(y2 - y1) < PROTOCOL["min_vertical_extent_px"]:
            continue
        if (y1 + y2) / 2 < PROTOCOL["min_segment_mid_y_fraction"] * height:
            continue
        anchor_x = x1 + (anchor_y - y1) * (x2 - x1) / (y2 - y1)
        if not (PROTOCOL["roi_left_fraction"] * width <= anchor_x
                < PROTOCOL["roi_right_fraction"] * width):
            continue
        length = float(np.hypot(x2 - x1, y2 - y1))
        segments.append((anchor_x, length, ((x1, y1), (x2, y2))))
    segments.sort(key=lambda item: item[0])
    groups: list[list] = []
    for segment in segments:
        if not groups or segment[0] - groups[-1][-1][0] > PROTOCOL["anchor_cluster_gap_px"]:
            groups.append([])
        groups[-1].append(segment)
    candidates = []
    for group in groups:
        length = sum(item[1] for item in group)
        if length < PROTOCOL["min_cluster_total_length_px"]:
            continue
        coordinates = np.asarray([point for item in group for point in item[2]], dtype=float)
        ys = coordinates[:, 1]
        xs = coordinates[:, 0]
        if np.ptp(ys) < 25:
            continue
        coefficients = np.polyfit(ys, xs, 1)
        y_start, y_end = max(int(np.min(ys)), 0), min(int(np.max(ys)), height - 1)
        sample_ys = range(y_start, y_end + 1, 8)
        points = [[float(np.clip(np.polyval(coefficients, y), 0, width - 1)), float(y)]
                  for y in sample_ys]
        if not points:
            continue
        candidates.append({"anchor_x_px": float(np.average(
            [item[0] for item in group], weights=[item[1] for item in group])),
            "pixel_points": points, "segment_count": len(group),
            "total_segment_length_px": length,
            "image_side_guess": "left" if np.mean(xs) < width / 2 else "right",
            "lane_identity": "unknown", "legal_style": "unknown"})
    return sorted(candidates, key=lambda item: item["anchor_x_px"])


def infer(capture_report_path: Path, m0_manifest_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use a new run_id")
    manifest = json.loads(m0_manifest_path.read_text(encoding="utf-8-sig"))
    if (manifest.get("status") != "SOURCE_AND_PROTOCOL_LOCKED"
            or manifest.get("schema") != "quan-lane-m0-rgb-availability-protocol-v1"
            or manifest["sources"]["capture"]["sha256"] != sha(capture_report_path)):
        raise RuntimeError("M0 source/protocol binding mismatch")
    capture = json.loads(capture_report_path.read_text(encoding="utf-8"))
    rows = select_rgb_records(capture, capture_report_path.parent)
    output_dir.mkdir(parents=True)
    predictions = output_dir / "predictions"
    predictions.mkdir()
    paths = []
    try:
        for row in rows:
            if sha(row["image_path"]) != row["image_sha256"]:
                raise RuntimeError(f"RGB file hash mismatch: {row['sample_id']}")
            image = cv2.imdecode(np.fromfile(str(row["image_path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (capture["camera"]["height"], capture["camera"]["width"]):
                raise RuntimeError(f"RGB image dimensions mismatch: {row['sample_id']}")
            candidates = extract_candidates(image)
            record = {"schema": "quan-rgb-only-paint-candidates-v1",
                      "sample_id": row["sample_id"], "frame_index": row["frame_index"],
                      "timestamp_ns": row["timestamp_ns"],
                      "image_sha256": row["image_sha256"],
                      "candidate_count": len(candidates), "candidates": candidates,
                      "numeric_ready": False, "warning_enabled": False,
                      "reason_codes": [] if candidates else ["NO_RGB_PAINT_CANDIDATE"]}
            path = predictions / (row["sample_id"] + ".json")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, allow_nan=False)
                stream.write("\n")
            paths.append(path)
        listing = hashlib.sha256("".join(
            path.name + ":" + sha(path) + "\n" for path in paths
        ).encode()).hexdigest()
        summary = {"schema": "quan-rgb-only-paint-inference-manifest-v1",
                   "status": "PREDICTION_COMPLETE",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "claim_scope": "Town04 development RGB-only paint proposals; no lane identity/physical GT",
                   "capture_report_sha256": sha(capture_report_path),
                   "m0_manifest_sha256": sha(m0_manifest_path),
                   "script_sha256": sha(Path(__file__)),
                   "protocol": PROTOCOL, "frame_count": len(paths),
                   "prediction_listing_sha256": listing,
                   "predictor_inputs": ["RGB"],
                   "predictor_excluded_inputs": ["CARLA map", "CARLA pose",
                                                 "semantic RoadLine", "CARLA depth",
                                                 "marking metadata"],
                   "warning_enabled": False}
        (output_dir / "inference_manifest.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary
    except Exception as error:
        (output_dir / "inference_incomplete.json").write_text(json.dumps(
            {"status": "INCOMPLETE", "error": str(error), "predictions_saved": len(paths)},
            indent=2) + "\n", encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-report", type=Path, required=True)
    parser.add_argument("--m0-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = infer(args.capture_report, args.m0_manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "frame_count": result["frame_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
