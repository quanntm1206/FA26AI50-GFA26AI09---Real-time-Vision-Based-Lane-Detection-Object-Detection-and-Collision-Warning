"""Conservative RGB-only visual wheel/stripe annotator for CARLA side views.

This consumes annotation_inputs/ and third-person RGB only. It never reads
sealed_oracle/, CARLA pose, map geometry, or onboard predictions. Ambiguity
produces ``unknown`` rather than a fabricated wheel crossing label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


WHEEL_CONTACT_PX = {
    "left": ((420, 480), (735, 480)),
    "right": ((605, 480), (300, 480)),
}
MIN_LINE_LENGTH = 75
MAX_SLOPE = 0.22
CONTACT_MARGIN_PX = 12


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_lines(image_bgr: np.ndarray, *, target_color: str | None = None) -> list[dict]:
    if image_bgr.shape[:2] != (768, 1024):
        raise ValueError("third-view image must be 1024x768")
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 45, 120), (45, 255, 255))
    # White paint and bright asphalt overlap in raw HSV. A horizontal
    # bright-stripe matched filter suppresses road texture before Hough.
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (41, 5), 0)
    response = 2 * smooth - np.roll(smooth, 14, axis=0) - np.roll(smooth, -14, axis=0)
    white = np.where(response > 18.0, 255, 0).astype(np.uint8)
    # Road marking near visible tire-ground level; discard sky/roof/guardrail.
    yellow[:365] = 0
    white[:340] = 0
    yellow[650:] = 0
    white[650:] = 0
    # The fixed chase view also sees bright wheel rims and body highlights;
    # these are not paint and must not seed a horizontal road-line fit.
    yellow[365:505, 200:820] = 0
    white[340:505, 200:820] = 0
    candidates = []
    for name, mask in (("yellow", yellow), ("white", white)):
        if target_color is not None and name != target_color:
            continue
        raw = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=35,
                              minLineLength=MIN_LINE_LENGTH, maxLineGap=25)
        if raw is None:
            continue
        for value in raw[:, 0]:
            x1, y1, x2, y2 = (int(v) for v in value)
            if x1 == x2:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) > MAX_SLOPE:
                continue
            candidates.append({"color": name, "x1": x1, "y1": y1,
                               "x2": x2, "y2": y2, "slope": slope,
                               "intercept": y1 - slope * x1,
                               "length": float(np.hypot(x2 - x1, y2 - y1))})
    return candidates


def annotate_image(image_bgr: np.ndarray, *, side: str,
                   target_color: str | None = None) -> dict:
    if side not in WHEEL_CONTACT_PX:
        raise ValueError("unknown side")
    if target_color not in (None, "yellow", "white"):
        raise ValueError("target_color must be visually verified yellow/white or None")
    candidates = candidate_lines(image_bgr, target_color=target_color)
    wheels = []
    for wheel_name, (x, y) in zip(("front", "rear"), WHEEL_CONTACT_PX[side]):
        nearby = []
        for line in candidates:
            predicted_y = line["slope"] * x + line["intercept"]
            if abs(predicted_y - y) > 160:
                continue
            left = min(line["x1"], line["x2"])
            right = max(line["x1"], line["x2"])
            # Single dash cannot be extrapolated through an invisible gap.
            directly_supported = left - 20 <= x <= right + 20
            nearby.append((abs(predicted_y - y), line, predicted_y,
                           directly_supported, left, right))
        # Prefer paint directly observed at the wheel's image x. A short
        # distant segment may extrapolate to y≈contact by accident.
        nearby.sort(key=lambda item: (not item[3], item[0], -item[1]["length"]))
        if not nearby:
            wheels.append({"wheel": wheel_name, "label": "unknown",
                           "reason": "NO_VISIBLE_PAINT_NEAR_WHEEL"})
            continue
        distance, line, line_y, direct, left, right = nearby[0]
        if not direct:
            # Allow interpolation only when two observed painted segments of
            # the same color bracket the wheel and agree on y at the wheel.
            agreeing = [part for part in nearby if part[1]["color"] == line["color"]
                        and abs(part[2] - line_y) <= 12]
            before = any(part[5] < x for part in agreeing)
            after = any(part[4] > x for part in agreeing)
            if not (before and after):
                wheels.append({"wheel": wheel_name, "label": "unknown",
                               "reason": "UNBRACKETED_DASH_GAP", "paint_color": line["color"]})
                continue
        delta = line_y - y
        label = "unknown" if abs(delta) <= CONTACT_MARGIN_PX else (
            "crossed" if delta < 0 else "not_crossed")
        wheels.append({"wheel": wheel_name, "label": label,
                       "reason": "NEAR_STRIPE_CENTER" if label == "unknown" else "VISIBLE_STRIPE_GEOMETRY",
                       "paint_color": line["color"], "line_y_px": round(line_y, 2),
                       "contact_y_px": y, "signed_image_delta_px": round(delta, 2),
                       "direct_paint_support": direct})
    if any(wheel["label"] == "crossed" for wheel in wheels):
        label = "crossed"
    elif all(wheel["label"] == "not_crossed" for wheel in wheels):
        label = "not_crossed"
    else:
        label = "unknown"
    return {"label": label, "wheels": wheels,
            "candidate_line_count": len(candidates),
            "reason_codes": sorted({wheel["reason"] for wheel in wheels
                                    if wheel["label"] == "unknown"})}


def annotate_run(capture_root: Path, output: Path, *, color_map: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    source = capture_root / "annotation_inputs"
    if not source.is_dir():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"crossed": 0, "not_crossed": 0, "unknown": 0}
    visual_colors = json.loads(color_map.read_text(encoding="utf-8")) if color_map else {}
    rows = []
    for path in sorted(source.glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        third = meta["images"]["third"]
        image_path = Path(third["path"])
        if sha256(image_path) != third["sha256"]:
            raise RuntimeError(f"third-view hash mismatch: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"unreadable third-view image: {image_path}")
        target_color = visual_colors.get(meta["route"], {}).get(meta["side"])
        estimate = annotate_image(image, side=meta["side"], target_color=target_color)
        counts[estimate["label"]] += 1
        rows.append({"sample_id": meta["sample_id"], "episode_id": meta["episode_id"],
                     "frame_index": meta["frame_index"], "split": meta["split"],
                     "route": meta["route"], "side": meta["side"],
                     "maneuver": meta["maneuver"], "carla_frame": third["carla_frame"],
                     "timestamp_ns": third["timestamp_ns"],
                     "third_view_sha256": third["sha256"],
                     "visual_target_color": target_color, **estimate})
    payload = {"schema": "carla-wheel-visual-annotation-v1", "status": "auto_visual_draft",
               "claim_scope": "RGB-only side-view CV annotator; not human-verified wheel-contact truth",
               "source_capture": str(capture_root), "count": len(rows),
               "visual_color_map_path": str(color_map) if color_map else None,
               "visual_color_map_sha256": sha256(color_map) if color_map else None,
               "counts": counts, "wheel_contact_px": WHEEL_CONTACT_PX,
               "contact_margin_px": CONTACT_MARGIN_PX, "rows": rows}
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"status": payload["status"], "count": len(rows), "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--color-map", type=Path)
    args = parser.parse_args()
    print(json.dumps(annotate_run(args.capture_root, args.output,
                                  color_map=args.color_map)))


if __name__ == "__main__":
    main()
