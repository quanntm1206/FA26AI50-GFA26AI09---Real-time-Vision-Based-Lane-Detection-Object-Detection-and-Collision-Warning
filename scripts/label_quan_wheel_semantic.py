"""Conservative simulator-assisted wheel/stripe labels from third-view sensors.

Only RGB, semantic tags and depth are read. CARLA pose/oracle are intentionally
absent from this module; ambiguous contact or stripe geometry stays unknown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


WHEEL_X = {"left": (420, 735), "right": (605, 300)}
CONTACT_MARGIN_PX = 12
MAX_POLY_RESIDUAL_P95_PX = 8
MIN_SUPPORT_PIXELS = 200
MAX_ONE_SIDED_EXTRAPOLATION_PX = 25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stripe_pixels(rgb: np.ndarray, tags: np.ndarray, color: str) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    if color == "yellow":
        color_mask = cv2.inRange(hsv, (15, 45, 120), (45, 255, 255)) > 0
    elif color == "white":
        color_mask = (hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 130)
    else:
        raise ValueError("color must be visually verified yellow or white")
    mask = (tags == 24) & color_mask
    mask[:300] = False
    mask[650:] = False
    return mask


def contact_y_from_car(tags: np.ndarray, x: int) -> int | None:
    strip = tags[340:580, max(0, x - 30):min(tags.shape[1], x + 31)] == 14
    yy = np.flatnonzero(strip.any(axis=1))
    return int(yy[-1] + 340) if yy.size else None


def fit_stripe(mask: np.ndarray, wheel_x: tuple[int, int]) -> dict | None:
    yy, xx = np.where(mask)
    if len(xx) < MIN_SUPPORT_PIXELS:
        return None
    # Bin medians remove unequal stripe widths and bound computation cost.
    bins = np.unique(xx // 8)
    centers = []
    for b in bins:
        points = yy[xx // 8 == b]
        if len(points) >= 2:
            centers.append((float(b * 8 + 4), float(np.median(points))))
    if len(centers) < 12:
        return None
    x = np.array([item[0] for item in centers])
    y = np.array([item[1] for item in centers])
    degree = 2 if len(x) >= 20 else 1
    try:
        coeff = np.polyfit(x, y, degree)
        residual = np.abs(y - np.polyval(coeff, x))
        keep = residual <= max(8.0, float(np.percentile(residual, 75)) * 1.5)
        if keep.sum() < 12:
            return None
        coeff = np.polyfit(x[keep], y[keep], degree)
        residual_p95 = float(np.percentile(np.abs(y[keep] - np.polyval(coeff, x[keep])), 95))
    except (np.linalg.LinAlgError, ValueError):
        return None
    if residual_p95 > MAX_POLY_RESIDUAL_P95_PX:
        return None
    supports = []
    for wx in wheel_x:
        left = x[keep][x[keep] < wx]
        right = x[keep][x[keep] > wx]
        if len(left) and len(right):
            gap = float(min(wx - left.max(), right.min() - wx))
        else:
            gap = float(min(abs(wx - x[keep].min()), abs(wx - x[keep].max())))
            if gap > MAX_ONE_SIDED_EXTRAPOLATION_PX:
                supports.append(None)
                continue
        supports.append({"line_y_px": float(np.polyval(coeff, wx)),
                         "support_gap_px": gap,
                         "uncertainty_px": max(CONTACT_MARGIN_PX, residual_p95 + 3.0 + 0.02 * gap)})
    return {"wheels": supports, "residual_p95_px": residual_p95,
            "support_min_x": float(x[keep].min()), "support_max_x": float(x[keep].max()),
            "support_pixels": int(len(xx))}


def label_frame(rgb: np.ndarray, tags: np.ndarray, depth: np.ndarray,
                *, side: str, target_color: str) -> dict:
    if side not in WHEEL_X or rgb.shape[:2] != (768, 1024) or tags.shape != (768, 1024) or depth.shape != tags.shape:
        raise ValueError("unsupported side or sensor dimensions")
    if not np.isfinite(depth).all() or not np.any(tags == 14):
        return {"label": "unknown", "reason_codes": ["INVALID_SENSOR_FRAME"], "wheels": []}
    xs = WHEEL_X[side]
    fit = fit_stripe(stripe_pixels(rgb, tags, target_color), xs)
    if fit is None:
        return {"label": "unknown", "reason_codes": ["STRIPE_FIT_UNSUPPORTED"],
                "wheels": [{"wheel": name, "label": "unknown", "reason": "STRIPE_FIT_UNSUPPORTED"}
                           for name in ("front", "rear")]}
    wheels = []
    for name, x, support in zip(("front", "rear"), xs, fit["wheels"]):
        contact_y = contact_y_from_car(tags, x)
        if contact_y is None or support is None:
            wheels.append({"wheel": name, "label": "unknown", "reason": "CONTACT_OR_STRIPE_UNSUPPORTED"})
            continue
        delta = support["line_y_px"] - contact_y
        uncertainty = support["uncertainty_px"]
        state = ("unknown" if abs(delta) <= uncertainty else
                 "crossed" if delta < 0 else "not_crossed")
        wheels.append({"wheel": name, "label": state,
                       "reason": "NEAR_CROSSING_BOUNDARY" if state == "unknown" else "OBSERVED_BRACKETED_STRIPE",
                       "contact_y_px": contact_y, "signed_image_delta_px": round(delta, 2),
                       "uncertainty_px": round(uncertainty, 2), **support})
    label = ("crossed" if any(w["label"] == "crossed" for w in wheels) else
             "not_crossed" if all(w["label"] == "not_crossed" for w in wheels) else "unknown")
    return {"label": label, "reason_codes": sorted({w["reason"] for w in wheels if w["label"] == "unknown"}),
            "wheels": wheels, "stripe_fit": {k: v for k, v in fit.items() if k != "wheels"}}


def label_run(capture_root: Path, output: Path, *, color_map: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    colors = json.loads(color_map.read_text(encoding="utf-8"))
    rows = []
    for path in sorted((capture_root / "annotation_inputs").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        images = meta["images"]
        if not {"onboard", "third", "semantic_tags", "depth"}.issubset(images):
            raise ValueError("sensor suite incomplete")
        frames = {(item["carla_frame"], item["timestamp_ns"]) for item in images.values()}
        if len(frames) != 1:
            raise ValueError("sensor synchronization mismatch")
        for item in images.values():
            if sha256(Path(item["path"])) != item["sha256"]:
                raise ValueError("sensor hash mismatch")
        color = colors[meta["route"]][meta["side"]]
        rgb = cv2.imread(images["third"]["path"], cv2.IMREAD_COLOR)
        tags = cv2.imread(images["semantic_tags"]["path"], cv2.IMREAD_GRAYSCALE)
        with np.load(images["depth"]["path"]) as archive:
            depth = archive["depth_m"]
        if rgb is None or tags is None:
            raise ValueError("unreadable RGB/semantic frame")
        estimate = label_frame(rgb, tags, depth, side=meta["side"], target_color=color)
        rows.append({"sample_id": meta["sample_id"], "episode_id": meta["episode_id"],
                     "frame_index": meta["frame_index"], "route": meta["route"],
                     "side": meta["side"], "maneuver": meta["maneuver"],
                     "timestamp_ns": images["third"]["timestamp_ns"],
                     "carla_frame": images["third"]["carla_frame"],
                     "target_color": color, **estimate})
    if not rows:
        raise ValueError("no annotation inputs")
    counts = {state: sum(row["label"] == state for row in rows)
              for state in ("crossed", "not_crossed", "unknown")}
    report = {"schema": "carla-wheel-semantic-draft-v1", "status": "auto_simulator_assisted_draft",
              "claim_scope": "Third-view semantic/depth visual geometry only; not human verified",
              "simulator_assisted": True, "warnings_enabled": False,
              "source_capture": str(capture_root), "color_map_sha256": sha256(color_map),
              "counts": counts, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--color-map", type=Path, required=True)
    args = parser.parse_args()
    report = label_run(args.capture_root, args.output, color_map=args.color_map)
    print(json.dumps({"status": report["status"], "counts": report["counts"]}))


if __name__ == "__main__":
    main()
