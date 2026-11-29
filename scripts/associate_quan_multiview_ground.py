"""Associate third-view painted-line candidates in vehicle-relative ground plane.

This is a visibility/identity probe, not wheel-crossing truth. It uses locked
camera mounts and RGB/semantic pixels only; no vehicle pose or OpenDRIVE oracle.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from scripts.label_quan_wheel_semantic import stripe_pixels


VIEWS = ("third", "front_oblique", "rear_oblique")


def mount(side: str, view: str) -> tuple[float, float, float, float, float]:
    if side not in ("left", "right"):
        raise ValueError("invalid side")
    sign = -1 if side == "left" else 1
    values = {"third": (0.5, 3.0, 4.0, -50.0, 90.0),
              "front_oblique": (2.4, 2.4, 1.3, -17.0, 140.0),
              "rear_oblique": (-2.4, 2.4, 1.3, -17.0, 40.0)}
    x, y, z, pitch, yaw = values[view]
    return x, sign * y, z, pitch, -sign * yaw


def ground_points(u: np.ndarray, v: np.ndarray, camera: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mx, my, mz, pitch_deg, yaw_deg = camera
    pitch, yaw = math.radians(pitch_deg), math.radians(yaw_deg)
    cu, cv = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    nu = (u - 512.0) / 512.0
    nv = (v - 384.0) / 512.0
    dx = cu * cp - cv * nu + cu * sp * nv
    dy = cv * cp + cu * nu + cv * sp * nv
    dz = sp - cp * nv
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = -mz / dz
        return mx + scale * dx, my + scale * dy, scale > 0


def candidates(rgb: np.ndarray, tags: np.ndarray, *, side: str, view: str, color: str) -> list[dict]:
    mask = stripe_pixels(rgb, tags, color).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    result = []
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < 60:
            continue
        yy, xx = np.where(labels == index)
        xx, yy = xx[::5], yy[::5]
        gx, gy, ahead = ground_points(xx.astype(float), yy.astype(float), mount(side, view))
        valid = ahead & np.isfinite(gx) & np.isfinite(gy) & (np.abs(gx) <= 8) & (np.abs(gy) <= 5)
        gx, gy = gx[valid], gy[valid]
        if len(gx) < 12 or np.ptp(gx) < 0.35:
            continue
        slope, y0 = np.polyfit(gx, gy, 1)
        residual = float(np.percentile(np.abs(gy - (slope * gx + y0)), 95))
        if residual > 0.18 or abs(slope) > 0.8:
            continue
        result.append({"view": view, "y_at_vehicle_center_m": float(y0),
                       "slope": float(slope), "residual_p95_m": residual,
                       "support_x_m": [float(gx.min()), float(gx.max())],
                       "pixel_count": int(stats[index, cv2.CC_STAT_AREA])})
    return result


def associate(items: list[dict], *, side: str) -> list[dict]:
    pairs = []
    for i, first in enumerate(items):
        for other in items[i + 1:]:
            if first["view"] == other["view"]:
                continue
            separation = abs(first["y_at_vehicle_center_m"] - other["y_at_vehicle_center_m"])
            slope_gap = abs(first["slope"] - other["slope"])
            if separation > 0.25 or slope_gap > 0.20:
                continue
            y = 0.5 * (first["y_at_vehicle_center_m"] + other["y_at_vehicle_center_m"])
            # Candidate is near the queried wheel, but this is NOT a crossing label.
            if abs(y - (-0.79 if side == "left" else 0.79)) > 2.5:
                continue
            pairs.append({"views": sorted((first["view"], other["view"])),
                          "y_at_vehicle_center_m": y, "separation_m": separation,
                          "slope_gap": slope_gap,
                          "uncertainty_floor_m": max(0.10, 0.5 * separation + first["residual_p95_m"] + other["residual_p95_m"])})
    return sorted(pairs, key=lambda item: (item["separation_m"], item["uncertainty_floor_m"]))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe(capture_root: Path, side_labels: Path, color_map: Path) -> dict:
    labels = {row["sample_id"]: row for row in json.loads(side_labels.read_text(encoding="utf-8"))["rows"]}
    colors = json.loads(color_map.read_text(encoding="utf-8"))
    rows = []
    groups = defaultdict(Counter)
    for path in sorted((capture_root / "annotation_inputs").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        sid, side = meta["sample_id"], meta["side"]
        if sid not in labels:
            raise ValueError("side label missing")
        source = meta["images"]
        if len({(image["carla_frame"], image["timestamp_ns"]) for image in source.values()}) != 1:
            raise ValueError("sensor synchronization mismatch")
        all_candidates = []
        for view in VIEWS:
            rgb_key = "third" if view == "third" else view + "_rgb"
            tag_key = "semantic_tags" if view == "third" else view + "_tags"
            rgb_path, tag_path = Path(source[rgb_key]["path"]), Path(source[tag_key]["path"])
            if sha256(rgb_path) != source[rgb_key]["sha256"] or sha256(tag_path) != source[tag_key]["sha256"]:
                raise ValueError("image hash mismatch")
            rgb = cv2.imread(str(rgb_path))
            tags = cv2.imread(str(tag_path), cv2.IMREAD_GRAYSCALE)
            if rgb is None or tags is None:
                raise ValueError("unreadable image")
            all_candidates += candidates(rgb, tags, side=side, view=view,
                                         color=colors[meta["route"]][side])
        pairs = associate(all_candidates, side=side)
        row = {"sample_id": sid, "episode_id": meta["episode_id"],
               "frame_index": meta["frame_index"], "side": side,
               "side_label": labels[sid]["label"], "candidate_count": len(all_candidates),
               "candidates": all_candidates,
               "cross_view_pairs": pairs, "ambiguous_multiple_pairs": len(pairs) > 1}
        if row["side_label"] == "unknown":
            group = groups[f"{meta['route']}__{side}"]
            group["unknown_side_total"] += 1
            group["has_cross_view_pair"] += bool(pairs)
            group["unique_pair_only"] += len(pairs) == 1
            group["ambiguous_multiple_pairs"] += len(pairs) > 1
        rows.append(row)
    return {"schema": "quan-multiview-ground-association-v1", "status": "identity_candidate_probe",
            "claim_scope": "Static mount/flat-ground pixel association, not contact truth or crossing labels",
            "source_capture": str(capture_root), "source_side_labels_sha256": sha256(side_labels),
            "warnings_enabled": False, "simulator_assisted": True,
            "groups": {key: dict(value) for key, value in groups.items()}, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--side-labels", type=Path, required=True)
    parser.add_argument("--color-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = probe(args.capture_root, args.side_labels, args.color_map)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "groups": report["groups"]}))


if __name__ == "__main__":
    main()
