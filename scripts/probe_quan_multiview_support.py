"""Check whether auxiliary CARLA views add visible car/paint, not crossing labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.label_quan_wheel_semantic import stripe_pixels


VIEWS = ("front_oblique", "rear_oblique")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def view_support(rgb: np.ndarray, tags: np.ndarray, color: str) -> dict:
    car = tags == 14
    yy, xx = np.where(car)
    if len(xx) == 0:
        return {"car_visible": False, "paint_near_car_pixels": 0, "candidate_support": False}
    paint = stripe_pixels(rgb, tags, color)
    near = np.zeros_like(paint)
    x0, x1 = max(0, int(xx.min()) - 120), min(tags.shape[1], int(xx.max()) + 121)
    y0, y1 = max(0, int(yy.max()) - 150), min(tags.shape[0], int(yy.max()) + 151)
    near[y0:y1, x0:x1] = True
    pixels = int(np.count_nonzero(paint & near))
    return {"car_visible": True, "paint_near_car_pixels": pixels,
            "candidate_support": pixels >= 50}


def probe(capture_root: Path, side_labels: Path, color_map: Path) -> dict:
    labels = json.loads(side_labels.read_text(encoding="utf-8"))
    by_id = {row["sample_id"]: row for row in labels["rows"]}
    colors = json.loads(color_map.read_text(encoding="utf-8"))
    rows = []
    groups = defaultdict(Counter)
    for path in sorted((capture_root / "annotation_inputs").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        sid = meta["sample_id"]
        if sid not in by_id:
            raise ValueError("side-label sample missing")
        images = meta["images"]
        if len({(item["carla_frame"], item["timestamp_ns"]) for item in images.values()}) != 1:
            raise ValueError("sensor synchronization mismatch")
        row = {"sample_id": sid, "episode_id": meta["episode_id"],
               "side_label": by_id[sid]["label"], "views": {}}
        for view in VIEWS:
            rgb_path = Path(images[f"{view}_rgb"]["path"])
            tag_path = Path(images[f"{view}_tags"]["path"])
            if sha256(rgb_path) != images[f"{view}_rgb"]["sha256"] or sha256(tag_path) != images[f"{view}_tags"]["sha256"]:
                raise ValueError("oblique image hash mismatch")
            rgb = cv2.imread(str(rgb_path))
            tags = cv2.imread(str(tag_path), cv2.IMREAD_GRAYSCALE)
            if rgb is None or tags is None:
                raise ValueError("oblique image unreadable")
            row["views"][view] = view_support(rgb, tags, colors[meta["route"]][meta["side"]])
        if row["side_label"] == "unknown":
            group = groups[f"{meta['route']}__{meta['side']}"]
            group["unknown_side_total"] += 1
            group["any_aux_candidate"] += any(v["candidate_support"] for v in row["views"].values())
            group["both_aux_candidates"] += all(v["candidate_support"] for v in row["views"].values())
            group["aux_car_missing"] += any(not v["car_visible"] for v in row["views"].values())
        rows.append(row)
    return {"schema": "quan-multiview-support-probe-v1", "status": "visibility_only",
            "claim_scope": "Additional near-car semantic paint pixels; NOT wheel-contact labels or coverage",
            "source_capture": str(capture_root), "source_side_labels_sha256": sha256(side_labels),
            "simulator_assisted": True, "warnings_enabled": False,
            "groups": {key: dict(counts) for key, counts in groups.items()}, "rows": rows}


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
