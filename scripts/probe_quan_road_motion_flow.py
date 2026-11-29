"""Measure causal road-plane flow support for CARLA curve-left blind intervals.

No pose/oracle input and no crossing labels. A good image homography only proves
visible road texture can be tracked; it does not reveal paint hidden by a tire.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


VIEWS = ("third", "front_oblique", "rear_oblique")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def road_mask(tags: np.ndarray) -> np.ndarray:
    mask = np.where((tags == 1) | (tags == 24), 255, 0).astype(np.uint8)
    mask[:260] = 0
    mask[700:] = 0
    return mask


def estimate_flow(previous: np.ndarray, current: np.ndarray,
                  previous_tags: np.ndarray, current_tags: np.ndarray) -> dict:
    cv2.setRNGSeed(17)
    mask = road_mask(previous_tags)
    points = cv2.goodFeaturesToTrack(previous, maxCorners=800, qualityLevel=0.01,
                                     minDistance=8, mask=mask)
    if points is None or len(points) < 40:
        return {"status": "insufficient_features", "features": 0 if points is None else len(points)}
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None,
                                               winSize=(21, 21), maxLevel=3)
    if moved is None or valid is None:
        return {"status": "flow_failed", "features": len(points)}
    src, dst = points.reshape(-1, 2), moved.reshape(-1, 2)
    keep = valid.reshape(-1).astype(bool) & np.isfinite(dst).all(axis=1)
    xi = np.clip(np.rint(dst[:, 0]).astype(int), 0, current.shape[1] - 1)
    yi = np.clip(np.rint(dst[:, 1]).astype(int), 0, current.shape[0] - 1)
    keep &= road_mask(current_tags)[yi, xi] > 0
    src, dst = src[keep], dst[keep]
    if len(src) < 30:
        return {"status": "insufficient_tracks", "features": len(points), "road_tracks": len(src)}
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if matrix is None or inliers is None:
        return {"status": "homography_failed", "features": len(points), "road_tracks": len(src)}
    inliers = inliers.reshape(-1).astype(bool)
    projected = cv2.perspectiveTransform(src[inliers].reshape(-1, 1, 2), matrix).reshape(-1, 2)
    median_error = float(np.median(np.linalg.norm(projected - dst[inliers], axis=1))) if inliers.any() else None
    passed = bool(inliers.sum() >= 30 and median_error is not None and median_error <= 1.5)
    return {"status": "pass" if passed else "low_quality", "features": len(points),
            "road_tracks": len(src), "inliers": int(inliers.sum()),
            "median_reprojection_px": median_error,
            "homography": matrix.tolist() if passed else None}


def probe(capture_root: Path, *, episode_id: str) -> dict:
    metas = [json.loads(path.read_text(encoding="utf-8"))
             for path in sorted((capture_root / "annotation_inputs").glob(f"{episode_id}__f*.json"))]
    if len(metas) != 80 or [row["frame_index"] for row in metas] != list(range(80)):
        raise ValueError("expected locked 80-frame continuous episode")
    rows = []
    for view in VIEWS:
        previous = None
        for meta in metas:
            images = meta["images"]
            rgb_key = "third" if view == "third" else view + "_rgb"
            tag_key = "semantic_tags" if view == "third" else view + "_tags"
            rgb_path, tag_path = Path(images[rgb_key]["path"]), Path(images[tag_key]["path"])
            if sha256(rgb_path) != images[rgb_key]["sha256"] or sha256(tag_path) != images[tag_key]["sha256"]:
                raise ValueError("image hash mismatch")
            gray = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE)
            tags = cv2.imread(str(tag_path), cv2.IMREAD_GRAYSCALE)
            if gray is None or tags is None:
                raise ValueError("unreadable frame")
            if previous is not None:
                result = estimate_flow(previous[0], gray, previous[1], tags)
                rows.append({"view": view, "from_frame": meta["frame_index"] - 1,
                             "to_frame": meta["frame_index"], **result})
            previous = (gray, tags)
    return {"schema": "quan-road-motion-flow-probe-v1", "status": "diagnostic_only",
            "claim_scope": "Road texture flow quality, not stripe/contact label or crossing accuracy",
            "episode_id": episode_id, "source_capture": str(capture_root),
            "warnings_enabled": False,
            "by_view": {view: {"pairs": sum(row["view"] == view for row in rows),
                               "pass": sum(row["view"] == view and row["status"] == "pass" for row in rows)}
                        for view in VIEWS}, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = probe(args.capture_root, episode_id=args.episode_id)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "by_view": report["by_view"]}))


if __name__ == "__main__":
    main()
