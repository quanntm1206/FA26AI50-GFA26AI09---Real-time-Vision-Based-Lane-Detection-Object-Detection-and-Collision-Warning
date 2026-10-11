"""KITTI Tracking labels (label_02) and simple per-frame IoU matching of predicted tracks to GT objects."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .kitti_object import nearest_footprint


def read_tracking_labels(path: str | Path) -> dict[int, list[dict]]:
    frames: dict[int, list[dict]] = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if not f or f[2] == "DontCare":
            continue
        hwl, xyz, ry = [float(v) for v in f[10:13]], [float(v) for v in f[13:16]], float(f[16])
        gt, lat = nearest_footprint(xyz, hwl, ry)
        frames[int(f[0])].append({"track_id": f[1], "kitti_class": f[2], "truncated": float(f[3]), "occluded": int(f[4]),
                                  "bbox_xyxy": [float(v) for v in f[6:10]], "hwl": hwl, "xyz": xyz, "ry": ry,
                                  "gt_nearest_m": gt, "gt_lateral_m": lat})
    return dict(frames)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_frame(preds: list[dict], gts: list[dict], *, min_iou: float = 0.5) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by IoU (descending). Returns (pred_index, gt_index) pairs."""
    cand = sorted(((iou(p["bbox_xyxy_px"], g["bbox_xyxy"]), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)),
                  reverse=True)
    used_p, used_g, pairs = set(), set(), []
    for v, i, j in cand:
        if v < min_iou:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j))
    return pairs
