from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class KittiCalib:
    P2: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    key: str


def read_calib(path: str | Path) -> KittiCalib:
    values: dict[str, list[float]] = {}
    raw: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        raw.append(rest.strip())
        values[name.strip()] = [float(v) for v in rest.split()]
    p2 = np.asarray(values["P2"], dtype=np.float64).reshape(3, 4)
    return KittiCalib(p2, float(p2[0, 0]), float(p2[1, 1]), float(p2[0, 2]), float(p2[1, 2]), "|".join(raw))


def read_labels(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if not f or f[0] == "DontCare":
            continue
        rows.append({
            "kitti_class": f[0], "truncated": float(f[1]), "occluded": int(float(f[2])), "alpha": float(f[3]),
            "bbox_xyxy": [float(v) for v in f[4:8]], "hwl": [float(v) for v in f[8:11]],
            "xyz": [float(v) for v in f[11:14]], "ry": float(f[14]),
        })
    return rows


def nearest_footprint(xyz, hwl, ry) -> tuple[float, float]:
    """Longitudinal/lateral (vehicle axes: x fwd, y left) of the nearest bottom corner.

    Port of adas-monocular ``kitti_nearest_footprint``. KITTI camera axes: x right, y down, z forward;
    ``xyz`` is the bottom-face centre.
    """
    x, _, z = (float(v) for v in xyz)
    _, width, length = (float(v) for v in hwl)
    c, s = math.cos(ry), math.sin(ry)
    corners = [(z - s * dx + c * dz, -(x + c * dx + s * dz))
               for dx in (length / 2, -length / 2) for dz in (width / 2, -width / 2)]
    nearest = min(k[0] for k in corners)
    tied = [k[1] for k in corners if k[0] - nearest <= 1e-6]
    lo, hi = min(tied), max(tied)
    lateral = 0.0 if lo <= 0.0 <= hi else (lo if abs(lo) < abs(hi) else hi)
    return nearest, lateral


def build_object_table(root: Path, cfg: dict) -> list[dict]:
    sub = cfg["eval_subset"]
    label_dir, calib_dir, image_dir = (root / "training" / d for d in ("label_2", "calib", "image_2"))
    out: list[dict] = []
    for label_path in sorted(label_dir.glob("*.txt")):
        sid = label_path.stem
        calib = read_calib(calib_dir / f"{sid}.txt")
        with Image.open(image_dir / f"{sid}.png") as im:  # header only, no decode
            w_img, h_img = im.size
        for idx, lab in enumerate(read_labels(label_path)):
            x1, y1, x2, y2 = lab["bbox_xyxy"]
            gt, lat = nearest_footprint(lab["xyz"], lab["hwl"], lab["ry"])
            out.append({
                "object_id": f"{sid}_{idx}", "sample_id": sid, **lab,
                "box_w": x2 - x1, "box_h": y2 - y1, "gt_nearest_m": gt, "gt_lateral_m": lat,
                "fx": calib.fx, "fy": calib.fy, "cx": calib.cx, "cy": calib.cy,
                "img_w": w_img, "img_h": h_img, "calib_key": calib.key,
                "eval_vehicle": (lab["kitti_class"] in sub["classes"] and lab["truncated"] <= sub["max_truncation"]
                                 and lab["occluded"] <= sub["max_occlusion"] and gt > 0),
            })
    return out
