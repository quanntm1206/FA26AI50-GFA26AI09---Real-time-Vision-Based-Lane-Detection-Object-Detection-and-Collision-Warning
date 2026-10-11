from __future__ import annotations

import math
from collections import defaultdict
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


def _png_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:  # header only, no decode
        return im.size


def _sizes_calib_group(samples: list[tuple[str, KittiCalib]], image_dir: Path) -> dict[str, tuple[int, int]]:
    by_key: dict[str, list[str]] = defaultdict(list)
    for sid, calib in samples:
        by_key[calib.key].append(sid)
    sizes: dict[str, tuple[int, int]] = {}
    missing: list[str] = []
    for key, sids in by_key.items():
        size = None
        for sid in sorted(sids):
            p = image_dir / f"{sid}.png"
            if p.is_file():
                size = _png_size(p)
                break
        if size is None:
            missing.append(key)
        else:
            sizes[key] = size
    if missing:
        raise RuntimeError(f"calib groups with no image: {missing}")
    return sizes


def build_object_table(root: Path, cfg: dict, image_size_mode: str = "read") -> list[dict]:
    sub = cfg["eval_subset"]
    label_dir, calib_dir, image_dir = (root / "training" / d for d in ("label_2", "calib", "image_2"))
    label_paths = sorted(label_dir.glob("*.txt"))
    samples: list[tuple[str, KittiCalib, list[dict]]] = []
    for label_path in label_paths:
        sid = label_path.stem
        calib = read_calib(calib_dir / f"{sid}.txt")
        samples.append((sid, calib, read_labels(label_path)))

    if image_size_mode == "read":
        size_by_sid = {sid: _png_size(image_dir / f"{sid}.png") for sid, _, _ in samples}
    elif image_size_mode == "calib_group":
        size_by_key = _sizes_calib_group([(sid, calib) for sid, calib, _ in samples], image_dir)
        size_by_sid = {sid: size_by_key[calib.key] for sid, calib, _ in samples}
    else:
        raise ValueError(f"unknown image_size_mode {image_size_mode!r}")

    out: list[dict] = []
    for sid, calib, labels in samples:
        w_img, h_img = size_by_sid[sid]
        for idx, lab in enumerate(labels):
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
