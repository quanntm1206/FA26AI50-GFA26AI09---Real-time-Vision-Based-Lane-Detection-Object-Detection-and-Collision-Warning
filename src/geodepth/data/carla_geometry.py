"""CARLA ground-truth geometry (numpy only, importable without the carla package).

Camera frame follows Unreal: x forward, y right, z up. Pinhole: u = cx + fx*y/x, v = cy - fy*z/x.
"""
from __future__ import annotations

import math

import numpy as np


def fov_to_fx(width_px: int, fov_deg: float) -> float:
    return width_px / (2.0 * math.tan(math.radians(fov_deg) / 2.0))


def to_camera(world_to_cam: np.ndarray, verts_world: np.ndarray) -> np.ndarray:
    homo = np.hstack([verts_world, np.ones((len(verts_world), 1))])
    return (np.asarray(world_to_cam) @ homo.T).T[:, :3]


def nearest_longitudinal(world_to_cam: np.ndarray, verts_world: np.ndarray) -> float:
    """Forward distance from the camera to the nearest point of the bottom face (KITTI-style nearest corner)."""
    cam = to_camera(world_to_cam, verts_world)
    z = cam[:, 2]
    bottom = cam[z <= np.sort(z)[3] + 1e-9][:4]
    return float(bottom[:, 0].min())


def project_box(world_to_cam, verts_world, f, cx, cy, image_wh) -> list[float] | None:
    """CARLA cameras have square pixels (fx = fy = f). Tight 2D box of the 8 projected vertices clipped to the image; None if any vertex is behind the camera."""
    cam = to_camera(world_to_cam, verts_world)
    if np.any(cam[:, 0] <= 0.1):
        return None
    u = cx + f * cam[:, 1] / cam[:, 0]
    v = cy - f * cam[:, 2] / cam[:, 0]
    w, h = image_wh
    x1, x2 = max(0.0, float(u.min())), min(float(w), float(u.max()))
    y1, y2 = max(0.0, float(v.min())), min(float(h), float(v.max()))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]
