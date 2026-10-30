"""Ego corridor: which objects are in the path of the ego vehicle.

Two rules, chosen per frame:
- lane: the object's box bottom-centre lies between the ego-lane boundaries found by CLRNet
  (boundaries are line fits on the lower part of each lane, extrapolated to the box bottom row);
- fixed (fallback when no ego lane): lateral offset X = (u - c_x) * (Z + d) / f_x, in path if |X| <= half_width_m.
  Z is the distance to the nearest face; d (corridor.lateral_offset_m, by prior class) moves it to the vehicle centre.
"""

import numpy as np


def _line_fit(pts: np.ndarray, H: int):
    """x = a*y + b fitted on lane points in the lower 40 % of the image (the near, straight part)."""
    pts = np.asarray(pts, float)
    near = pts[pts[:, 1] >= 0.6 * H]
    use = near if len(near) >= 2 else pts
    if len(use) < 2 or np.ptp(use[:, 1]) < 1e-6:
        return None
    a, b = np.polyfit(use[:, 1], use[:, 0], 1)
    return float(a), float(b)


def lateral_offsets(cfg: dict) -> dict:
    """Detector class -> near-to-centre offset d (m), via the KITTI prior class named in config. Empty = no offset."""
    by_prior = cfg["corridor"].get("lateral_offset_m") or {}
    return {
        det: float(by_prior[k])
        for det, k in cfg["range"]["class_to_prior"].items()
        if k in by_prior
    }


class EgoCorridor:
    def __init__(self, cfg: dict, fx: float, cx: float):
        self.half_w = float(cfg["corridor"]["half_width_m"])
        self.margin = float(cfg["corridor"]["lane_margin_px"])
        self.fx, self.cx = float(fx), float(cx)
        self.offsets = lateral_offsets(cfg)

    def lane_bounds(self, lanes: list, ego_idx, H: int):
        """(left_fit, right_fit) or None if the ego lane is not available this frame."""
        if not lanes or ego_idx is None or min(ego_idx) < 0:
            return None
        left = _line_fit(lanes[ego_idx[0]]["pts"], H)
        right = _line_fit(lanes[ego_idx[1]]["pts"], H)
        return (left, right) if left and right else None

    def tag(self, objects: list, bounds) -> str:
        """Set o['in_path'] (bool) and o['lateral_m'] for each object; returns the rule used."""
        for o in objects:
            x1, _, x2, y2 = o["box"]
            u = 0.5 * (x1 + x2)
            d = self.offsets.get(o.get("cls"), 0.0)
            o["lateral_m"] = float((u - self.cx) * (o["z_m"] + d) / self.fx)
            if bounds is not None:
                (al, bl), (ar, br) = bounds
                o["in_path"] = bool(
                    al * y2 + bl - self.margin <= u <= ar * y2 + br + self.margin
                )
            else:
                o["in_path"] = bool(abs(o["lateral_m"]) <= self.half_w)
        return "lane" if bounds is not None else "fixed"
