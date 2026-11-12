# vendored from ADAS_Pipeline_v1@c0e7743:src/adas/policies.py
"""Alert policies applied after detection + range/TTC + corridor (protocols/protocol_e1b.json).

- lead_only: FCW looks only at the closest in-path object (CIPV), not at every in-path object.
- CutInTracker: warns when an object in the adjacent band (1.75 < |X| <= 5.25 m) moves toward the ego corridor fast
  enough to reach it within `t_enter_s`. Lateral speed = least-squares slope of |X| over the same window as TTC.
"""

from collections import deque

import numpy as np

from dtt import ttc as T


def lead_only(objects: list):
    """Closest in-path object (smallest z_m) or None. FCW level of the frame = its level."""
    cands = [o for o in objects if o.get("in_path")]
    return min(cands, key=lambda o: o["z_m"]) if cands else None


class CutInTracker:
    def __init__(self, cfg: dict):
        c, t = cfg["cutin"], cfg["ttc"]
        self.inner, self.outer = (
            float(cfg["corridor"]["half_width_m"]),
            float(c["band_outer_m"]),
        )
        self.max_z, self.t_enter, self.min_v = (
            float(c["max_z_m"]),
            float(c["t_enter_s"]),
            float(c["min_lateral_mps"]),
        )
        self.window, self.dt = int(t["window"]), 1.0 / float(t["fps"])
        self.hist = {}  # track_id -> deque[(frame, |X|)]

    def update(self, frame: int, objects: list) -> list:
        """Needs o['lateral_m'], o['z_m']; sets o['cutin'] (bool) and o['lateral_mps'] (None until a full window)."""
        for o in objects:
            ax = abs(o["lateral_m"])
            dq = self.hist.setdefault(o["track_id"], deque(maxlen=self.window))
            dq.append((frame, ax))
            v = None
            if len(dq) == self.window:
                fr = np.array([f for f, _ in dq])
                v = float(
                    T.rolling_slope(
                        fr, np.array([x for _, x in dq]), self.window, self.dt
                    )[-1]
                )
                v = None if np.isnan(v) else v
            o["lateral_mps"] = v
            o["cutin"] = bool(
                v is not None
                and v <= -self.min_v
                and self.inner < ax <= self.outer
                and o["z_m"] <= self.max_z
                and (ax - self.inner) / -v <= self.t_enter
            )
        alive = {o["track_id"] for o in objects}
        for tid in [
            t
            for t in self.hist
            if t not in alive and self.hist[t][-1][0] < frame - self.window
        ]:
            del self.hist[tid]
        return objects
