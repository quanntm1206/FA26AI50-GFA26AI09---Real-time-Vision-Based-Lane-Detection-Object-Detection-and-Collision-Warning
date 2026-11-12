# vendored from ADAS_Pipeline_v1@c0e7743:src/adas/ego_speed.py
"""Ego speed from a LaneTeach `gps.csv` (1 Hz Android Location fixes, column `video_ms` = position in the video).

    elapsed_ns,utc_ms,lat,lon,alt_m,h_acc_m,speed_mps,speed_acc_mps,bearing_deg,bearing_acc_deg,video_ms

`EgoSpeed.at(video_ms)` interpolates `speed_mps` linearly between the two neighbouring fixes; it returns None
when the nearest fixes are more than `max_gap_ms` apart, outside the recording, or have speed accuracy worse
than `max_speed_acc_mps`. Used for the low-speed FCW gate and time headway (THW = Z / v) in `pipeline.py`.
"""

import csv
from bisect import bisect_left
from pathlib import Path


class EgoSpeed:
    def __init__(
        self, gps_csv, max_gap_ms: float = 2000.0, max_speed_acc_mps: float = 2.0
    ):
        self.t, self.v = [], []
        with Path(gps_csv).open(newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    t, v = float(row["video_ms"]), float(row["speed_mps"])
                except (KeyError, ValueError):
                    continue
                acc = row.get("speed_acc_mps") or ""
                if acc and float(acc) > max_speed_acc_mps:
                    continue
                if self.t and t <= self.t[-1]:
                    continue
                self.t.append(t)
                self.v.append(v)
        self.max_gap_ms = max_gap_ms

    def __len__(self):
        return len(self.t)

    def at(self, video_ms: float):
        if not self.t or video_ms < self.t[0] or video_ms > self.t[-1]:
            return None
        i = bisect_left(self.t, video_ms)
        if self.t[i] == video_ms:
            return self.v[i]
        t0, t1 = self.t[i - 1], self.t[i]
        if t1 - t0 > self.max_gap_ms:
            return None
        w = (video_ms - t0) / (t1 - t0)
        return self.v[i - 1] * (1.0 - w) + self.v[i] * w


def thw_s(z_m, v_mps, min_v_mps: float):
    """Time headway to the lead object: distance / own speed (s); None below `min_v_mps` or without a range."""
    if z_m is None or v_mps is None or v_mps < min_v_mps:
        return None
    return z_m / v_mps
