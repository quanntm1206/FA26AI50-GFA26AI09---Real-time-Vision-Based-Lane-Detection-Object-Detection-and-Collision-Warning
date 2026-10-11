"""Ground-truth TTC from KITTI Tracking ranges and helpers to join runtime outputs with GT."""
from __future__ import annotations

import numpy as np

CLOSING_EPS_MPS = 0.05  # same as adas_baselines.depth.ttc.estimate_ttc


def frame_index(frame_id: str) -> int:
    return int(frame_id.rsplit("_", 1)[1])


def gt_ttc(ranges: dict[int, float], idx: int, *, dt: float = 0.1, window: int = 5) -> float | None:
    """Least-squares closing speed over the last `window` GT frames ending at idx; None if not closing / no history."""
    frames = [i for i in range(idx - window + 1, idx + 1) if i in ranges]
    if len(frames) < window or idx not in ranges:
        return None
    t = np.array(frames, float) * dt
    slope = np.polyfit(t, np.array([ranges[i] for i in frames]), 1)[0]
    closing = -slope
    return float(ranges[idx] / closing) if closing > CLOSING_EPS_MPS else None
