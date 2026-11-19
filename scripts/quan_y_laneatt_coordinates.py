"""Explicit LaneATT CULane-writer coordinate mask; never clip points."""

from __future__ import annotations

import numpy as np


def filter_official_writer_points(points: np.ndarray, *, width: int,
                                  height: int) -> tuple[np.ndarray, int]:
    """Apply upstream ``(xs >= 0) & (xs < 1)`` in original pixels.

    Upstream LaneATT CULane writer uses 1640×590 and samples y in [0, 590).
    This function is a documented research policy, not a checkpoint change.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or width <= 0 or height <= 0:
        raise ValueError("expected Nx2 original-image points and positive size")
    valid = (np.isfinite(array).all(axis=1)
             & (array[:, 0] >= 0) & (array[:, 0] < width)
             & (array[:, 1] >= 0) & (array[:, 1] < height))
    return array[valid].copy(), int(len(array) - int(valid.sum()))
