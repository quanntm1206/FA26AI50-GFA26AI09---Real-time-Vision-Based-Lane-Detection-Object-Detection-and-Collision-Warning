"""Line segments with LSD (Grompone von Gioi et al., TPAMI 2010; OpenCV >= 4.5.4)."""

import cv2
import numpy as np


def detect_segments(gray: np.ndarray, min_len_frac: float) -> np.ndarray:
    """(n, 4) segments x1, y1, x2, y2 (pixels) longer than min_len_frac * image diagonal."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = lsd.detect(gray)[0]
    if segs is None:
        return np.zeros((0, 4))
    segs = segs.reshape(-1, 4).astype(float)
    diag = float(np.hypot(*gray.shape[:2]))
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[length >= min_len_frac * diag]


def homogeneous_lines(segs: np.ndarray) -> np.ndarray:
    """Line through each segment, scaled so that (a, b) has unit norm (then l . (x, y, 1) is a distance in px)."""
    p1 = np.c_[segs[:, :2], np.ones(len(segs))]
    p2 = np.c_[segs[:, 2:], np.ones(len(segs))]
    lines = np.cross(p1, p2)
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
