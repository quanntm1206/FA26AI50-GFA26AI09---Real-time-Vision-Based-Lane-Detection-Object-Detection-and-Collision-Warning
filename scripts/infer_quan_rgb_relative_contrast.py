"""W1 RGB-only relative-contrast lane-paint proposals; research sidecar only.

The pre-registered W0 mask replaces absolute brightness with positive local
value contrast. Frozen Hough/ROI/geometry stays inside ``extract_candidates``.
This module never reads simulator map, semantic, pose, depth or legal labels.
"""

from __future__ import annotations

import cv2
import numpy as np

from scripts.infer_quan_rgb_paint_candidates import extract_candidates


def local_contrast_binary(bgr: np.ndarray, *, threshold: int) -> np.ndarray:
    if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
            or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 100
            or type(threshold) is not int or threshold not in (8, 12, 16)):
        raise ValueError("expected uint8 BGR image and preregistered threshold")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    local_mean = cv2.GaussianBlur(value.astype(np.float32), (0, 0), sigmaX=9,
                                  sigmaY=9, borderType=cv2.BORDER_DEFAULT)
    positive_contrast = value.astype(np.float32) - local_mean >= threshold
    white = positive_contrast & (saturation <= 100) & (value >= 80)
    yellow = (positive_contrast & (hue >= 15) & (hue <= 40)
              & (saturation >= 55) & (value >= 80))
    return np.uint8(white | yellow) * 255


def extract_relative_candidates(bgr: np.ndarray, *, threshold: int) -> list[dict]:
    mask = local_contrast_binary(bgr, threshold=threshold)
    # White 255 / black 0 BGR makes the unchanged frozen extractor use this mask
    # as its white HSV input. It applies the original ROI, Hough and clustering.
    return extract_candidates(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
