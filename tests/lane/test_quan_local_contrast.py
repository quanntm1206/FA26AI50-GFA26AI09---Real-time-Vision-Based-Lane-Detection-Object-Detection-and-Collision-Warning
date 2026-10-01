"""W1 relative-contrast proposal must avoid bright-road flood and keep paint."""

import cv2
import numpy as np
import pytest

from scripts.infer_quan_rgb_relative_contrast import (
    extract_relative_candidates, local_contrast_binary,
)


def test_uniform_bright_road_does_not_flood_mask():
    image = np.full((590, 1640, 3), 242, dtype=np.uint8)
    assert np.count_nonzero(local_contrast_binary(image, threshold=8)) == 0
    assert extract_relative_candidates(image, threshold=8) == []


def test_brighter_paint_survives_on_bright_road():
    image = np.full((590, 1640, 3), 210, dtype=np.uint8)
    cv2.line(image, (500, 550), (790, 280), (255, 255, 255), 7)
    cv2.line(image, (1140, 550), (850, 280), (255, 255, 255), 7)
    candidates = extract_relative_candidates(image, threshold=12)
    assert len(candidates) >= 2
    assert all(candidate["lane_identity"] == "unknown" for candidate in candidates)
    assert all(candidate["legal_style"] == "unknown" for candidate in candidates)


@pytest.mark.parametrize("image,threshold", [
    (np.zeros((10, 10), dtype=np.uint8), 8),
    (np.zeros((100, 100, 3), dtype=np.float32), 8),
    (np.zeros((100, 100, 3), dtype=np.uint8), 0),
])
def test_invalid_input_fails_closed(image, threshold):
    with pytest.raises(ValueError):
        local_contrast_binary(image, threshold=threshold)
