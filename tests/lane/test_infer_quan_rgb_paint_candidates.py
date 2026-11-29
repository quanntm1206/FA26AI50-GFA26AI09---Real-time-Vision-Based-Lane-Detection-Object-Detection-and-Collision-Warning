"""RGB paint candidates are independent of CARLA semantic/map/depth oracle."""

import cv2
import numpy as np

from scripts.infer_quan_rgb_paint_candidates import extract_candidates


def test_two_bright_lines_produce_two_pixel_candidates() -> None:
    image = np.full((590, 1640, 3), 95, dtype=np.uint8)
    cv2.line(image, (430, 580), (620, 300), (245, 245, 245), 7)
    cv2.line(image, (1220, 580), (980, 300), (245, 245, 245), 7)
    result = extract_candidates(image)
    assert len(result) == 2
    anchors = sorted(item["anchor_x_px"] for item in result)
    assert 350 < anchors[0] < 550
    assert 1100 < anchors[1] < 1320
    assert all(item["pixel_points"] for item in result)


def test_no_paint_fails_closed() -> None:
    image = np.full((590, 1640, 3), 95, dtype=np.uint8)
    assert extract_candidates(image) == []


def test_invalid_frame_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="uint8 BGR"):
        extract_candidates(np.zeros((590, 1640), dtype=np.uint8))
