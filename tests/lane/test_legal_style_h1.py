"""Research H1 local-contrast candidate; not an APK/legal release classifier."""

from __future__ import annotations

import cv2
import numpy as np

from adas_baselines.lane.legal_style_h1 import classify_lane_style_h1


def _scene(color: tuple[int, int, int] | None, *, dashed: bool = False) -> tuple[np.ndarray, list[list[float]]]:
    image = np.full((200, 120, 3), 185, np.uint8)
    if color is not None:
        if dashed:
            for top in range(10, 190, 40):
                cv2.line(image, (60, top), (60, top + 8), color, 5)
        else:
            cv2.line(image, (60, 10), (60, 190), color, 5)
    return image, [[60.0, 10.0], [60.0, 190.0]]


def test_h1_uses_road_contrast_not_absolute_white_pavement() -> None:
    image, line = _scene((245, 245, 245))
    result = classify_lane_style_h1(image, line)
    assert (result.style, result.color) == ("solid", "white")
    assert result.multiplicity == "unknown"
    assert result.occupancy_ratio > 0.8


def test_h1_distinguishes_yellow_solid_and_white_dashed() -> None:
    image, line = _scene((0, 230, 230))
    yellow = classify_lane_style_h1(image, line)
    assert (yellow.style, yellow.color) == ("solid", "yellow")
    image, line = _scene((245, 245, 245), dashed=True)
    white = classify_lane_style_h1(image, line)
    assert (white.style, white.color) == ("dashed", "white")


def test_h1_abstains_without_visible_line_or_valid_polyline() -> None:
    image, line = _scene(None)
    assert classify_lane_style_h1(image, line).style == "unknown"
    assert classify_lane_style_h1(image, [[60.0, 10.0]]).color == "unknown"
