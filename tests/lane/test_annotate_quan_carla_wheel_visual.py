import cv2
import numpy as np

from scripts.annotate_quan_carla_wheel_visual import annotate_image


def _frame_with_yellow_stripe(y: int | None):
    image = np.full((768, 1024, 3), (175, 184, 182), dtype=np.uint8)
    if y is not None:
        cv2.line(image, (0, y), (1023, y), (35, 220, 235), thickness=12)
    return image


def test_visual_labeler_fails_closed_when_no_paint():
    result = annotate_image(_frame_with_yellow_stripe(None), side="left")
    assert result["label"] == "unknown"


def test_visual_labeler_detects_clear_stripe_before_and_after_wheel():
    assert annotate_image(_frame_with_yellow_stripe(565), side="left")["label"] == "not_crossed"
    assert annotate_image(_frame_with_yellow_stripe(425), side="left")["label"] == "crossed"


def test_visual_labeler_abstains_at_stripe_center():
    assert annotate_image(_frame_with_yellow_stripe(480), side="left")["label"] == "unknown"
