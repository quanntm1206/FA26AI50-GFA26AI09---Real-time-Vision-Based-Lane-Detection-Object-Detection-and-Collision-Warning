from __future__ import annotations

import pytest

from scripts.evaluate_fly_looming_nuscenes import scale_bbox


def test_scale_bbox_preserves_center_and_clips_to_image() -> None:
    assert scale_bbox((40.0, 30.0, 60.0, 50.0), 0.5, 100, 80) == pytest.approx(
        (45.0, 35.0, 55.0, 45.0)
    )
    assert scale_bbox((0.0, 0.0, 20.0, 20.0), 2.0, 100, 80) == pytest.approx(
        (0.0, 0.0, 30.0, 30.0)
    )


def test_scale_bbox_rejects_invalid_scale() -> None:
    with pytest.raises(ValueError, match="scale"):
        scale_bbox((0.0, 0.0, 20.0, 20.0), 0.0, 100, 80)
