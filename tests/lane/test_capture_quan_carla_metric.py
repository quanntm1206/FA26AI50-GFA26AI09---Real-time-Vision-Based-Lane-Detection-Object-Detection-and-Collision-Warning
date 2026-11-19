import pytest

from scripts.capture_quan_carla_metric import signed_center_right_m, world_right


@pytest.mark.parametrize("side,offset", [("left", -0.5), ("left", 0.0), ("left", 0.5),
                                         ("right", -0.5), ("right", 0.0), ("right", 0.5)])
def test_frozen_offset_is_signed_footprint_intrusion(side: str, offset: float) -> None:
    lane_width, extent, bbox_right = 3.5, 0.894339, 0.000332
    center = signed_center_right_m(side, lane_width, extent, bbox_right, offset)
    actual = (-center - bbox_right + extent - lane_width / 2) if side == "left" else (
        center + bbox_right + extent - lane_width / 2)
    assert actual == pytest.approx(offset)


def test_world_right_matches_carla_y_right_convention() -> None:
    assert world_right(0.0) == pytest.approx((0.0, 1.0))
    assert world_right(90.0) == pytest.approx((-1.0, 0.0))


def test_offset_rejects_unknown_side_and_width() -> None:
    with pytest.raises(ValueError):
        signed_center_right_m("center", 3.5, 0.9, 0, 0)
    with pytest.raises(ValueError):
        signed_center_right_m("left", 0, 0.9, 0, 0)
