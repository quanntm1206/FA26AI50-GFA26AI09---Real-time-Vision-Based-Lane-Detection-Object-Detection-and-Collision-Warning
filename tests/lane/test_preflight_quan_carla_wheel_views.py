import pytest

from scripts.preflight_quan_carla_wheel_views import (
    CONTACT_VIEWS, CURVE_LEFT_FRAMES, FRAMES, VIEWS, curve_left_contact_ids,
    decode_depth_m, decode_roadline_mask, decode_semantic_tags, mount, selected_ids,
)


class FakeCarla:
    class Location:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Rotation(Location):
        pass

    class Transform:
        def __init__(self, location, rotation):
            self.location = location
            self.rotation = rotation


def test_preselected_frames_cover_both_sides_and_transition():
    ids = selected_ids()
    assert len(ids) == 2 * len(FRAMES)
    assert any("__left__" in sample for sample in ids)
    assert any("__right__" in sample for sample in ids)
    assert 40 in FRAMES and 60 in FRAMES


def test_views_mirror_across_vehicle_without_changing_onboard_input():
    assert set(VIEWS) == {"side_near", "front_oblique", "rear_oblique"}
    left = mount(FakeCarla, "left", "front_oblique")
    right = mount(FakeCarla, "right", "front_oblique")
    assert left.location.y == -right.location.y
    assert left.rotation.yaw == -right.rotation.yaw


def test_curve_left_contact_sweep_is_separate_visibility_only_selection():
    ids = curve_left_contact_ids()
    assert len(ids) == len(CURVE_LEFT_FRAMES)
    assert all("__curve__left__cross_return__" in sample for sample in ids)
    assert {29, 30, 32, 42, 43}.issubset(CURVE_LEFT_FRAMES)
    assert not set(CONTACT_VIEWS) & set(VIEWS)
    view = mount(FakeCarla, "left", "front_wheel_side_low", views=CONTACT_VIEWS)
    assert view.location.y < 0 and view.rotation.yaw > 0


def test_semantic_and_depth_decode_validate_shape():
    assert decode_semantic_tags(bytes([0, 0, 24, 255]), 1, 1).item() == 24
    assert decode_roadline_mask(bytes([0, 0, 24, 255]), 1, 1).item()
    assert decode_depth_m(bytes([0, 0, 0, 255]), 1, 1).item() == 0
    with pytest.raises(ValueError, match="byte count"):
        decode_semantic_tags(b"", 1, 1)
