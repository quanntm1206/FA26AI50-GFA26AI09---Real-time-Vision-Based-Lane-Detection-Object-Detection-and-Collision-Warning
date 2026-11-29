import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ext_fcw import open_adas_fcw as oa  # noqa: E402

W, H = oa.resized_size(1920, 1080)          # 384 x 216
V0, HEIGHT = 479.1, 1.283                   # A73 calibration of 20261004_082052


@pytest.fixture(scope="module")
def bv():
    return oa.bird_view_for_a73(V0, HEIGHT)


def box_on_ground(z_bottom, x_center=0.0, width_m=1.8, height_m=1.5, size=oa.A73_SIZE, cls=2):
    """A box of an upright object standing on the road at distance z_bottom, in the resized frame."""
    pitch = oa.pitch_from_horizon(V0, oa.A73_K[1], oa.A73_K[3])
    ul, vb = oa.ground_to_pixel(oa.A73_K, HEIGHT, pitch, x_center - width_m / 2, z_bottom)
    ur, _ = oa.ground_to_pixel(oa.A73_K, HEIGHT, pitch, x_center + width_m / 2, z_bottom)
    px_per_m = (ur - ul) / width_m
    sx, sy = W / size[0], H / size[1]
    return oa.Box(ul * sx, (vb - height_m * px_per_m) * sy, ur * sx, vb * sy, cls)


def test_resized_size_and_danger_distance():
    assert oa.resized_size(1920, 1080) == (384, 216)
    assert oa.resized_size(300, 200) == (300, 200)
    assert oa.danger_distance_m(36.0) == pytest.approx(15.0, abs=1e-4)      # speed / 3.6 * 1.5
    assert oa.danger_distance_m(72.0) == pytest.approx(30.0, abs=1e-4)


def test_horizon_and_pitch():
    pitch = oa.pitch_from_horizon(V0, 1278.3, 540.0)
    assert pitch == pytest.approx(math.atan(60.9 / 1278.3))
    u, v = oa.ground_to_pixel(oa.A73_K, HEIGHT, pitch, 0.0, 1e7)
    assert v == pytest.approx(V0, abs=0.01) and u == pytest.approx(960.0, abs=0.01)


@pytest.mark.parametrize("z", [8.0, 12.0, 20.0, 30.0])
def test_camera_model_distance_of_synthetic_box(bv, z):
    b = box_on_ground(z)
    d = bv.box_distance(b, W, H)
    assert d == pytest.approx(z, abs=0.05)       # bird's-eye model over the same flat road returns the ground distance


def test_distance_negative_when_below_car_line(bv):
    assert bv.distance_to_car(bv.car_y + 10) == -1.0                      # y below the car line (birdview_model.cpp:65-67)
    assert bv.distance_to_car(bv.car_y - 100) > 0.0


def test_no_warning_below_min_speed(bv):
    warn, n = oa.is_in_danger(bv, W, H, [box_on_ground(8.0)], 24.9)
    assert not warn and n == 0


def test_warning_when_object_inside_danger_distance(bv):
    # 50 km/h -> danger distance 20.83 m; car 10 m ahead in the lane
    warn, n = oa.is_in_danger(bv, W, H, [box_on_ground(10.0)], 50.0)
    assert warn and n > oa.OVERLAP_PIXELS


def test_no_warning_when_object_beyond_danger_distance(bv):
    warn, _ = oa.is_in_danger(bv, W, H, [box_on_ground(30.0, height_m=1.0)], 50.0)     # bottom at 30 m > 20.8 m zone end
    assert not warn


def test_no_warning_when_object_beside_the_lane(bv):
    warn, _ = oa.is_in_danger(bv, W, H, [box_on_ground(10.0, x_center=3.5)], 50.0)     # car width 1.8 m -> zone +-0.9 m; box spans 2.6..4.4 m
    assert not warn


def test_tiny_box_filtered_and_low_score_filtered():
    big = oa.Box(100, 100, 150, 150, 2, 0.9)
    assert oa.filter_boxes([oa.Box(100, 100, 109, 150), oa.Box(100, 100, 150, 109), oa.Box(1, 1, 50, 50, 2, 0.39), big]) == [big]
    assert oa.filter_boxes([oa.Box(0, 0, 10, 10, 2, 0.4)])                # exactly 10 px and score 0.4 pass (>=)


def test_every_class_triggers_including_traffic_light(bv):
    b = box_on_ground(10.0, cls=oa.CLASS_NAMES.index("traffic_light"))
    warn, _ = oa.is_in_danger(bv, W, H, [b], 50.0)
    assert warn                                                          # object mask has no class filter (collision_warning_controller.cpp:78-84)


def test_onsets_are_rising_edges_only(bv):
    near = box_on_ground(10.0)
    sx, sy = 1920 / W, 1080 / H
    near_orig = oa.Box(near.x1 * sx, near.y1 * sy, near.x2 * sx, near.y2 * sy, 2)
    frames = [(0.0, [], 60.0), (0.1, [near_orig], 60.0), (0.2, [near_orig], 60.0), (0.3, [near_orig], 60.0),
              (0.4, [], 60.0), (0.5, [near_orig], 60.0), (0.6, [near_orig], 20.0), (0.7, [near_orig], 60.0)]
    ons = oa.onsets_from_detections(frames, bv, W, H, (1920, 1080))
    assert [o["t_s"] for o in ons] == [0.1, 0.5, 0.7]                    # 0.6 s is below 25 km/h -> falls out, re-arms at 0.7 s
    assert ons[0]["distance_m"] == pytest.approx(10.0, abs=0.2)
    assert ons[0]["track_box"].startswith("car:") and "overlap_px=" in ons[0]["reason"]


def test_detector_not_available():
    with pytest.raises(oa.DetectorUnavailable):
        oa.Detector()
