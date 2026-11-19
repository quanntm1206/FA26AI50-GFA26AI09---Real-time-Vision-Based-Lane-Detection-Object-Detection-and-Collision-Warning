"""Phase C regression cases for signed footprint-to-curved-boundary distance."""

import math

import pytest

from adas_baselines.lane.curve_geometry import (
    CurveGeometryError,
    crossing_at_five_cm,
    footprint_clearance_to_boundary,
)


FOOTPRINT = ((-2.0, -0.9), (-2.0, 0.9), (2.0, -0.9), (2.0, 0.9))


def arc(radius: float, lateral_offset: float, turn: int = 1) -> tuple[tuple[float, float], ...]:
    points = []
    for index in range(-40, 41):
        x = index / 4
        y = turn * (radius - math.sqrt(radius * radius - x * x)) + lateral_offset
        points.append((x, y))
    return tuple(points)


def test_straight_clearance_and_left_right_symmetry() -> None:
    left = tuple((float(x), 1.75) for x in range(-10, 11, 2))
    right = tuple((float(x), -1.75) for x in range(-10, 11, 2))
    assert footprint_clearance_to_boundary(left, FOOTPRINT, side="left") == pytest.approx(0.85)
    assert footprint_clearance_to_boundary(right, FOOTPRINT, side="right") == pytest.approx(0.85)
    shifted = tuple((x, y + 0.95) for x, y in FOOTPRINT)
    assert footprint_clearance_to_boundary(left, shifted, side="left") == pytest.approx(-0.10)


@pytest.mark.parametrize("turn", [-1, 1])
def test_constant_radius_curve_uses_local_segment_for_each_corner(turn: int) -> None:
    left = arc(15.0, 1.75, turn)
    right = arc(15.0, -1.75, turn)
    assert footprint_clearance_to_boundary(left, FOOTPRINT, side="left") > 0
    assert footprint_clearance_to_boundary(right, FOOTPRINT, side="right") > 0
    shifted = tuple((x, y + 1.0) for x, y in FOOTPRINT)
    assert footprint_clearance_to_boundary(left, shifted, side="left") < 0


def test_s_curve_and_slope_xy_remain_finite() -> None:
    points = tuple((x / 4, math.sin(x / 8) + 1.75) for x in range(-40, 41))
    assert math.isfinite(footprint_clearance_to_boundary(points, FOOTPRINT, side="left"))


def test_invalid_topology_fails_closed() -> None:
    with pytest.raises(CurveGeometryError):
        footprint_clearance_to_boundary(((0, 0), (0, 0)), FOOTPRINT, side="left")
    with pytest.raises(CurveGeometryError):
        footprint_clearance_to_boundary(((0, 0), (1, 1), (0, 2)), FOOTPRINT, side="left")
    with pytest.raises(CurveGeometryError, match="outside boundary coverage"):
        footprint_clearance_to_boundary(((5, 1.75), (7, 1.75)), FOOTPRINT, side="left")
    with pytest.raises(CurveGeometryError, match="discontinuous"):
        footprint_clearance_to_boundary(((-5, 1.75), (5, 1.75)), FOOTPRINT, side="left")


def test_heading_error_checks_each_corner_against_local_tangent() -> None:
    angle = math.radians(12)
    rotated = tuple((x * math.cos(angle) - y * math.sin(angle),
                     x * math.sin(angle) + y * math.cos(angle)) for x, y in FOOTPRINT)
    left = arc(15.0, 1.75)
    assert math.isfinite(footprint_clearance_to_boundary(left, rotated, side="left"))
    assert footprint_clearance_to_boundary(left, rotated, side="left") < footprint_clearance_to_boundary(left, FOOTPRINT, side="left")


def test_exact_touch_and_intrusion_sizes() -> None:
    boundary = tuple((float(x), 1.75) for x in range(-10, 11, 2))
    touching = tuple((x, y + 0.85) for x, y in FOOTPRINT)
    assert footprint_clearance_to_boundary(boundary, touching, side="left") == pytest.approx(0)
    for centimetres in (5, 10, 20, 50):
        shifted = tuple((x, y + 0.85 + centimetres / 100) for x, y in FOOTPRINT)
        assert -footprint_clearance_to_boundary(boundary, shifted, side="left") == pytest.approx(centimetres / 100)


@pytest.mark.parametrize("centimetres,expected", [(4.999, False), (5.0, False), (5.001, True)])
def test_crossing_boundary_with_locked_epsilon(centimetres: float, expected: bool) -> None:
    assert crossing_at_five_cm(centimetres / 100) is expected
