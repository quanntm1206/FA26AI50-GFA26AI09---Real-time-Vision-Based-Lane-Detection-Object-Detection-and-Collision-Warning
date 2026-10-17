"""Unit tests for curvature / Stanley lateral math (no CARLA)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_CAPTURE = _REPO / "scripts/risk/carla_fcw_capture.py"


def _load_fcw():
    spec = importlib.util.spec_from_file_location("carla_fcw_capture", _CAPTURE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_fcw()


def test_curvature_straight_line_zero(mod):
    kappa = mod.curvature_kappa_from_xy(0.0, 0.0, 1.0, 0.0, 2.0, 0.0)
    assert kappa == pytest.approx(0.0, abs=1e-9)


def test_curvature_constant_radius_right(mod):
    # Circle radius 50 m; th increasing moves toward +Y = right turn in CARLA/UE.
    R = 50.0
    ds = 1.0
    dth = ds / R
    th0 = 0.0
    pts = [
        (R * math.cos(th0 + i * dth), R * math.sin(th0 + i * dth))
        for i in range(3)
    ]
    kappa = mod.curvature_kappa_from_xy(
        pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1],
    )
    assert kappa == pytest.approx(1.0 / R, rel=0.05)
    assert kappa > 0.0


def test_feedforward_matches_atan_L_over_R(mod):
    L, R = 2.8, 40.0
    max_steer = math.radians(70.0)
    ff = mod.curvature_feedforward_steer(1.0 / R, L, max_steer, limit=1.0)
    expected = math.atan(L / R) / max_steer
    assert ff == pytest.approx(expected, rel=1e-6)
    assert ff > 0.0  # + = right


def test_stanley_zero_on_path(mod):
    assert mod.stanley_correction_rad(0.0, 0.0, 20.0, k=4.0, eps=2.0) == pytest.approx(0.0)


def test_stanley_sign_right_cross_track(mod):
    # + cross_track -> + correction (steer right), matching pure_pursuit_steer.
    pos = mod.stanley_correction_rad(0.0, 0.5, 10.0, k=4.0, eps=2.0)
    neg = mod.stanley_correction_rad(0.0, -0.5, 10.0, k=4.0, eps=2.0)
    assert pos > 0.0
    assert neg < 0.0
    assert pos == pytest.approx(-neg)


def test_stanley_steer_cmd_combines_ff_and_correction(mod):
    L, R = 2.8, 50.0
    max_steer = math.radians(70.0)
    cmd = mod.stanley_steer_cmd(
        1.0 / R, 0.0, 0.0, 20.0, L, max_steer, k=4.0, eps=2.0, limit=1.0, ff_scale=1.0,
    )
    assert cmd == pytest.approx(math.atan(L / R) / max_steer, rel=1e-6)
