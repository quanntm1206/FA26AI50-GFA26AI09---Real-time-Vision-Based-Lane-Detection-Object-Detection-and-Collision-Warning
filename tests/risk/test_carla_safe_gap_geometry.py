from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "carla_safe_gap_geometry",
    Path(__file__).resolve().parents[2] / "scripts/risk/carla_safe_gap_geometry.py",
)
geom = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(geom)


def test_bumper_gap_straight_following():
    # ego at origin yaw 0, extent 2; lead at x=20 yaw 0 extent 2 -> gap = 20-2-2 = 16
    gap = geom.bumper_gap_m(
        (0.0, 0.0, 0.0), 0.0, (2.0, 1.0, 0.8),
        (20.0, 0.0, 0.0), 0.0, (2.0, 1.0, 0.8),
    )
    assert gap == pytest.approx(16.0)


def test_bumper_gap_lead_rotated_90():
    # lead at x=20, yaw 90 (facing +y); extent x=3,y=1 -> corners span differently
    gap = geom.bumper_gap_m(
        (0.0, 0.0, 0.0), 0.0, (2.0, 1.0, 0.8),
        (20.0, 0.0, 0.0), 90.0, (3.0, 1.0, 0.8),
    )
    # with yaw 90 clockwise: local +x maps to +y; local +y maps to -x
    # corners x world = 20 - (+-1) = 19..21; min proj = 19; gap = 19-2 = 17
    assert gap == pytest.approx(17.0)


def test_bumper_gap_lead_behind_negative():
    gap = geom.bumper_gap_m(
        (0.0, 0.0, 0.0), 0.0, (2.0, 1.0, 0.8),
        (-10.0, 0.0, 0.0), 0.0, (2.0, 1.0, 0.8),
    )
    # min lead corner x = -12; gap = -12 - 2 = -14
    assert gap == pytest.approx(-14.0)


def test_sim_gps_hold_latency_none_before_and_seed():
    t_s = [0.0, 0.5, 1.0, 1.5, 2.0]
    v = [10.0, 10.0, 12.0, 12.0, 12.0]
    # rate 1 Hz, latency 0.5, sigma 0
    out = geom.sim_gps_series(t_s, v, rate_hz=1.0, latency_s=0.5, sigma_mps=0.0, seed=1)
    # fix at 0: sample_t=-0.5 -> None
    # fix at 1: sample_t=0.5 -> 10
    # fix at 2: sample_t=1.5 -> 12
    assert out[0] is None  # t=0 before/at first usable? first fix t=0 is None value
    # at t=0.5: last fix with ft<=0.5 is ft=0 (None)
    assert out[1] is None
    # at t=1.0: last fix ft=1.0 value=10
    assert out[2] == pytest.approx(10.0)
    assert out[4] == pytest.approx(12.0)

    a = geom.sim_gps_series(t_s, v, rate_hz=1.0, latency_s=0.0, sigma_mps=0.1, seed=7)
    b = geom.sim_gps_series(t_s, v, rate_hz=1.0, latency_s=0.0, sigma_mps=0.1, seed=7)
    assert a == b
    c = geom.sim_gps_series(t_s, v, rate_hz=1.0, latency_s=0.0, sigma_mps=0.1, seed=8)
    assert a != c


def test_road_fraction():
    tags = np.array([[1, 1, 2], [1, 0, 2]])
    assert geom.road_fraction(tags) == pytest.approx(0.5)
