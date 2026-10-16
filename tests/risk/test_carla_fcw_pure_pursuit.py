"""Unit tests for CUTIN_CLOSE pure-pursuit steer (no CARLA)."""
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


def test_pure_pursuit_steer_zero(mod):
    assert mod.pure_pursuit_steer(0.0, 10.0) == pytest.approx(0.0)


def test_pure_pursuit_steer_sign(mod):
    left = mod.pure_pursuit_steer(0.3, 10.0)
    right = mod.pure_pursuit_steer(-0.3, 10.0)
    assert left > 0.0
    assert right < 0.0
    assert left == pytest.approx(-right)


def test_pure_pursuit_steer_clamping(mod):
    # Large alpha / short lookahead saturates the limit.
    steer = mod.pure_pursuit_steer(math.pi / 2, 1.0, limit=0.6)
    assert steer == pytest.approx(0.6)
    steer_neg = mod.pure_pursuit_steer(-math.pi / 2, 1.0, limit=0.6)
    assert steer_neg == pytest.approx(-0.6)
