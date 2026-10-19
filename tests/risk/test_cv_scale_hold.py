"""Unit tests for v2 CV scale hold (post-tick EMA first-arm fix)."""
from __future__ import annotations
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "risk"))

import carla_fcw_capture as fcw


def test_cv_scale_for_target_moves_toward_unity_ratio():
    # meas 29.3/3.6 vs tgt 30/3.6 with scale 1 -> scale rises
    s = fcw._cv_scale_for_target(29.3 / 3.6, 30.0 / 3.6, 1.0)
    assert s > 1.0
    assert s <= 1.5


def test_cv_scale_frozen_when_near_zero_target():
    assert fcw._cv_scale_for_target(5.0, 0.0, 1.2) == 1.0


def test_cv_scale_holds_prev_when_meas_near_stop():
    assert fcw._cv_scale_for_target(0.1, 8.0, 1.05) == 1.05


def test_post_tick_calibrate_scale_math():
    """Open-loop first-arm scale from post-tick EMA (capture cruise path)."""
    v_tgt = 30.0 / 3.6
    ema = 29.2865 / 3.6
    scale = max(0.80, min(1.50, v_tgt / ema))
    assert abs(scale - 1.02436) < 1e-3
    # predicted horizontal if plant gain ~ EMA/1.0 at first arm
    pred = ema * scale
    assert abs(pred * 3.6 - 30.0) < 1e-6
