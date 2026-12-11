"""scripts/phone/ttc_clock_sim.py: the 0.1 s frame clock does nothing at exactly 10 Hz and changes dt at other rates."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import ttc_clock_sim as sim  # noqa: E402


def test_clock_is_exact_on_kitti_times():
    assert [sim.rounded_time(i / 10, 10.0) for i in range(50)] == [i / 10 for i in range(50)]


def test_clock_distorts_the_step_at_other_rates():
    t = [sim.rounded_time(i / 14.44, 10.0) for i in range(60)]
    steps = {round(b - a, 6) for a, b in zip(t, t[1:])}
    assert steps == {0.0, 0.1}


def test_filter_finds_a_noise_free_ttc():
    p = sim.load_params()
    ekf = sim.ScaleEkf(p)
    speed, z = 10.0, 60.0
    for i in range(36):
        z = 60.0 - speed * i / 10
        ekf.step(i / 10, sim.FY_PX * p["car_h_m"] / z, z)
    assert math.isclose(1 / ekf.r, z / speed, rel_tol=0.02)


def test_rounding_raises_the_error_but_barely_moves_the_warning():
    p = sim.load_params()
    a = sim.summary(p, 6.77, 8.0, False, 60)
    b = sim.summary(p, 6.77, 8.0, True, 60)
    assert b["rel_err_median"] > a["rel_err_median"]
    assert b["true_ttc_at_level1_mean_s"] == pytest.approx(a["true_ttc_at_level1_mean_s"], abs=0.1)
