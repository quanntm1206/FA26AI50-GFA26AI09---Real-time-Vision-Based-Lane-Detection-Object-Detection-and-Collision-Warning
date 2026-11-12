"""v11 step 3a: DepthEKF / HybridEKF on synthetic constant-velocity tracks."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.ttc_kf import ScaleEKF
from dtt.v11.ttc_depth import DepthEKF, HybridEKF, meas_sigma, r_of_rho

P = dict(
    sigma_e=1.5, sigma_a=10.0, sigma_l0=0.05, sigma_r0=0.5, sa_min=0.05, sa_max=1.0, gate_nis=9.0,
    max_skips=3, max_jump=1.3, max_gap_s=0.25, max_rT=0.5, min_age=5, alpha_dt=0.1,
)
DT = 0.1


def track(z0=40.0, v=8.0, n=45):
    t = np.arange(n) * DT
    return t, z0 - v * t


def test_depth_ekf_noiseless_recovers_log_rate():
    # Z linear: ln Z has rate -v/Z; the filter must follow it (TTC = Z/v) within a few percent after warm-up
    t, z = track()
    f = DepthEKF(P)
    for k, (ti, zi) in enumerate(zip(t, z)):
        o = f.step(ti, math.log(zi), 0.01)
        if k == 30:  # t = 3 s, Z = 16 m, TTC = 2 s (a log-rate model lags at the very end of a linear approach)
            assert abs(o["ttc"] - zi / 8.0) / (zi / 8.0) < 0.1
    assert o["alpha"] == pytest.approx(math.exp(DT * o["rho"]))
    assert o["r"] == pytest.approx((1 - o["alpha"]) / DT)


def test_depth_ekf_noisy_ttc_within_tolerance():
    rng = np.random.default_rng(0)
    t, z = track(z0=60.0, v=10.0, n=55)  # TTC 6 s -> 0.6 s
    f = DepthEKF(P)
    errs = []
    for ti, zi in zip(t, z):
        o = f.step(ti, math.log(zi) + rng.normal(0, 0.01), 0.01)
        if o["age"] > 20 and zi / 10.0 < 5:
            errs.append(abs(o["ttc"] - zi / 10.0) / (zi / 10.0))
    assert np.median(errs) < 0.3


def test_depth_ekf_missing_frames_and_gap_reinit():
    t, z = track()
    f = DepthEKF(P)
    for k, (ti, zi) in enumerate(zip(t, z)):
        o = f.step(ti, math.log(zi) if k % 3 else float("nan"), 0.01)
        assert o["status"] in ("init", "update", "missing", "none")
    assert o["age"] > 30 and np.isfinite(o["rho"]) and o["rho"] < 0
    # gap larger than max_gap_s -> re-init, rate reset to 0
    o = f.step(t[-1] + 1.0, math.log(20.0), 0.01)
    assert o["status"] == "init" and o["rho"] == 0.0 and o["age"] == 1


def test_depth_ekf_nan_inf_safe():
    f = DepthEKF(P)
    assert f.step(0.0, float("nan"), 0.1)["status"] == "none"
    assert f.step(0.1, math.log(30.0), 0.1)["status"] == "init"
    for bad in ((float("nan"), 0.1), (math.log(30.0), float("nan")), (math.log(30.0), 0.0), (float("inf"), 0.1), (None, None)):
        o = f.step(0.2, *bad)
        assert o["status"] == "missing" and np.isfinite(o["rho"])
        f.t = 0.1  # keep dt valid for the next bad input
    assert f.step(0.2, math.log(30.0), 0.1)["status"] in ("update", "gated")


def test_depth_ekf_jump_reinit_and_gate():
    f = DepthEKF(P)
    for k in range(10):
        f.step(k * DT, math.log(30.0), 0.02)
    assert f.step(1.0, math.log(30.0 * 2.0), 0.02)["status"] == "reinit_jump"
    f = DepthEKF(P)
    for k in range(10):
        f.step(k * DT, math.log(30.0), 0.01)
    assert f.step(1.0, math.log(30.0 * 1.15), 0.01)["status"] == "gated"  # |nu| = 0.14 < ln 1.3 but NIS >> 9


def test_meas_sigma():
    assert meas_sigma(0.07, 1.0, 0.0) == pytest.approx(0.07)
    assert meas_sigma(0.1, 0.1, 0.01) == pytest.approx(math.hypot(0.01, 0.01))
    assert math.isnan(meas_sigma(float("nan"), 1.0, 0.1)) and math.isnan(meas_sigma(-1, 1.0, 0.1))
    assert r_of_rho(0.0, 0.1) == 0.0 and r_of_rho(1.0, 0.1) < 0 < r_of_rho(-1.0, 0.1)  # receding -> negative r


def _run_hybrid(z, bias=1.0, sig_z=0.05, rng=None, k_scale=300.0):
    f, o = HybridEKF(P), None
    for k, zi in enumerate(z):
        h = k_scale / zi + (rng.normal(0, 0.3) if rng is not None else 0.0)
        lz = math.log(zi * bias) + (rng.normal(0, sig_z) if rng is not None else 0.0)
        o = f.step(k * DT, 0.5 * h, h, zi, True, lz, sig_z)
    return o


def test_hybrid_without_depth_equals_scale_ekf():
    t, z = track()
    a, b = ScaleEKF(P), HybridEKF(P)
    for k, zi in enumerate(z):
        h = 300.0 / zi
        oa = a.step(k * DT, 0.5 * h, h, zi, True)
        ob = b.step(k * DT, 0.5 * h, h, zi, True, float("nan"), float("nan"))
        assert ob["r"] == pytest.approx(oa["r"], rel=1e-9, abs=1e-12) and ob["status"] == oa["status"]


def test_hybrid_ttc_and_bias_robust():
    rng = np.random.default_rng(1)
    t, z = track(z0=50.0, v=10.0, n=45)
    o = _run_hybrid(z, bias=1.3, rng=rng)  # constant 30 % depth bias must not matter (c absorbs it)
    assert abs(1 / o["r"] - z[-1] / 10.0) / (z[-1] / 10.0) < 0.3
    assert np.isfinite(o["sigma_r"]) and o["sigma_r"] > 0


def test_hybrid_missing_depth_and_frames():
    t, z = track()
    f = HybridEKF(P)
    for k, zi in enumerate(z):
        if k % 4 == 0:
            continue  # dropped frame (T = 0.2 s < max_gap_s)
        h = 300.0 / zi
        lz = math.log(zi) if k % 2 else float("nan")
        o = f.step(k * DT, 0.5 * h, h, zi, True, lz, 0.05)
        assert np.isfinite(o["r"])
    assert o["r"] > 0
