from __future__ import annotations

import math

import numpy as np

from adas_baselines.risk.speed_fusion import (
    SpeedKalman,
    estimate_forward_axis,
    fuse_offline,
    sim_imu_from_speed,
    speed_error_by_phase,
)


def _ramp(t0=0.0, t1=20.0, dt=0.1, a=1.0, v0=5.0):
    t = np.arange(t0, t1 + 1e-9, dt)
    v = v0 + a * (t - t0)
    return t.tolist(), v.tolist()


def test_constant_accel_fused_beats_zoh():
    t, v = _ramp()
    # 1 Hz GPS with 0.5 s latency (hold)
    rate = 1.0
    latency = 0.5
    t_gps, v_gps = [], []
    for k in range(int(t[-1] * rate) + 1):
        ft = k / rate
        sample_t = ft - latency
        if sample_t < t[0]:
            continue
        # interpolate GT
        vv = float(np.interp(sample_t, t, v))
        t_gps.append(ft)
        v_gps.append(vv)
    a_imu = sim_imu_from_speed(t, v, noise_sigma=0.05, bias=0.0, seed=1)
    fused = fuse_offline(t, a_imu, t_gps, v_gps, 0.09, latency, 0.2, 0.005, t)
    # ZOH: last fix with ft <= query
    zoh = []
    for tq in t:
        val = None
        for ft, vv in zip(t_gps, v_gps):
            if ft <= tq:
                val = vv
            else:
                break
        zoh.append(val)
    f_err = [abs(a - b) for a, b in zip(fused, v) if a is not None]
    z_err = [abs(a - b) for a, b in zip(zoh, v) if a is not None]
    assert np.mean(f_err) < 0.5 * np.mean(z_err)


def test_delayed_measurement_latency_0_5():
    t, v = _ramp(a=1.5, v0=2.0)
    latency = 0.5
    rate = 1.0
    t_gps, v_gps = [], []
    for k in range(int(t[-1] * rate) + 1):
        ft = k / rate
        sample_t = ft - latency
        if sample_t < t[0]:
            continue
        t_gps.append(ft)
        v_gps.append(float(np.interp(sample_t, t, v)))
    a_imu = sim_imu_from_speed(t, v, 0.05, 0.0, seed=2)
    fused = fuse_offline(t, a_imu, t_gps, v_gps, 0.09, latency, 0.2, 0.005, t)
    zoh = []
    for tq in t:
        val = None
        for ft, vv in zip(t_gps, v_gps):
            if ft <= tq:
                val = vv
        zoh.append(val)
    f_errs = [abs(a - b) * 3.6 for a, b in zip(fused, v) if a is not None]
    z_errs = [abs(a - b) * 3.6 for a, b in zip(zoh, v) if a is not None]
    assert np.percentile(f_errs, 95) < np.percentile(z_errs, 95)


def test_bias_converges():
    t = np.arange(0, 30, 0.1)
    v = np.full_like(t, 10.0)  # constant speed -> true accel 0
    true_bias = 0.2
    a_imu = sim_imu_from_speed(t.tolist(), v.tolist(), 0.01, true_bias, seed=3)
    # GPS every 1s exact
    t_gps = list(range(0, 30))
    v_gps = [10.0] * len(t_gps)
    kf = SpeedKalman(0.2, 0.005, 0.01)
    # run manually checking bias at end via fuse then SpeedKalman
    fused = fuse_offline(t.tolist(), a_imu, t_gps, v_gps, 0.05, 0.0, 0.2, 0.005, t.tolist())
    # re-run to get bias
    kf = SpeedKalman(0.2, 0.005, 0.05 ** 2 + 0.05 ** 2)
    last_t = None
    gi = 0
    for i, ti in enumerate(t.tolist()):
        if last_t is not None and kf.speed() is not None:
            kf.predict(a_imu[i], ti - last_t)
        last_t = ti
        while gi < len(t_gps) and t_gps[gi] <= ti + 1e-9:
            kf.update(v_gps[gi])
            gi += 1
    assert kf.bias() is not None
    assert abs(kf.bias() - true_bias) < 0.08


def test_axis_estimation_rotated():
    rng = np.random.default_rng(0)
    # true forward axis rotated
    axis = np.array([0.0, 1.0 / math.sqrt(2), 1.0 / math.sqrt(2)])
    t_gps = np.arange(0, 40, 1.0)
    # accel profile along axis
    a_true = 0.5 * np.sin(0.3 * t_gps)
    v = np.cumsum(np.concatenate([[5.0], a_true[:-1]]))
    # IMU at 50 Hz
    t_acc = np.arange(0, 40, 0.02)
    a_long = np.interp(t_acc, t_gps, a_true)
    g = np.array([0.0, 0.0, 9.81])
    acc = g + np.outer(a_long, axis) + rng.normal(0, 0.02, size=(len(t_acc), 3))
    info = estimate_forward_axis(t_acc.tolist(), acc.tolist(), t_gps.tolist(), v.tolist())
    assert info["r2"] > 0.9
    got = np.asarray(info["axis"])
    # direction may flip
    assert abs(abs(float(np.dot(got, axis))) - 1.0) < 0.15


def test_sim_imu_reproducible():
    t, v = _ramp()
    a1 = sim_imu_from_speed(t, v, 0.1, 0.05, seed=99)
    a2 = sim_imu_from_speed(t, v, 0.1, 0.05, seed=99)
    a3 = sim_imu_from_speed(t, v, 0.1, 0.05, seed=100)
    assert a1 == a2
    assert a1 != a3


def test_phase_split_counts():
    t = list(np.arange(0, 30, 0.5))
    v_gt = [10.0 + (0.0 if ti < 15 else 2.0 * (ti - 15)) for ti in t]  # accel after 15
    v_est = [vg + 0.1 for vg in v_gt]
    ph = speed_error_by_phase(t, v_gt, v_est, startup_s=10.0, steady_acc=0.5)
    assert ph["startup"]["n"] > 0
    assert ph["transient"]["n"] > 0
    assert ph["steady"]["n"] > 0
    assert ph["startup"]["n"] + ph["transient"]["n"] + ph["steady"]["n"] == len(t)
