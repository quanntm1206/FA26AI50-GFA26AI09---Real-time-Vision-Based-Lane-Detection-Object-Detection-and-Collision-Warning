"""v8 Kalman TTC: synthetic approach with box jitter; hysteresis; gating."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.ttc_kf import ScaleEKF, WindowLS, levels_hysteresis

P = dict(sigma_e=2.5, sigma_a=3.0, sa_min=0.05, sa_max=1.0, sigma_l0=0.05, sigma_r0=0.5, gate_nis=9.0, max_skips=3,
         max_jump=1.3, max_gap_s=0.25, max_rT=0.5)
F, H_CAR, W_CAR = 720.0, 1.5, 1.7


def approach(z0=40.0, v=10.0, n=30, fps=10.0, sigma=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fps
    z = z0 - v * t
    h = F * H_CAR / z + rng.normal(0, sigma, n) * math.sqrt(2)
    w = F * W_CAR / z + rng.normal(0, sigma, n) * math.sqrt(2)
    return t, z, h, w


def test_ekf_tracks_true_ttc_and_beats_window_noise():
    errs_kf, errs_ls = [], []
    for seed in range(30):
        t, z, h, w = approach(seed=seed)
        kf, ls = ScaleEKF(P), WindowLS(5, 10.0)
        for i, (ti, zi, hi, wi) in enumerate(zip(t, z, h, w)):
            o = kf.step(ti, wi, hi, zi, False)
            r_ls = ls.step(i, hi)
            if i >= 15:  # true TTC 2.5 .. 1.1 s
                true_r = 10.0 / zi
                errs_kf.append(o["r"] - true_r)
                if r_ls is not None:
                    errs_ls.append(r_ls - true_r)
    assert abs(np.mean(errs_kf)) < 0.05          # no large bias / lag at constant closing speed
    assert np.std(errs_kf) < 0.7 * np.std(errs_ls)


def test_static_object_has_no_ttc():
    kf = ScaleEKF(P)
    rng = np.random.default_rng(3)
    for i in range(40):
        o = kf.step(i / 10, 60 + rng.normal(0, 2), 50 + rng.normal(0, 2), 20.0, False)
    assert abs(o["r"]) < 0.15  # TTC > 6 s


def test_box_jump_reinitialises():
    kf = ScaleEKF(P)
    for i in range(10):
        kf.step(i / 10, 60, 50, 20.0, False)
    assert kf.step(1.0, 120, 100, 20.0, False)["status"] == "reinit_jump"


def test_hysteresis_holds_and_needs_off_threshold():
    cfg = dict(warn_s=2.7, critical_s=1.5, warn_off_s=3.2, critical_off_s=1.8, min_hold_s=0.5)
    t = np.arange(8) / 10
    r = np.array([0.30, 0.38, 0.35, 0.33, 0.30, 0.30, 0.30, 0.30])  # crosses 2.7 s once, hovers at 2.9-3.0 s
    lvl = levels_hysteresis(r, t, cfg)
    assert list(lvl[:4]) == [0, 1, 1, 1]  # 0.35 / 0.33 stay above the off threshold 1/3.2
    assert lvl[4] == 1 and lvl[6] == 0     # held until 0.5 s after the switch, then released
