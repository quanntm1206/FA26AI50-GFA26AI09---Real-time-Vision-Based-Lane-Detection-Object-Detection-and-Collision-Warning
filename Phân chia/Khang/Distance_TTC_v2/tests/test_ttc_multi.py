"""v10: multi-cue EKF and the motion-in-depth conventions."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.sf15_io import mid, tau_to_ttc
from dtt.ttc_multi import MultiCueEKF, logtau_of_r, r_of_logtau

P = dict(
    sigma_e=1.5,
    sigma_a=10.0,
    sa_min=0.05,
    sa_max=1.0,
    sigma_l0=0.05,
    sigma_r0=0.5,
    gate_nis=9.0,
    max_skips=3,
    max_jump=1.3,
    max_gap_s=0.25,
    max_rT=0.5,
)
DT = 0.1


def _approach(ttc0=4.0, z0=20.0, n=30):
    """Constant closing speed: Z(t) = z0 - v t, box height ~ 1/Z."""
    v = z0 / ttc0
    t = np.arange(n) * DT
    z = z0 - v * t
    return t, z, 1500.0 / z


def test_logtau_roundtrip_and_paper_ttc():
    r = 1 / 2.5
    for k in (1, 2):
        assert abs(r_of_logtau(logtau_of_r(r, k, DT), k, DT) - r) < 1e-12
    # paper convention: forward pair tau = Z1/Z0 = 1 - dt/TTC0 -> TTC0 = dt/(1 - tau)
    assert abs(float(tau_to_ttc(math.log(1 - DT / 3.0))) - 3.0) < 1e-9
    assert float(mid(0.001, 0.0)) == 10.0


def test_exact_cue_converges_faster_than_box():
    t, z, h = _approach()
    box, multi = MultiCueEKF(P), MultiCueEKF(P)
    errs_b, errs_m = [], []
    for i in range(len(t)):
        rb = box.step(t[i], 0, h[i], z[i], True)["r"]
        cues = []
        if i >= 1:
            cues.append((1, math.log(z[i] / z[i - 1]), 0.002, DT))
        rm = multi.step(t[i], 0, h[i], z[i], True, cues)["r"]
        true_r = 1 / (z[i] / (z[0] / 4.0))
        errs_b.append(abs(rb - true_r))
        errs_m.append(abs(rm - true_r))
    assert np.mean(errs_m[1:6]) < 0.5 * np.mean(
        errs_b[1:6]
    )  # warm-up: cue gives r from the 2nd frame
    assert errs_m[-1] < 0.02


def test_huge_cue_noise_equals_box_only():
    t, z, h = _approach()
    box, multi = MultiCueEKF(P), MultiCueEKF(P)
    for i in range(len(t)):
        rb = box.step(t[i], 0, h[i], z[i], True)["r"]
        rm = multi.step(t[i], 0, h[i], z[i], True, [(1, 0.3, 1e3, DT)])["r"]
    assert abs(rb - rm) < 1e-6


def test_outlier_cue_is_gated():
    t, z, h = _approach()
    f = MultiCueEKF(P)
    for i in range(20):
        f.step(t[i], 0, h[i], z[i], True)
    before = f.x.copy()
    f.step(t[20], 0, h[20], z[20], True, [(1, -2.0, 0.002, DT)])
    assert f.n_cue_gated == 1 and abs(f.x[1] - before[1]) < 0.5
