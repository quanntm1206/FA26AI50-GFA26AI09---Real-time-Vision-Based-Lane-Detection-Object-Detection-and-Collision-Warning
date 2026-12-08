"""Run: python -m tests.test_repeatability   (or pytest)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.geometry import apply_height_offset, fit_height_offset
from dtt.metrics import bootstrap_diff_clustered, bootstrap_mean_clustered, bootstrap_median_clustered, repeatability


def synthetic(sw, sb, n_tracks=400, n_obs=60, seed=0):
    """e = track offset (std sb) + slope * (t - mean t) + frame noise (std sw)."""
    rng = np.random.RandomState(seed)
    e, track, t = [], [], []
    for k in range(n_tracks):
        tt = np.arange(n_obs, dtype=float)
        e.append(rng.randn() * sb + rng.uniform(-0.01, 0.01) * (tt - tt.mean()) + rng.randn(n_obs) * sw)
        track += [k] * n_obs; t.append(tt)
    return np.concatenate(e), np.array(track), np.concatenate(t)


def test_recovers_known_sigmas():
    e, track, t = synthetic(sw=0.05, sb=0.10)
    r = repeatability(e, track, t, rc_factor=2.77)
    assert abs(r["sigma_within"] - 0.05) / 0.05 < 0.05
    assert abs(r["sigma_between"] - 0.10) / 0.10 < 0.05
    assert abs(r["icc"] - 0.8) < 0.03                      # 0.1^2 / (0.1^2 + 0.05^2)
    assert abs(r["rc"] - 2.77 * r["sigma_within"]) < 1e-12
    assert r["n_tracks"] == 400 and r["n_obs"] == 400 * 60


def test_short_tracks_are_skipped_and_bias():
    e, track, t = synthetic(sw=0.05, sb=0.10, n_tracks=50)
    e2 = np.append(e + 0.2, [9.0, 9.0]); track2 = np.append(track, [999, 999]); t2 = np.append(t, [0.0, 1.0])
    r = repeatability(e2, track2, t2, rc_factor=2.77)
    assert r["n_tracks"] == 50                              # the 2-observation track is dropped
    assert abs(r["bias"] - 0.2) < 0.05


def test_clustered_bootstrap():
    rng = np.random.RandomState(1)
    cl = np.repeat(np.arange(200), 5)
    a = rng.randn(1000) + 1.0 + np.repeat(rng.randn(200), 5)
    m = bootstrap_mean_clustered(a, cl, 500, 3)
    assert m["lo"] < m["est"] < m["hi"] and abs(m["est"] - a.mean()) < 1e-12
    d = bootstrap_diff_clustered(a, a, cl, 500, 3)
    assert d["est"] == 0 and d["lo"] == 0 and d["hi"] == 0
    md = bootstrap_median_clustered(a, cl, 300, 3)
    assert md["lo"] < md["est"] < md["hi"] and abs(md["est"] - np.median(a)) < 1e-12


def test_height_offset():
    df = pd.DataFrame(dict(type=["Car"] * 5, dim_h=[1.5] * 5, fy=[700.0] * 5, box_h=[100.0] * 5, Z=[12.0] * 5))
    p = fit_height_offset(df, "Z", ["Car"])
    assert p["Car"][0] == 1.5 and abs(p["Car"][1] - (12.0 - 700 * 1.5 / 100)) < 1e-12      # d = 1.5 m
    z = apply_height_offset(700.0, p, ["Car", "Car"], np.array([100.0, 50.0]))
    assert np.allclose(z, [12.0, 700 * 1.5 / 50 + 1.5])


if __name__ == "__main__":
    test_recovers_known_sigmas(); test_short_tracks_are_skipped_and_bias(); test_clustered_bootstrap(); test_height_offset()
