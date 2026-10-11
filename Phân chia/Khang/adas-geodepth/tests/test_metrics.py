import math

import numpy as np

from geodepth.eval.bootstrap import paired_bootstrap
from geodepth.eval.metrics import binned_metrics, distance_metrics


def test_distance_metrics_known_values():
    gt = np.array([10.0, 20.0, 40.0, 5.0])
    pred = np.array([11.0, 18.0, np.nan, 5.0])
    m = distance_metrics(pred, gt)
    assert m["n"] == 3 and math.isclose(m["coverage"], 0.75)
    assert math.isclose(m["abs_rel"], (0.1 + 0.1 + 0.0) / 3)
    assert math.isclose(m["mae"], 1.0)
    assert math.isclose(m["rmse"], math.sqrt((1 + 4 + 0) / 3))
    assert m["delta1"] == 1.0


def test_binned_metrics_keys():
    b = binned_metrics(np.array([5.0, 55.0]), np.array([5.0, 60.0]), [0, 10, 20, 30, 50, math.inf])
    assert set(b) == {"0-10", "10-20", "20-30", "30-50", ">50"}
    assert b["10-20"]["n"] == 0 and b[">50"]["n"] == 1


def test_paired_bootstrap_detects_improvement():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 0.1, 500)
    b = a + 0.05
    r = paired_bootstrap(a, b, n_resamples=2000, seed=17)
    assert r["better"] and r["ci_high"] < 0 and math.isclose(r["delta"], -0.05, abs_tol=1e-9)


def test_paired_bootstrap_chunked_matches_full():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 300), rng.normal(0.1, 1, 300)
    r1 = paired_bootstrap(a, b, n_resamples=3000, seed=17, chunk=3000)
    r2 = paired_bootstrap(a, b, n_resamples=3000, seed=17, chunk=700)
    assert math.isclose(r1["ci_low"], r2["ci_low"]) and math.isclose(r1["ci_high"], r2["ci_high"])
