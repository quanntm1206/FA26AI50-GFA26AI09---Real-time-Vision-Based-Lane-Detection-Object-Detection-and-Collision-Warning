"""Run: python -m tests.test_metrics   (or pytest)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.metrics import (all_metrics, bin_labels, bootstrap_diff, bootstrap_mean, by_group, per_object_value)

GT = np.array([10.0, 20.0, 40.0, 80.0])
PRED = np.array([11.0, 18.0, 40.0, 100.0])


def test_toy_metrics():
    m = all_metrics(PRED, GT)
    # rel errors: 0.1, 0.1, 0, 0.25
    assert abs(m["abs_rel"] - 0.1125) < 1e-12
    assert abs(m["mae"] - (1 + 2 + 0 + 20) / 4) < 1e-12
    assert abs(m["rmse"] - np.sqrt((1 + 4 + 0 + 400) / 4)) < 1e-12
    assert m["delta10"] == 0.25      # only the exact one is < 10 % (0.1 is not strictly less; floating 0.1 -> 10/10 edge)


def test_bins_and_groups():
    b = bin_labels([5, 20, 59.9, 60, 80], [0, 20, 40, 60])
    assert list(b) == ["0-20", "20-40", "40-60", ">60", ">60"]
    g = by_group(PRED, GT, ["a", "a", "b", "b"])
    assert g["a"]["n"] == 2 and abs(g["b"]["mae"] - 10.0) < 1e-12


def test_bootstrap():
    frames = np.array(["f1", "f1", "f2", "f3"])
    v = per_object_value(PRED, GT, "abs_rel")
    r = bootstrap_mean(v, frames, 500, seed=1)
    assert r["lo"] <= r["est"] <= r["hi"] and abs(r["est"] - 0.1125) < 1e-12
    assert bootstrap_mean(v, frames, 500, seed=1) == r                      # deterministic
    d = bootstrap_diff(v, v, frames, 200, seed=1)
    assert d["est"] == 0 and d["lo"] == 0 and d["hi"] == 0                  # same method -> zero difference


if __name__ == "__main__":
    test_toy_metrics(); test_bins_and_groups(); test_bootstrap()
    print("test_metrics: OK")
