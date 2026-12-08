"""Run: python -m tests.test_geometry   (or pytest)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.geometry import learned_priors, lookup, z_from_height


def test_hand_example():
    # f=721.5377, H=1.5 m, box 50 px high -> 721.5377*1.5/50 = 21.646131 m
    assert abs(z_from_height(721.5377, 1.5, 50) - 21.646) < 1e-3


def test_vectorised():
    z = z_from_height(np.array([700.0, 700.0]), np.array([1.5, 3.0]), np.array([100.0, 100.0]))
    assert np.allclose(z, [10.5, 21.0])


def test_learned_prior_is_median_per_class():
    df = pd.DataFrame({"type": ["Car", "Car", "Car", "Van"], "dim_h": [1.4, 1.5, 9.0, 2.0]})
    p = learned_priors(df, ["Car", "Van"])
    assert p == {"Car": 1.5, "Van": 2.0}
    assert list(lookup(p, ["Van", "Car"])) == [2.0, 1.5]


if __name__ == "__main__":
    test_hand_example(); test_vectorised(); test_learned_prior_is_median_per_class()
    print("test_geometry: OK")
