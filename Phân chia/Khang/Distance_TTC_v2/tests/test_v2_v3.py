"""Run: python -m tests.test_v2_v3   (or pytest)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.geometry import fit_effective_height, fit_fusion_weight, fuse, ground_plane_z, z_from_height


def test_fit_effective_height_toy():
    # Car: true box height always 1.8 m-equivalent, so gt_z * box_h / f_y = 1.8 for every row; Van = 2.5 (+ one outlier)
    fy = 700.0
    z = np.array([10.0, 20.0, 30.0, 10.0, 20.0, 40.0])
    h_eff = np.array([1.8, 1.8, 1.8, 2.5, 2.5, 9.0])
    df = pd.DataFrame({"type": ["Car"] * 3 + ["Van"] * 3, "Z": z, "fy": fy, "box_h": fy * h_eff / z})
    p = fit_effective_height(df, ["Car", "Van"])
    assert abs(p["Car"] - 1.8) < 1e-9 and abs(p["Van"] - 2.5) < 1e-9     # median ignores the outlier
    assert abs(z_from_height(fy, p["Car"], fy * 1.8 / 20.0) - 20.0) < 1e-9  # round trip


def test_ground_plane_and_fallback():
    fy, cy, cam_h = 700.0, 170.0, 1.65
    # bottom edge 70 px below the horizon -> 700*1.65/70 = 16.5 m ; the second box is above the horizon -> invalid (NaN)
    gp = ground_plane_z(fy, cy, np.array([240.0, 160.0]), cam_h, 0.0, 5.0)
    assert abs(gp[0] - 16.5) < 1e-9 and np.isnan(gp[1])
    z_v2 = np.array([20.0, 30.0])
    out = fuse(z_v2, gp, 0.5)
    assert abs(out[0] - np.sqrt(20.0 * 16.5)) < 1e-9      # geometric blend where valid
    assert out[1] == 30.0                                  # fallback to V2 where ground plane invalid
    assert np.allclose(fuse(z_v2, gp, 1.0), z_v2)          # w=1 -> pure V2


def test_fusion_weight_grid():
    gt = np.array([10.0, 20.0, 30.0, 40.0])
    assert fit_fusion_weight(gt * 1.3, gt, gt)[0] == 0.0        # V2 biased, ground plane perfect -> w=0
    assert fit_fusion_weight(gt, gt * 1.3, gt)[0] == 1.0        # reverse -> w=1
    w, curve = fit_fusion_weight(gt * 1.2, gt * 0.8, gt)
    assert 0.0 < w < 1.0 and len(curve) == 21


if __name__ == "__main__":
    test_fit_effective_height_toy(); test_ground_plane_and_fallback(); test_fusion_weight_grid()
    print("test_v2_v3: OK")
