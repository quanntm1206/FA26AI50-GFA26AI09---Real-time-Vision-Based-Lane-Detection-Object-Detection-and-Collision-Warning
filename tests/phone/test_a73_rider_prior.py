"""amendment 73 a73_rider_prior helpers. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import a73_rider_prior as rp  # noqa: E402


def test_z_near_axis_aligned():
    # facing the camera (ry = -pi/2 -> length along z): near face at z - l/2
    import math
    assert abs(rp.z_near(1.7, 0.6, 1.8, 0.0, 20.0, -math.pi / 2) - 19.1) < 1e-6
    assert abs(rp.z_near(1.7, 0.6, 1.8, 0.0, 20.0, 0.0) - 19.7) < 1e-6   # width along z


def test_match_recovers_height():
    fy, H, z = rp.FY_KITTI, 1.2, 15.0
    h = fy * H / z
    cyc = {3: [{"box": [100.0, 100.0, 160.0, 100.0 + h * 1.3], "z_near": z}]}
    tr = pd.DataFrame([{"video_ms": 300, "cls": "rider", "x1": 105.0, "y1": 100.0, "x2": 150.0, "y2": 100.0 + h}])
    r = rp.match(tr, cyc)
    assert len(r) == 1 and abs(r[0]["H"] - H) < 1e-9


def test_match_ignores_other_classes_and_far():
    cyc = {0: [{"box": [0.0, 0.0, 50.0, 50.0], "z_near": 60.0}]}
    tr = pd.DataFrame([{"video_ms": 0, "cls": "rider", "x1": 5.0, "y1": 5.0, "x2": 45.0, "y2": 45.0},
                       {"video_ms": 0, "cls": "car", "x1": 5.0, "y1": 5.0, "x2": 45.0, "y2": 45.0}])
    assert rp.match(tr, cyc) == []
