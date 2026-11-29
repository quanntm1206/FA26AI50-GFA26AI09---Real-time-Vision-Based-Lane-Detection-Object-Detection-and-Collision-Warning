"""amendment 70 a70_tailgate helpers. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import a70_tailgate as at  # noqa: E402


def test_gt_headway_from_episode_name():
    assert abs(at.gt_headway("ep000_CCRb_ClearNoon_40kmh_charger_2020_g5_a6_ov100") - 5 / (40 / 3.6)) < 1e-9
    assert abs(at.gt_headway("ep9_MOTOb_WetCloudyNoon_60kmh_zx125_g25_a8_ov100") - 1.5) < 1e-9
    assert at.gt_headway("no_match") is None


def test_domains_match_registration():
    # 40 km/h gap 5 m and 60 km/h gaps 5 / 8 m are tailgating; 40 km/h gap 8 m is in between; gap 25 m is safe
    hw = {k: at.gt_headway(f"ep_CCRb_x_{k[0]}kmh_c_g{k[1]}_a6") for k in [(40, 5), (60, 5), (60, 8), (40, 8), (40, 25), (60, 25)]}
    assert all(hw[k] <= at.TAILGATE_MAX_S for k in [(40, 5), (60, 5), (60, 8)])
    assert at.TAILGATE_MAX_S < hw[(40, 8)] < at.SAFE_MIN_S
    assert all(hw[k] >= at.SAFE_MIN_S for k in [(40, 25), (60, 25)])


def test_poisson_ci_contains_rate():
    lo, hi = at.poisson_ci(8, 1.0)
    assert lo < 8 < hi and lo > 3 and hi < 16
