"""amendment 67: CAMP 3-tiered inverse-TTC model (scripts/phone/camp_fcw.py) and its use in warn_rules_replay. Synthetic data only."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import camp_fcw as cf  # noqa: E402
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()
L = math.log(1 / 0.75 - 1)            # -1.0986


def test_stationary_hand_computed():
    vf = 13.89                         # 50 km/h, lead stopped
    dtr = vf * 1.38                    # 19.168 m consumed during driver RT + brake delay
    bor = -24.225 * vf / (L - 9.073 + 0.1195 * vf)   # 39.53 m braking-onset range
    ra = dtr + bor
    assert abs(ra - 58.70) < 0.05
    assert cf.camp_alert(ra - 0.1, vf, 0.0)[0] and not cf.camp_alert(ra + 0.1, vf, 0.0)[0]
    assert abs(cf.camp_alert(10.0, vf, 0.0)[1] - ra) < 1e-9


def test_moving_and_braking_cases():
    vf, vl = 13.89, 8.33
    ra_move = (vf - vl) * 1.38 + (-12.584) * (vf - vl) / (L - 6.092 + 0.1195 * vf)
    assert abs(cf.camp_alert(1.0, vf, vl)[1] - ra_move) < 1e-9
    al = -3.0                          # braking lead: VLp = 8.33 - 4.14 = 4.19 > 0
    vlp = vl + al * 1.38
    ra_brake = (vf - vl) * 1.38 + 0.5 * (0 - al) * 1.38 ** 2 + (-18.816) * (vf - vlp) / (L - 6.092 + 0.1195 * vf)
    assert abs(cf.camp_alert(1.0, vf, vl, 0.0, al)[1] - ra_brake) < 1e-9
    assert ra_brake > ra_move           # a braking lead alerts at a longer range


def test_interpolation_halfway():
    a, b = cf.camp_ab(8.0, (-0.49 - 0.98) / 2)
    assert abs(a - 6.092) < 1e-12 and abs(b - (-12.584 - 18.816) / 2) < 1e-9


def test_no_alert_conditions():
    assert cf.camp_alert(1.0, 4.0, 0.0) == (False, 0.0)        # VF < VFmin 4.47
    assert cf.camp_alert(1.0, 10.0, 12.0) == (False, 0.0)      # lead faster: VFp < VLp
    assert cf.camp_alert(float("nan"), 10.0, 0.0) == (False, 0.0)


def track(n=60, z0=60.0, closing=10.0, vf=14.0):
    k = np.arange(n)
    z = np.maximum(z0 - closing * k / 10.0, 1.0)
    return pd.DataFrame({"video_ms": k * 100, "track_id": 1, "cls": "car", "x1": 0.0, "x2": 0.0, "y1": 0.0, "y2": 100.0 * z0 / z,
                         "v2m_m": z, "range_m": z, "is_lead": 1, "predicted": 0, "level": 0, "ttc_s": np.nan,
                         "ego_speed_mps": vf, "ego_along_mps2": 0.0})


def test_replay_default_unchanged_and_camp_earlier():
    tr = track()
    lv0 = wr.mirror(tr, P)[0]
    lv_off = wr.mirror(tr, P, camp=None)[0]
    np.testing.assert_array_equal(lv0, lv_off)
    lv_c = wr.mirror(tr, P, camp="C0")[0]
    assert lv0.max() == 2 and lv_c.max() == 2
    assert int(np.argmax(lv_c >= 2)) < int(np.argmax(lv0 >= 2))    # CAMP audible earlier than TTC <= 1.5 s
    np.testing.assert_array_equal(np.minimum(lv_c, 1)[lv_c < 2], np.minimum(lv0, 1)[lv_c < 2])   # level 1 path unchanged


def test_replay_camp_needs_ego_and_known_arm():
    tr = track().drop(columns=["ego_speed_mps"])
    with pytest.raises(ValueError):
        wr.mirror(tr, P, camp="C0")
    with pytest.raises(ValueError):
        wr.mirror(track(), P, camp="C9")


def test_cli_camp_requires_ego_dir(tmp_path):
    with pytest.raises(SystemExit):
        wr.main(["--runs", str(tmp_path), "--out", str(tmp_path / "o"), "--camp", "C0"])
