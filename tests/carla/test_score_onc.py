import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carla"))
import score_onc as so  # noqa: E402


def actor(x, y, vx, vy, ego=False, yaw=0.0, base="car"):
    return {"ego": ego, "base_type": base, "speed_mps": math.hypot(vx, vy), "x": x, "y": y, "yaw_deg": yaw, "vx": vx, "vy": vy,
            "extent_x": 2.25, "extent_y": 0.9}


def head_on_ticks(n=80, dt=0.1):
    """Ego at x=0 going +x at 10 m/s, other at x=100 going -x at 10 m/s, same lane. Contact at ~t = 4.6 s."""
    out = []
    for k in range(n):
        t = k * dt
        out.append({"t_s": round(t, 3), "actors": [actor(10 * t, 0, 10, 0, ego=True), actor(100 - 10 * t, 0, -10, 0, base="truck")]})
    return out


def onset(gt, t_s, **kw):
    i = int(np.argmin(np.abs(np.asarray(gt["t_s"]) - t_s)))
    return {"i": i, "vr": kw.get("vr", math.nan), "lat": kw.get("lat", math.nan), "cls": kw.get("cls", "car")}


@pytest.fixture(scope="module")
def gt():
    return so.build_gt(head_on_ticks())


def test_gt_threat_and_ttc(gt):
    t, thr, ttc = so.gt_arrays(gt)
    assert not thr[0] and thr.any()
    i = int(np.argmax(thr))
    assert 1.4 < t[i] <= 1.9                  # threat when overlap is within 3 s: contact at ~4.6 s
    assert abs(ttc[0] - 4.775) < 0.05
    assert gt["type"][i] == "truck"
    assert gt["v_ego"][0] == 10.0


def test_onset_two_seconds_before_contact_is_clean(gt):
    t, thr, ttc = so.gt_arrays(gt)
    t_contact = t[0] + ttc[0]
    on = onset(gt, t_contact - 2.0)
    r = so.score_episode(gt, [on])
    assert r["false"] == []
    assert len(r["events"]) == 1 and not r["events"][0]["missed"] and not r["events"][0]["unwarnable"]
    assert 1.7 < r["events"][0]["lead_ttc_s"] < 2.3


def test_onset_without_threat_is_false(gt):
    r = so.score_episode(gt, [onset(gt, 0.2)])
    assert len(r["false"]) == 1 and r["false"][0]["type"] == "car"
    assert r["events"][0]["missed"]            # the single onset does not cover the event


def test_no_onset_is_missed(gt):
    r = so.score_episode(gt, [])
    assert r["false"] == [] and len(r["events"]) == 1 and r["events"][0]["missed"]
    a = so.aggregate([r])
    assert a["missed"] == 1 and a["events"] == 1 and a["miss_rate"] == 1.0


def test_onset_too_late_is_missed(gt):
    t, _, ttc = so.gt_arrays(gt)
    r = so.score_episode(gt, [onset(gt, t[0] + ttc[0] - 1.0)])    # ttc 1.0 < 1.5: after the window, still a correct (non-false) onset
    assert r["false"] == [] and r["events"][0]["missed"]


def test_unwarnable_event():
    ticks = head_on_ticks()
    # ego starts 10 m from the other: threat and ttc <= 1.5 s from the first tick
    for k, tk in enumerate(ticks):
        t = k * 0.1
        tk["actors"] = [actor(10 * t, 0, 10, 0, ego=True), actor(30 - 10 * t, 0, -10, 0)]
    g = so.build_gt(ticks)
    r = so.score_episode(g, [])
    assert r["events"][0]["unwarnable"] and not r["events"][0]["missed"]
    a = so.aggregate([r])
    assert a["events"] == 0 and a["unwarnable"] == 1 and a["miss_rate"] is None


def test_oracle_scores_zero_false_zero_missed(gt):
    r = so.score_episode(gt, so.oracle_onsets(gt))
    a = so.aggregate([r])
    assert a["false"] == 0 and a["missed"] == 0 and a["events"] == 1


def test_far_actor_no_threat():
    ticks = [{"t_s": 0.1 * k, "actors": [actor(10 * 0.1 * k, 0, 10, 0, ego=True), actor(10 * 0.1 * k, 200, 10, 0)]} for k in range(20)]
    g = so.build_gt(ticks)
    assert not any(g["threat"]) and all(x is None for x in g["ttc_min"])


def test_rising_edges():
    assert so.rising_edges(np.array([0, 1, 2, 0, 0, 2, 2, 1])) == [1, 5]
    assert so.rising_edges(np.array([1, 1, 0])) == [0]


def test_gates():
    on = {"i": 0, "vr": -15.0, "lat": -2.0, "cls": "car"}
    assert so.gate_blocks(on, 5.0, "oncoming", 4.0, 1.0)          # 15 > 9 and lat < -1
    assert not so.gate_blocks(on, 5.0, "oncoming", 11.0, 1.0)     # 15 < 16
    assert not so.gate_blocks({**on, "lat": 2.0}, 5.0, "oncoming", 4.0, 1.0)   # right side
    assert not so.gate_blocks({**on, "lat": math.nan}, 5.0, "oncoming", 4.0, 1.0)
    assert so.gate_blocks({**on, "lat": 2.0}, 5.0, "corridor", 0, 1.5)
    assert not so.gate_blocks({**on, "lat": 1.0}, 5.0, "corridor", 0, 1.5)


def test_replay_onsets_and_gate(gt):
    import pandas as pd
    t = np.asarray(gt["t_s"])
    rows = [{"video_ms": int(round(t[k] * 1000)), "is_lead": 1, "level": 1 if 20 <= k < 30 else 0, "cls": "car",
             "radar_vr_mps": -15.0, "radar_lat_m": -2.0} for k in range(15, 35)]
    on = so.replay_onsets(pd.DataFrame(rows), gt)
    assert [o["i"] for o in on] == [20] and on[0]["vr"] == -15.0
    assert so.apply_gate(on, gt, "oncoming", 4.0, 1.0) == []      # ego 10 m/s: 15 > 14 -> blocked
    assert len(so.apply_gate(on, gt, "oncoming", 6.0, 1.0)) == 1


def test_confidence_intervals():
    lo, hi = so.clopper_pearson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    lo, hi = so.poisson_ci(0, 2.0)
    assert lo == 0.0 and abs(hi - 3.689 / 2.0) < 0.01
