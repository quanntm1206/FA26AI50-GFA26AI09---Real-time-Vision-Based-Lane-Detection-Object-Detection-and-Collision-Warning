"""R3 holdout protocol is predeclared and disjoint from Town04 pilot."""

from __future__ import annotations

from scripts.capture_quan_carla_r3_holdout import EPISODES, ROUTES, target_frame


def test_r3_holdout_protocol_has_24_balanced_episodes() -> None:
    assert len(EPISODES) == 24
    assert len({item["episode_id"] for item in EPISODES}) == 24
    assert {item["weather"] for item in EPISODES} == {"clear_noon", "cloudy_sunset"}
    assert {item["maneuver"] for item in EPISODES} == {"stay", "cross"}
    assert {item["side"] for item in EPISODES} == {"left", "right"}
    assert len(ROUTES) == 3
    assert all(item["map"] == "Town10HD_Opt" for item in EPISODES)
    assert all(item["control_variant"] == "pilot_211_lagged_18" for item in EPISODES)


def test_r3_crossing_onset_is_delayed_without_future_information() -> None:
    assert target_frame(0, "cross") == 0
    assert target_frame(18, "cross") == 0
    assert target_frame(19, "cross") == 1
    assert target_frame(40, "cross") == 22
    assert target_frame(40, "stay") == 40
