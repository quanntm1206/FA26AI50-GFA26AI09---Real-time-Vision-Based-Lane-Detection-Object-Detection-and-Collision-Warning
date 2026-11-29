import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "a73_phase3_consistency", Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase3_consistency.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_ground_plane_uses_native_width_and_rejects_above_horizon():
    geometry = {"y_vp_px": 400, "h_m_at_assumed_lane_width_3p6m": 1.5}
    assert mod.ground_plane_distance([0, 0, 100, 600], geometry, 1920) == pytest.approx(9.585)
    assert mod.ground_plane_distance([0, 0, 100, 400], geometry, 1920) is None
    assert mod.ground_plane_distance([0, 0, 100, 600], geometry, 960) == pytest.approx(4.7925)


def test_straightness_gate_rejects_curved_lane():
    straight = {"points": [[100, 100], [110, 200], [120, 300]]}
    curved = {"points": [[100, 100], [220, 200], [120, 300]]}
    assert mod.is_straight_lane(straight, 1920)
    assert not mod.is_straight_lane(curved, 1920)


def test_ttc_guard_requires_monotonic_two_sources_and_ego_speed():
    track = [
        {"t_ms": 0, "gp_m": 14, "da_m": 15, "speed_kmh": 36},
        {"t_ms": 1000, "gp_m": 10, "da_m": 11, "speed_kmh": 36},
        {"t_ms": 2000, "gp_m": 6, "da_m": 7, "speed_kmh": 36},
    ]
    result = mod.guarded_ttc(track)
    assert result["gp_s"] == pytest.approx(1.5)
    assert result["da_s"] == pytest.approx(1.75)
    assert mod.guarded_ttc(track[:2]) is None
    assert mod.guarded_ttc([{**track[0], "speed_kmh": 0}, *track[1:]]) is None
    assert mod.guarded_ttc([track[0], track[1], {**track[2], "da_m": 12}]) is None
