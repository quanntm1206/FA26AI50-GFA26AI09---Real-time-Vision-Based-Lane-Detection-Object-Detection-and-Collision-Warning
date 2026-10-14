"""Route filtering by yaw change / length and mesh-aware route choice."""
from __future__ import annotations

import numpy as np


def test_filter_rejects_short_or_gentle(h4):
    rows = [
        {"road_id": 1, "lane_id": -1, "length_m": 50, "yaw_change_45m_deg": 40, "left": "Broken", "right": "Solid"},
        {"road_id": 2, "lane_id": -1, "length_m": 80, "yaw_change_45m_deg": 20, "left": "Broken", "right": "Solid"},
        {"road_id": 3, "lane_id": 1, "length_m": 90, "yaw_change_45m_deg": 35, "left": "Broken", "right": "Broken"},
    ]
    kept = h4.filter_curve_candidates(rows)
    assert [r["road_id"] for r in kept] == [3]
    assert kept[0]["radius_m_approx"] == round(h4.approx_radius_m(35.0), 1)


def test_yaw_delta_wraps(h4):
    assert h4.yaw_delta_deg(170, -170) == 20
    assert h4.yaw_delta_deg(10, 40) == 30


def test_choose_routes_buckets_and_marking_pref(h4):
    def ok_stations():
        return [
            {"road_frac_bottom_third": 0.95, "roadline_pixels_lower_half": 600},
            {"road_frac_bottom_third": 0.92, "roadline_pixels_lower_half": 550},
            {"road_frac_bottom_third": 0.91, "roadline_pixels_lower_half": 520},
        ]

    candidates = [
        {
            "road_id": 10,
            "lane_id": -3,
            "length_m": 78,
            "yaw_change_45m_deg": 127,
            "radius_m_approx": 20.0,
            "left": "Solid",
            "right": "Broken",
            "pass_mesh": True,
            "stations": ok_stations(),
            "name": "t6road10",
        },
        {
            "road_id": 10,
            "lane_id": -4,
            "length_m": 78,
            "yaw_change_45m_deg": 127,
            "radius_m_approx": 20.0,
            "left": "Broken",
            "right": "Broken",
            "pass_mesh": True,
            "stations": ok_stations(),
            "name": "t6road10",
        },
        {
            "road_id": 50,
            "lane_id": 2,
            "length_m": 100,
            "yaw_change_45m_deg": 50,
            "radius_m_approx": 51.6,
            "left": "Broken",
            "right": "Solid",
            "pass_mesh": True,
            "stations": ok_stations(),
            "name": "t6road50",
        },
        {
            "road_id": 71,
            "lane_id": -1,
            "length_m": 120,
            "yaw_change_45m_deg": 31,
            "radius_m_approx": 83.0,
            "left": "Solid",
            "right": "Broken",
            "pass_mesh": True,
            "stations": ok_stations(),
            "name": "t6road71",
        },
        {
            "road_id": 99,
            "lane_id": -1,
            "length_m": 90,
            "yaw_change_45m_deg": 100,
            "radius_m_approx": 25.0,
            "left": "Broken",
            "right": "Broken",
            "pass_mesh": False,
            "stations": [{"road_frac_bottom_third": 0.0, "roadline_pixels_lower_half": 0}] * 3,
            "name": "t6road99",
        },
    ]
    picked = h4.choose_routes(candidates)
    assert len(picked) == 3
    assert [p["curve_class"] for p in picked] == ["tight", "medium", "gentle"]
    tight = picked[0]
    assert tight["road_id"] == 10
    assert tight["lane_id"] == -4


def test_semantic_roi_metrics(h4):
    tags = np.zeros((30, 10), dtype=np.uint8)
    tags[20:, :] = h4.ROAD_TAG
    # RoadLine only in lower-half but outside bottom-third (rows 15..19)
    tags[15:20, 0] = h4.ROADLINE_TAG
    assert h4.road_frac_bottom_third(tags) == 1.0
    assert h4.roadline_pixels_lower_half(tags) == 5
    assert h4.station_passes(0.9, 500)
    assert not h4.station_passes(0.89, 500)
    assert not h4.station_passes(0.95, 499)
