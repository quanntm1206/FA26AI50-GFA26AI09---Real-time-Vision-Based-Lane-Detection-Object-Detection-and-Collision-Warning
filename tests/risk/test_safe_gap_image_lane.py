from __future__ import annotations

from adas_baselines.risk.safe_gap import select_lead_hybrid_img, select_lead_image_lane


def _rec(rel, stale, rng, ts, track_id="t1", lat=0.0):
    return {
        "track_id": track_id,
        "timestamp_ns": ts,
        "lane_relation": {"relation": rel},
        "fused": {
            "stale": stale,
            "range_longitudinal_m": rng,
            "range_lateral_m": lat,
            "range_sigma_m": 0.5,
        },
    }


def _lane_frame(left_pts, right_pts, image_wh=(1000, 1000), conf=0.9):
    return {
        "schema": "lane-frame-v1",
        "image_wh": list(image_wh),
        "lanes": [
            {"lane_index": 0, "ego_side": "ego_left", "confidence": conf, "points_px": left_pts},
            {"lane_index": 1, "ego_side": "ego_right", "confidence": conf, "points_px": right_pts},
        ],
    }


def _track_frame(dets, image_wh=(1000, 1000)):
    return {
        "schema": "track-frame-v1",
        "image_wh": list(image_wh),
        "detections": dets,
    }


def test_straight_lanes_nearest_inside():
    t = 1_000_000_000
    # vertical corridor x in [400, 600] for all y
    left = [[400, 900], [400, 100]]
    right = [[600, 900], [600, 100]]
    lane_fr = _lane_frame(left, right)
    track_fr = _track_frame([
        {"track_id": "far", "bbox_xyxy_px": [480, 200, 520, 260], "contact_point_px": [500, 260]},
        {"track_id": "near", "bbox_xyxy_px": [480, 500, 520, 560], "contact_point_px": [500, 560]},
        {"track_id": "out", "bbox_xyxy_px": [700, 500, 740, 560], "contact_point_px": [720, 560]},
    ])
    records = [
        _rec("UNKNOWN", False, 40.0, t, "far"),
        _rec("UNKNOWN", False, 15.0, t, "near"),
        _rec("UNKNOWN", False, 10.0, t, "out"),
    ]
    lead, reasons = select_lead_image_lane(records, track_fr, lane_fr, t)
    assert lead is not None and lead["track_id"] == "near"
    assert "LEAD_BY_IMAGE_LANE" in reasons


def test_curved_lanes():
    t = 1_000_000_000
    # left/right slant: at y=500, left≈450, right≈550
    left = [[300, 900], [450, 500], [550, 100]]
    right = [[500, 900], [550, 500], [650, 100]]
    lane_fr = _lane_frame(left, right)
    track_fr = _track_frame([
        {"track_id": "in", "contact_point_px": [500, 500]},
        {"track_id": "out", "contact_point_px": [700, 500]},
    ])
    records = [
        _rec("OUTSIDE_COVERAGE", False, 25.0, t, "in"),
        _rec("OUTSIDE_COVERAGE", False, 20.0, t, "out"),
    ]
    lead, reasons = select_lead_image_lane(records, track_fr, lane_fr, t)
    assert lead is not None and lead["track_id"] == "in"
    assert reasons == ["LEAD_BY_IMAGE_LANE"]


def test_far_lead_within_extrapolation():
    t = 1_000_000_000
    # polylines only down to y=200; contact at y=80 is 120 px above top → within 15% of 1000
    left = [[400, 900], [400, 200]]
    right = [[600, 900], [600, 200]]
    lane_fr = _lane_frame(left, right, image_wh=(1000, 1000))
    track_fr = _track_frame([
        {"track_id": "far", "contact_point_px": [500, 80]},
    ], image_wh=(1000, 1000))
    records = [_rec("UNKNOWN", False, 70.0, t, "far")]
    lead, reasons = select_lead_image_lane(records, track_fr, lane_fr, t)
    assert lead is not None and lead["track_id"] == "far"
    assert "LEAD_BY_IMAGE_LANE" in reasons

    # beyond 15% of image height → rejected
    track_fr2 = _track_frame([{"track_id": "too_far", "contact_point_px": [500, 20]}])
    lead2, reasons2 = select_lead_image_lane(
        [_rec("UNKNOWN", False, 75.0, t, "too_far")], track_fr2, lane_fr, t,
    )
    assert lead2 is None
    assert "ABOVE_LANE_EXTENT" in reasons2


def test_adjacent_lane_car_rejected():
    t = 1_000_000_000
    left = [[400, 900], [400, 100]]
    right = [[600, 900], [600, 100]]
    lane_fr = _lane_frame(left, right)
    track_fr = _track_frame([
        {"track_id": "adj", "contact_point_px": [750, 400]},
    ])
    lead, reasons = select_lead_image_lane(
        [_rec("UNKNOWN", False, 20.0, t, "adj")], track_fr, lane_fr, t,
    )
    assert lead is None
    assert "NO_LEAD_IN_IMAGE_LANE" in reasons


def test_missing_ego_boundary():
    t = 1_000_000_000
    lane_fr = {
        "image_wh": [1000, 1000],
        "lanes": [
            {"lane_index": 0, "ego_side": "ego_left", "confidence": 0.9, "points_px": [[400, 900], [400, 100]]},
            # no ego_right
            {"lane_index": 1, "ego_side": "other", "confidence": 0.9, "points_px": [[600, 900], [600, 100]]},
        ],
    }
    track_fr = _track_frame([{"track_id": "t", "contact_point_px": [500, 400]}])
    lead, reasons = select_lead_image_lane(
        [_rec("UNKNOWN", False, 20.0, t, "t")], track_fr, lane_fr, t,
    )
    assert lead is None and reasons == ["NO_EGO_LANE_IMAGE"]

    # low confidence right boundary also counts as missing
    lane_lo = _lane_frame([[400, 900], [400, 100]], [[600, 900], [600, 100]], conf=0.1)
    lead2, reasons2 = select_lead_image_lane(
        [_rec("UNKNOWN", False, 20.0, t, "t")], track_fr, lane_lo, t, min_lane_conf=0.3,
    )
    assert lead2 is None and reasons2 == ["NO_EGO_LANE_IMAGE"]


def test_margin_frac_includes_near_edge():
    t = 1_000_000_000
    left = [[400, 900], [400, 100]]
    right = [[600, 900], [600, 100]]  # width 200
    lane_fr = _lane_frame(left, right)
    # x=610 is 10 px outside right; margin_frac=0.1 → m=20 → included
    track_fr = _track_frame([{"track_id": "edge", "contact_point_px": [610, 400]}])
    records = [_rec("UNKNOWN", False, 22.0, t, "edge")]
    lead0, _ = select_lead_image_lane(records, track_fr, lane_fr, t, margin_frac=0.0)
    assert lead0 is None
    lead1, reasons = select_lead_image_lane(records, track_fr, lane_fr, t, margin_frac=0.1)
    assert lead1 is not None and lead1["track_id"] == "edge"
    assert "LEAD_BY_IMAGE_LANE" in reasons


def test_hybrid_img_lane_wins_and_nearer_of_fallbacks():
    t = 1_000_000_000
    corridor = {
        "corridor": {
            "source": "detected",
            "width_m": 4.0,
            "centerline_coeffs": [0.0, 0.0, 0.0],
            "reject_reason": None,
        }
    }
    left = [[400, 900], [400, 100]]
    right = [[600, 900], [600, 100]]
    lane_fr = _lane_frame(left, right)
    track_fr = _track_frame([
        {"track_id": "img", "contact_point_px": [500, 300]},
        {"track_id": "corr", "contact_point_px": [500, 500]},
        {"track_id": "same", "contact_point_px": [500, 600]},
    ])

    same = _rec("SAME_LANE", False, 50.0, t, "same")
    lead, reasons = select_lead_hybrid_img(
        [same], corridor, track_fr, lane_fr, t,
    )
    assert lead["track_id"] == "same"
    assert reasons == ["LEAD_BY_LANE_RELATION", "LEAD_BY_HYBRID_IMG"]

    # corridor near (10 m, lat 0) vs image farther (60 m) → corridor wins
    corr = _rec("UNKNOWN", False, 10.0, t, "corr", lat=0.0)
    img = _rec("UNKNOWN", False, 60.0, t, "img", lat=5.0)  # outside corridor width
    lead, reasons = select_lead_hybrid_img(
        [corr, img], corridor, track_fr, lane_fr, t, corridor_max_m=40.0,
    )
    assert lead["track_id"] == "corr"
    assert "LEAD_BY_CORRIDOR_FALLBACK" in reasons
    assert "LEAD_BY_HYBRID_IMG" in reasons

    # corridor candidate beyond corridor_max_m and outside image ego lane → image wins
    track_fr2 = _track_frame([
        {"track_id": "img", "contact_point_px": [500, 300]},
        {"track_id": "corr", "contact_point_px": [100, 500]},  # outside ego image lane
    ])
    corr_far = _rec("UNKNOWN", False, 50.0, t, "corr", lat=0.0)
    lead, reasons = select_lead_hybrid_img(
        [corr_far, img], corridor, track_fr2, lane_fr, t, corridor_max_m=40.0,
    )
    assert lead["track_id"] == "img"
    assert "LEAD_BY_IMAGE_LANE" in reasons
    assert "LEAD_BY_HYBRID_IMG" in reasons


def test_boundary_extrapolation_independent_of_point_order():
    from adas_baselines.risk.safe_gap import _boundary_x_at_y

    bottom_up = [[100.0, 700.0], [300.0, 500.0], [400.0, 400.0]]
    top_down = list(reversed(bottom_up))
    for pts in (bottom_up, top_down):
        x, reason = _boundary_x_at_y(pts, 380.0, 720.0)
        assert reason is None and abs(x - 420.0) < 1e-6
        x_low, reason_low = _boundary_x_at_y(pts, 710.0, 720.0)
        assert reason_low is None and abs(x_low - 90.0) < 1e-6
