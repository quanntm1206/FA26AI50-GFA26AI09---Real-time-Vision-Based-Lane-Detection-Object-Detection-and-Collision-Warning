"""Tests for runtime/ego_corridor.py (synthetic only — no dataset files)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO), str(RUNTIME), str(GATES)]

import corridor_frames_check as CFC  # noqa: E402
import ego_corridor as EC  # noqa: E402
from adas_baselines.lane.intrusion import CameraProfile, project_image_points_to_ground  # noqa: E402


def _profile(**kwargs) -> CameraProfile:
    base = dict(
        camera_id="test",
        image_width=1280,
        image_height=720,
        fx=1000.0,
        fy=1000.0,
        cx=640.0,
        cy=360.0,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        camera_height_m=1.5,
        camera_pitch_deg=0.0,
        camera_yaw_deg=0.0,
        camera_roll_deg=0.0,
        camera_offset_from_vehicle_center_m=0.0,
        calibration_method="unit-test",
        calibration_error=0.0,
    )
    base.update(kwargs)
    return CameraProfile(**base)


def _xs(n: int = 15) -> list[float]:
    return list(np.linspace(5.0, 40.0, n))


def _lane_ground(left_y, right_y, xs=None) -> dict:
    xs = _xs() if xs is None else list(xs)
    left = [[float(x), float(left_y(x) if callable(left_y) else left_y)] for x in xs]
    right = [[float(x), float(right_y(x) if callable(right_y) else right_y)] for x in xs]
    return {
        "frame_id": "f",
        "timestamp_ns": 0,
        "left_boundary_ground_points_m": left,
        "right_boundary_ground_points_m": right,
        "valid": True,
        "reason": None,
    }


def _invalid_ground() -> dict:
    return {
        "frame_id": "f",
        "timestamp_ns": 0,
        "left_boundary_ground_points_m": [],
        "right_boundary_ground_points_m": [],
        "valid": False,
        "reason": "LANE_STATUS_no_lanes",
    }


def _ground_to_px_polyline(y_m: float, profile: CameraProfile, xs=None) -> list[list[float]]:
    xs = _xs() if xs is None else list(xs)
    pts = EC.ground_to_image([[x, y_m] for x in xs], profile)
    # image y must be strictly decreasing for lane_frame style; sort by v descending
    pts = sorted(pts, key=lambda p: -p[1])
    return pts


def _contact_px(x_m: float, y_m: float, profile: CameraProfile) -> list[float]:
    return EC.ground_to_image([[x_m, y_m]], profile)[0]


def _det_at(x_m: float, y_m: float, profile: CameraProfile, *, track_id, label="car", half_w=0.9):
    cp = _contact_px(x_m, y_m, profile)
    # bottom corners at y_m +/- half_w
    bl = EC.ground_to_image([[x_m, y_m - half_w]], profile)[0]
    br = EC.ground_to_image([[x_m, y_m + half_w]], profile)[0]
    u1, u2 = sorted([bl[0], br[0]])
    v = cp[1]
    return {
        "track_id": track_id,
        "label": label,
        "confidence": 0.9,
        "bbox_xyxy_px": [u1, v - 40.0, u2, v],
        "contact_point_px": cp,
    }

def test_straight_lanes_detected():
    profile = _profile()
    corr = EC.EgoCorridor()
    st = corr.update(_lane_ground(1.75, -1.75), None, profile, 0)
    assert st["source"] == "detected"
    assert st["width_m"] == pytest.approx(3.5, abs=0.01)
    assert st["centerline_coeffs"][0] == pytest.approx(0.0, abs=0.05)
    assert st["width_source"] == "measured"


def test_curved_lanes_c2():
    profile = _profile()
    corr = EC.EgoCorridor()
    left = lambda x: 1.75 + 0.002 * x * x
    right = lambda x: -1.75 + 0.002 * x * x
    st = corr.update(_lane_ground(left, right), None, profile, 0)
    assert st["source"] == "detected"
    assert st["centerline_coeffs"][2] == pytest.approx(0.002, abs=0.0005)


def test_dropout_held_then_virtual_session_median():
    profile = _profile()
    corr = EC.EgoCorridor()
    t0 = 0
    corr.update(_lane_ground(1.75, -1.75), None, profile, t0)
    st_hold = corr.update(_invalid_ground(), None, profile, t0 + int(1e9))
    assert st_hold["source"] == "held"
    st_vir = corr.update(_invalid_ground(), None, profile, t0 + int(2.5e9))
    assert st_vir["source"] == "virtual"
    assert st_vir["width_source"] == "session_median"
    assert st_vir["width_m"] == pytest.approx(3.5, abs=0.01)


def test_cold_start_virtual_widths():
    profile = _profile()
    corr = EC.EgoCorridor()
    st = corr.update(None, None, profile, 0)
    assert st["source"] == "virtual"
    assert st["width_m"] == pytest.approx(3.5)
    assert st["width_source"] == "default"
    corr2 = EC.EgoCorridor(cold_start_width_m=3.8)
    st2 = corr2.update(_invalid_ground(), None, profile, 0)
    assert st2["width_m"] == pytest.approx(3.8)
    assert st2["width_source"] == "cold_start_param"


def test_width_outlier_and_jump_rejected():
    profile = _profile()
    corr = EC.EgoCorridor()
    # first establish detected 3.5
    corr.update(_lane_ground(1.75, -1.75), None, profile, 0)
    # outlier 5.2 m
    st_out = corr.update(_lane_ground(2.6, -2.6), None, profile, int(0.05e9))
    assert st_out["reject_reason"] == "WIDTH_OUT_OF_RANGE"
    assert st_out["source"] == "held"
    # re-detect clean, then jump 3.5 -> 4.3
    corr2 = EC.EgoCorridor()
    corr2.update(_lane_ground(1.75, -1.75), None, profile, 0)
    st_jump = corr2.update(_lane_ground(2.15, -2.15), None, profile, int(0.05e9))
    assert abs(4.3 - 3.5) > EC.MAX_WIDTH_JUMP_M
    assert st_jump["reject_reason"] == "WIDTH_JUMP"


def test_adjacent_abc_lanes():
    profile = _profile()
    # ego middle B: boundaries +1.75 / -1.75; others at +5.25 and -5.25
    lg = _lane_ground(1.75, -1.75)
    other_left = _ground_to_px_polyline(5.25, profile)
    other_right = _ground_to_px_polyline(-5.25, profile)
    lane_row = {
        "lanes": [
            {"lane_index": 0, "ego_side": "ego_left", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(1.75, profile)},
            {"lane_index": 1, "ego_side": "ego_right", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(-1.75, profile)},
            {"lane_index": 2, "ego_side": "other", "confidence": 1.0, "points_px": other_left},
            {"lane_index": 3, "ego_side": "other", "confidence": 1.0, "points_px": other_right},
        ]
    }
    corr = EC.EgoCorridor()
    st = corr.update(lg, lane_row, profile, 0)
    assert st["adjacent_left"] == "detected"
    assert st["adjacent_right"] == "detected"

    # ego on left lane A: only right other at -5.25
    lane_row_a = {
        "lanes": [
            {"lane_index": 0, "ego_side": "ego_left", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(1.75, profile)},
            {"lane_index": 1, "ego_side": "ego_right", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(-1.75, profile)},
            {"lane_index": 2, "ego_side": "other", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(-5.25, profile)},
        ]
    }
    corr_a = EC.EgoCorridor()
    st_a = corr_a.update(lg, lane_row_a, profile, 0)
    assert st_a["adjacent_left"] == "none"
    assert st_a["adjacent_right"] == "detected"

    # mirrored: only left other
    lane_row_c = {
        "lanes": [
            {"lane_index": 0, "ego_side": "ego_left", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(1.75, profile)},
            {"lane_index": 1, "ego_side": "ego_right", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(-1.75, profile)},
            {"lane_index": 2, "ego_side": "other", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(5.25, profile)},
        ]
    }
    corr_c = EC.EgoCorridor()
    st_c = corr_c.update(lg, lane_row_c, profile, 0)
    assert st_c["adjacent_left"] == "detected"
    assert st_c["adjacent_right"] == "none"

def test_ground_image_roundtrip():
    profile = _profile()
    for x in (10.0, 20.0, 40.0):
        for y in (-2.0, 0.0, 2.0):
            img = EC.ground_to_image([[x, y]], profile)
            assert img, f"no image for {(x,y)}"
            g = project_image_points_to_ground((img[0],), profile)[0]
            assert abs(g[0] - x) < 0.05
            assert abs(g[1] - y) < 0.05
    # image -> ground -> image
    for u, v in ((640.0, 460.0), (500.0, 500.0), (700.0, 420.0)):
        g = project_image_points_to_ground(((u, v),), profile)[0]
        back = EC.ground_to_image([[g[0], g[1]]], profile)[0]
        assert abs(back[0] - u) < 0.5
        assert abs(back[1] - v) < 0.5


def test_assign_tracks_bins_and_straddle():
    profile = _profile()
    corr = EC.EgoCorridor()
    lg = _lane_ground(1.75, -1.75)
    other_left = _ground_to_px_polyline(5.25, profile)
    other_right = _ground_to_px_polyline(-5.25, profile)
    lane_row = {
        "lanes": [
            {"lane_index": 0, "ego_side": "ego_left", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(1.75, profile)},
            {"lane_index": 1, "ego_side": "ego_right", "confidence": 1.0,
             "points_px": _ground_to_px_polyline(-1.75, profile)},
            {"lane_index": 2, "ego_side": "other", "confidence": 1.0, "points_px": other_left},
            {"lane_index": 3, "ego_side": "other", "confidence": 1.0, "points_px": other_right},
        ]
    }
    corr.update(lg, lane_row, profile, 0)
    hist = EC.TrackHistory()

    # car straight ahead -> ego
    d_ego = _det_at(15.0, 0.0, profile, track_id=1, label="car")
    # car at y=+3.5 -> adj_left
    d_adj = _det_at(15.0, 3.5, profile, track_id=2, label="car")
    # straddling: y=+2.2, box ground width ~2.3 m so overlap_ego >= STRADDLE_EGO_FRAC
    d_str = _det_at(15.0, 2.2, profile, track_id=3, label="car", half_w=1.15)
    # pedestrian watch
    d_ped = _det_at(15.0, 7.0, profile, track_id=4, label="pedestrian", half_w=0.3)
    # static car outside watch band
    d_out = _det_at(15.0, 7.0, profile, track_id=5, label="car", half_w=0.9)
    # above horizon -> unknown
    d_unk = {
        "track_id": 6,
        "label": "car",
        "confidence": 0.5,
        "bbox_xyxy_px": [600.0, 80.0, 680.0, 100.0],
        "contact_point_px": [640.0, 100.0],
    }

    rows = EC.assign_tracks(
        corr,
        {"detections": [d_ego, d_adj, d_str, d_ped, d_out, d_unk]},
        profile,
        hist,
        int(0.1e9),
    )
    by = {r["key"]: r for r in rows}
    assert by["1"]["bin"] == "ego"
    assert by["2"]["bin"] == "adj_left"
    assert by["3"]["bin"] == "ego" and by["3"]["straddling"] is True
    assert by["4"]["bin"] == "watch"
    assert by["5"]["bin"] == "outside"
    assert by["6"]["bin"] == "unknown" and by["6"]["reason"] == "NO_GROUND_CONTACT"

    # moving car ending at y=+7.0 with v_y ~= -2.5 -> watch via prediction into corridor
    hist_m = EC.TrackHistory()
    tid = 10
    base_t = int(1e9)
    out = None
    for i in range(5):
        t = base_t + int(i * 0.1e9)
        y = 8.0 + (-2.5) * (i * 0.1)  # 8.0 -> 7.0 over 0.4 s
        det = _det_at(15.0, y, profile, track_id=tid, label="car")
        out = EC.assign_tracks(corr, {"detections": [det]}, profile, hist_m, t)
    assert out[0]["lateral_velocity_mps"] == pytest.approx(-2.5, abs=0.3)
    assert out[0]["bin"] == "watch"


def test_virtual_adjacent_assumed_confidence():
    profile = _profile()
    corr = EC.EgoCorridor()
    st = corr.update(None, None, profile, 0)
    assert st["source"] == "virtual"
    assert st["adjacent_left"] == "assumed"
    assert st["adjacent_right"] == "assumed"
    assert st["confidence"] == pytest.approx(0.2)


def _valid_corridor_row(**overrides) -> dict:
    row = {
        "schema": "corridor_frame_v1",
        "frame_id": "f0",
        "timestamp_ns": 1000,
        "camera_profile_id": "test",
        "corridor": {
            "source": "detected",
            "confidence": 0.9,
            "width_m": 3.5,
            "width_source": "measured",
            "centerline_coeffs": [0.0, 0.0, 0.0],
            "adjacent_left": "detected",
            "adjacent_right": "none",
            "age_ms": 0.0,
            "reject_reason": None,
        },
        "polygons_ground_m": {
            "ego": [[2.0, 1.75], [10.0, 1.75], [10.0, -1.75], [2.0, -1.75], [2.0, 1.75]],
        },
        "assignments": [
            {
                "key": "1",
                "track_id": "1",
                "label": "car",
                "bin": "ego",
                "lateral_m": 0.0,
                "longitudinal_m": 15.0,
                "lateral_offset_from_center_m": 0.0,
                "overlap_ego": 1.0,
                "straddling": False,
                "lateral_velocity_mps": None,
                "predicted_bin": "ego",
                "confidence": 0.45,
                "reason": None,
            }
        ],
    }
    for k, v in overrides.items():
        if k == "corridor":
            row["corridor"] = {**row["corridor"], **v}
        else:
            row[k] = v
    return row


def test_corridor_validator_pass_and_fail(tmp_path: Path):
    good = tmp_path / "good.jsonl"
    r1 = _valid_corridor_row()
    r2 = _valid_corridor_row(frame_id="f1", timestamp_ns=2000)
    good.write_text(json.dumps(r1) + '\n' + json.dumps(r2) + '\n', encoding="utf-8")
    errs, stats = CFC.validate_corridor_file(good)
    assert errs == [], errs
    assert stats["frames"] == 2

    bad_bin = tmp_path / "bad_bin.jsonl"
    row = _valid_corridor_row()
    row["assignments"][0]["bin"] = "watch_left"
    bad_bin.write_text(json.dumps(row) + '\n', encoding="utf-8")
    errs, _ = CFC.validate_corridor_file(bad_bin)
    assert errs and any("bin" in e or "watch_left" in e for e in errs)

    bad_vir = tmp_path / "bad_vir.jsonl"
    row = _valid_corridor_row(
        corridor={
            "source": "virtual",
            "confidence": 0.2,
            "width_m": 3.5,
            "width_source": "default",
            "adjacent_left": "detected",
            "adjacent_right": "assumed",
            "age_ms": None,
            "reject_reason": None,
        }
    )
    bad_vir.write_text(json.dumps(row) + '\n', encoding="utf-8")
    errs, _ = CFC.validate_corridor_file(bad_vir)
    assert errs and any("assumed" in e for e in errs)

    bad_ts = tmp_path / "bad_ts.jsonl"
    a = _valid_corridor_row(timestamp_ns=2000)
    b = _valid_corridor_row(frame_id="f1", timestamp_ns=1000)
    bad_ts.write_text(json.dumps(a) + '\n' + json.dumps(b) + '\n', encoding="utf-8")
    errs, _ = CFC.validate_corridor_file(bad_ts)
    assert errs and any("timestamp" in e for e in errs)

    bad_dup = tmp_path / "bad_dup.jsonl"
    row = _valid_corridor_row()
    row["assignments"] = row["assignments"] + [dict(row["assignments"][0])]
    bad_dup.write_text(json.dumps(row) + '\n', encoding="utf-8")
    errs, _ = CFC.validate_corridor_file(bad_dup)
    assert errs and any("duplicate" in e for e in errs)


def test_virtual_uses_learned_median_pose_and_reacquires_without_blending():
    """After the hold expires the virtual lane keeps the learned offset/heading (residual camera yaw), not (0, 0, 0)."""
    prof = _profile()
    cor = EC.EgoCorridor()
    t = 0
    for _ in range(5):  # slanted lane: centre y = 0.3 - 0.06 x (as A73 before yaw calibration)
        cor.update(_lane_ground(lambda x: 2.0 + 0.3 - 0.06 * x, lambda x: -2.0 + 0.3 - 0.06 * x), None, prof, t)
        t += 100_000_000
    st = cor.update(_invalid_ground(), None, prof, t + 3_000_000_000)
    assert st["source"] == "virtual"
    assert st["centerline_coeffs"][0] == pytest.approx(0.3, abs=0.02)
    assert st["centerline_coeffs"][1] == pytest.approx(-0.06, abs=0.002)
    assert st["centerline_coeffs"][2] == 0.0
    assert st["width_m"] == pytest.approx(4.0, abs=0.01)
    # re-acquisition after virtual: take the measurement as is (no EMA with the placeholder)
    st = cor.update(_lane_ground(1.6, -1.6), None, prof, t + 3_100_000_000)
    assert st["source"] == "detected"
    assert st["width_m"] == pytest.approx(3.2, abs=0.01)
    assert st["centerline_coeffs"][1] == pytest.approx(0.0, abs=1e-3)


def test_profile_calibration_sidecar_lane_width_prior(tmp_path: Path):
    """lane_width_prior_m lives in <profile>.calibration.json (camera_profile_v1 rejects unknown keys)."""
    from lane_ground import load_camera_profile
    import parallel_perception as PP

    prof = {
        "schema": "camera-profile-v1", "camera_id": "cam", "image_width": 1280, "image_height": 720,
        "fx": 1000.0, "fy": 1000.0, "cx": 640.0, "cy": 360.0, "distortion_coefficients": [0, 0, 0, 0, 0],
        "camera_height_m": 1.5, "camera_pitch_deg": 0.0, "camera_yaw_deg": 3.0, "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0, "calibration_method": "t", "calibration_error": 0.0,
        "calibration_valid": False, "source": "t",
    }
    path = tmp_path / "cam.json"
    path.write_text(json.dumps(prof), encoding="utf-8")
    _, meta = load_camera_profile(path)
    assert "lane_width_prior_m" not in meta
    assert PP._cold_width(None, meta) is None
    (tmp_path / "cam.calibration.json").write_text(json.dumps({"lane_width_prior_m": 3.9}), encoding="utf-8")
    p, meta = load_camera_profile(path)
    assert p.camera_yaw_deg == 3.0
    assert meta["lane_width_prior_m"] == 3.9
    assert PP._cold_width(None, meta) == 3.9
    assert PP._cold_width(3.5, meta) == 3.5
    cor = EC.EgoCorridor(cold_start_width_m=PP._cold_width(None, meta))
    st = cor.update(_invalid_ground(), None, _profile(), 0)
    assert st["width_m"] == 3.9 and st["width_source"] == "cold_start_param"


def test_far_objects_binned_to_150m_and_signs_not_assigned():
    prof = _profile(camera_pitch_deg=1.0)
    cor = EC.EgoCorridor()
    cor.update(_lane_ground(1.75, -1.75), None, prof, 0)
    row = {"detections": [
        _det_at(100.0, 0.2, prof, track_id=1),  # 100 m ahead in the ego lane: still a TTC target
        _det_at(30.0, 0.0, prof, track_id=2),
        _det_at(30.0, 3.5, prof, track_id=3, label="traffic sign"),
        _det_at(30.0, 0.0, prof, track_id=4, label="traffic light"),
    ]}
    out = {a["key"]: a for a in EC.assign_tracks(cor, row, prof, EC.TrackHistory(), 0)}
    assert set(out) == {"1", "2"}
    assert out["1"]["bin"] == "ego" and out["2"]["bin"] == "ego"
    assert out["1"]["confidence"] == pytest.approx(out["2"]["confidence"] * 0.5)
    far = {"detections": [_det_at(160.0, 0.0, prof, track_id=5)]}
    assert EC.assign_tracks(cor, far, prof, EC.TrackHistory(), 0)[0]["bin"] == "outside"


def test_no_ground_contact_far_by_size_is_outside():
    prof = _profile()
    cor = EC.EgoCorridor()
    cor.update(_lane_ground(1.75, -1.75), None, prof, 0)
    above = 360.0 - 5.0  # contact above the horizon (pitch 0 -> horizon at cy)
    tiny = {"track_id": 1, "label": "car", "confidence": 0.9,
            "bbox_xyxy_px": [630.0, above - 6.0, 650.0, above], "contact_point_px": [640.0, above]}
    big = dict(tiny, track_id=2, bbox_xyxy_px=[600.0, above - 60.0, 680.0, above])
    out = {a["key"]: a for a in EC.assign_tracks(cor, {"detections": [tiny, big]}, prof, EC.TrackHistory(), 0)}
    assert (out["1"]["bin"], out["1"]["reason"]) == ("outside", "FAR_BY_SIZE")  # >= 1000*1.3/6 = 217 m
    assert (out["2"]["bin"], out["2"]["reason"]) == ("unknown", "NO_GROUND_CONTACT")  # >= 22 m: could be close
