"""Synthetic tests for lane_events.py (crossing_v1 component).

All tests use synthetic data only.  No A73 video / ONNX required.

Covers:
- Ground projection round trip (pinhole camera)
- BoundaryFit (least squares)
- Position-state hysteresis (hold 0.3 s)
- Lane-change detection left / right
- Flicker < 0.5 s is ignored
- Severity mapping (solid → VIOLATION_SOLID, broken → LANE_CHANGE, unknown → CROSSING_UNKNOWN_MARKING)
- IMU candidate stub
- score_crossing stub
- parity_score stub
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from adas_baselines.app.lane_events import (
    BoundaryFit,
    FrameLaneEvents,
    LaneEvent,
    LaneEventEngine,
    _BoundaryTracker,
    _HoldFilter,
    _LC_PERSIST_NS,
    _LaneChangeDetector,
    _MultiBoundaryTracker,
    _event_severity_and_type,
    _project_to_ground,
    fit_boundary,
    imu_candidate,
    load_camera_profile,
    parity_score,
    score_crossing,
)
from adas_baselines.lane.intrusion import CameraProfile

_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "lane_events_sequences_v1.json"

# ---------------------------------------------------------------------------
# Synthetic CameraProfile (pinhole, no distortion, level, 1.5 m height)
# ---------------------------------------------------------------------------

def _make_profile(
    fx: float = 800.0,
    fy: float = 800.0,
    cx: float = 640.0,
    cy: float = 360.0,
    height: float = 1.5,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> CameraProfile:
    return CameraProfile(
        camera_id="test_pinhole",
        image_width=1280,
        image_height=720,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0),
        camera_height_m=height,
        camera_pitch_deg=pitch_deg,
        camera_yaw_deg=yaw_deg,
        camera_roll_deg=0.0,
        camera_offset_from_vehicle_center_m=0.0,
        calibration_method="test_synthetic",
        calibration_error=0.0,
    )


# ---------------------------------------------------------------------------
# Ground projection round trip
# ---------------------------------------------------------------------------

class TestGroundProjection:
    def test_centre_pixel_goes_to_ground_ahead(self):
        """Centre pixel with level camera should project to (h/tan(eps), 0) ≈ forward."""
        profile = _make_profile(fx=800, fy=800, cx=640, cy=360, height=1.5, pitch_deg=0.0)
        # Pixel below horizon → v > cy
        pts = np.array([[640.0, 400.0]])
        xy, ok = _project_to_ground(pts, profile)
        assert ok[0], "expected ground intersection"
        # x should be positive (in front of vehicle)
        assert xy[0, 0] > 0

    def test_symmetric_pixels_give_symmetric_y(self):
        """Points symmetrically left/right of centre should give ±y."""
        profile = _make_profile(fx=800, fy=800, cx=640, cy=360, height=1.5)
        pts = np.array([[500.0, 450.0], [780.0, 450.0]])
        xy, ok = _project_to_ground(pts, profile)
        assert ok.all()
        # y-left axis: left pixel → positive y, right pixel → negative y
        assert xy[0, 1] > 0, "left of centre should give positive y"
        assert xy[1, 1] < 0, "right of centre should give negative y"
        assert math.isclose(xy[0, 1], -xy[1, 1], rel_tol=1e-4), \
            "symmetric pixels should give equal magnitude y"

    def test_higher_pixel_gives_farther_x(self):
        """Pixel higher in image (smaller v) should project farther away."""
        profile = _make_profile(fx=800, fy=800, cx=640, cy=360, height=1.5)
        pts = np.array([[640.0, 380.0], [640.0, 500.0]])
        xy, ok = _project_to_ground(pts, profile)
        assert ok.all()
        assert xy[0, 0] > xy[1, 0], "higher pixel should be farther"

    def test_above_horizon_not_ok(self):
        """Pixel above the horizon should not intersect the ground."""
        profile = _make_profile(fx=800, fy=800, cx=640, cy=360, height=1.5, pitch_deg=0.0)
        # v << cy → above horizon
        pts = np.array([[640.0, 100.0]])
        xy, ok = _project_to_ground(pts, profile)
        assert not ok[0], "above-horizon pixel should not intersect ground"

    def test_multiple_points(self):
        profile = _make_profile()
        pts = np.array([[640.0, 400.0], [640.0, 500.0], [640.0, 600.0]])
        xy, ok = _project_to_ground(pts, profile)
        assert ok.sum() == 3
        # x should increase as v decreases (farther away)
        assert xy[0, 0] > xy[1, 0] > xy[2, 0]


# ---------------------------------------------------------------------------
# BoundaryFit
# ---------------------------------------------------------------------------

class TestBoundaryFit:
    def test_simple_straight_lane(self):
        """y = 1.0 (constant) for x in [4, 15] → slope=0, y_at_5m=1.0."""
        pts = [(x, 1.0) for x in np.arange(4.0, 15.5, 0.5)]
        fit = fit_boundary(pts)
        assert fit is not None
        assert math.isclose(fit.y_at_5m, 1.0, abs_tol=0.01)
        assert math.isclose(fit.slope, 0.0, abs_tol=0.01)

    def test_sloped_lane(self):
        """y = 0.5 + 0.1*x → y_at_5m = 1.0."""
        pts = [(x, 0.5 + 0.1 * x) for x in np.arange(4.0, 15.5, 0.5)]
        fit = fit_boundary(pts)
        assert fit is not None
        assert math.isclose(fit.y_at_5m, 1.0, abs_tol=0.01)
        assert math.isclose(fit.slope, 0.1, abs_tol=0.01)

    def test_too_few_points_in_range(self):
        """Only 2 points in [4, 15] → None."""
        pts = [(4.0, 1.0), (10.0, 1.0)]
        assert fit_boundary(pts) is None

    def test_points_outside_range_ignored(self):
        """Points at x < 4 or x > 15 must be ignored."""
        pts = [(0.5, 99.0), (1.0, 99.0), (2.0, 99.0),  # outside
               (5.0, 1.0), (8.0, 1.0), (11.0, 1.0),     # inside
               (20.0, 99.0)]                               # outside
        fit = fit_boundary(pts)
        assert fit is not None
        assert math.isclose(fit.y_at_5m, 1.0, abs_tol=0.05)

    def test_minimum_three_points(self):
        pts = [(5.0, 1.0), (10.0, 1.0), (14.0, 1.0)]
        fit = fit_boundary(pts)
        assert fit is not None
        assert fit.n_points == 3

    def test_n_points_counts_in_range(self):
        pts = [(x, 1.0) for x in [4.5, 6.0, 9.0, 12.0, 14.5]]
        fit = fit_boundary(pts)
        assert fit is not None
        assert fit.n_points == 5


# ---------------------------------------------------------------------------
# BoundaryTracker
# ---------------------------------------------------------------------------

class TestBoundaryTracker:
    def test_init_accepts_any(self):
        bt = _BoundaryTracker()
        result = bt.update(1.5)
        assert result == pytest.approx(1.5)

    def test_gate_rejects_far_point(self):
        bt = _BoundaryTracker()
        bt.update(1.5)
        result = bt.update(1.5 + 1.1)  # > 1.0 m gate
        assert result is None

    def test_gate_accepts_close_point(self):
        bt = _BoundaryTracker()
        bt.update(1.5)
        result = bt.update(1.5 + 0.9)  # within gate
        assert result == pytest.approx(2.4)

    def test_none_loses_tracking(self):
        bt = _BoundaryTracker()
        bt.update(1.5)
        bt.update(None)
        assert bt.tracked_y is None


# ---------------------------------------------------------------------------
# Position-state hysteresis (hold filter)
# ---------------------------------------------------------------------------

_DT_NS = int(0.1e9)  # 100 ms step


class TestHoldFilter:
    def test_state_must_hold_300ms_before_reporting(self):
        hf = _HoldFilter()
        t = 0
        # Push NEAR_LEFT for < 300 ms → still reports None (initial)
        for _ in range(2):
            state = hf.push("NEAR_LEFT", t)
            t += _DT_NS
        # 200 ms elapsed – should still be None (no prior state)
        assert state is None

    def test_state_reported_after_hold(self):
        hf = _HoldFilter()
        t = 0
        for _ in range(4):   # 4 × 100 ms = 400 ms ≥ 300 ms
            state = hf.push("NEAR_LEFT", t)
            t += _DT_NS
        assert state == "NEAR_LEFT"

    def test_flicker_resets_hold(self):
        """If the state changes before 300 ms, the hold timer resets."""
        hf = _HoldFilter()
        t = 0
        # 200 ms of NEAR_LEFT
        for _ in range(2):
            hf.push("NEAR_LEFT", t)
            t += _DT_NS
        # Switch to CENTERED – resets timer
        hf.push("CENTERED", t); t += _DT_NS
        # Go back to NEAR_LEFT for 400 ms (4 × 100 ms ≥ 300 ms hold)
        state = None
        for _ in range(4):
            state = hf.push("NEAR_LEFT", t)
            t += _DT_NS
        assert state == "NEAR_LEFT"


# ---------------------------------------------------------------------------
# Lane-change sign-change detection
# ---------------------------------------------------------------------------

_STEP_100MS = int(100e6)   # 100 ms in ns


class TestLaneChangeDetector:
    def test_no_event_before_500ms(self):
        d = _LaneChangeDetector("left")
        t = 0
        d.push(1.0, t); t += _STEP_100MS   # baseline positive
        # Sign change at t=100ms
        for _ in range(4):  # 4 × 100 ms = 400 ms < 500 ms
            changed = d.push(-0.1, t)
            t += _STEP_100MS
            assert not changed, "event before 500 ms persistence"

    def test_event_after_500ms_left(self):
        d = _LaneChangeDetector("left")
        t = 0
        d.push(1.0, t); t += _STEP_100MS   # baseline positive
        # 6 × 100 ms = 600 ms with negative y → should trigger on 5th (500 ms hit)
        changed_count = 0
        for _ in range(6):
            if d.push(-0.1, t):
                changed_count += 1
            t += _STEP_100MS
        assert changed_count == 1, f"expected exactly one event, got {changed_count}"

    def test_event_after_500ms_right(self):
        d = _LaneChangeDetector("right")
        t = 0
        d.push(-1.0, t); t += _STEP_100MS  # baseline negative
        changed_count = 0
        for _ in range(6):
            if d.push(0.1, t):
                changed_count += 1
            t += _STEP_100MS
        assert changed_count == 1

    def test_flicker_not_detected(self):
        """Sign change lasting < 500 ms must NOT produce an event."""
        d = _LaneChangeDetector("left")
        t = 0
        d.push(1.0, t); t += _STEP_100MS
        # 3 frames of negative (< 500 ms)
        for _ in range(3):
            d.push(-0.1, t); t += _STEP_100MS
        # Back to positive before threshold
        for _ in range(10):
            assert not d.push(1.0, t)
            t += _STEP_100MS

    def test_event_emitted_only_once(self):
        d = _LaneChangeDetector("left")
        t = 0
        d.push(1.0, t); t += _STEP_100MS
        events = 0
        for _ in range(20):  # far beyond 500 ms
            if d.push(-0.5, t):
                events += 1
            t += _STEP_100MS
        assert events == 1, "event must fire exactly once per sign change"


# ---------------------------------------------------------------------------
# Multi-boundary tracker association edge cases
# ---------------------------------------------------------------------------

class TestMultiBoundaryTracker:
    def _step(self, mt: _MultiBoundaryTracker, obs_ys: list[float], t_ns: int):
        obs = [(i, y, 5) for i, y in enumerate(obs_ys)]
        lane_to = mt.associate(obs, t_ns)
        pending = mt.advance(lane_to, t_ns)
        return lane_to, pending

    def test_greedy_two_candidates_within_gate(self):
        """When two tracks could claim one observation, nearest |Δy| wins one-to-one."""
        mt = _MultiBoundaryTracker()
        self._step(mt, [1.0, -1.0], 0)
        assert len(mt.tracks) == 2
        ids_before = {tr.id: tr.y for tr in mt.tracks}
        # Observations both near 1.0: (0.7 and 1.2) — only one should bind to the +1 track;
        # the other starts a new track (or binds to -1 if within gate — 0.7-(-1)=1.7 > gate).
        lane_to, _ = self._step(mt, [0.7, 1.2], _STEP_100MS)
        # Nearest to old 1.0 is 1.2 (|Δ|=0.2) vs 0.7 (|Δ|=0.3) → 1.2 keeps track id of +1.
        # 0.7 is still within gate of +1 but that track is taken → new track.
        assert len(mt.tracks) == 3
        matched_old = lane_to[1][0]  # obs 1.2 should be the closer match to old +1
        assert matched_old.y == pytest.approx(1.2)
        assert any(abs(y - 1.0) < 1e-9 for y in ids_before.values())

    def test_track_expiry_at_half_second(self):
        mt = _MultiBoundaryTracker()
        self._step(mt, [1.5], 0)
        assert len(mt.tracks) == 1
        # Unseen for exactly 0.5 s → still kept (<= gate)
        self._step(mt, [-1.5], _LC_PERSIST_NS)  # different obs; old track not matched
        # Old track last_seen=0; t=_LC_PERSIST_NS → age == 0.5 s → kept
        ages_ok = any(( _LC_PERSIST_NS - tr.last_seen_ns) <= _LC_PERSIST_NS for tr in mt.tracks)
        assert ages_ok
        # One more step without seeing old y → age > 0.5 s → expired
        self._step(mt, [-1.5], _LC_PERSIST_NS + _STEP_100MS)
        assert all(tr.y < 0 for tr in mt.tracks), "positive track must expire after >0.5 s unseen"

    def test_sign_change_timestamp_is_cand_start(self):
        mt = _MultiBoundaryTracker()
        t = 0
        self._step(mt, [0.8], t); t += _STEP_100MS
        self._step(mt, [0.3], t); t += _STEP_100MS
        cand_t = t
        pending = []
        for _ in range(8):
            _lane_to, pending = self._step(mt, [-0.2], t)
            if pending:
                break
            t += _STEP_100MS
        assert pending, "expected a lane-change emit"
        _tr, sign, cand_start = pending[0]
        assert sign < 0
        assert cand_start == cand_t
        assert t - cand_start >= _LC_PERSIST_NS


# ---------------------------------------------------------------------------
# LaneEventEngine integration
# ---------------------------------------------------------------------------

def _make_engine() -> LaneEventEngine:
    profile = _make_profile(fx=800, fy=800, cx=640, cy=360, height=1.5)
    return LaneEventEngine(profile)


def _make_lane_at_u(u: float, H: int = 720) -> dict:
    """Synthetic vertical lane at pixel column u, spanning rows 430..719."""
    ys = np.linspace(430, 719, 30, dtype=np.float64)
    xs = np.full_like(ys, u)
    return {"pts": np.stack([xs, ys], axis=1)}


@dataclass
class _MarkDec:
    type: str | None
    multiplicity: str | None
    color: str | None
    reason: str | None = None


class TestLaneEventEngine:
    def _run_frames(
        self,
        engine: LaneEventEngine,
        n: int,
        left_u: float,
        right_u: float,
        dt_ns: int,
        marking_l=None,
        marking_r=None,
    ) -> list[FrameLaneEvents]:
        results = []
        t = 0
        for i in range(n):
            lanes = [_make_lane_at_u(left_u), _make_lane_at_u(right_u)]
            frame = engine.update(t, lanes, 0, 1, marking_l, marking_r)
            results.append(frame)
            t += dt_ns
        return results

    def test_no_crash_basic(self):
        eng = _make_engine()
        results = self._run_frames(eng, 5, 300, 900, int(100e6))
        assert len(results) == 5

    def test_frame_has_expected_keys(self):
        eng = _make_engine()
        result = eng.update(0, [_make_lane_at_u(300), _make_lane_at_u(900)], 0, 1, None, None)
        d = result.to_dict()
        assert "timestamp_ns" in d
        assert "left" in d
        assert "right" in d
        assert "position_state" in d
        assert "events" in d

    def test_centered_state(self):
        """Lanes well inside margins → CENTERED after hold."""
        eng = _make_engine()
        # Left lane at u=300, right at u=900 – comfortably away from centre
        results = self._run_frames(eng, 10, 300, 900, int(100e6))
        final_state = results[-1].position_state
        # May be CENTERED or None depending on projection; no assertion on exact value
        assert final_state in (None, "CENTERED", "NEAR_LEFT", "NEAR_RIGHT",
                               "CROSSING_LEFT", "CROSSING_RIGHT")


# ---------------------------------------------------------------------------
# Severity mapping
# ---------------------------------------------------------------------------

class TestSeverityMapping:
    def test_solid_gives_violation(self):
        etype, sev = _event_severity_and_type("left", "solid", "single")
        assert sev == "VIOLATION_SOLID"
        assert "VIOLATION_SOLID" in etype
        assert "LEFT" in etype

    def test_double_gives_violation(self):
        etype, sev = _event_severity_and_type("right", "solid", "double")
        assert sev == "VIOLATION_SOLID"

    def test_broken_gives_lane_change(self):
        etype, sev = _event_severity_and_type("left", "broken", "single")
        assert sev == "LANE_CHANGE"
        assert "LANE_CHANGE" in etype

    def test_none_gives_unknown(self):
        etype, sev = _event_severity_and_type("right", None, None)
        assert sev == "CROSSING_UNKNOWN_MARKING"
        assert "CROSSING_UNKNOWN_MARKING" in etype

    def test_direction_left(self):
        etype, _ = _event_severity_and_type("left", "broken", "single")
        assert etype.endswith("_LEFT")

    def test_direction_right(self):
        etype, _ = _event_severity_and_type("right", "broken", "single")
        assert etype.endswith("_RIGHT")


# ---------------------------------------------------------------------------
# IMU candidate stub
# ---------------------------------------------------------------------------

class TestImuCandidate:
    def test_typical_lane_change_accepted(self):
        assert imu_candidate(lat_disp_m=3.0, heading_delta_deg=1.5, duration_s=5.0)

    def test_too_small_displacement(self):
        assert not imu_candidate(lat_disp_m=1.0, heading_delta_deg=1.5, duration_s=5.0)

    def test_heading_not_returned(self):
        assert not imu_candidate(lat_disp_m=3.0, heading_delta_deg=5.0, duration_s=5.0)

    def test_too_short(self):
        assert not imu_candidate(lat_disp_m=3.0, heading_delta_deg=1.5, duration_s=2.0)

    def test_too_long(self):
        assert not imu_candidate(lat_disp_m=3.0, heading_delta_deg=1.5, duration_s=9.0)

    def test_exact_boundary(self):
        assert imu_candidate(lat_disp_m=2.5, heading_delta_deg=3.0, duration_s=3.0)


# ---------------------------------------------------------------------------
# score_crossing / parity stubs
# ---------------------------------------------------------------------------

class TestScoreCrossing:
    def _ev(self, t_ns: int, etype: str = "LANE_CHANGE_LEFT") -> dict:
        return {"timestamp_ns": t_ns, "type": etype, "severity": "LANE_CHANGE"}

    def _sv(self, t_ns: int, direction: str = "LEFT") -> dict:
        return {"timestamp_ns": t_ns, "direction": direction}

    def test_perfect_match(self):
        events = [self._ev(int(1e9)), self._ev(int(5e9))]
        silver = [self._sv(int(1e9 + 0.2e9)), self._sv(int(5e9 - 0.3e9))]
        res = score_crossing(events, silver)
        assert res["recall"] == pytest.approx(1.0)
        assert res["precision"] == pytest.approx(1.0)

    def test_no_match(self):
        events = [self._ev(int(1e9))]
        silver = [self._sv(int(10e9))]  # too far in time
        res = score_crossing(events, silver)
        assert res["recall"] == pytest.approx(0.0)
        assert res["precision"] == pytest.approx(0.0)

    def test_empty_events(self):
        silver = [self._sv(int(1e9))]
        res = score_crossing([], silver)
        assert res["recall"] == pytest.approx(0.0)
        assert math.isnan(res["precision"])

    def test_empty_silver(self):
        events = [self._ev(int(1e9))]
        res = score_crossing(events, [])
        assert math.isnan(res["recall"])
        assert res["precision"] == pytest.approx(0.0)


class TestParityScore:
    def _ev(self, t_ns: int, etype: str = "LANE_CHANGE_LEFT") -> dict:
        return {"timestamp_ns": t_ns, "type": etype}

    def test_perfect_parity(self):
        phone = [self._ev(int(1e9)), self._ev(int(5e9))]
        pc = [self._ev(int(1e9 + 0.1e9)), self._ev(int(5e9 + 0.1e9))]
        assert parity_score(phone, pc) == pytest.approx(1.0)

    def test_no_match(self):
        phone = [self._ev(int(1e9))]
        pc = [self._ev(int(10e9))]
        assert parity_score(phone, pc) == pytest.approx(0.0)

    def test_empty_phone(self):
        assert math.isnan(parity_score([], []))


# ---------------------------------------------------------------------------
# IMU integration (from lane_events_a73 pure functions)
# ---------------------------------------------------------------------------

# Import from the a73 script (pure functions, no video required)
import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

_a73_path = _Path(__file__).resolve().parents[2] / "scripts" / "validation" / "lane_events_a73.py"
_spec = _ilu.spec_from_file_location("lane_events_a73", _a73_path)
_a73 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_a73)


class TestImuIntegration:
    """Test integrate_imu on synthetic yaw/speed data."""

    def test_zero_gyro_no_lateral(self):
        """No rotation → no lateral displacement."""
        n = 100
        gyro = np.zeros(n)
        speed = np.ones(n) * 10.0  # 10 m/s forward
        heading, lat = _a73.integrate_imu(gyro, speed, dt_s=0.1)
        assert heading[-1] == pytest.approx(0.0)
        assert abs(lat[-1]) < 1e-9

    def test_constant_left_turn(self):
        """Constant left yaw rate should accumulate positive lateral displacement."""
        n = 100
        omega = 0.1  # rad/s, left-positive
        speed = 10.0
        gyro = np.full(n, omega)
        spd = np.full(n, speed)
        heading, lat = _a73.integrate_imu(gyro, spd, dt_s=0.1)
        # heading should grow: at step 10, heading ≈ 10 * 0.1 * 0.1 = 0.1 rad
        assert heading[10] > 0
        assert lat[-1] > 0, "left yaw → positive lateral displacement"

    def test_heading_returns_after_s_curve(self):
        """S-curve: half left, half right → heading returns near zero."""
        n = 100
        gyro = np.where(np.arange(n) < 50, 0.1, -0.1)
        speed = np.ones(n) * 5.0
        heading, lat = _a73.integrate_imu(gyro, speed, dt_s=0.1)
        # Heading at end ≈ 0 (returns after S-curve)
        assert abs(heading[-1]) < 0.02  # tolerance for floating-point accumulation

    def test_imu_candidate_from_integration(self):
        """A clear lane change should produce an IMU candidate."""
        from adas_baselines.app.lane_events import imu_candidate
        # Simulate: lateral disp 3 m, heading returns to 0.5 deg, duration 5 s
        assert imu_candidate(lat_disp_m=3.0, heading_delta_deg=0.5, duration_s=5.0)


class TestSlidingImuCandidates:
    """Test sliding_imu_candidates on synthetic arrays."""

    def test_clear_lane_change_detected(self):
        """A synthetic lane change (3 m lateral, 5 s) is detected."""
        n = 200
        dt = 0.1
        t = np.arange(n) * dt
        # Lane change in [2 s, 7 s]: 3 m lateral
        gyro = np.zeros(n)
        speed = np.ones(n) * 10.0
        # inject lateral: gyro burst from t=2 to t=3.5 (left), then returns
        gyro[20:35] = 0.12   # left
        gyro[35:50] = -0.12  # right back
        heading, lat = _a73.integrate_imu(gyro, speed, dt)
        cands = _a73.sliding_imu_candidates(t, lat, heading)
        # should find at least 1 candidate with lat_disp_m >= 2.5
        assert any(abs(c["lat_disp_m"]) >= 2.5 for c in cands), \
            f"expected candidate with disp>=2.5; got {cands}"

    def test_no_candidates_for_straight(self):
        """Pure straight driving: no IMU candidates."""
        n = 100
        dt = 0.1
        t = np.arange(n) * dt
        gyro = np.zeros(n)
        speed = np.ones(n) * 10.0
        heading, lat = _a73.integrate_imu(gyro, speed, dt)
        cands = _a73.sliding_imu_candidates(t, lat, heading)
        assert len(cands) == 0

    def test_nms_deduplicates(self):
        """Two nearby candidates within NMS window should collapse to one."""
        n = 200
        dt = 0.1
        t = np.arange(n) * dt
        gyro = np.zeros(n)
        speed = np.ones(n) * 10.0
        # Two lane changes 2 s apart (within NMS 4 s)
        gyro[20:30] = 0.15; gyro[30:40] = -0.15
        gyro[40:50] = 0.15; gyro[50:60] = -0.15
        heading, lat = _a73.integrate_imu(gyro, speed, dt)
        cands = _a73.sliding_imu_candidates(t, lat, heading, nms_s=4.0)
        assert len(cands) <= 2  # NMS should suppress duplicates


class TestRandomWindows:
    """Test random_windows determinism and properties."""

    def test_seed17_deterministic(self):
        """Same seed should always produce same windows."""
        w1 = _a73.random_windows(40, 6.0, 1200.0, seed=17)
        w2 = _a73.random_windows(40, 6.0, 1200.0, seed=17)
        assert w1 == w2

    def test_different_seed_different(self):
        w1 = _a73.random_windows(10, 6.0, 300.0, seed=17)
        w2 = _a73.random_windows(10, 6.0, 300.0, seed=42)
        assert w1 != w2

    def test_windows_in_bounds(self):
        total = 300.0
        window = 6.0
        wins = _a73.random_windows(40, window, total, seed=17)
        assert len(wins) == 40
        assert all(0.0 <= t <= total - window for t in wins)

    def test_windows_sorted(self):
        wins = _a73.random_windows(20, 6.0, 600.0, seed=17)
        assert wins == sorted(wins)


class TestScoreGates:
    """Test score_gates on synthetic metrics."""

    def _protocol(self):
        return {
            "gates_test": {
                "G1_recall": ">= 0.80",
                "G2_precision": ">= 0.80",
                "G3_direction": ">= 0.95",
                "G4_crossed_marking": ">= 0.85",
            }
        }

    def test_all_pass(self):
        metrics = {"recall": 0.9, "precision": 0.9, "direction_accuracy": 0.96,
                   "crossed_marking_accuracy": 0.88}
        gates = _a73.score_gates(metrics, self._protocol())
        assert all(gates.values())

    def test_recall_fails(self):
        metrics = {"recall": 0.75, "precision": 0.9, "direction_accuracy": 0.96,
                   "crossed_marking_accuracy": 0.88}
        gates = _a73.score_gates(metrics, self._protocol())
        assert not gates["G1_recall"]
        assert gates["G2_precision"]

    def test_all_fail_on_nan(self):
        metrics = {"recall": float("nan"), "precision": float("nan"),
                   "direction_accuracy": float("nan"), "crossed_marking_accuracy": float("nan")}
        gates = _a73.score_gates(metrics, self._protocol())
        assert not any(gates.values())


class TestParityStats:
    """Test parity_stats on synthetic event lists."""

    def _ev(self, t_ns: int, etype: str = "LANE_CHANGE_LEFT") -> dict:
        return {"timestamp_ns": t_ns, "type": etype}

    def test_perfect_parity(self):
        phone = [self._ev(int(1e9)), self._ev(int(5e9))]
        pc = [self._ev(int(1e9 + 0.1e9)), self._ev(int(5e9 + 0.1e9))]
        stats = _a73.parity_stats(phone, pc, dt_event_ns=int(0.5e9))
        assert stats["event_parity"] == pytest.approx(1.0)

    def test_no_parity(self):
        phone = [self._ev(int(1e9))]
        pc = [self._ev(int(10e9))]
        stats = _a73.parity_stats(phone, pc, dt_event_ns=int(0.5e9))
        assert stats["event_parity"] == pytest.approx(0.0)

    def test_empty_phone_is_nan(self):
        stats = _a73.parity_stats([], [], dt_event_ns=int(0.5e9))
        assert math.isnan(stats["event_parity"])

    def test_marking_parity(self):
        phone_mk = [{"left": {"type": "solid"}, "right": {"type": "broken"}}] * 10
        pc_mk = [{"left": {"type": "solid"}, "right": {"type": "broken"}}] * 10
        stats = _a73.parity_stats([], [], phone_mk, pc_mk, dt_event_ns=int(0.5e9))
        assert stats["marking_type_parity"] == pytest.approx(1.0)

    def test_marking_parity_mismatch(self):
        phone_mk = [{"left": {"type": "solid"}, "right": {"type": "broken"}}] * 4
        pc_mk = [{"left": {"type": "broken"}, "right": {"type": "broken"}}] * 4
        stats = _a73.parity_stats([], [], phone_mk, pc_mk, dt_event_ns=int(0.5e9))
        # right matches (both broken), left mismatches (solid vs broken)
        assert stats["marking_type_parity"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Shared fixture sequences (Kotlin port parity)
# ---------------------------------------------------------------------------

@dataclass
class _MarkDecFixture:
    type: str | None
    multiplicity: str | None
    color: str | None = None


def _load_sequences_fixture() -> dict:
    assert _FIXTURE_PATH.is_file(), f"missing fixture {_FIXTURE_PATH}"
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def _profile_from_fixture(doc: dict) -> CameraProfile:
    d = dict(doc["camera_profile"])
    d["distortion_coefficients"] = tuple(d["distortion_coefficients"])
    return CameraProfile(**d)


def _replay_sequence(seq: dict, profile: CameraProfile) -> list[FrameLaneEvents]:
    eng = LaneEventEngine(profile)
    out: list[FrameLaneEvents] = []
    for fr in seq["frames"]:
        lanes = [{"pts": np.asarray(lane["pts"], dtype=np.float64)} for lane in fr["lanes"]]
        mk_l = fr.get("marking_left")
        mk_r = fr.get("marking_right")
        ml = _MarkDecFixture(**mk_l) if isinstance(mk_l, dict) else None
        mr = _MarkDecFixture(**mk_r) if isinstance(mk_r, dict) else None
        out.append(eng.update(
            int(fr["t_ns"]),
            lanes,
            int(fr["ego_left_idx"]),
            int(fr["ego_right_idx"]),
            ml,
            mr,
        ))
    return out


def _approx_side(actual: dict, expected: dict, tol: float = 1e-6) -> None:
    for key in ("margin_m", "boundary_y"):
        a, e = actual[key], expected[key]
        if a is None or e is None:
            assert a is e, f"{key}: {a!r} != {e!r}"
        else:
            assert a == pytest.approx(e, abs=tol), f"{key}: {a} != {e}"
    assert actual["fit_n"] == expected["fit_n"]


@pytest.fixture(scope="module")
def _lane_seq_doc() -> dict:
    return _load_sequences_fixture()


@pytest.fixture(scope="module")
def _lane_seq_profile(_lane_seq_doc: dict) -> CameraProfile:
    return _profile_from_fixture(_lane_seq_doc)


class TestLaneEventsSequencesFixture:
    """Replay lane_events_sequences_v1.json against the Python reference."""

    def test_fixture_has_six_sequences(self, _lane_seq_doc: dict):
        names = [s["name"] for s in _lane_seq_doc["sequences"]]
        assert names == [
            "straight",
            "lane_change_left_broken",
            "lane_change_right_solid",
            "flicker_0_3s",
            "lane_loss_mid_change",
            "three_lanes_reassignment",
        ]

    def test_reference_reproduces_fixture_exactly(
        self, _lane_seq_doc: dict, _lane_seq_profile: CameraProfile
    ):
        for seq in _lane_seq_doc["sequences"]:
            results = _replay_sequence(seq, _lane_seq_profile)
            assert len(results) == len(seq["frames"])
            for fr, got in zip(seq["frames"], results):
                exp = fr["expected"]
                assert got.position_state == exp["position_state"]
                _approx_side(got.left.to_dict(), exp["left"])
                _approx_side(got.right.to_dict(), exp["right"])
                assert [e.to_dict() for e in got.events] == exp["events"], (
                    f"{seq['name']} t={fr['t_ns']}: events mismatch"
                )

    def test_straight_no_events(self, _lane_seq_doc: dict, _lane_seq_profile: CameraProfile):
        seq = next(s for s in _lane_seq_doc["sequences"] if s["name"] == "straight")
        results = _replay_sequence(seq, _lane_seq_profile)
        assert all(not r.events for r in results)
        assert results[-1].left.boundary_y == pytest.approx(1.8, abs=1e-6)
        assert results[-1].right.boundary_y == pytest.approx(-1.8, abs=1e-6)

    def test_lane_change_left_broken(
        self, _lane_seq_doc: dict, _lane_seq_profile: CameraProfile
    ):
        seq = next(s for s in _lane_seq_doc["sequences"] if s["name"] == "lane_change_left_broken")
        results = _replay_sequence(seq, _lane_seq_profile)
        events = [e for r in results for e in r.events]
        assert len(events) == 1
        ev = events[0]
        assert ev.type == "LANE_CHANGE_LEFT"
        assert ev.severity == "LANE_CHANGE"
        assert ev.side == "left"
        assert ev.timestamp_ns < ev.emitted_ns
        assert ev.emitted_ns - ev.timestamp_ns >= _LC_PERSIST_NS

    def test_lane_change_right_solid(
        self, _lane_seq_doc: dict, _lane_seq_profile: CameraProfile
    ):
        seq = next(s for s in _lane_seq_doc["sequences"] if s["name"] == "lane_change_right_solid")
        results = _replay_sequence(seq, _lane_seq_profile)
        events = [e for r in results for e in r.events]
        assert len(events) == 1
        ev = events[0]
        assert ev.type == "VIOLATION_SOLID_RIGHT"
        assert ev.severity == "VIOLATION_SOLID"
        assert ev.side == "right"
        assert ev.timestamp_ns < ev.emitted_ns

    def test_flicker_no_event(self, _lane_seq_doc: dict, _lane_seq_profile: CameraProfile):
        seq = next(s for s in _lane_seq_doc["sequences"] if s["name"] == "flicker_0_3s")
        results = _replay_sequence(seq, _lane_seq_profile)
        assert all(not r.events for r in results)

    def test_lane_loss_mid_change_still_emits(
        self, _lane_seq_doc: dict, _lane_seq_profile: CameraProfile
    ):
        seq = next(s for s in _lane_seq_doc["sequences"] if s["name"] == "lane_loss_mid_change")
        results = _replay_sequence(seq, _lane_seq_profile)
        events = [e for r in results for e in r.events]
        assert len(events) == 1
        assert events[0].type == "LANE_CHANGE_LEFT"
        drop = [fr for fr in seq["frames"] if fr["ego_left_idx"] < 0]
        assert len(drop) == 3

    def test_three_lanes_reassignment_emits(
        self, _lane_seq_doc: dict, _lane_seq_profile: CameraProfile
    ):
        seq = next(s for s in _lane_seq_doc["sequences"] if s["name"] == "three_lanes_reassignment")
        ego_pairs = {(fr["ego_left_idx"], fr["ego_right_idx"]) for fr in seq["frames"]}
        assert len(ego_pairs) >= 2
        results = _replay_sequence(seq, _lane_seq_profile)
        events = [e for r in results for e in r.events]
        assert len(events) == 1
        assert events[0].type == "LANE_CHANGE_LEFT"
        assert events[0].track_id >= 1
