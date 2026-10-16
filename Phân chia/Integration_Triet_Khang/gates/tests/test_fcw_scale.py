"""Tests for runtime/fcw_scale.py and --fcw-scale CLI wiring (no models/images)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "src"),
    str(REPO / "object_rv2" / "parallel_pipeline"),
    str(PKG / "machine"),
    str(RUNTIME),
    str(GATES),
]

import parallel_perception as PP  # noqa: E402
from fcw_scale import FcwScale, lead  # noqa: E402


def _risk(tid, range_m, *, same_lane=True, in_path=False, relation=None):
    if relation is not None:
        rel = relation
    else:
        rel = "SAME_LANE" if same_lane else "OTHER"
    return {
        "track_id": tid,
        "lane_relation": {"relation": rel},
        "risk": {"in_ego_path": in_path, "level": "none"},
        "fused": {"range_longitudinal_m": range_m},
    }


def _track(tid, h, *, y0=10.0, x0=10.0, w=20.0):
    return {
        "detections": [
            {
                "track_id": tid,
                "bbox_xyxy_px": [x0, y0, x0 + w, y0 + h],
            }
        ]
    }


# --- reference E4 + streak (fixed dt=0.1), copied from ttc_v2 KF / episode ---


class _RefKF:
    def __init__(self, q_acc, dt=0.1):
        self.dt, self.q, self.x, self.P = dt, q_acc, None, None

    def step(self, z, r):
        F = np.array([[1, self.dt], [0, 1]])
        G = np.array([[0.5 * self.dt**2], [self.dt]])
        Q = G @ G.T * self.q**2
        if self.x is None:
            self.x, self.P = np.array([z, 0.0]), np.diag([r**2, 10.0**2])
            return self.x
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        if z is not None:
            H = np.array([[1.0, 0.0]])
            S = H @ self.P @ H.T + r**2
            K = self.P @ H.T / S
            self.x = self.x + (K * (z - H @ self.x)).ravel()
            self.P = (np.eye(2) - K @ H) @ self.P
        return self.x


def _ref_e4_sequence(frames, *, threshold_s=3.5, debounce=2, q=0.5, r=0.02):
    """frames: list of (frame_id, risk_rows, track_row). Fixed dt=0.1."""
    kh, cur, streak = _RefKF(q), None, 0
    out = []
    for fid, risk_rows, track_row in frames:
        boxes = {
            str(d.get("track_id")): d["bbox_xyxy_px"]
            for d in (track_row or {}).get("detections") or []
            if d.get("track_id") is not None
        }
        ld = lead(risk_rows)
        tid = str(ld["track_id"]) if ld else None
        if tid != cur:
            kh, cur = _RefKF(q), tid
        ttc = None
        if ld is not None and tid in boxes:
            bb = boxes[tid]
            x = kh.step(math.log(max(bb[3] - bb[1], 2)), r)
            ttc = 1 / x[1] if x[1] > 0.01 else None
        streak = streak + 1 if (ttc is not None and ttc < threshold_s) else 0
        warn = streak >= debounce
        out.append((ttc, warn, tid))
    return out


def test_lead_picks_closest_same_lane_or_in_path():
    rows = [
        _risk("a", 40.0, same_lane=True),
        _risk("b", 20.0, same_lane=False, in_path=True),
        _risk("c", 10.0, same_lane=False, in_path=False),  # ignored
    ]
    assert str(lead(rows)["track_id"]) == "b"


def test_approaching_lead_ttc_and_warning_band():
    """h(t)=k/(Z0-v t) at 10 Hz; after 1 s TTC within 0.3 s; warn in [3.0, 3.6] true TTC."""
    Z0, v, k = 40.0, 8.0, 800.0  # true TTC0 = 5.0 s
    fcw = FcwScale()
    hz = 10.0
    first_warn_true_ttc = None
    ttc_at_1s = None
    for i in range(0, 60):
        t = i / hz
        gap = Z0 - v * t
        if gap <= 0.5:
            break
        h = k / gap
        true_ttc = gap / v
        ts = int(round(t * 1e9))
        row = fcw.update(
            f"f_{i}",
            ts,
            _track("1", h),
            [_risk("1", gap)],
        )
        if abs(t - 1.0) < 1e-9:
            ttc_at_1s = row["ttc_scale_s"]
            assert ttc_at_1s is not None
            assert abs(ttc_at_1s - true_ttc) <= 0.3
        if row["warning"] and first_warn_true_ttc is None:
            first_warn_true_ttc = true_ttc
    assert ttc_at_1s is not None
    assert first_warn_true_ttc is not None
    assert 3.0 <= first_warn_true_ttc <= 3.6


def test_no_warning_receding_or_constant_distance():
    for kind in ("recede", "const"):
        fcw = FcwScale()
        Z0, v, k = 30.0, 5.0, 600.0
        warned = False
        for i in range(40):
            t = i / 10.0
            if kind == "recede":
                gap = Z0 + v * t
            else:
                gap = Z0
            h = k / gap
            row = fcw.update(
                f"{kind}_{i}",
                int(round(t * 1e9)),
                _track("1", h),
                [_risk("1", gap)],
            )
            warned = warned or row["warning"]
        assert not warned, kind


def test_equivalence_vs_reference_e4_fixed_dt():
    rng = np.random.default_rng(17)
    frames = []
    tids = ["10", "20", "30"]
    cur = "10"
    for i in range(80):
        if rng.random() < 0.12:
            cur = str(rng.choice(tids))
        gap = float(rng.uniform(8.0, 50.0))
        risk = [_risk(cur, gap)]
        # occasionally add a distractor farther away
        if rng.random() < 0.3:
            risk.append(_risk("99", gap + 20.0))
        miss = rng.random() < 0.15
        if miss:
            track = {"detections": []}
        else:
            h = float(rng.uniform(12.0, 120.0))
            track = _track(cur, h)
            # sometimes a second box
            if rng.random() < 0.2:
                track["detections"].append(
                    {
                        "track_id": "99",
                        "bbox_xyxy_px": [0.0, 0.0, 10.0, 30.0],
                    }
                )
        frames.append((f"ep_{i}", risk, track))

    ref = _ref_e4_sequence(frames)
    fcw = FcwScale()
    for i, (fid, risk, track) in enumerate(frames):
        ts = int(round(i * 0.1 * 1e9))
        row = fcw.update(fid, ts, track, risk)
        r_ttc, r_warn, r_tid = ref[i]
        assert row["lead_track_id"] == r_tid
        if r_ttc is None:
            assert row["ttc_scale_s"] is None
        else:
            assert row["ttc_scale_s"] is not None
            assert abs(row["ttc_scale_s"] - r_ttc) <= 1e-9
        assert bool(row["warning"]) is bool(r_warn)


def test_fcw_scale_requires_fusion_hook(tmp_path, capsys):
    imgs = tmp_path / "seq"
    imgs.mkdir()
    # no real decode needed — fails at startup before backends
    rc = PP._run_cli(
        [
            "--images",
            str(imgs),
            "--out-dir",
            str(tmp_path / "out"),
            "--det-result",
            str(tmp_path / "d.json"),
            "--fcw-scale",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "--fcw-scale" in err and "fusion-hook" in err.lower()


def _unknown_risk(tid, range_m):
    return _risk(tid, range_m, relation="UNKNOWN", in_path=None)


def test_lead_corridor_fallback_picks_nearest_ego_bin():
    rows = [
        _unknown_risk("near_ego", 15.0),
        _unknown_risk("far_ego", 40.0),
        _unknown_risk("adj", 10.0),
        _unknown_risk("watch", 8.0),
    ]
    bins = {
        "near_ego": "ego",
        "far_ego": "ego",
        "adj": "adj_left",
        "watch": "watch",
    }
    ld = lead(rows, bins)
    assert ld is not None
    assert str(ld["track_id"]) == "near_ego"


def test_lead_corridor_ignores_known_relation_even_if_ego_bin():
    rows = [
        _risk("other", 12.0, relation="OTHER_LANE", in_path=None),
        _unknown_risk("ego_unknown", 30.0),
    ]
    bins = {"other": "ego", "ego_unknown": "ego"}
    ld = lead(rows, bins)
    assert ld is not None
    assert str(ld["track_id"]) == "ego_unknown"


def test_lead_source_lane_ignores_bins():
    rows = [_unknown_risk("ego_unknown", 15.0)]
    bins = {"ego_unknown": "ego"}
    assert lead(rows, None) is None
    fcw_lane = FcwScale(lead_source="lane")
    row = fcw_lane.update("f0", 0, _track("ego_unknown", 40.0), rows, corridor_bins=bins)
    assert row["lead_track_id"] is None
    assert row["lead_source_used"] is None
    assert row["rule"]["lead_source"] == "lane"

    fcw_both = FcwScale(lead_source="lane+corridor")
    row2 = fcw_both.update("f0", 0, _track("ego_unknown", 40.0), rows, corridor_bins=bins)
    assert row2["lead_track_id"] == "ego_unknown"
    assert row2["lead_source_used"] == "corridor"
    assert row2["rule"]["lead_source"] == "lane+corridor"


def test_fcw_lead_source_corridor_requires_corridor_on(tmp_path, capsys):
    imgs = tmp_path / "seq"
    imgs.mkdir()
    rc = PP._run_cli(
        [
            "--images",
            str(imgs),
            "--out-dir",
            str(tmp_path / "out"),
            "--det-result",
            str(tmp_path / "d.json"),
            "--fcw-scale",
            "--fusion-hook",
            "dummy:hook",
            "--fcw-lead-source",
            "lane+corridor",
            "--corridor",
            "off",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "lane+corridor" in err and "corridor" in err.lower()


def _assignment(tid, *, bin_name="ego", overlap_ego=1.0, lateral_m=0.0):
    return {
        "track_id": tid,
        "bin": bin_name,
        "overlap_ego": overlap_ego,
        "lateral_offset_from_center_m": lateral_m,
    }


def test_lead_source_corridor_strict_rejects_low_overlap_or_far_lateral():
    rows = [_unknown_risk("t1", 15.0)]
    fcw = FcwScale(lead_source="lane+corridor-strict")

    low_overlap = {"t1": _assignment("t1", overlap_ego=0.3, lateral_m=0.5)}
    row = fcw.update("f0", 0, _track("t1", 40.0), rows, corridor_assignments=low_overlap)
    assert row["lead_track_id"] is None
    assert row["rule"]["lead_source"] == "lane+corridor-strict"

    far_lat = {"t1": _assignment("t1", overlap_ego=0.6, lateral_m=1.4)}
    row2 = fcw.update("f1", 0, _track("t1", 40.0), rows, corridor_assignments=far_lat)
    assert row2["lead_track_id"] is None


def test_lead_source_corridor_strict_accepts_overlap_and_lateral():
    rows = [_unknown_risk("t1", 15.0)]
    assignments = {"t1": _assignment("t1", overlap_ego=0.6, lateral_m=0.5)}
    fcw = FcwScale(lead_source="lane+corridor-strict")
    row = fcw.update("f0", 0, _track("t1", 40.0), rows, corridor_assignments=assignments)
    assert row["lead_track_id"] == "t1"
    assert row["lead_source_used"] == "corridor"
    assert row["rule"]["lead_source"] == "lane+corridor-strict"


def test_lead_source_corridor_strict_never_overrides_known_relation():
    rows = [
        _risk("other", 12.0, relation="OTHER_LANE", in_path=None),
        _unknown_risk("ego_unknown", 30.0),
    ]
    assignments = {
        "other": _assignment("other", overlap_ego=0.9, lateral_m=0.1),
        "ego_unknown": _assignment("ego_unknown", overlap_ego=0.6, lateral_m=0.5),
    }
    fcw = FcwScale(lead_source="lane+corridor-strict")
    row = fcw.update("f0", 0, _track("ego_unknown", 40.0), rows, corridor_assignments=assignments)
    assert row["lead_track_id"] == "ego_unknown"
    assert row["lead_source_used"] == "corridor"


def test_lead_source_lane_plus_corridor_unchanged_with_bins():
    """lane+corridor still accepts bin-ego via corridor_bins (no strict filters)."""
    rows = [_unknown_risk("ego_unknown", 15.0)]
    bins = {"ego_unknown": "ego"}
    # Low overlap / far lateral would fail strict, but lane+corridor ignores those fields.
    assignments = {
        "ego_unknown": _assignment("ego_unknown", overlap_ego=0.3, lateral_m=1.4),
    }
    fcw = FcwScale(lead_source="lane+corridor")
    row_bins = fcw.update("f0", 0, _track("ego_unknown", 40.0), rows, corridor_bins=bins)
    assert row_bins["lead_track_id"] == "ego_unknown"
    assert row_bins["lead_source_used"] == "corridor"

    row_asg = fcw.update(
        "f1", 0, _track("ego_unknown", 40.0), rows, corridor_assignments=assignments
    )
    assert row_asg["lead_track_id"] == "ego_unknown"
    assert row_asg["lead_source_used"] == "corridor"


def test_fcw_lead_source_strict_requires_corridor_on(tmp_path, capsys):
    imgs = tmp_path / "seq"
    imgs.mkdir()
    rc = PP._run_cli(
        [
            "--images",
            str(imgs),
            "--out-dir",
            str(tmp_path / "out"),
            "--det-result",
            str(tmp_path / "d.json"),
            "--fcw-scale",
            "--fusion-hook",
            "dummy:hook",
            "--fcw-lead-source",
            "lane+corridor-strict",
            "--corridor",
            "off",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "lane+corridor-strict" in err and "corridor" in err.lower()
