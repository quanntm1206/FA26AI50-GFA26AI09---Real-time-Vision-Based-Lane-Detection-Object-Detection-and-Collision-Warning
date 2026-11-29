from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from adas_baselines.risk.safe_gap import LeadHold


def _rec(
    track_id: str,
    *,
    rng: float,
    lat: float | None = 0.0,
    relation: str = "SAME_LANE",
    stale: bool = False,
    ts: int = 0,
) -> dict:
    fused = {"stale": stale, "range_longitudinal_m": rng, "range_sigma_m": 0.3}
    if lat is not None:
        fused["range_lateral_m"] = lat
    return {
        "track_id": track_id,
        "timestamp_ns": ts,
        "lane_relation": {"relation": relation},
        "fused": fused,
    }


def test_hold_within_window():
    h = LeadHold(hold_s=2.0)
    t0 = 1_000_000_000
    selected = _rec("L1", rng=50.0, lat=0.1, ts=t0)
    lead, reasons = h.update(selected, [selected], t0)
    assert lead is selected and "LEAD_SELECTED" in reasons

    # selector finds nothing 1s later; track still present
    t1 = t0 + int(1.0 * 1e9)
    held_rec = _rec("L1", rng=49.0, lat=0.2, relation="UNKNOWN", ts=t1)
    lead, reasons = h.update(None, [held_rec], t1)
    assert lead is not None and lead["track_id"] == "L1"
    assert reasons == ["LEAD_HELD"]


def test_release_after_hold_s():
    h = LeadHold(hold_s=2.0)
    t0 = 1_000_000_000
    selected = _rec("L1", rng=50.0, lat=0.0, ts=t0)
    h.update(selected, [selected], t0)
    t_late = t0 + int(2.000_000_001 * 1e9)
    held_rec = _rec("L1", rng=50.0, lat=0.0, relation="UNKNOWN", ts=t_late)
    lead, reasons = h.update(None, [held_rec], t_late)
    assert lead is None
    assert reasons == ["LEAD_RELEASED_HOLD_EXPIRED"]


def test_release_on_adjacent():
    h = LeadHold(hold_s=2.0)
    t0 = 1_000_000_000
    selected = _rec("L1", rng=50.0, lat=0.0, ts=t0)
    h.update(selected, [selected], t0)
    t1 = t0 + int(0.5 * 1e9)
    adj = _rec("L1", rng=50.0, lat=0.0, relation="ADJACENT", ts=t1)
    lead, reasons = h.update(None, [adj], t1)
    assert lead is None
    assert reasons == ["LEAD_RELEASED_ADJACENT"]


def test_release_on_lateral_jump():
    h = LeadHold(hold_s=2.0, max_lateral_jump_m=1.5)
    t0 = 1_000_000_000
    selected = _rec("L1", rng=50.0, lat=0.0, ts=t0)
    h.update(selected, [selected], t0)
    t1 = t0 + int(0.5 * 1e9)
    jumped = _rec("L1", rng=50.0, lat=2.0, relation="UNKNOWN", ts=t1)
    lead, reasons = h.update(None, [jumped], t1)
    assert lead is None
    assert reasons == ["LEAD_RELEASED_LATERAL_JUMP"]


def test_release_on_range_jump():
    h = LeadHold(hold_s=2.0, max_range_jump_frac=0.3)
    t0 = 1_000_000_000
    selected = _rec("L1", rng=50.0, lat=0.0, ts=t0)
    h.update(selected, [selected], t0)
    t1 = t0 + int(0.5 * 1e9)
    jumped = _rec("L1", rng=70.0, lat=0.0, relation="UNKNOWN", ts=t1)  # 40% jump
    lead, reasons = h.update(None, [jumped], t1)
    assert lead is None
    assert reasons == ["LEAD_RELEASED_RANGE_JUMP"]


def test_reset_clears_hold():
    h = LeadHold(hold_s=2.0)
    t0 = 1_000_000_000
    selected = _rec("L1", rng=50.0, lat=0.0, ts=t0)
    h.update(selected, [selected], t0)
    h.reset()
    t1 = t0 + int(0.5 * 1e9)
    held_rec = _rec("L1", rng=50.0, lat=0.0, relation="UNKNOWN", ts=t1)
    lead, reasons = h.update(None, [held_rec], t1)
    assert lead is None
    assert reasons == []


def _load_carla_build():
    spec = importlib.util.spec_from_file_location(
        "carla_build_eval_input",
        Path(__file__).resolve().parents[2] / "scripts/risk/carla_build_eval_input.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_eval_flag_default_off_equivalence():
    """lead_hold_s=0 (default) matches pre-hold behaviour (no sticky lead)."""
    m = _load_carla_build()
    t0 = 1_000_000_000
    frames = [
        {
            "episode": "ep",
            "frame_id": "ep_000000",
            "t_s": 0.0,
            "gt_speed_mps": 10.0,
            "gt_gap_m": 50.0,
            "sim_gps_speed_mps_L0.5": 10.0,
            "sim_gps_sigma_mps": 0.1,
            "timestamp_ns": t0,
        },
        {
            "episode": "ep",
            "frame_id": "ep_000001",
            "t_s": 1.0,
            "gt_speed_mps": 10.0,
            "gt_gap_m": 49.0,
            "sim_gps_speed_mps_L0.5": 10.0,
            "sim_gps_sigma_mps": 0.1,
            "timestamp_ns": t0 + 1_000_000_000,
        },
    ]
    # Frame 0 has SAME_LANE lead; frame 1 only UNKNOWN so selector finds nothing.
    tracks = {
        "ep_000000": [_rec("L1", rng=50.0, lat=0.0, relation="SAME_LANE", ts=t0)],
        "ep_000001": [_rec("L1", rng=49.0, lat=0.0, relation="UNKNOWN", ts=t0 + 1_000_000_000)],
    }
    off = m.build_episodes(frames, tracks, {}, "same_lane", 0.5, lead_hold_s=0.0)
    default = m.build_episodes(frames, tracks, {}, "same_lane", 0.5)
    on = m.build_episodes(frames, tracks, {}, "same_lane", 0.5, lead_hold_s=2.0)

    assert off[0]["pred_range_m"] == pytest.approx(50.0)
    assert off[1]["pred_range_m"] is None
    assert default == off
    assert on[0]["pred_range_m"] == pytest.approx(50.0)
    assert on[1]["pred_range_m"] == pytest.approx(49.0)


def test_a73_lead_hold_flag_default_off(tmp_path: Path):
    spec = importlib.util.spec_from_file_location(
        "a73_safe_gap",
        Path(__file__).resolve().parents[2] / "scripts/risk/a73_safe_gap.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    gps = tmp_path / "gps.csv"
    gps.write_text(
        "video_ms,speed_mps,speed_acc_mps\n0,10,0.1\n1000,10,0.1\n",
        encoding="utf-8",
    )
    tracks = tmp_path / "tracks.jsonl"
    t0 = 1_000_000_000
    rows = [
        {**_rec("L1", rng=40.0, lat=0.0, relation="SAME_LANE", ts=t0), "frame_id": "f0"},
        {
            **_rec("L1", rng=39.0, lat=0.0, relation="UNKNOWN", ts=t0 + 1_000_000_000),
            "frame_id": "f1",
        },
    ]
    with tracks.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    frames = tmp_path / "frames.csv"
    frames.write_text(
        "frame_id,video_ms,timestamp_ns\n"
        f"f0,0,{t0}\n"
        f"f1,1000,{t0 + 1_000_000_000}\n",
        encoding="utf-8",
    )

    out0 = tmp_path / "out0"
    out_default = tmp_path / "out_default"
    mod.run(gps, tracks, frames, out0, lead_hold_s=0.0)
    mod.run(gps, tracks, frames, out_default)

    csv0 = (out0 / "safe_gap_frames.csv").read_text(encoding="utf-8")
    csvd = (out_default / "safe_gap_frames.csv").read_text(encoding="utf-8")
    assert csv0 == csvd
