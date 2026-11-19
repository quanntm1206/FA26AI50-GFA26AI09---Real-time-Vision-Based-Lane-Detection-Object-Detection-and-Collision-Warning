"""Tests of scripts/phone/lead_debounce_replay.py (amendment 4c, S1): the Python mirror of LeadDebounce.kt on hand-made sequences (the
cases of LeadDebounceTest.kt), B2 before / after, warn_delay, the offline gate, a synthetic run on disk and the CLI. numpy only;
synthetic data in tmp_path."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import box_flicker as bf  # noqa: E402
import lead_debounce_replay as ldr  # noqa: E402

ALL = {1, 2, 3, 4}


def feed(d, cand, n, ttc=None, present=ALL):
    return [d.update(cand, ttc, present) for _ in range(n)]


def steady(d, tid, n=10):
    assert feed(d, tid, n) == [tid] * n


# ---------------------------------------------------------------- mirror of LeadDebounce.kt (same cases as LeadDebounceTest.kt)


def test_constants_are_the_registered_values():
    assert (ldr.CONFIRM_FRAMES, ldr.LOST_FRAMES, ldr.BYPASS_TTC_S) == (5, 3, 2.0)
    assert (ldr.B2_REDUCTION_MIN, ldr.P95_DELAY_MAX_MS) == (0.5, 200.0)


def test_steady_lead_stays_and_first_lead_is_taken_at_once():
    d = ldr.LeadDebounceMirror()
    assert d.update(7, None, {7}) == 7
    steady(ldr.LeadDebounceMirror(), 1, 50)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_flicker_of_one_to_four_frames_is_suppressed(k):
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert feed(d, 2, k) == [1] * k
    assert feed(d, 1, 10) == [1] * 10


def test_five_consecutive_frames_switch():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert feed(d, 2, 5) == [1, 1, 1, 1, 2]
    assert feed(d, 2, 2) == [2, 2]
    assert feed(d, 1, 2) == [2, 2]       # the switch holds against a short flicker back


def test_alternating_or_interrupted_candidates_never_confirm():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert [d.update(2 if k % 2 == 0 else 3, None, ALL) for k in range(20)] == [1] * 20
    feed(d, 2, 4)
    assert d.update(1, None, ALL) == 1
    assert feed(d, 2, 5) == [1, 1, 1, 1, 2]


def test_null_candidate_breaks_the_streak_and_keeps_the_lead():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    feed(d, 2, 4)
    assert d.update(None, None, ALL) == 1
    assert feed(d, 2, 5) == [1, 1, 1, 1, 2]
    assert feed(d, None, 30) == [2] * 30


def test_no_lead_and_null_candidates_give_none():
    assert feed(ldr.LeadDebounceMirror(), None, 5, present=set()) == [None] * 5


def test_missing_lead_switches_after_three_frames():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert feed(d, 2, 4, present={2, 3, 4}) == [1, 1, 2, 2]


def test_missing_lead_without_candidate_ends_the_lead():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert feed(d, None, 4, present={2, 3}) == [1, 1, None, None]
    assert d.update(3, None, ALL) == 3


def test_a_shorter_absence_resets_the_counter():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert feed(d, None, 2, present={2, 3}) == [1, 1]
    assert feed(d, None, 1) == [1]
    assert feed(d, None, 2, present={2, 3}) == [1, 1]


def test_low_ttc_candidate_switches_at_once():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert d.update(2, 1.99, ALL) == 2


def test_ttc_at_threshold_unknown_or_of_the_current_lead_does_not_bypass():
    d = ldr.LeadDebounceMirror()
    steady(d, 1)
    assert d.update(2, 2.0, ALL) == 1
    assert d.update(3, None, ALL) == 1
    assert d.update(4, float("nan"), ALL) == 1
    assert d.update(2, 7.5, ALL) == 1
    assert feed(d, 1, 5, ttc=0.5) == [1] * 5


def test_custom_parameters_and_reset():
    d = ldr.LeadDebounceMirror(confirm_frames=2, lost_frames=1, bypass_ttc_s=1.0)
    steady(d, 1, 3)
    assert feed(d, 2, 2) == [1, 2]
    assert d.update(1, 1.5, ALL) == 2    # 1.5 >= 1.0: no bypass
    d.reset()
    assert d.current is None and d.update(3, None, ALL) == 3
    with pytest.raises(ValueError):
        ldr.LeadDebounceMirror(confirm_frames=0)
    with pytest.raises(ValueError):
        ldr.LeadDebounceMirror(lost_frames=0)


def test_debounce_sequence_on_a_hand_made_run():
    # 1 x10, flicker 2 x3, 1 x5, 3 x2 / 1 x1 / 3 x5 (confirms on its fifth), track 3 with ttc 1.5 on the first frame of a new lead 4
    cands = [1] * 10 + [2] * 3 + [1] * 5 + [3, 3, 1] + [3] * 5 + [4]
    ttcs = [None] * (len(cands) - 1) + [1.5]
    out = ldr.debounce_sequence(cands, ttcs, [ALL] * len(cands))
    assert out == [1] * 10 + [1] * 3 + [1] * 5 + [1, 1, 1] + [1, 1, 1, 1, 3] + [4]
    assert ldr.debounce_sequence([1, 2, 2], [None] * 3, [ALL] * 3, confirm_frames=2) == [1, 1, 2]


# ---------------------------------------------------------------- scoring


def test_lead_switches_is_the_b2_of_box_flicker():
    lead = [None, 1, 1, None, 2, 2, 1, None, None, 1, 3]
    t = [k * 0.5 for k in range(len(lead))]
    mine = ldr.lead_switches(lead, t)
    theirs = bf.score_window(t, [{} for _ in lead], lead)
    assert mine["lead_switches"] == theirs["lead_switches"] == 3
    assert mine["lead_switches_per_min"] == pytest.approx(theirs["lead_switches_per_min"])
    assert mine["minutes"] == pytest.approx(theirs["minutes"])
    assert ldr.lead_switches([1], [0.0])["lead_switches_per_min"] is None


def _frames(n, dt=0.1):
    return [{"frame_id": k, "t_s": k * dt} for k in range(n)], [10**12 + int(k * dt * 1e9) for k in range(n)]


def _tracks(lead_per_frame, ttc=None, present=ALL):
    return {k: {"lead": tid, "ttc": (ttc or {}).get(k), "present": set(present)} for k, tid in enumerate(lead_per_frame)}


def _warn(frame_tns, k, level=2):
    return {"t_ns": frame_tns[k], "level": level, "kind": "state", "detail": "TOO_CLOSE"}


def test_warn_delay_zero_delayed_bypassed_and_lost():
    # lead 1 for 20 frames, flicker 2 x3, 1 until 60, then 2 for good
    lead = [1] * 20 + [2] * 3 + [1] * 37 + [2] * 30
    frames, tns = _frames(len(lead))
    tracks = _tracks(lead, ttc={61: 1.0})      # frame 61 is the second frame of the permanent 2: candidate ttc 1.0 s -> bypass
    warns = [_warn(tns, 10), _warn(tns, 21), _warn(tns, 60)]
    r = ldr.analyze(frames, tns, tracks, warns, from_min=0, to_min=1)
    wd = r["warn_delay"]
    assert wd["warning_events_scored"] == 3
    assert [e["delay_ms"] for e in wd["events"]] == [pytest.approx(0.0), None, pytest.approx(100.0)]   # 60: switch at frame 61 (bypass)
    assert wd["delays_ms"] == [pytest.approx(0.0), pytest.approx(100.0)]
    assert wd["lost_events"] == 1 and wd["max_ms"] == pytest.approx(100.0)
    assert wd["p95_ms"] == pytest.approx(95.0)
    assert r["gates"]["offline"]["no_warning_event_lost"] is False and r["gates"]["offline"]["pass"] is False
    # B2: selector 1->2, 2->1, 1->2 = 3; debounced 1->2 = 1
    assert r["b2"]["before"]["lead_switches"] == 3 and r["b2"]["after"]["lead_switches"] == 1
    assert r["b2"]["reduction_rel"] == pytest.approx(1 - 1 / 3)


def test_warn_delay_of_a_confirmed_switch_is_four_frames():
    lead = [1] * 20 + [2] * 30
    frames, tns = _frames(len(lead))
    r = ldr.analyze(frames, tns, _tracks(lead), [_warn(tns, 20)], from_min=0, to_min=1)
    assert r["warn_delay"]["delays_ms"] == [pytest.approx(400.0)]
    g = r["gates"]["offline"]
    assert g["no_warning_event_lost"] and g["p95_warn_delay_ms"] == pytest.approx(400.0) and g["p95_le_200ms"] is False
    assert g["b2_reduced_ge_50pct"] is False and g["pass"] is False      # 1 switch before, 1 after


def test_warning_without_selector_lead_or_outside_the_window_is_not_scored():
    lead = [None] * 5 + [1] * 15
    frames, tns = _frames(len(lead))
    warns = [_warn(tns, 2), _warn(tns, 10)]
    r = ldr.analyze(frames, tns, _tracks(lead), warns, from_min=0, to_min=1)
    wd = r["warn_delay"]
    assert (wd["warning_events_in_window"], wd["warning_events_without_selector_lead"], wd["warning_events_scored"]) == (2, 1, 1)
    r2 = ldr.analyze(frames, tns, _tracks(lead), warns, from_min=0.5, to_min=1)
    assert r2["warn_delay"]["warning_events_in_window"] == 0 and r2["warn_delay"]["p95_ms"] is None
    assert r2["gates"]["offline"]["pass"] is None
    far = [{"t_ns": tns[-1] + 5 * 10**9, "level": 2, "kind": "state", "detail": "TOO_CLOSE"}]
    assert ldr.analyze(frames, tns, _tracks(lead), far, from_min=0, to_min=1)["warn_delay"]["warning_events_outside_frames"] == 1


def test_warn_delay_horizon():
    lead = [1] * 5 + [2] * 40
    frames, tns = _frames(len(lead))
    tr = _tracks(lead)
    # the same event with a 0.3 s horizon: the switch comes after 0.4 s -> lost
    r = ldr.analyze(frames, tns, tr, [_warn(tns, 5)], from_min=0, to_min=1, horizon_s=0.3)
    assert r["warn_delay"]["lost_events"] == 1
    r = ldr.analyze(frames, tns, tr, [_warn(tns, 5)], from_min=0, to_min=1)
    assert r["warn_delay"]["lost_events"] == 0


def test_gates_offline_values():
    ok = ldr.gates_offline(27.0, 10.0, [0.0, 100.0, 150.0], 0)
    assert ok["pass"] is True and ok["b2_reduction_rel"] == pytest.approx(1 - 10 / 27)
    assert ldr.gates_offline(27.0, 14.0, [0.0], 0)["b2_reduced_ge_50pct"] is False             # 48 %
    assert ldr.gates_offline(27.0, 13.5, [0.0], 0)["b2_reduced_ge_50pct"] is True              # exactly 50 %
    assert ldr.gates_offline(27.0, 10.0, [0.0, 300.0], 0)["p95_le_200ms"] is False
    assert ldr.gates_offline(27.0, 10.0, [0.0], 1)["pass"] is False
    assert ldr.gates_offline(0.0, 0.0, [0.0], 0)["pass"] is None


# ---------------------------------------------------------------- events.csv / run on disk


def test_event_level():
    assert ldr.event_level({"t_ns": "1", "kind": "state", "detail": "TOO_CLOSE"}) == 2
    assert ldr.event_level({"t_ns": "1", "kind": "state", "detail": "UNCERTAIN"}) == 1
    assert ldr.event_level({"t_ns": "1", "kind": "state", "detail": "SAFE"}) == 0
    assert ldr.event_level({"t_ns": "1", "kind": "lane_state", "detail": "NEAR_LEFT"}) is None
    assert ldr.event_level({"t_ns": "1", "kind": "x", "detail": "", "level": "2"}) == 2
    assert ldr.event_level({"t_ns": "1", "kind": "x", "detail": "", "level": "MODERATE"}) == 1
    assert ldr.event_level({"t_ns": "1", "kind": "x", "detail": "", "level": ""}) is None


T0 = 83_660_000_000_000
DT_MS = 100


def _write_run(run: Path):
    """200 frames of 100 ms: lead 1, flicker to 2 on frames 50-52, lead 1, lead 2 from frame 150. Tracks 1 and 2 on every frame; the
    rows of frames 10 and 11 are predicted."""
    run.mkdir(parents=True)
    lead = [1 if (k < 50 or 53 <= k < 150) else 2 for k in range(200)]
    (run / "metrics.csv").write_text("t_ns,frame_id,det_ms,video_ms\n" + "".join(
        f"{T0 + k * DT_MS * 10**6},{k + 1},10.0,{k * DT_MS}\n" for k in range(200)), encoding="utf-8")
    head = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n"
    rows = []
    for k in range(200):
        for tid in (1, 2):
            rows.append(f"{T0 + k * DT_MS * 10**6},{k + 1},{k * DT_MS},{tid},car,0.9,0,0,10,10,30.0,,,0,{int(lead[k] == tid)},,{int(k in (10, 11))}\n")
    (run / "tracks.csv").write_text(head + "".join(rows), encoding="utf-8")
    ev = [(0, "state", "SAFE"), (5, "lane_state", "NEAR_LEFT"), (51, "state", "TOO_CLOSE"), (120, "state", "TOO_CLOSE"),
          (150, "state", "TOO_CLOSE"), (190, "state", "SAFE")]
    (run / "events.csv").write_text("t_ns,kind,detail\n" + "".join(f"{T0 + k * DT_MS * 10**6},{kind},{d}\n" for k, kind, d in ev), encoding="utf-8")


def test_read_tracks_present_modes(tmp_path):
    _write_run(tmp_path / "run")
    all_rows = ldr.read_tracks(tmp_path / "run" / "tracks.csv")
    det_rows = ldr.read_tracks(tmp_path / "run" / "tracks.csv", "detected")
    assert all_rows[11]["present"] == {1, 2} and det_rows[11]["present"] == set() and det_rows[13]["present"] == {1, 2}
    assert all_rows[1]["lead"] == 1 and all_rows[151]["lead"] == 2 and all_rows[1]["ttc"] is None


def test_cli_on_a_synthetic_run(tmp_path, capsys):
    _write_run(tmp_path / "run")
    out = tmp_path / "o" / "ld.json"
    assert ldr.main(["--run", str(tmp_path / "run"), "--out", str(out), "--from-min", "0", "--to-min", "1"]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["cmd"] == "lead_debounce_replay" and line["lost"] == 1 and line["gate_pass"] is False
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["params"]["lead_debounce"] == {"confirm_frames": 5, "lost_frames": 3, "bypass_ttc_s": 2.0}
    assert res["params"]["window_min"] == [0.0, 1.0] and res["params"]["present"] == "all"
    assert res["b2"]["before"]["lead_switches"] == 3 and res["b2"]["after"]["lead_switches"] == 1
    assert res["b2"]["reduction_rel"] == pytest.approx(2 / 3)
    wd = res["warn_delay"]
    assert wd["warning_events_scored"] == 3 and wd["lost_events"] == 1
    assert wd["delays_ms"] == [pytest.approx(0.0), pytest.approx(400.0)]
    assert wd["max_ms"] == pytest.approx(400.0)
    assert [e["frame_id"] for e in wd["events"]] == [52, 121, 151] and [e["lead_track"] for e in wd["events"]] == [2, 1, 2]
    g = res["gates"]["offline"]
    assert g["b2_reduced_ge_50pct"] is True and g["no_warning_event_lost"] is False and g["p95_le_200ms"] is False and g["pass"] is False
    assert out.read_text(encoding="utf-8").startswith("{\n ")        # indent 1


def test_cli_missing_file_and_parameters(tmp_path):
    with pytest.raises(SystemExit):
        ldr.main(["--run", str(tmp_path / "nope"), "--out", str(tmp_path / "o.json")])
    _write_run(tmp_path / "run")
    out = tmp_path / "o.json"
    # confirm after 2 frames: the flicker of 3 frames now switches and switches back; the gate input changes
    ldr.main(["--run", str(tmp_path / "run"), "--out", str(out), "--from-min", "0", "--to-min", "1", "--confirm-frames", "2"])
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["b2"]["after"]["lead_switches"] == 3 and res["warn_delay"]["lost_events"] == 0
