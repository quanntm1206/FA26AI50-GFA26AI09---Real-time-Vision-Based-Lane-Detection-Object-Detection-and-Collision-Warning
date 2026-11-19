"""Tests of scripts/phone/lead_debounce_replay.py (amendment 4c, S1): the Python mirror of LeadDebounce.kt on hand-made sequences (the
cases of LeadDebounceTest.kt), B2 before / after, warn_delay, the offline gate, a synthetic run on disk and the CLI. Amendment 5 (S1c, EV):
the mirrors of TtcEstimator.kt (3 hand cases) and TtcGate.kt, the per-track history, the gated replay (FW) and the warning rows of
events.csv. numpy only; synthetic data in tmp_path."""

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



# ---------------------------------------------------------------- amendment 5 (S1c): TtcEstimator.kt / TtcGate.kt mirrors

S = 10**9


def test_ttc_estimate_three_hand_cases():
    # 1. closing 10 m/s over the whole history: the oldest sample (t <= now - 0.5 s) is the first one -> 40 / 10 = 4.0 s
    assert ldr.ttc_estimate([(0, 50.0), (S // 2, 45.0), (S, 40.0)], S) == pytest.approx(4.0)
    # 2. the first sample of the list is taken even when it is far older than 0.5 s (Kotlin firstOrNull): dt 2 s, closing 5 m/s -> 30 / 5 = 6.0 s
    assert ldr.ttc_estimate([(0, 40.0), (S, 39.0), (2 * S, 30.0)], 2 * S) == pytest.approx(6.0)
    # 3. no sample old enough: the first one is the base, dt = 0.4 s >= 0.25, closing 2.5 m/s -> 19 / 2.5 = 7.6 s
    assert ldr.ttc_estimate([(2 * S, 20.0), (2 * S + 4 * S // 10, 19.0)], 2 * S + 4 * S // 10) == pytest.approx(7.6)


def test_ttc_estimate_null_cases():
    assert ldr.ttc_estimate([], S) is None
    assert ldr.ttc_estimate([(0, 30.0)], S) is None                                  # < 2 samples
    assert ldr.ttc_estimate([(0, 30.0), (S // 5, 29.0)], S // 5) is None             # dt 0.2 s < 0.25 s
    assert ldr.ttc_estimate([(0, 20.0), (S, 25.0)], S) is None                       # opening
    assert ldr.ttc_estimate([(0, 20.0), (S, 20.0)], S) is None                       # not closing
    assert ldr.ttc_estimate([(0, 5.0), (S, 0.0)], S) == 0.0                          # range 0: clamped at 0


def test_ttc_gate_history_under_one_second_is_null():
    assert ldr.ttc_gate([(0, 30.0), (int(0.9 * S), 20.0)]) is False
    assert ldr.ttc_gate([(0, 30.0), (S - 1, 20.0)]) is False
    assert ldr.ttc_gate([(0, 30.0), (S, 20.0)]) is True                              # exactly 1.0 s
    assert ldr.ttc_gate([(0, 30.0)]) is False and ldr.ttc_gate([]) is False


def test_ttc_gate_range_over_sixty_metres_is_null():
    assert ldr.ttc_gate([(0, 70.0), (2 * S, 60.1)]) is False
    assert ldr.ttc_gate([(0, 70.0), (2 * S, 60.0)]) is True                          # the last range counts, 60 m passes
    assert ldr.ttc_gate([(0, 40.0), (2 * S, 70.0)]) is False                         # opening to 70 m
    assert ldr.GATE_MIN_HISTORY_S == 1.0 and ldr.GATE_MAX_RANGE_M == 60.0 and ldr.LEAD_RECENT_FRAMES == 3


def test_mixed_lead_history_is_cleared_when_the_lead_changes():
    g = ldr.LeadRangeHistoryMirror(gate=True)
    for t, r in ((0, 50.0), (S // 2, 45.0), (S, 40.0)):
        g.update(1, t, r)
    assert g.ttc(S) == pytest.approx(4.0)
    g.update(2, S + S // 10, 30.0)                                                   # a new lead track: history of lead 1 dropped
    assert g.hist == [(S + S // 10, 30.0)] and g.ttc(S + S // 10) is None
    g.update(None, S + S // 5, None)                                                 # null counts as a different id
    g.update(2, S + 3 * S // 10, 29.0)
    assert g.hist == [(S + 3 * S // 10, 29.0)]
    # gate off: the old behaviour, two tracks in one history -> a TTC from the mixed ranges
    m = ldr.LeadRangeHistoryMirror(gate=False)
    for lead, t, r in ((1, 0, 50.0), (1, S // 2, 45.0), (1, S, 40.0), (2, S + S // 10, 30.0)):
        m.update(lead, t, r)
    assert m.ttc(S + S // 10) == pytest.approx(30.0 / (20.0 / 1.1))


def test_track_histories_use_real_rows_and_drop_absent_tracks():
    h = ldr.TrackRangeHistories()
    h.update(0, [(7, 50.0, 0), (8, 20.0, 1), (9, None, 0)])                          # predicted and range-less rows add no sample
    assert h.h == {7: [(0, 50.0)]}
    h.update(S, [(7, 48.0, 0), (8, 19.0, 1)])
    assert h.ttc(7, S, gate=True) == pytest.approx(24.0) and h.ttc(8, S, gate=True) is None and h.ttc(99, S, gate=False) is None
    assert 9 not in h.h and 8 not in h.h
    h.update(S + S // 10, [])                                                        # absent from a frame: history dropped
    h.update(S + S // 5, [(7, 47.0, 0)])
    assert h.h == {7: [(S + S // 5, 47.0)]} and h.ttc(7, S + S // 5, gate=True) is None
    for k in range(200):
        h.update(2 * S + k, [(7, 40.0, 0)])
    assert len(h.h[7]) == ldr.HIST_CAP


def _approach(n, dt=0.1):
    frames = [{"frame_id": k, "t_s": k * dt} for k in range(n)]
    return frames, [10**12 + int(round(k * dt * 1e9)) for k in range(n)]


def _row(lead, rows):
    return {"lead": lead, "ttc": None, "present": {r[0] for r in rows}, "rows": rows}


def test_far_new_track_warns_ungated_and_not_gated():
    # a new lead track at 100 m closing at 36 m/s (noisy ranges): the ungated TTC is in the warning band from the 4th frame at 89 m
    # (the F16_r1 track 1352 case); gated, it stays null until the history spans 1 s and the range is <= 60 m (frame 12, 56.8 m)
    n = 20
    frames, tns = _approach(n)
    tracks = {k: _row(5, [(5, 100.0 - 3.6 * k, 0)]) for k in range(n)}
    r = ldr.analyze(frames, tns, tracks, [], from_min=0, to_min=1, with_ttc_gate=True)
    g, u = r["ttc_gate"]["gated"], r["ttc_gate"]["ungated"]
    assert [e["frame_id"] for e in u["events"]] == [3] and u["fw"] == 1 and r["ttc_gate"]["fw_ungated"] == 1
    assert u["events"][0]["range_m"] == pytest.approx(89.2) and u["events"][0]["far"] is True
    assert [e["frame_id"] for e in g["events"]] == [12] and g["fw"] == 0 and r["ttc_gate"]["fw_gated"] == 0
    assert g["events"][0]["range_m"] == pytest.approx(56.8) and g["events"][0]["ttc_s"] == pytest.approx(56.8 / 36.0)
    assert g["events"][0]["track"] == 5 and g["warning_onsets"] == 1 and u["warning_onsets"] == 1
    assert "ttc_gate" not in ldr.analyze(frames, tns, tracks, [], from_min=0, to_min=1)


def test_replay_window_and_onsets_before_the_window_are_not_listed():
    n = 20
    frames, tns = _approach(n)
    tracks = {k: _row(5, [(5, 100.0 - 3.6 * k, 0)]) for k in range(n)}
    lo_res = ldr.replay_ttc(frames, tns, tracks, 5, n, False)
    assert lo_res["onsets"] == []                                                    # the onset (frame 3) is before lo; the band stays on
    assert ldr.replay_ttc(frames, tns, tracks, 0, 3, False)["onsets"] == []
    assert [o["frame_id"] for o in ldr.replay_ttc(frames, tns, tracks, 0, n, False)["onsets"]] == [3]


def test_debounced_lead_that_is_not_a_recent_selector_lead_has_no_ttc():
    # track 1 closes at 15 m/s from 40 m; it is the selector lead on frames 0-14, there is no selector lead on 15-17, it is back on 18-19
    n = 20
    frames, tns = _approach(n)
    tracks = {k: _row(1 if (k < 15 or k >= 18) else None, [(1, 40.0 - 1.5 * k, 0)]) for k in range(n)}
    r = ldr.replay_ttc(frames, tns, tracks, 0, n, True)
    assert [o["frame_id"] for o in r["onsets"]] == [10, 18]       # gate opens at 1 s; out of the last 3 selector leads on frames 17-... -> null; back on 18
    assert r["debounced"] == [1] * n                              # a null candidate never replaces the lead
    u = ldr.replay_ttc(frames, tns, tracks, 0, n, False)
    assert [o["frame_id"] for o in u["onsets"]] == [3]            # no gate: in the band from the 4th frame and never out of it


def test_gated_candidate_ttc_does_not_bypass_the_debounce():
    # lead 1 steady at 30 m; from frame 15 the selector's lead is track 2, new at 100 m and closing 60 m/s (6 m per frame). Ungated, its TTC is
    # < 2.0 s from its 4th frame (82 m / 60 m/s = 1.37 s, frame 18) and the lead switches at once; gated (range > 60 m, history < 1 s) the
    # candidate has no TTC, so the 5 consecutive frame rule applies (frame 19)
    n = 40
    frames, tns = _approach(n)
    tracks = {}
    for k in range(n):
        rows = [(1, 30.0, 0)] + ([(2, 100.0 - 6.0 * (k - 15), 0)] if k >= 15 else [])
        tracks[k] = _row(1 if k < 15 else 2, rows)
    gated = ldr.replay_ttc(frames, tns, tracks, 0, n, True)["debounced"]
    ungated = ldr.replay_ttc(frames, tns, tracks, 0, n, False)["debounced"]
    assert gated[17] == 1 and gated[18] == 1 and gated[19] == 2
    assert ungated[17] == 1 and ungated[18] == 2


# ---------------------------------------------------------------- amendment 5 (EV): warning rows of events.csv


def test_event_level_of_warning_rows():
    assert ldr.parse_detail("level=2;track=7;ttc=1.250;range=10.13") == {"level": "2", "track": "7", "ttc": "1.250", "range": "10.13"}
    assert ldr.parse_detail("level=1;track=;ttc=;range=") == {"level": "1", "track": "", "ttc": "", "range": ""}
    assert ldr.parse_detail("") == {}
    assert ldr.event_level({"t_ns": "1", "kind": "warning", "detail": "level=2;track=7;ttc=1.2;range=9"}) == 2
    assert ldr.event_level({"t_ns": "1", "kind": "warning", "detail": "level=1;track=;ttc=;range="}) == 1
    assert ldr.event_level({"t_ns": "1", "kind": "warning", "detail": "track=7"}) is None
    assert ldr.event_level({"t_ns": "1", "kind": "warning_end", "detail": "level=0;track=7;ttc=;range="}) is None


def test_read_warnings_prefers_warning_rows_over_state_rows(tmp_path):
    ev = tmp_path / "events.csv"
    ev.write_text("t_ns,kind,detail\n"
                  "10,state,TOO_CLOSE\n"
                  "20,warning,level=1;track=7;ttc=2.500;range=18.00\n"
                  "30,warning_end,level=0;track=7;ttc=;range=19.00\n"
                  "40,state,UNCERTAIN\n"
                  "50,warning,level=2;track=8;ttc=1.000;range=9.00\n", encoding="utf-8")
    w = ldr.read_warnings(ev)
    assert [(x["t_ns"], x["level"], x["kind"]) for x in w] == [(20, 1, "warning"), (50, 2, "warning")]
    assert [x["t_ns"] for x in ldr.read_warnings(ev, min_level=2)] == [50]
    # without warning rows: the state rows as before
    old = tmp_path / "old.csv"
    old.write_text("t_ns,kind,detail\n10,state,TOO_CLOSE\n40,state,UNCERTAIN\n45,state,SAFE\n", encoding="utf-8")
    assert [(x["t_ns"], x["level"]) for x in ldr.read_warnings(old)] == [(10, 2), (40, 1)]


def test_cli_uses_warning_rows_when_present(tmp_path, capsys):
    _write_run(tmp_path / "run")
    ev = tmp_path / "run" / "events.csv"
    ev.write_text("t_ns,kind,detail\n" + "".join(f"{T0 + k * DT_MS * 10**6},{kind},{d}\n" for k, kind, d in [
        (0, "state", "SAFE"), (51, "warning", "level=2;track=2;ttc=1.0;range=9.0"), (60, "warning_end", "level=0;track=2;ttc=;range="),
        (120, "warning", "level=1;track=1;ttc=2.5;range=18.0"), (125, "state", "TOO_CLOSE")]), encoding="utf-8")
    out = tmp_path / "o.json"
    assert ldr.main(["--run", str(tmp_path / "run"), "--out", str(out), "--from-min", "0", "--to-min", "1"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["params"]["warning_rows"] == 2 and res["params"]["warning_row_kind"] == "warning"
    assert res["warn_delay"]["warning_events_scored"] == 2 and res["warn_delay"]["lost_events"] == 1


def test_cli_with_ttc_gate_on_a_synthetic_run(tmp_path, capsys):
    # the run of test_cli_on_a_synthetic_run: ranges are constant (no closing, no TTC) -> no onsets, the debounce result is the same
    _write_run(tmp_path / "run")
    out = tmp_path / "o" / "ldg.json"
    assert ldr.main(["--run", str(tmp_path / "run"), "--out", str(out), "--from-min", "0", "--to-min", "1", "--ttc-gate"]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["ttc_gate"] is True and line["onsets_gated"] == 0 and line["fw_gated"] == 0 and line["onsets_ungated"] == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["params"]["ttc_gate"] == {"min_history_s": 1.0, "max_range_m": 60.0, "lead_recent_frames": 3, "warn_band_s": 2.7,
                                         "history_cap": 120}
    assert res["b2"]["before"]["lead_switches"] == 3 and res["b2"]["after"]["lead_switches"] == 1
    assert res["ttc_gate"]["gated"] == {"warning_onsets": 0, "fw": 0, "events": []}
    plain = tmp_path / "o" / "ld.json"
    ldr.main(["--run", str(tmp_path / "run"), "--out", str(plain), "--from-min", "0", "--to-min", "1"])
    assert json.loads(plain.read_text(encoding="utf-8"))["params"]["ttc_gate"] is None
    assert "ttc_gate" not in json.loads(plain.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- amendment_5c (S1d): ttc_gate on40 = 40 m + closing-speed bound


def test_s1d_constants_and_modes():
    assert (ldr.GATE_MAX_RANGE_M_S1D, ldr.MAX_CLOSING_MPS, ldr.GATE_MAX_RANGE_M) == (40.0, 25.0, 60.0)
    assert ldr.GATE_MODES == ("on", "on40")
    assert ldr.gate_max_range_m("on") == 60.0 and ldr.gate_max_range_m("on40") == 40.0
    with pytest.raises(ValueError):
        ldr.gate_max_range_m("off")


def test_ttc_gate_on40_range_over_forty_metres_is_null():
    far = [(0, 55.0), (2 * S, 45.0)]
    assert ldr.ttc_gate(far, "on40") is False and ldr.ttc_gate(far, "on") is True and ldr.ttc_gate(far) is True
    assert ldr.ttc_gate([(0, 55.0), (2 * S, 40.0)], "on40") is True                  # 40 m passes
    assert ldr.ttc_gate([(0, 55.0), (2 * S, 40.1)], "on40") is False
    assert ldr.ttc_gate([(0, 30.0), (S - 1, 20.0)], "on40") is False                 # the 1 s history rule is kept
    assert ldr.ttc_gate([], "on40") is False
    with pytest.raises(ValueError):
        ldr.ttc_gate(far, "off")


def _closing_hist(closing_mps, last_range_m=30.0):
    """11 samples over 1 s (100 ms steps) ending at last_range_m, closing at closing_mps: TtcEstimator value = last_range_m / closing_mps."""
    return [(k * S // 10, last_range_m + closing_mps * (10 - k) * 0.1) for k in range(11)]


def test_limit_closing_thirty_dropped_twenty_kept():
    h30, h20 = _closing_hist(30.0), _closing_hist(20.0)
    t30, t20 = ldr.ttc_estimate(h30, S), ldr.ttc_estimate(h20, S)
    assert t30 == pytest.approx(1.0) and t20 == pytest.approx(1.5)
    assert ldr.limit_closing(h30, t30, "on40") is None
    assert ldr.limit_closing(h20, t20, "on40") == t20
    assert ldr.limit_closing(h30, t30, "on") == t30                                  # S1c keeps it


def test_limit_closing_edges():
    h = [(0, 50.0), (S, 25.0)]
    assert ldr.limit_closing(h, 1.0, "on40") == 1.0                                  # exactly 25 m/s: not above the bound
    assert ldr.limit_closing(h, 0.99, "on40") is None
    assert ldr.limit_closing(h, None, "on40") is None
    assert ldr.limit_closing([], 2.0, "on40") == 2.0
    assert ldr.limit_closing(h, 0.0, "on40") is None                                 # ttc 0 at range 25 m: infinite closing speed
    assert ldr.limit_closing([(0, 1.0), (S, 0.0)], 0.0, "on40") == 0.0               # range 0: kept
    with pytest.raises(ValueError):
        ldr.limit_closing(h, 1.0, "bogus")


def test_track_histories_on40_range_and_closing():
    h = ldr.TrackRangeHistories()
    for k in range(11):                                                              # track 7: 30 m/s, 60 -> 30 m; track 8: 20 m/s, 50 -> 30 m
        h.update(k * S // 10, [(7, 60.0 - 3.0 * k, 0), (8, 50.0 - 2.0 * k, 0)])
    assert h.ttc(7, S, gate=True, mode="on") == pytest.approx(1.0)                  # S1c: kept
    assert h.ttc(7, S, gate=True, mode="on40") is None                              # S1d: 30 m/s
    assert h.ttc(8, S, gate=True, mode="on40") == pytest.approx(1.5)                # 20 m/s kept
    assert h.ttc(7, S, gate=False, mode="on40") == pytest.approx(1.0)               # no gate: the mode does nothing
    h2 = ldr.TrackRangeHistories()
    for k in range(11):                                                              # 45 m at the end: over the 40 m limit
        h2.update(k * S // 10, [(9, 55.0 - 1.0 * k, 0)])
    assert h2.ttc(9, S, gate=True, mode="on") is not None and h2.ttc(9, S, gate=True, mode="on40") is None


def test_lead_range_history_mirror_on40():
    g = ldr.LeadRangeHistoryMirror(gate=True, mode="on40")
    for k in range(11):
        g.update(1, k * S // 10, 60.0 - 3.0 * k)
    assert g.ttc(S) is None                                                          # 30 m/s dropped
    ok = ldr.LeadRangeHistoryMirror(gate=True, mode="on40")
    for k in range(11):
        ok.update(1, k * S // 10, 50.0 - 2.0 * k)
    assert ok.ttc(S) == pytest.approx(1.5)
    s1c = ldr.LeadRangeHistoryMirror(gate=True, mode="on")
    for k in range(11):
        s1c.update(1, k * S // 10, 60.0 - 3.0 * k)
    assert s1c.ttc(S) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ldr.LeadRangeHistoryMirror(mode="off")


def _oncoming(n=26):
    """One lead track 5 at 80 m closing at 30 m/s (3 m per 100 ms frame): oncoming traffic (the last frame is at 5 m)."""
    frames, tns = _approach(n)
    return frames, tns, {k: _row(5, [(5, 80.0 - 3.0 * k, 0)]) for k in range(n)}


def test_replay_on40_drops_the_oncoming_onsets_that_s1c_keeps():
    frames, tns, tracks = _oncoming()
    n = len(frames)
    s1c = ldr.replay_ttc(frames, tns, tracks, 0, n, True, "on")["onsets"]
    s1d = ldr.replay_ttc(frames, tns, tracks, 0, n, True, "on40")["onsets"]
    raw = ldr.replay_ttc(frames, tns, tracks, 0, n, False, "on40")["onsets"]
    # S1c: the gate opens at frame 10 (1 s history, 50 m <= 60 m) and the TTC 1.67 s warns on a target > 40 m
    assert [o["frame_id"] for o in s1c] == [10] and s1c[0]["range_m"] == pytest.approx(50.0) and s1c[0]["gt_40m"] is True
    assert s1c[0]["far"] is False
    # S1d: no TTC beyond 40 m, and from 40 m on the closing speed (30 m/s) is over the bound: no onset at all
    assert s1d == []
    assert [o["frame_id"] for o in raw] == [3] and raw[0]["gt_40m"] is True          # the ungated replay is not changed by the mode


def test_replay_on40_keeps_a_same_direction_lead_closing_at_twenty():
    n = 30
    frames, tns = _approach(n)
    tracks = {k: _row(5, [(5, 60.0 - 2.0 * k, 0)]) for k in range(n)}                # 20 m/s, 40 m after 1 s: TTC 2.0 s
    s1c = ldr.replay_ttc(frames, tns, tracks, 0, n, True, "on")["onsets"]
    s1d = ldr.replay_ttc(frames, tns, tracks, 0, n, True, "on40")["onsets"]
    assert [o["frame_id"] for o in s1c] == [o["frame_id"] for o in s1d] == [10]
    assert s1d[0]["range_m"] == pytest.approx(40.0) and s1d[0]["gt_40m"] is False and s1d[0]["ttc_s"] == pytest.approx(2.0)


def test_mark_false_onsets_matches_t_and_track_within_one_second():
    onsets = [{"t_s": 10.0, "track": 5}, {"t_s": 20.0, "track": 5}, {"t_s": 30.0, "track": 6}, {"t_s": 40.0, "track": 7}]
    labels = [{"t_s": 10.9, "track": 5}, {"t_s": 20.0, "track": 6}, {"t_s": 31.0, "track": 6}, {"t_s": 99.0, "track": 7}]
    r = ldr.mark_false_onsets(onsets, labels)
    assert [o["false_label"] for o in onsets] == [True, False, True, False]
    assert r == {"false_onsets": 2, "labels_total": 4, "labels_matched": 2, "labels_unmatched": 2}
    assert ldr.mark_false_onsets([], labels)["false_onsets"] == 0 and ldr.mark_false_onsets(onsets, [])["false_onsets"] == 0


def test_read_false_labels(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps({"false": [{"t_s": 612.3, "track": 1352}, {"t_s": 700, "track": "9"}]}), encoding="utf-8")
    assert ldr.read_false_labels(p) == [{"t_s": 612.3, "track": 1352}, {"t_s": 700.0, "track": 9}]
    for bad in ('{"nope": []}', '{"false": [{"t_s": 1}]}', "not json"):
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(SystemExit):
            ldr.read_false_labels(p)
    with pytest.raises(SystemExit):
        ldr.read_false_labels(tmp_path / "missing.json")


def test_analyze_on40_block_counts_gt_40m_and_false_labels():
    frames, tns, tracks = _oncoming()
    labels = [{"t_s": 0.5, "track": 5}, {"t_s": 5.0, "track": 5}]
    s1c = ldr.analyze(frames, tns, tracks, [], from_min=0, to_min=1, with_ttc_gate=True, ttc_gate_mode="on", false_labels=labels)["ttc_gate"]
    assert "mode" not in s1c and "onsets_gt_40m_gated" not in s1c
    assert s1c["gated"]["warning_onsets"] == 1 and s1c["false_onsets_gated"] == 1 and s1c["false_onsets_ungated"] == 1
    assert s1c["false_labels"] == {"total": 2, "tol_s": 1.0, "matched_gated": 1, "unmatched_gated": 1, "matched_ungated": 1,
                                   "unmatched_ungated": 1}
    assert s1c["gated"]["events"][0]["false_label"] is True
    s1d = ldr.analyze(frames, tns, tracks, [], from_min=0, to_min=1, with_ttc_gate=True, ttc_gate_mode="on40", false_labels=labels)["ttc_gate"]
    assert s1d["mode"] == "on40" and s1d["gated"]["warning_onsets"] == 0 and s1d["fw_gated"] == 0
    assert s1d["onsets_gt_40m_gated"] == 0 and s1d["onsets_gt_40m_ungated"] == 1
    assert s1d["false_onsets_gated"] == 0 and s1d["false_onsets_ungated"] == 1 and s1d["false_labels"]["unmatched_gated"] == 2
    no_labels = ldr.analyze(frames, tns, tracks, [], from_min=0, to_min=1, with_ttc_gate=True, ttc_gate_mode="on40")["ttc_gate"]
    assert "false_onsets_gated" not in no_labels and "false_labels" not in no_labels
    with pytest.raises(ValueError):
        ldr.analyze(frames, tns, tracks, [], from_min=0, to_min=1, with_ttc_gate=True, ttc_gate_mode="off")


def _write_oncoming_run(run: Path, n=26):
    run.mkdir(parents=True)
    (run / "metrics.csv").write_text("t_ns,frame_id,det_ms,video_ms\n" + "".join(
        f"{T0 + k * DT_MS * 10**6},{k + 1},10.0,{k * DT_MS}\n" for k in range(n)), encoding="utf-8")
    head = "t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted\n"
    (run / "tracks.csv").write_text(head + "".join(
        f"{T0 + k * DT_MS * 10**6},{k + 1},{k * DT_MS},5,car,0.9,0,0,10,10,{80.0 - 3.0 * k},,,0,1,,0\n" for k in range(n)), encoding="utf-8")
    (run / "events.csv").write_text("t_ns,kind,detail\n", encoding="utf-8")


def test_cli_ttc_gate_mode_defaults_to_on_and_rejects_unknown():
    p = ldr.build_parser()
    a = p.parse_args(["--run", "r", "--out", "o"])
    assert a.ttc_gate_mode == "on" and a.false_labels is None and a.ttc_gate is False
    assert p.parse_args(["--run", "r", "--out", "o", "--ttc-gate-mode", "on40"]).ttc_gate_mode == "on40"
    with pytest.raises(SystemExit):
        p.parse_args(["--run", "r", "--out", "o", "--ttc-gate-mode", "off"])


def test_cli_s1d_on_an_oncoming_run_with_false_labels(tmp_path, capsys):
    _write_oncoming_run(tmp_path / "run")
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"false": [{"t_s": 1.2, "track": 5}]}), encoding="utf-8")
    base = ["--run", str(tmp_path / "run"), "--from-min", "0", "--to-min", "1"]
    # default mode (on = S1c): the oncoming target warns
    out_on = tmp_path / "o" / "on.json"
    assert ldr.main(base + ["--ttc-gate", "--false-labels", str(labels), "--out", str(out_on)]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["onsets_gated"] == 1 and line["fw_gated"] == 0 and line["false_onsets_gated"] == 1 and "ttc_gate_mode" not in line
    res = json.loads(out_on.read_text(encoding="utf-8"))
    assert res["params"]["ttc_gate_mode"] == "on" and res["params"]["ttc_gate"]["max_range_m"] == 60.0
    assert "max_closing_mps" not in res["params"]["ttc_gate"]
    assert res["params"]["false_labels"] == {"file": str(labels), "count": 1, "tol_s": 1.0}
    # on40 (implies --ttc-gate)
    out40 = tmp_path / "o" / "on40.json"
    assert ldr.main(base + ["--ttc-gate-mode", "on40", "--false-labels", str(labels), "--out", str(out40)]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["ttc_gate"] is True and line["ttc_gate_mode"] == "on40"
    assert line["onsets_gated"] == 0 and line["onsets_gt_40m_gated"] == 0 and line["onsets_gt_40m_ungated"] == 1
    assert line["false_onsets_gated"] == 0 and line["false_onsets_ungated"] == 1
    res = json.loads(out40.read_text(encoding="utf-8"))
    assert res["params"]["ttc_gate"]["max_range_m"] == 40.0 and res["params"]["ttc_gate"]["max_closing_mps"] == 25.0
    assert res["params"]["ttc_gate_mode"] == "on40" and "amendment_5c" in res["params"]["protocol"]
    assert res["ttc_gate"]["mode"] == "on40" and out40.read_text(encoding="utf-8").startswith("{\n ")
    # no gate flags at all: no ttc_gate block, ttc_gate_mode None
    plain = tmp_path / "o" / "plain.json"
    ldr.main(base + ["--out", str(plain)])
    pr = json.loads(plain.read_text(encoding="utf-8"))
    assert "ttc_gate" not in pr and pr["params"]["ttc_gate"] is None and pr["params"]["ttc_gate_mode"] is None
