"""Tests of scripts/phone/box_flicker.py (B1 track breaks / box jitter, B2 lead switches, Python mirror of BoxSmoother.kt):
hand-made sequences, a synthetic run on disk, the B1 gate and the CLI. numpy only; synthetic data in tmp_path."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import box_flicker as bf  # noqa: E402

DT = 1.0 / 14.0


def _box(tid=1, cx=300.0, cy=300.0, w=80.0, h=60.0):
    return (tid, cx, cy, w, h)


# ---------------------------------------------------------------- mirror of BoxSmoother.kt (same cases as BoxSmootherTest.kt)


def test_constants_are_the_registered_values():
    assert (bf.MIN_CUTOFF_HZ, bf.BETA, bf.D_CUTOFF_HZ) == (1.0, 0.007, 1.0)
    assert bf.MAX_MISSED_FRAMES == 3 and bf.MISSED_ALPHA == 0.5


def test_constant_box_stays_constant():
    s = bf.BoxSmootherMirror()
    for k in range(100):
        out = s.update([_box()], k * DT)
        assert len(out) == 1 and out[0].alpha == 1.0 and out[0].missed == 0
        assert (out[0].cx, out[0].cy, out[0].w, out[0].h) == pytest.approx((300.0, 300.0, 80.0, 60.0), abs=1e-9)


def test_step_first_frame_hand_value_and_convergence():
    s = bf.BoxSmootherMirror()
    for k in range(20):
        s.update([_box(cx=300.0)], k * DT)
    seq = [s.update([_box(cx=400.0)], (20 + k) * DT)[0].cx for k in range(60)]
    # dx = 1400 px/s, dx_hat = 0.3098 x 1400 = 433.7, cutoff = 1 + 0.007 x 433.7 = 4.036 Hz, alpha = 0.6443 -> 300 + 64.43
    assert seq[0] == pytest.approx(364.43, abs=0.05)                     # the same number as BoxSmootherTest.kt
    assert all(b >= a for a, b in zip(seq, seq[1:])) and max(seq) <= 400.0 + 1e-9
    assert abs(seq[9] - 400.0) < 1.0 and abs(seq[-1] - 400.0) < 0.01


def test_missing_track_kept_three_frames_then_dropped():
    s = bf.BoxSmootherMirror()
    last = None
    for k in range(5):
        last = s.update([_box(tid=7, cx=300.0 + 4.0 * k)], k * DT)[0]
    for miss in (1, 2, 3):
        out = s.update([], (4 + miss) * DT)
        assert len(out) == 1 and out[0].tid == 7 and out[0].alpha == bf.MISSED_ALPHA and out[0].missed == miss
        assert (out[0].cx, out[0].cy, out[0].w, out[0].h) == (last.cx, last.cy, last.w, last.h)     # last smoothed box, not moved
    assert s.update([], 8 * DT) == [] and s.update([], 9 * DT) == []


def test_return_within_three_frames_continues_the_filter_and_after_the_drop_starts_fresh():
    a = bf.BoxSmootherMirror()
    for k in range(5):
        a.update([_box(tid=7, cx=300.0)], k * DT)
    a.update([], 5 * DT)
    a.update([], 6 * DT)
    back = a.update([_box(tid=7, cx=400.0)], 7 * DT)
    assert len(back) == 1 and back[0].alpha == 1.0 and back[0].missed == 0 and 301.0 < back[0].cx < 399.0
    b = bf.BoxSmootherMirror()
    for k in range(5):
        b.update([_box(tid=7, cx=300.0)], k * DT)
    for k in range(5, 9):
        b.update([], k * DT)
    assert b.update([_box(tid=7, cx=400.0)], 9 * DT)[0].cx == 400.0


def test_kept_boxes_follow_the_detected_ones_and_tracks_are_independent():
    s = bf.BoxSmootherMirror()
    for k in range(10):
        s.update([_box(1, 100.0), _box(2, 500.0)], k * DT)
    out = s.update([_box(2, 600.0)], 10 * DT)
    assert [o.tid for o in out] == [2, 1] and out[0].alpha == 1.0 and out[1].alpha == bf.MISSED_ALPHA
    assert 501.0 < out[0].cx < 599.0 and out[1].cx == pytest.approx(100.0)


def test_cutoff_follows_the_speed_and_fast_motion_lags_less_than_a_fixed_cutoff():
    still, fast = bf.OneEuroFilterMirror(), bf.OneEuroFilterMirror()
    for k in range(40):
        still.filter(100.0, k * DT)
        fast.filter(100.0 + 50.0 * k, k * DT)                            # 700 px/s
    assert still.last_cutoff == 1.0
    assert 4.0 < fast.last_cutoff <= 1.0 + 0.007 * 700.0 + 1e-9

    def lag(beta):
        f = bf.OneEuroFilterMirror(beta=beta)
        raw = out = 0.0
        for k in range(120):
            raw = 100.0 + 50.0 * k
            out = f.filter(raw, k * DT)
        return raw - out

    fixed, adaptive = lag(0.0), lag(bf.BETA)
    assert fixed > 100.0 and 0.0 < adaptive < 0.5 * fixed


def test_time_comes_from_the_frame_timestamps_and_a_repeated_one_changes_nothing():
    def first_step(spacing):
        f = bf.OneEuroFilterMirror()
        for k in range(5):
            f.filter(300.0, k * spacing)
        return f.filter(400.0, 5 * spacing)

    assert first_step(1.0) > first_step(DT) + 10.0
    f = bf.OneEuroFilterMirror()
    for k in range(5):
        f.filter(300.0, k * DT)
    a = f.filter(310.0, 5 * DT)
    assert f.filter(500.0, 5 * DT) == a and f.filter(500.0, 4 * DT) == a and not np.isnan(a)


# ---------------------------------------------------------------- scoring by hand


def _frames_dict(n, step=1.0):
    return [i * step for i in range(n)]


def test_score_window_gaps_short_tracks_jumps_and_censoring():
    n = 10
    drawn = [dict() for _ in range(n)]
    for i in range(n):
        if i != 4:
            cx = 100.0 if i <= 3 else {5: 100.0, 6: 110.0, 7: 210.0, 8: 220.0, 9: 230.0}[i]
            drawn[i][1] = (cx, 0.0, i != 7)                              # track 1: one gap (frame 4), frame 7 predicted
    drawn[3][2] = (50.0, 50.0, True)                                     # track 2: a single frame in the middle: short
    drawn[0][3], drawn[1][3] = (0.0, 0.0, True), (3.0, 4.0, True)        # track 3: starts at the window start: censored, jump 5
    drawn[8][4], drawn[9][4] = (0.0, 0.0, True), (0.0, 0.0, True)        # track 4: ends at the window end: censored
    r = bf.score_window(_frames_dict(n), drawn, [1, 1, None, 1, 2, 2, None, 3, 3, 3])
    assert r["tracks"] == 4 and r["track_gaps"] == 1 and r["track_short"] == 1 and r["track_breaks"] == 2
    assert r["span_s"] == 9.0 and r["minutes"] == pytest.approx(0.15)
    assert r["breaks_per_min"] == pytest.approx(2 / 0.15)
    assert r["jump_p90_px"] == pytest.approx(np.percentile([0, 0, 0, 10, 10, 5, 0], 90))              # predicted rows left out
    assert r["jump_p90_px_all_rows"] == pytest.approx(np.percentile([0, 0, 0, 10, 100, 10, 10, 5, 0], 90))
    assert (r["jump_pairs"], r["jump_pairs_all_rows"]) == (7, 9)
    assert r["lead_switches"] == 2 and r["lead_switches_per_min"] == pytest.approx(2 / 0.15)       # 1 -> 2 -> 3, the gaps do not count


def test_track_of_exactly_the_short_length_is_not_a_break_and_empty_input_is_safe():
    drawn = [{}, {1: (0.0, 0.0, True)}, {1: (0.0, 0.0, True)}, {}]
    assert bf.score_window([0.0, 1.0, 2.0, 3.0], drawn, [None] * 4)["track_short"] == 0          # life 1.0 s, not < 1 s
    e = bf.score_window([], [], [])
    assert e["frames"] == 0 and e["breaks_per_min"] is None and e["jump_p90_px"] is None and e["lead_switches"] == 0
    one = bf.score_window([5.0], [{1: (0.0, 0.0, True)}], [1])
    assert one["breaks_per_min"] is None and one["track_breaks"] == 0


# ---------------------------------------------------------------- a run on disk


def _write_run(run: Path, n_frames, step_s, rows, video=True, t0_ns=7_000_000_000):
    """rows = [(frame index, track_id, cx, cy, predicted, is_lead)] ; boxes are 40 x 40."""
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ns", "frame_id", "det_ms", "video_ms"])
        for i in range(n_frames):
            w.writerow([t0_ns + int(round(i * step_s * 1e9)), i + 1, 10.0, int(round(i * step_s * 1000)) if video else ""])
    with open(run / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("t_ns,frame_id,video_ms,track_id,cls,conf,x1,y1,x2,y2,range_m,v2m_m,ttc_s,level,is_lead,fuc_status,predicted".split(","))
        for i, tid, cx, cy, pred, lead in rows:
            w.writerow([t0_ns + int(round(i * step_s * 1e9)), i + 1, int(round(i * step_s * 1000)) if video else "", tid, "car", 0.9,
                        cx - 20, cy - 20, cx + 20, cy + 20, "", "", "", 0, lead, "", pred])
    return run


def _scenario_rows():
    rows = []
    for i in range(100):
        a_lead = 1 if (i < 30 or 41 <= i <= 49) else 0
        if i != 50:
            rows.append((i, 1, 100.0 + 5.0 * i, 200.0, 0, a_lead))                      # A: gap at frame 50, lead on 0..29 and 41..49
        if 10 <= i <= 14:
            rows.append((i, 2, 700.0, 200.0, 0, 0))                                     # B: 0.4 s long: short
        if i <= 8:
            rows.append((i, 3, 900.0, 200.0, 0, 0))                                     # C: cut by the window start
        if i >= 90:
            rows.append((i, 4, 50.0, 400.0, 0, 0))                                      # D: cut by the window end
        if 20 <= i <= 40:
            rows.append((i, 5, 400.0 + (30.0 if i >= 30 else 0.0), 300.0, 0, 1 if 30 <= i <= 40 else 0))   # E: one 30 px jump, lead 30..40
    return rows


def test_run_on_disk_breaks_jitter_and_lead_switches(tmp_path):
    run = _write_run(tmp_path / "run", 100, 0.1, _scenario_rows())
    frames, basis = bf.read_frames(run / "metrics.csv")
    assert basis == "video_ms" and len(frames) == 100 and frames[3]["t_s"] == pytest.approx(0.3)
    r = bf.analyze(frames, bf.read_tracks(run / "tracks.csv"), 0.0, 10.0)["raw"]
    assert r["tracks"] == 5 and r["track_gaps"] == 1 and r["track_short"] == 1 and r["track_breaks"] == 2
    assert r["breaks_per_min"] == pytest.approx(2 / (9.9 / 60.0))
    assert r["jump_pairs"] == 138 and r["jump_p90_px"] == pytest.approx(5.0)
    assert r["lead_switches"] == 2                                                      # A -> E at frame 30, E -> A at frame 41


def test_window_cuts_the_frames(tmp_path):
    rows = [(i, 1, 100.0, 100.0, 0, 0) for i in range(120)]
    run = _write_run(tmp_path / "run", 120, 1.0, rows)
    frames, _ = bf.read_frames(run / "metrics.csv")
    r = bf.analyze(frames, bf.read_tracks(run / "tracks.csv"), 0.5, 1.0)["raw"]       # 30 s .. 60 s inclusive
    assert r["frames"] == 31 and r["span_s"] == 30.0 and r["minutes"] == pytest.approx(0.5) and r["track_breaks"] == 0


def test_time_basis_falls_back_to_t_ns_when_video_ms_is_blank(tmp_path):
    run = _write_run(tmp_path / "run", 5, 0.5, [(i, 1, 100.0, 100.0, 0, 0) for i in range(5)], video=False)
    frames, basis = bf.read_frames(run / "metrics.csv")
    assert basis == "t_ns" and [f["t_s"] for f in frames] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])


# ---------------------------------------------------------------- smoothing on a run, B1 gate


def _jitter_rows(absent):
    rows = []
    for i in range(100):
        if i in absent:
            continue
        rows.append((i, 1, 300.0 + (3.0 if i % 2 == 0 else -3.0), 300.0, 0, 0))
    return rows


def test_smoothing_removes_jitter_and_a_short_miss_and_passes_the_gate(tmp_path):
    run = _write_run(tmp_path / "run", 100, 0.1, _jitter_rows({40, 41}))
    frames, _ = bf.read_frames(run / "metrics.csv")
    res = bf.analyze(frames, bf.read_tracks(run / "tracks.csv"), 0.0, 10.0, smooth=True)
    raw, sm, gate = res["raw"], res["smooth"], res["b1_gate"]
    assert raw["track_gaps"] == 1 and sm["track_gaps"] == 0                              # kept for up to 3 frames at half opacity
    assert raw["jump_p90_px"] == pytest.approx(6.0) and sm["jump_p90_px"] < 0.7 * raw["jump_p90_px"]
    assert sm["jump_p90_px_all_rows"] < raw["jump_p90_px_all_rows"]
    assert sm["lead_switches"] == raw["lead_switches"] == 0                              # B2 does not depend on the HUD boxes
    assert gate["breaks_not_worse"] is True and gate["lead_switches_not_worse"] is True
    assert gate["jitter_gain"] >= bf.JITTER_GAIN_MIN and gate["jitter_gain_ge_30pct"] is True and gate["pass"] is True


def test_a_miss_longer_than_three_frames_is_still_a_break_after_smoothing(tmp_path):
    run = _write_run(tmp_path / "run", 100, 0.1, _jitter_rows({40, 41, 42, 43, 44}))
    frames, _ = bf.read_frames(run / "metrics.csv")
    res = bf.analyze(frames, bf.read_tracks(run / "tracks.csv"), 0.0, 10.0, smooth=True)
    assert res["raw"]["track_gaps"] == 1 and res["smooth"]["track_gaps"] == 1             # drawn on 40..42, absent on 43 and 44
    assert res["b1_gate"]["breaks_not_worse"] is True


def test_gate_fails_when_breaks_get_worse_or_jitter_does_not_improve():
    raw = {"breaks_per_min": 5.0, "lead_switches_per_min": 1.0, "jump_p90_px": 10.0}
    ok = {"breaks_per_min": 5.0, "lead_switches_per_min": 1.0, "jump_p90_px": 7.0}
    assert bf.b1_gate(raw, ok)["pass"] is True                                           # exactly 30 % better and nothing worse
    assert bf.b1_gate(raw, {**ok, "jump_p90_px": 7.5})["pass"] is False                  # 25 %
    assert bf.b1_gate(raw, {**ok, "breaks_per_min": 5.1})["pass"] is False
    assert bf.b1_gate(raw, {**ok, "lead_switches_per_min": 1.5})["pass"] is False
    assert bf.b1_gate({**raw, "jump_p90_px": None}, ok)["pass"] is None                  # no jitter data: not decided


# ---------------------------------------------------------------- cli


def test_cli_writes_json_with_params_and_prints_one_summary_line(tmp_path, capsys):
    run = _write_run(tmp_path / "run", 100, 0.1, _jitter_rows({40, 41}))
    out = tmp_path / "o" / "flicker.json"
    assert bf.main(["--run", str(run), "--smooth", "--from-min", "0", "--to-min", "10", "--out", str(out)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    s = json.loads(lines[0])
    assert s["cmd"] == "box_flicker" and s["b1_gate_pass"] is True and s["out"] == str(out)
    d = json.loads(out.read_text(encoding="utf-8"))
    assert {"params", "raw", "smooth", "b1_gate"} <= set(d)
    p = d["params"]
    assert p["window_min"] == [0.0, 10.0] and p["smooth"] is True and p["time_basis"] == "video_ms" and p["frames_total"] == 100
    assert p["box_smoother"] == {"min_cutoff_hz": 1.0, "beta": 0.007, "d_cutoff_hz": 1.0, "max_missed_frames": 3, "missed_alpha": 0.5}
    assert out.read_text(encoding="utf-8").startswith('{\n "params"')                  # indent 1


def test_cli_without_smooth_has_only_raw_and_missing_files_fail(tmp_path, capsys):
    run = _write_run(tmp_path / "run", 20, 0.1, _jitter_rows(set()))
    out = tmp_path / "flicker.json"
    assert bf.main(["--run", str(run), "--from-min", "0", "--to-min", "10", "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert "raw" in d and "smooth" not in d and "b1_gate" not in d
    capsys.readouterr()
    (run / "metrics.csv").unlink()
    with pytest.raises(SystemExit):
        bf.main(["--run", str(run), "--out", str(out)])
    with pytest.raises(SystemExit):
        bf.main(["--out", str(out)])
