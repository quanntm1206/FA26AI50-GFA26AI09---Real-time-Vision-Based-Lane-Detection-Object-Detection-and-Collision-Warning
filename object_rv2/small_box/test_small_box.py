import pytest

import fcw_gate_replay as G


@pytest.mark.parametrize("kmh,lo,hi", [(50, 43, 45), (60, 55, 57), (80, 85, 87)])
def test_required_range_matches_e2_table(kmh, lo, hi):
    assert lo < G.required_range_m(kmh) < hi


def test_speed_gate_at_60():
    assert 33 < G.h_min_for_speed(60) < 35


def test_height_is_converted_to_a73_pixels():
    assert G.h_equiv(10, 639) == pytest.approx(20)


def test_warning_runs_split():
    rows = [{"warning": w} for w in (False, True, True, False, True)]
    assert [len(r) for r in G.warning_runs(rows)] == [2, 1]


def test_warning_run_at_end_is_kept():
    assert [len(r) for r in G.warning_runs([{"warning": True}])] == [1]


def run(*hs):
    return [{"h": h, "timestamp_ns": i * 100_000_000} for i, h in enumerate(hs)]


def test_gate_delays_until_box_is_large_enough():
    out = G.gate_run(run(10, 12, 30), 25)
    assert (out["suppressed"], out["delay_frames"], out["h_at_onset"]) == (False, 2, 10)
    assert out["delay_s"] == pytest.approx(0.2)


def test_gate_suppresses_when_box_never_large_enough():
    assert G.gate_run(run(10, 12), 25)["suppressed"] is True


def test_unknown_height_never_suppresses():
    out = G.gate_run(run(None, 10), 25)
    assert (out["suppressed"], out["delay_frames"]) == (False, 0)


def test_class_norm_truck_is_farther_than_car_of_same_pixels():
    assert G.h_norm(64, 1278.0, "truck") == pytest.approx(30)
    assert G.h_norm(64, 1278.0, "car") == pytest.approx(64)
    assert G.h_norm(64, 1278.0, "unknown") == pytest.approx(64)
