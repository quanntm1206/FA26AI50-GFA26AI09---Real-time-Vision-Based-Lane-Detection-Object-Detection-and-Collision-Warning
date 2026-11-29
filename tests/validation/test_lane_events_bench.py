import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "lane_events_bench", Path(__file__).resolve().parents[2] / "scripts" / "validation" / "lane_events_bench.py")
B = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(B)


def _frames(states, marks):
    return [{"t_ms": i * 100, "state": s, "mark_left": m, "mark_right": ["solid", "single"]}
            for i, (s, m) in enumerate(zip(states, marks))]


def test_parity_rates_and_gates():
    pc = {"frames": _frames(["CENTERED"] * 10, [["broken", "single"]] * 10),
          "events": [{"kind": "LANE_CHANGE_LEFT", "t_ms": 300}, {"kind": "LANE_CHANGE_RIGHT", "t_ms": 900}]}
    phone = {"frames": _frames(["CENTERED"] * 9 + ["NEAR_LEFT"], [["broken", "single"]] * 9 + [None]),
             "events": [{"kind": "LANE_CHANGE_LEFT", "t_ms": 700}, {"kind": "LANE_CHANGE_RIGHT", "t_ms": 1500}],
             "latency_ms": [10.0, 20.0, 30.0]}
    r = B.parity(phone, pc)
    assert r["events_matched"] == 1 and r["event_rate"] == 0.5
    assert r["marking_rate"] == pytest.approx(19 / 20)
    assert r["state_rate"] == pytest.approx(0.9)
    assert r["gates"] == {"events": False, "marking": True, "state": False}
    assert r["G5"] is False


def test_parity_rejects_different_frame_lists():
    pc = {"frames": _frames(["CENTERED"], [None]), "events": []}
    phone = {"frames": [{"t_ms": 5, "state": "CENTERED", "mark_left": None, "mark_right": None}], "events": []}
    with pytest.raises(SystemExit):
        B.parity(phone, pc)
