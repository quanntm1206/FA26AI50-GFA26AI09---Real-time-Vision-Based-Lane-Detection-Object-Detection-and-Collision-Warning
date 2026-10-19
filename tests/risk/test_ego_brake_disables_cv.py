"""Regression: pass-2 ego brake must disable constant velocity even after cruise (not only warmup)."""
from pathlib import Path

CAPTURE = Path(__file__).resolve().parents[2] / "scripts" / "risk" / "carla_fcw_capture.py"


def test_ego_brake_schedule_disables_cv_unconditionally():
    text = CAPTURE.read_text(encoding="utf-8")
    start = text.find("# pass-2 ego brake schedule")
    assert start > 0
    end = text.find("elif is_v2 and not is_cutin and in_warmup:", start)
    block = text[start:end]
    assert "_disable_cv(ego" in block
    assert "if warmup_active:" not in block
    assert "CV / set_target must be off" in block


def test_pass2_cruise_skips_ego_cv_when_sched_set():
    text = CAPTURE.read_text(encoding="utf-8")
    assert "Pass-2 (sched set): NEVER arm ego CV" in text
    assert "if sched is not None:" in text


def test_brake_ramp_helper_still_present():
    text = CAPTURE.read_text(encoding="utf-8")
    assert "def brake_ramp_value(" in text
    assert "def parse_brake_schedule(" in text
