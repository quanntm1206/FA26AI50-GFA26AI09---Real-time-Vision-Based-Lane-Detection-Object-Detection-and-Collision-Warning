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


def test_pass2_prebrake_replays_pass1_ego_control():
    """amendment 65: before t_brake the pass-2 ego uses the pass-1 speed hold (PI branch only behind the flag);
    the brake branch (tested above) disables CV at the onset."""
    text = CAPTURE.read_text(encoding="utf-8")
    assert "PASS2_PI_PREBRAKE = False" in text
    assert text.count("if sched is not None and PASS2_PI_PREBRAKE:") == 3


def test_brake_ramp_helper_still_present():
    text = CAPTURE.read_text(encoding="utf-8")
    assert "def brake_ramp_value(" in text
    assert "def parse_brake_schedule(" in text
