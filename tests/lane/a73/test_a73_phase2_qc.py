import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "a73_phase2_qc", Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase2_qc.py"
)
qc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qc)


def test_thermal_join_uses_latest_sample_at_each_video_timestamp():
    pts = np.array([0.0, 0.033, 10.0, 10.067, 20.0, 20.033])
    status = qc.thermal_at_ms(pts[:-1] * 1000, [(0, 0), (10000, 4), (20000, 0)])
    assert status.tolist() == [0, 0, 4, 4, 0]


def test_tone_onset_accounts_for_audio_stream_start_time():
    rng = np.random.default_rng(4)
    t = np.arange(32000) / 16000
    signal = rng.normal(0, 20, len(t))
    signal[(t >= 0.2) & (t < 0.32)] += 3000 * np.sin(2 * np.pi * 1200 * t[(t >= 0.2) & (t < 0.32)])
    result = qc.detect_start_tone(signal, event_video_ms=250, audio_start_ms=50)
    assert result["onset_video_ms"] is not None
    assert 220 <= result["onset_video_ms"] <= 270
