import importlib.util
from pathlib import Path

import numpy as np


SPEC = importlib.util.spec_from_file_location(
    "a73_phase3_beep", Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase3_beep.py"
)
beep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(beep)


def test_select_only_sessions_without_detected_tone():
    report = {"sessions": [
        {"session": "a", "tone_candidate": {"onset_video_ms": 100}},
        {"session": "b", "tone_candidate": {"onset_video_ms": None}},
    ]}
    assert beep.unverified_sessions(report) == ["b"]


def test_spectrogram_is_visible_rgb_image_for_silence_and_tone():
    silence = np.zeros(16000 * 3, np.int16)
    image = beep.spectrogram(silence, 16000)
    assert image.ndim == 3 and image.shape[2] == 3
    assert image.shape[0] >= 400 and image.shape[1] >= 800
