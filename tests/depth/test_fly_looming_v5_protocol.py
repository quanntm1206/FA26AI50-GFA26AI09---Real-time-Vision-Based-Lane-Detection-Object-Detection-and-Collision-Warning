from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from adas_baselines.depth.looming import LoomingConfig, LoomingDetector


ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / "scripts" / "evaluate_fly_looming.py"
CONFIG = ROOT / "configs" / "depth" / "fly_looming_v5.yaml"


def _load_evaluator():
    spec = importlib.util.spec_from_file_location("evaluate_fly_looming_v5", EVALUATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _uniform_frame(value: int, *, width: int = 40, height: int = 30):
    return tuple(tuple(value for _ in range(width)) for _ in range(height))


def _rectangle_frame(size: int, *, width: int = 40, height: int = 30):
    left = width // 2 - size // 2
    right = left + size
    top = height // 2 - size // 2
    bottom = top + size
    return tuple(
        tuple(220 if left <= x < right and top <= y < bottom else 25 for x in range(width))
        for y in range(height)
    )


def _detector(mode: str) -> LoomingDetector:
    return LoomingDetector(
        LoomingConfig(
            width=40,
            height=30,
            motion_search_radius=2,
            confidence_model="residual_directional_v2",
            emd_response_threshold=0.0001,
            high_score_threshold=0.001,
            minimum_confidence=0.001,
            photometric_normalization=mode,
            photometric_static_tolerance=1.0 / 255.0,
            photometric_minimum_shift=0.10,
        )
    )


def test_v5_selective_normalization_rejects_verified_global_flicker() -> None:
    detector = _detector("selective_global_median_shift_v5")

    observations = [
        detector.update(_uniform_frame(value), index / 15.0, in_ego_path=True)
        for index, value in enumerate((40, 210, 40, 210, 40, 210))
    ]

    assert observations[0].reason == "missing_temporal_evidence"
    assert all(item.reason == "no_looming" for item in observations[1:])
    assert detector.last_photometric_static is True


def test_v5_non_photometric_frames_replay_the_v3_raw_path() -> None:
    v3 = _detector("disabled")
    v5 = _detector("selective_global_median_shift_v5")

    v3_observations = []
    v5_observations = []
    for index, size in enumerate((6, 8, 10, 12, 15, 18, 21)):
        frame = _rectangle_frame(size)
        timestamp = index / 15.0
        v3.update(frame, timestamp, in_ego_path=True)
        v5.update(frame, timestamp, in_ego_path=True)
        bounds = (8, 3, 32, 27)
        v3_observations.append(
            v3.score_region(
                bounds,
                track_id="track",
                in_ego_path=True,
                fresh=True,
                association_stable=True,
            )
        )
        v5_observations.append(
            v5.score_region(
                bounds,
                track_id="track",
                in_ego_path=True,
                fresh=True,
                association_stable=True,
            )
        )

    assert v5.last_photometric_static is False
    for expected, actual in zip(v3_observations, v5_observations, strict=True):
        assert actual.reason == expected.reason
        assert actual.looming_score == pytest.approx(expected.looming_score, abs=1e-12)
        assert actual.confidence == pytest.approx(expected.confidence, abs=1e-12)
        assert actual.angular_expansion_rate == pytest.approx(
            expected.angular_expansion_rate, abs=1e-12
        )


def test_v5_config_reuses_v4_corpus_and_adds_no_grid_dimension() -> None:
    module = _load_evaluator()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    v4 = json.loads(
        (ROOT / "configs" / "depth" / "fly_looming_v4.yaml").read_text(encoding="utf-8")
    )

    assert module._protocol_version(config) == "v5"
    module._validate_experiment_config(config)
    assert config["development_grid"] == v4["development_grid"]
    assert config["synthetic_v2"] == v4["synthetic_v2"]
    assert config["photometric_normalization"]["id"] == "selective_global_median_shift_v5"
    assert module._selection_parameter_keys("v5")[-3:] == (
        "photometric_normalization",
        "photometric_static_tolerance",
        "photometric_minimum_shift",
    )

