from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from adas_baselines.depth.looming import LoomingConfig, LoomingDetector


ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / "scripts" / "evaluate_fly_looming.py"
CONFIG = ROOT / "configs" / "depth" / "fly_looming_v4.yaml"


def _load_evaluator():
    spec = importlib.util.spec_from_file_location("evaluate_fly_looming_v4", EVALUATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _uniform_frame(value: int, *, width: int = 40, height: int = 30):
    return tuple(tuple(value for _ in range(width)) for _ in range(height))


def test_v4_global_median_shift_converts_verified_flicker_to_no_looming() -> None:
    detector = LoomingDetector(
        LoomingConfig(
            width=40,
            height=30,
            motion_search_radius=2,
            confidence_model="residual_directional_v2",
            emd_response_threshold=0.0001,
            high_score_threshold=0.001,
            minimum_confidence=0.001,
            photometric_normalization="global_median_shift_v4",
            photometric_static_tolerance=1.0 / 255.0,
            photometric_minimum_shift=0.10,
        )
    )

    observations = [
        detector.update(_uniform_frame(value), index / 15.0, in_ego_path=True)
        for index, value in enumerate((40, 210, 40, 210, 40, 210))
    ]

    assert observations[0].reason == "missing_temporal_evidence"
    assert all(item.reason == "no_looming" for item in observations[1:])
    assert all(item.angular_expansion_rate == 0.0 for item in observations[1:])
    assert all(item.looming_score == 0.0 for item in observations[1:])
    assert detector.last_photometric_static is True
    assert detector.last_photometric_residual <= detector.config.photometric_static_tolerance


def test_v4_does_not_treat_constant_textureless_frames_as_verified_flicker() -> None:
    detector = LoomingDetector(
        LoomingConfig(
            width=40,
            height=30,
            motion_search_radius=2,
            confidence_model="residual_directional_v2",
            photometric_normalization="global_median_shift_v4",
            photometric_minimum_shift=0.10,
        )
    )

    detector.update(_uniform_frame(40), 0.0, in_ego_path=True)
    observation = detector.update(_uniform_frame(40), 0.1, in_ego_path=True)

    assert observation.reason == "unknown_ego_motion"
    assert detector.last_photometric_static is False


def test_v3_default_keeps_fail_closed_flicker_behavior() -> None:
    detector = LoomingDetector(
        LoomingConfig(
            width=40,
            height=30,
            motion_search_radius=2,
            confidence_model="residual_directional_v2",
        )
    )

    detector.update(_uniform_frame(40), 0.0, in_ego_path=True)
    observation = detector.update(_uniform_frame(210), 0.1, in_ego_path=True)

    assert observation.reason == "unknown_ego_motion"


def test_v4_config_is_versioned_and_reuses_the_protected_v3_corpus() -> None:
    module = _load_evaluator()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    v3 = json.loads(
        (ROOT / "configs" / "depth" / "fly_looming_v3.yaml").read_text(encoding="utf-8")
    )

    assert module._protocol_version(config) == "v4"
    module._validate_experiment_config(config)
    assert config["artifact_root"] == "artifacts/depth/looming_v4"
    assert config["photometric_normalization"] == {
        "id": "global_median_shift_v4",
        "static_tolerance": 1.0 / 255.0,
        "minimum_shift": 0.10,
    }
    assert config["synthetic_v2"] == v3["synthetic_v2"]

    v3_sequences = module._build_synthetic_corpus(
        200,
        150,
        split="dev",
        protocol_version="v3",
        synthetic_v2_config=config["synthetic_v2"],
    )
    v4_sequences = module._build_synthetic_corpus(
        200,
        150,
        split="dev",
        protocol_version="v4",
        synthetic_v2_config=config["synthetic_v2"],
    )
    assert v4_sequences == v3_sequences


def test_v4_detector_config_carries_only_the_fixed_photometric_change() -> None:
    module = _load_evaluator()
    parameters = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.6,
        "persistence_frames": 3,
        "warning_score_threshold": 0.001,
        "minimum_confidence_threshold": 0.001,
        "emd_response_threshold": 0.0001,
        "confidence_model": "residual_directional_v2",
        "photometric_normalization": "global_median_shift_v4",
        "photometric_static_tolerance": 1.0 / 255.0,
        "photometric_minimum_shift": 0.10,
    }

    detector_config = module._make_detector_config(parameters, 200, 150)

    assert detector_config.photometric_normalization == "global_median_shift_v4"
    assert detector_config.photometric_static_tolerance == 1.0 / 255.0
    assert detector_config.photometric_minimum_shift == 0.10


def test_v4_selected_parameter_schema_preserves_photometric_provenance() -> None:
    module = _load_evaluator()

    assert module._selection_parameter_keys("v4")[-3:] == (
        "photometric_normalization",
        "photometric_static_tolerance",
        "photometric_minimum_shift",
    )

