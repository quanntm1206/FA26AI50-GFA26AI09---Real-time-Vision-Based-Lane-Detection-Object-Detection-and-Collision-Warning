from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / "scripts" / "evaluate_fly_looming.py"
CONFIG = ROOT / "configs" / "depth" / "fly_looming_v3.yaml"


def _load_module():
    spec = importlib.util.spec_from_file_location("evaluate_fly_looming_v3", EVALUATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v3_config_locks_lower_emd_floor_without_changing_the_corpus() -> None:
    module = _load_module()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    assert module._protocol_version(config) == "v3"
    module._validate_experiment_config(config)
    assert config["artifact_root"] == "artifacts/depth/looming_v3"
    assert config["confidence_model"]["id"] == "residual_directional_v2"
    assert config["development_grid"]["emd_response_thresholds"] == [0.0001, 0.0002, 0.0003]
    assert config["development_grid"]["warning_score_thresholds"] == [
        0.001,
        0.002,
        0.005,
        0.01,
        0.02,
    ]
    assert config["development_grid"]["minimum_confidence_thresholds"] == [
        0.001,
        0.002,
        0.005,
        0.01,
        0.02,
    ]
    v2 = json.loads((ROOT / "configs" / "depth" / "fly_looming_v2.yaml").read_text(encoding="utf-8"))
    assert config["synthetic_v2"] == v2["synthetic_v2"]


def test_v3_emd_threshold_is_part_of_detector_config_and_candidate_identity() -> None:
    module = _load_module()
    parameters = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.001,
        "minimum_confidence_threshold": 0.001,
        "emd_response_threshold": 0.0002,
        "confidence_model": "residual_directional_v2",
    }

    detector_config = module._make_detector_config(parameters, 200, 150)

    assert detector_config.emd_response_threshold == 0.0002
    assert "emd0.0002" in module._candidate_id(parameters)


def test_v3_dev_gate_controls_freeze_status() -> None:
    module = _load_module()
    passing_metrics = {
        "v2_gate_evidence": {
            "approaching_sequence_count": 18,
            "detected_approaching_sequence_count": 18,
            "control_warning_count": 0,
            "post_recession_warning_count": 0,
            "post_warmup_coverage": 1.0,
            "warning_lead_frames": [3] * 18,
            "b0_suppression_count": 0,
        }
    }
    runtime = {
        "detector_only_gate": {"passed": True},
        "total_latency_ms": {"p95": 5.0},
        "process_rss_mb": {"peak_incremental": 1.0},
        "median_drift_fraction": 0.01,
        "protocol": {"warmup_frames": 50, "measured_frames": 1000, "repeats": 3},
    }

    passed = module._protocol_validation_gate(passing_metrics, runtime)
    failed = module._protocol_validation_gate(
        {
            "v2_gate_evidence": {
                **passing_metrics["v2_gate_evidence"],
                "detected_approaching_sequence_count": 17,
            }
        },
        runtime,
    )

    assert passed["status"] == "passed"
    assert module._v3_frozen_status(True, passed, split="dev") == "complete"
    assert failed["status"] == "failed"
    assert module._v3_frozen_status(True, failed, split="dev") == "rejected"


def test_v3_builds_the_same_protected_dev_corpus_as_v2() -> None:
    module = _load_module()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    v2_sequences = module._build_synthetic_corpus(
        200,
        150,
        split="dev",
        protocol_version="v2",
        synthetic_v2_config=config["synthetic_v2"],
    )
    v3_sequences = module._build_synthetic_corpus(
        200,
        150,
        split="dev",
        protocol_version="v3",
        synthetic_v2_config=config["synthetic_v2"],
    )

    assert v3_sequences == v2_sequences


def test_v3_run_writes_v2_v3_comparison_not_v1_v2(tmp_path: Path) -> None:
    module = _load_module()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    baseline = tmp_path / "v2_summary.json"
    baseline.write_text(
        json.dumps(
            {
                "protocol_version": "v2",
                "event_metrics": {"B2": {}},
                "runtime": {"total_latency_ms": {}},
                "conclusion": "reject",
            }
        ),
        encoding="utf-8",
    )
    config["lineage"]["baseline_artifacts"] = [str(baseline)]
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    module._write_protocol_comparison(
        protocol_version="v3",
        config=config,
        summary={
            "protocol_version": "v3",
            "event_metrics": {"B2": {}},
            "runtime": {"total_latency_ms": {}},
            "conclusion": "reject",
        },
        output_dir=run_dir,
    )

    assert (run_dir / "v2_v3_comparison.json").is_file()
    assert (run_dir / "v2_v3_comparison.md").is_file()
    assert not (run_dir / "v1_v2_comparison.json").exists()
