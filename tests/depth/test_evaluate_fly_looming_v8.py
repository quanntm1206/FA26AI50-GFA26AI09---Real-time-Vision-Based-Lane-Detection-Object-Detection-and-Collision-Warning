from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_v8 import (
    _candidate_rank,
    _parameter_grid,
    apply_causal_smoothing,
)


ROOT = Path(__file__).resolve().parents[2]


def _row(timestamp: float, rate: float, annotation: str) -> dict[str, object]:
    return {
        "annotation_token": annotation,
        "scene_token": "scene-a",
        "instance_token": "track-a",
        "timestamp_seconds": timestamp,
        "bbox_rate": rate,
    }


def test_v8_smoothing_does_not_use_future_rows() -> None:
    prefix = [_row(0.0, 0.10, "a"), _row(0.5, 0.12, "b")]
    parameters = {
        "horizon_seconds": 2.0,
        "decay_seconds": 1.0,
        "minimum_support": 2,
        "maximum_relative_mad": 1.0,
    }

    before = apply_causal_smoothing(prefix, **parameters)
    after = apply_causal_smoothing(prefix + [_row(1.0, 5.0, "c")], **parameters)

    assert before == after[:2]
    assert before[0]["v8_reason"] == "insufficient_support"
    assert before[1]["v8_bbox_rate"] is not None


def test_v8_candidate_ranking_requires_coverage_before_accuracy() -> None:
    low_coverage = {
        "candidate_index": 0,
        "metrics": {"coverage": 0.79, "mae_seconds": 0.1, "rmse_seconds": 0.2},
    }
    eligible = {
        "candidate_index": 1,
        "metrics": {"coverage": 0.80, "mae_seconds": 0.5, "rmse_seconds": 0.6},
    }

    assert _candidate_rank(eligible, minimum_coverage=0.8) < _candidate_rank(
        low_coverage, minimum_coverage=0.8
    )


def test_v8_preregistered_config_preserves_sealed_validation_and_source_hashes() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v8.yaml").read_text(encoding="utf-8")
    )

    assert config["protocol_version"] == "v8"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert config["controlled_change"]["single_hypothesis"] is True
    assert config["controlled_change"]["future_frames_for_features"] is False
    assert config["dataset"]["sealed_validation_policy"]["requires_dev_gate_pass"] is True

    source = config["source_v7"]
    for name in ("predictions", "final_summary"):
        path = ROOT / source[name]
        assert sha256(path.read_bytes()).hexdigest() == source[f"{name}_sha256"]
    summary = json.loads((ROOT / source["final_summary"]).read_text(encoding="utf-8"))
    assert summary["protocol_version"] == "v7"
    assert summary["conclusion"] == "reject"

    candidates = _parameter_grid(config["smoothing_grid"])
    assert len(candidates) == 18
    assert len({json.dumps(item, sort_keys=True) for item in candidates}) == 18
