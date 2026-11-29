from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_v9 import (
    baseline_scale_prediction,
    conservative_hybrid_prediction,
    select_parameter_by_sequence_cv,
)


ROOT = Path(__file__).resolve().parents[2]


def _row(
    sequence: str,
    oracle: float,
    baseline: float,
    looming: float | None,
) -> dict[str, object]:
    return {
        "sequence_id": sequence,
        "oracle_ttc_seconds": oracle,
        "experimental_ttc_seconds": looming,
        "baseline_ttc_seconds": {"finite_difference": baseline},
    }


def test_v9_hybrid_never_increases_or_removes_baseline_ttc() -> None:
    assert conservative_hybrid_prediction(
        _row("a", 4.0, 5.0, 3.0), alpha=0.25, baseline_method="finite_difference"
    ) == pytest.approx(4.5)
    assert conservative_hybrid_prediction(
        _row("a", 4.0, 5.0, 7.0), alpha=1.0, baseline_method="finite_difference"
    ) == pytest.approx(5.0)
    assert conservative_hybrid_prediction(
        _row("a", 4.0, 5.0, None), alpha=1.0, baseline_method="finite_difference"
    ) == pytest.approx(5.0)


def test_v9_baseline_scale_is_conservative() -> None:
    row = _row("a", 4.0, 5.0, None)
    assert baseline_scale_prediction(
        row, scale=0.9, baseline_method="finite_difference"
    ) == pytest.approx(4.5)
    with pytest.raises(ValueError, match="within"):
        baseline_scale_prediction(row, scale=1.1, baseline_method="finite_difference")


def test_v9_sequence_cv_does_not_fit_on_held_out_sequence() -> None:
    rows = [
        _row("a", 4.0, 6.0, 4.0),
        _row("a", 5.0, 7.0, 5.0),
        _row("b", 5.0, 5.0, 1.0),
        _row("b", 6.0, 6.0, 1.0),
    ]

    result = select_parameter_by_sequence_cv(
        rows,
        parameters=(0.0, 1.0),
        predictor=lambda row, parameter: conservative_hybrid_prediction(
            row, alpha=parameter, baseline_method="finite_difference"
        ),
    )

    chosen = {fold["held_out_sequence"]: fold["selected_parameter"] for fold in result["folds"]}
    assert chosen == {"a": 0.0, "b": 1.0}
    assert result["coverage"] == 1.0


def test_v9_config_locks_conservative_fusion_and_v8_evidence() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v9.yaml").read_text(encoding="utf-8")
    )

    assert config["protocol_version"] == "v9"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert config["controlled_change"]["single_hypothesis"] is True
    assert config["controlled_change"]["never_increase_baseline_ttc"] is True
    assert config["selection"]["unit"] == "scene"
    assert config["selection"]["no_validation_tuning"] is True

    source = config["source_v8"]
    for name in ("ttc_predictions", "final_summary"):
        path = ROOT / source[name]
        assert sha256(path.read_bytes()).hexdigest() == source[f"{name}_sha256"]
