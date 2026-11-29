from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_v14 import (
    conservative_hybrid_prediction,
    fit_clipped_median_alpha,
    fit_clipped_median_baseline_scale,
    select_continuous_parameter_by_sequence_cv,
)


ROOT = Path(__file__).resolve().parents[2]


def _row(
    sequence_id: str,
    *,
    baseline: float,
    looming: float | None,
    oracle: float,
) -> dict[str, object]:
    return {
        "sequence_id": sequence_id,
        "baseline_ttc_seconds": {"finite_difference": baseline},
        "experimental_ttc_seconds": looming,
        "oracle_ttc_seconds": oracle,
    }


def test_v14_alpha_is_clipped_median_of_active_ratios() -> None:
    rows = [
        _row("a", baseline=10.0, looming=5.0, oracle=9.0),  # ratio 0.2
        _row("a", baseline=10.0, looming=5.0, oracle=8.0),  # ratio 0.4
        _row("a", baseline=10.0, looming=5.0, oracle=0.0),  # ratio 2 -> clipped after median
        _row("a", baseline=10.0, looming=12.0, oracle=1.0),  # inactive
    ]
    assert fit_clipped_median_alpha(rows, baseline_method="finite_difference") == pytest.approx(
        0.4
    )

    clipped = [
        _row("a", baseline=10.0, looming=5.0, oracle=-5.0),
        _row("a", baseline=10.0, looming=5.0, oracle=-10.0),
    ]
    assert fit_clipped_median_alpha(
        clipped, baseline_method="finite_difference"
    ) == pytest.approx(1.0)


def test_v14_scene_cv_never_fits_on_held_out_scene() -> None:
    rows = [
        _row("scene-a", baseline=10.0, looming=5.0, oracle=10.0),  # alpha 0
        _row("scene-b", baseline=10.0, looming=5.0, oracle=5.0),  # alpha 1
    ]
    result = select_continuous_parameter_by_sequence_cv(
        rows,
        fitter=lambda train: fit_clipped_median_alpha(
            train, baseline_method="finite_difference"
        ),
        predictor=lambda row, alpha: conservative_hybrid_prediction(
            row, alpha=alpha, baseline_method="finite_difference"
        ),
        parameter_name="alpha",
    )
    folds = {fold["held_out_sequence"]: fold for fold in result["folds"]}
    assert folds["scene-a"]["selected_parameter"] == pytest.approx(1.0)
    assert folds["scene-b"]["selected_parameter"] == pytest.approx(0.0)
    assert "scene-a" not in folds["scene-a"]["fit_sequences"]
    assert "scene-b" not in folds["scene-b"]["fit_sequences"]


def test_v14_fusion_never_increases_baseline_ttc() -> None:
    row = _row("a", baseline=6.0, looming=4.0, oracle=3.0)
    for alpha in (0.0, 0.15, 1.0):
        prediction = conservative_hybrid_prediction(
            row, alpha=alpha, baseline_method="finite_difference"
        )
        assert prediction is not None
        assert prediction <= 6.0

    row["experimental_ttc_seconds"] = 8.0
    assert conservative_hybrid_prediction(
        row, alpha=1.0, baseline_method="finite_difference"
    ) == pytest.approx(6.0)


def test_v14_baseline_scale_is_clipped_median_ratio() -> None:
    rows = [
        _row("a", baseline=10.0, looming=None, oracle=8.0),
        _row("a", baseline=10.0, looming=None, oracle=9.0),
        _row("a", baseline=10.0, looming=None, oracle=12.0),
    ]
    assert fit_clipped_median_baseline_scale(
        rows, baseline_method="finite_difference"
    ) == pytest.approx(0.9)


def test_v14_config_locks_v12_source_and_registry() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v14.yaml").read_text(encoding="utf-8")
    )
    assert config["protocol_version"] == "v14"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert config["controlled_change"]["single_hypothesis"] is True
    assert config["controlled_change"]["never_increase_baseline_ttc"] is True
    assert config["selection"]["method"] == "leave-one-scene-out-clipped-median-l1"
    assert "alpha_grid" not in config["selection"]
    for name in ("ttc_predictions", "final_summary", "runtime"):
        path = ROOT / config["source_v12"][name]
        assert sha256(path.read_bytes()).hexdigest() == config["source_v12"][f"{name}_sha256"]
