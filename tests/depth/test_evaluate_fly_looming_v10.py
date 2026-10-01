from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_v10 import bounded_hybrid_prediction


ROOT = Path(__file__).resolve().parents[2]


def _row(baseline: float, looming: float | None) -> dict[str, object]:
    return {
        "baseline_ttc_seconds": {"finite_difference": baseline},
        "experimental_ttc_seconds": looming,
    }


def test_v10_bounds_correction_to_one_keyframe() -> None:
    assert bounded_hybrid_prediction(
        _row(6.0, 2.0),
        alpha=1.0,
        baseline_method="finite_difference",
        maximum_correction_seconds=0.5,
    ) == pytest.approx(5.5)


def test_v10_keeps_baseline_when_looming_is_missing_or_less_conservative() -> None:
    for looming in (None, 7.0):
        assert bounded_hybrid_prediction(
            _row(6.0, looming),
            alpha=1.0,
            baseline_method="finite_difference",
            maximum_correction_seconds=0.5,
        ) == pytest.approx(6.0)


def test_v10_config_is_terminal_bounded_combination() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v10.yaml").read_text(encoding="utf-8")
    )
    assert config["protocol_version"] == "v10"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert config["controlled_change"]["single_hypothesis"] is True
    assert config["controlled_change"]["maximum_correction_seconds"] == 0.5
    assert config["selection"]["alpha_grid"] == [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    for section_name, names in (
        ("source_v8", ("ttc_predictions", "final_summary")),
        ("lineage_v9", ("final_summary",)),
    ):
        section = config[section_name]
        for name in names:
            path = ROOT / section[name]
            assert sha256(path.read_bytes()).hexdigest() == section[f"{name}_sha256"]
