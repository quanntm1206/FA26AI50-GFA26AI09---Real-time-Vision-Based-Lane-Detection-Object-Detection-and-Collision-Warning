from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_v13 import conservative_hybrid_prediction


ROOT = Path(__file__).resolve().parents[2]


def test_v13_hybrid_only_moves_toward_lower_height_ttc() -> None:
    row = {
        "baseline_ttc_seconds": {"finite_difference": 6.0},
        "experimental_ttc_seconds": 4.0,
    }
    assert conservative_hybrid_prediction(
        row, alpha=0.25, baseline_method="finite_difference"
    ) == pytest.approx(5.5)
    row["experimental_ttc_seconds"] = 8.0
    assert conservative_hybrid_prediction(
        row, alpha=1.0, baseline_method="finite_difference"
    ) == pytest.approx(6.0)


def test_v13_config_locks_v12_source_and_registry() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v13.yaml").read_text(encoding="utf-8")
    )
    assert config["protocol_version"] == "v13"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert config["controlled_change"]["single_hypothesis"] is True
    assert config["controlled_change"]["never_increase_baseline_ttc"] is True
    for name in ("ttc_predictions", "final_summary", "runtime"):
        path = ROOT / config["source_v12"][name]
        assert sha256(path.read_bytes()).hexdigest() == config["source_v12"][f"{name}_sha256"]
