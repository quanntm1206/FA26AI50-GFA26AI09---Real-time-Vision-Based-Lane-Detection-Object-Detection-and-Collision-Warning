from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_v14_validation import (
    build_frozen_height_calibration,
    claim_validation_once,
)


ROOT = Path(__file__).resolve().parents[2]


def test_v14_validation_claim_is_one_shot_and_atomic(tmp_path: Path) -> None:
    ledger = tmp_path / "goal_state.json"
    ledger.write_text(
        json.dumps({"validation_consumed": False, "current_version": "V14"}),
        encoding="utf-8",
    )

    claim_validation_once(ledger, run_id="validation-a")
    claimed = json.loads(ledger.read_text(encoding="utf-8"))
    assert claimed["validation_consumed"] is True
    assert claimed["validation_run_id"] == "validation-a"
    assert not list(tmp_path.glob("*.tmp"))

    with pytest.raises(ValueError, match="already consumed"):
        claim_validation_once(ledger, run_id="validation-b")


def test_v14_validation_uses_preregistered_frozen_height_calibration() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v14_validation.yaml").read_text(
            encoding="utf-8"
        )
    )
    calibration = build_frozen_height_calibration(config)
    frozen = config["frozen_parameters"]["height_calibration"]
    assert calibration.transform == frozen["transform"]
    assert list(calibration.coefficients) == frozen["coefficients"]
    assert calibration.fitted_count == frozen["fitted_count"]
    assert calibration.fitted_sequence_count == frozen["fitted_sequence_count"]


def test_v14_validation_config_locks_sources_registry_and_no_refit() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v14_validation.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert config["protocol_version"] == "v14-validation"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert config["split"] == "sealed_validation"
    assert config["validation_policy"]["maximum_evaluations"] == 1
    assert config["validation_policy"]["refit_on_validation"] is False
    assert config["validation_policy"]["tune_from_validation"] is False
    for source in ("dev_source", "dataset"):
        for key, value in config[source].items():
            if key.endswith("_sha256"):
                path_key = key.removesuffix("_sha256")
                path = ROOT / config[source][path_key]
                assert sha256(path.read_bytes()).hexdigest() == value
