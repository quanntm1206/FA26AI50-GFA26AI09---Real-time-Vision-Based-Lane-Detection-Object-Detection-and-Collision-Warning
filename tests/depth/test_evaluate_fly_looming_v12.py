from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

import pytest

from adas_baselines.depth.ttc import TTC_METHODS
from scripts.evaluate_fly_looming_v12 import causal_bbox_height_expansion


ROOT = Path(__file__).resolve().parents[2]


def test_v12_height_expansion_uses_only_previous_and_current_bbox() -> None:
    rate = causal_bbox_height_expansion(
        previous_bbox=(10.0, 10.0, 30.0, 30.0),
        current_bbox=(8.0, 8.0, 32.0, 32.0),
        elapsed_seconds=0.5,
    )
    assert rate == pytest.approx(math.log(24.0 / 20.0) / 0.5)


def test_v12_height_expansion_rejects_invalid_time_or_bbox() -> None:
    with pytest.raises(ValueError, match="elapsed"):
        causal_bbox_height_expansion(
            previous_bbox=(0.0, 0.0, 10.0, 10.0),
            current_bbox=(0.0, 0.0, 10.0, 11.0),
            elapsed_seconds=0.0,
        )
    with pytest.raises(ValueError, match="height"):
        causal_bbox_height_expansion(
            previous_bbox=(0.0, 10.0, 10.0, 10.0),
            current_bbox=(0.0, 0.0, 10.0, 11.0),
            elapsed_seconds=0.5,
        )


def test_v12_config_preserves_registry_and_v11_lineage() -> None:
    config = json.loads(
        (ROOT / "configs/depth/fly_looming_v12.yaml").read_text(encoding="utf-8")
    )
    assert config["protocol_version"] == "v12"
    assert config["experimental_method_id"] not in TTC_METHODS
    assert config["controlled_change"]["single_hypothesis"] is True
    assert config["controlled_change"]["future_frames_for_features"] is False
    lineage = config["lineage"]
    path = ROOT / lineage["v11_summary"]
    assert sha256(path.read_bytes()).hexdigest() == lineage["v11_summary_sha256"]
