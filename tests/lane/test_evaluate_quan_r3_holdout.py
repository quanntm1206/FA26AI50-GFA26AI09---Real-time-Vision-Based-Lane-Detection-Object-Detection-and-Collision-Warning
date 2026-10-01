"""New-map R3 evaluator must freeze thresholds and count abstention."""

from __future__ import annotations

import pytest

from scripts.evaluate_quan_r3_holdout import evaluate_early_rows, frozen_thresholds, hash_equal


def _row(ep: str, frame: int, truth: float | None, score: float | None) -> dict:
    return {"episode_id": ep, "frame_index": frame, "timestamp_ns": frame * 100_000_000,
            "scenario": "curve_a", "weather": "clear_noon", "side": "left", "maneuver": "cross",
            "ground_truth_signed_intrusion_m": truth,
            "early_scores": {"one_frame": score, "causal_trend": score}}


def test_thresholds_are_read_only_from_pilot_design() -> None:
    payload = {"early_warning": {
        "one_frame": {"threshold_selected_on_seed_201": {"threshold": -0.7}},
        "causal_trend": {"threshold_selected_on_seed_201": {"threshold": -0.3}},
    }}
    assert frozen_thresholds(payload) == {"one_frame": -0.7, "causal_trend": -0.3}
    del payload["early_warning"]["one_frame"]["threshold_selected_on_seed_201"]
    with pytest.raises((KeyError, ValueError)):
        frozen_thresholds(payload)


def test_sha256_hex_comparison_is_case_insensitive_but_exact() -> None:
    assert hash_equal("ab" * 32, "AB" * 32)
    assert not hash_equal("ab" * 32, "ac" * 32)


def test_gt_null_excludes_whole_episode_and_missing_score_is_fn() -> None:
    rows = [_row("valid", 0, -0.2, None), _row("valid", 1, 0.1, 0.3),
            _row("invalid", 0, None, 0.3), _row("invalid", 1, 0.1, 0.3)]
    result = evaluate_early_rows(rows, {"one_frame": 0.0, "causal_trend": 0.0})
    assert result["gt_invalid_episode_count"] == 1
    assert result["gt_invalid_episode_ids"] == ["invalid"]
    assert result["overall"]["one_frame"]["frames"] == 1
    assert result["overall"]["one_frame"]["fn"] == 1
    assert result["overall"]["one_frame"]["score_coverage"] == 0
