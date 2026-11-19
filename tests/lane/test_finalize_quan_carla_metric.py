import pytest

from scripts.finalize_quan_carla_metric import acceptance, paired_gap


def test_paired_gap_rejects_mismatched_frames() -> None:
    with pytest.raises(ValueError, match="frame IDs differ"):
        paired_gap({"a": {}}, {"b": {}})


def test_paired_gap_uses_same_image_and_valid_estimates_only() -> None:
    base = {"side": "left", "image_sha256": "abc",
            "ground_truth": {"left_clearance_m": -0.1},
            "estimate": {"left_clearance_m": -0.12}}
    pred = {**base, "estimate": {"left_clearance_m": -0.2}}
    gap = paired_gap({"a": base}, {"a": pred})
    assert gap["paired_valid_samples"] == 1
    assert gap["mean_extra_absolute_error_m"] == pytest.approx(0.08)
    with pytest.raises(ValueError, match="different source frame"):
        paired_gap({"a": base}, {"a": {**pred, "image_sha256": "other"}})


def test_acceptance_requires_every_metric_present() -> None:
    assert not any(acceptance({}).values())
    outcome = acceptance({"intrusion_mae_m": 0.09, "intrusion_p95_abs_m": 0.19,
                          "crossing_f1": 0.91, "correction_direction_accuracy": 0.96})
    assert all(outcome.values())
