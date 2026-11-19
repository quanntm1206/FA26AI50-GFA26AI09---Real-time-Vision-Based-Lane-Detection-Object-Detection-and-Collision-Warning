import pytest

from scripts.summarize_quan_semantic_label_gate import summarize


def test_low_coverage_blocks_even_if_conditional_f1_is_perfect():
    labels = {"counts": {"crossed": 0, "not_crossed": 1, "unknown": 1}, "rows": [
        {"sample_id": "a", "route": "straight", "side": "left", "maneuver": "stay",
         "label": "not_crossed", "reason_codes": []},
        {"sample_id": "b", "route": "curve", "side": "right", "maneuver": "cross_return",
         "label": "unknown", "reason_codes": ["STRIPE_FIT_UNSUPPORTED"]},
    ]}
    audit = {"overall": {"f1_on_known": 1.0}, "rows": [
        {"sample_id": "a", "visual_label": "not_crossed", "oracle": False},
        {"sample_id": "b", "visual_label": "unknown", "oracle": True},
    ]}
    result = summarize(labels, audit)
    assert result["status"] == "no_go"
    assert result["oracle_positive_known"] == 0
    assert result["conditional_f1_is_not_release_metric"]


def test_sample_mismatch_rejected():
    with pytest.raises(ValueError, match="IDs differ"):
        summarize({"rows": [{"sample_id": "a"}]}, {"rows": []})
