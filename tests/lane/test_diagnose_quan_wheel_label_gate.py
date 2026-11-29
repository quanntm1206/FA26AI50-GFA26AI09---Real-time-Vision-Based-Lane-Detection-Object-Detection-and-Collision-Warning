import pytest

from scripts.diagnose_quan_wheel_label_gate import diagnose


def test_counts_unknown_by_stratum_and_wheel():
    labels = {"counts": {"unknown": 1}, "rows": [{
        "sample_id": "s1", "label": "unknown", "route": "straight", "side": "right",
        "maneuver": "cross_return", "visual_target_color": "white",
        "reason_codes": ["UNBRACKETED_DASH_GAP"],
        "wheels": [{"wheel": "front", "label": "unknown", "reason": "UNBRACKETED_DASH_GAP"},
                   {"wheel": "rear", "label": "not_crossed"}],
    }]}
    audit = {"rows": [{"sample_id": "s1", "visual_label": "unknown", "oracle": True}]}
    result = diagnose(labels, audit)
    assert result["strata"]["side"]["right"]["unknown"] == 1
    assert result["strata"]["oracle_state"]["crossed"]["unknown"] == 1
    assert result["wheel"]["front"]["UNBRACKETED_DASH_GAP"] == 1


def test_rejects_misaligned_samples():
    with pytest.raises(ValueError, match="sample IDs differ"):
        diagnose({"rows": [{"sample_id": "a"}]}, {"rows": []})
