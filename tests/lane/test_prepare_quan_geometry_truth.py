import json

import pytest

from scripts.prepare_quan_geometry_truth import prepare


def test_geometry_truth_keeps_oracle_provenance_and_visual_unknown_separate(tmp_path):
    capture = tmp_path / "capture"
    sealed = capture / "sealed_oracle"
    sealed.mkdir(parents=True)
    rows = []
    for frame, clearance, visual in ((0, 0.4, "unknown"), (1, -0.2, "crossed")):
        sample = f"development__curve__left__cross_return__s301__f{frame:03d}"
        (sealed / f"{sample}.json").write_text(json.dumps({"sample_id": sample}))
        rows.append({"sample_id": sample, "episode_id": "development__curve__left__cross_return__s301",
                     "scenario": "curve", "side": "left", "maneuver": "cross_return",
                     "frame_index": frame, "visual_label": visual, "oracle": clearance < 0,
                     "oracle_signed_clearance_m": clearance, "oracle_reason": None})
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"schema": "carla-wheel-visual-oracle-audit-v1",
                                 "claim_scope": "CARLA geometry of wheel centers vs OpenDRIVE lane boundary; not painted-stripe-center or road-real truth",
                                 "rows": rows}))
    result = prepare(audit, capture, expected_frames=2)
    assert result["status"] == "simulator_geometry_only"
    assert result["geometry_known"] == 2
    assert result["visual_unknown"] == 1
    assert [row["state"] for row in result["rows"]] == ["not_crossed", "crossed"]
    assert result["painted_stripe_contact"] is False
    assert result["predictor_oracle_access_allowed"] is False


def test_geometry_truth_rejects_missing_or_inconsistent_source(tmp_path):
    audit = tmp_path / "audit.json"
    sample = "development__curve__left__stay__s301__f000"
    audit.write_text(json.dumps({"schema": "carla-wheel-visual-oracle-audit-v1",
                                 "claim_scope": "CARLA geometry of wheel centers vs OpenDRIVE lane boundary; not painted-stripe-center or road-real truth",
                                 "rows": [{"sample_id": sample, "episode_id": "e", "scenario": "curve",
                                           "side": "left", "maneuver": "stay", "frame_index": 0,
                                           "visual_label": "unknown", "oracle": False,
                                           "oracle_signed_clearance_m": -0.1, "oracle_reason": None}]}))
    with pytest.raises(ValueError, match="oracle sign mismatch"):
        prepare(audit, tmp_path, expected_frames=1)
