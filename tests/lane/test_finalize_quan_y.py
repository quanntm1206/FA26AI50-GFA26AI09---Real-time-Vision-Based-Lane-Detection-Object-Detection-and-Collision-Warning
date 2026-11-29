"""Y development gate must not silently launch or skip confirmation."""

import json

import pytest

from scripts.finalize_quan_y import finalize
from scripts.validate_quan_carla_roadline_dynamic import sha


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_no_go_skips_confirmation_and_eligible_requires_it(tmp_path):
    models = ("clrnet", "ufld", "laneatt")
    sources = ("Town04_road5", "Town05_road19")
    protocol = _write(tmp_path / "protocol.json", {
        "schema": "quan-y0-proposal-recall-protocol-v1", "models": models,
        "development_sources": {s: {} for s in sources},
        "development_candidate_gate": {
            "min_two_side_frames_each_episode": 25,
            "reference_ready_required_each": 30,
            "shifted_match_total_max": 0}})
    score_data = {"schema": "quan-y2-frozen-proposal-recall-v1",
                  "status": "DEVELOPMENT_DIAGNOSTIC_ONLY", "frame_count": 60,
                  "summaries": {s: {"reference_ready_frames": 30, "models": {
                      m: {"two_matched_side_frames": 20, "shifted_match_total": 0}
                      for m in models}} for s in sources},
                  "development_eligibility": {m: False for m in models}}
    score = _write(tmp_path / "score.json", score_data)
    runtime = _write(tmp_path / "runtime.json", {"status": "TIMING_COMPLETE",
        "results": {m: {"invalid_lanes_total": 0, "p50_total_ms": 1,
                         "p95_total_ms": 2} for m in models}})
    gallery = _write(tmp_path / "gallery.json", {"entry_count": 60,
                                                  "source_summary_sha256": sha(score)})
    test_log = tmp_path / "test.log"
    test_log.write_text("912 passed, 4 skipped", encoding="utf-8")
    output = tmp_path / "decision.json"
    result = finalize(protocol, score, runtime, gallery, test_log, output)
    assert result["status"] == "NO_GO_DEVELOPMENT"
    assert result["y4_confirmation"] == "SKIPPED_PRE_REGISTERED_GATE_NOT_MET"
    score_data["summaries"][sources[0]]["models"]["clrnet"]["two_matched_side_frames"] = 25
    score_data["summaries"][sources[1]]["models"]["clrnet"]["two_matched_side_frames"] = 25
    score_data["development_eligibility"]["clrnet"] = True
    _write(score, score_data)
    _write(gallery, {"entry_count": 60, "source_summary_sha256": sha(score)})
    with pytest.raises(RuntimeError, match="confirmation required"):
        finalize(protocol, score, runtime, gallery, test_log, tmp_path / "go.json")
