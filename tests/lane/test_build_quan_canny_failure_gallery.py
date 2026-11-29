"""Guardrails for the report-only frozen Canny gallery."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_quan_canny_failure_gallery.py"


def load_module():
    spec = importlib.util.spec_from_file_location("build_quan_canny_failure_gallery", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_presence_category_is_not_per_image_accuracy():
    gallery = load_module()
    assert gallery.presence_category(True, False) == "definite_miss"
    assert gallery.presence_category(False, True) == "definite_false_positive"
    assert gallery.presence_category(False, False) == "correct_empty"
    assert gallery.presence_category(True, True) == "both_present_unverified"
    assert "success" not in gallery.presence_category(True, True)


def test_scenario_selection_is_deterministic_stratified_and_order_invariant():
    gallery = load_module()
    rows = [
        {"sample_id": f"sample_{i}", "presence_category": "definite_miss"}
        for i in range(20)
    ] + [
        {"sample_id": f"candidate_{i}", "presence_category": "both_present_unverified"}
        for i in range(20)
    ]
    selected = gallery.select_scenario_rows(rows, "night", seed=17, per_category=2)
    assert selected == gallery.select_scenario_rows(list(reversed(rows)), "night", 17, 2)
    assert len(selected) == 4
    assert {row["presence_category"] for row in selected} == {
        "definite_miss", "both_present_unverified"
    }


def test_reject_path_escape_and_missing_frozen_hash(tmp_path):
    gallery = load_module()
    with pytest.raises(ValueError, match="unsafe"):
        gallery.safe_relative_image("../../secret.jpg")
    with pytest.raises(ValueError, match="unsafe"):
        gallery.safe_relative_image("C:/secret.jpg")
    run = tmp_path / "run"
    run.mkdir()
    (run / "frozen_config.json").write_text("{}")
    (run / "final_summary.json").write_text(json.dumps({"artifact_hashes": {}}))
    with pytest.raises(ValueError, match="frozen_config_sha256"):
        gallery.verify_frozen_run(run)


def test_frozen_run_provenance_accepts_only_matching_hashes(tmp_path):
    gallery = load_module()
    run = tmp_path / "run"
    (run / "protocol").mkdir(parents=True)
    (run / "frozen_config.json").write_text('{"roi_top":0.55}', encoding="utf-8")
    (run / "protocol" / "test_images.txt").write_text("/sample.jpg\n", encoding="utf-8")
    (run / "final_test_repaired.json").write_text("{}", encoding="utf-8")
    summary = {
        "artifact_hashes": {
            "frozen_config_sha256": gallery.sha256(run / "frozen_config.json"),
            "test_list_sha256": gallery.sha256(run / "protocol" / "test_images.txt"),
        },
        "checkpoint": {"frozen": True, "test_used_for_selection": False},
        "dataset": {"split": "test", "evaluated_samples": 34680},
        "evaluator": {"raw_output_sha256": gallery.sha256(run / "final_test_repaired.json")},
    }
    (run / "final_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    assert gallery.verify_frozen_run(run) == summary
    (run / "final_test_repaired.json").write_text('{"tampered":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="raw evaluator hash mismatch"):
        gallery.verify_frozen_run(run)


def test_existing_output_is_rejected_before_any_source_scan(tmp_path):
    gallery = load_module()
    output = tmp_path / "gallery"
    output.mkdir()
    (output / "sentinel.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        gallery.build_gallery(tmp_path / "missing_run", tmp_path / "missing_data", output)
    assert (output / "sentinel.txt").read_text(encoding="utf-8") == "preserve"
