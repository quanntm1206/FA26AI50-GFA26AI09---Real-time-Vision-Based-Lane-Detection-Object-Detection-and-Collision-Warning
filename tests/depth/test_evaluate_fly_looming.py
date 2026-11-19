from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "evaluate_fly_looming.py"
CONFIG = ROOT / "configs" / "depth" / "fly_looming.yaml"
V2_CONFIG = ROOT / "configs" / "depth" / "fly_looming_v2.yaml"


def _load_module():
    spec = importlib.util.spec_from_file_location("evaluate_fly_looming", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _small_config(tmp_path: Path) -> Path:
    payload = json.loads(CONFIG.read_text(encoding="utf-8"))
    payload["input"]["width_px"] = 32
    payload["input"]["height_px"] = 24
    payload["development_grid"] = {
        "receptive_field_radii_normalized": [0.04],
        "gf_decay_seconds": [0.15],
        "persistence_frames": [3],
        "warning_score_thresholds": [0.50],
        "minimum_confidence_thresholds": [0.50],
    }
    path = tmp_path / "fly_looming.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _small_v2_config(tmp_path: Path) -> Path:
    payload = json.loads(V2_CONFIG.read_text(encoding="utf-8"))
    payload["input"]["width_px"] = 40
    payload["input"]["height_px"] = 30
    payload["development_grid"] = {
        "receptive_field_radii_normalized": [0.04],
        "gf_decay_seconds": [0.15],
        "persistence_frames": [3],
        "warning_score_thresholds": [0.08],
        "minimum_confidence_thresholds": [0.15],
    }
    path = tmp_path / "fly_looming_v2.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_rejects_sealed_test_split() -> None:
    module = _load_module()

    with pytest.raises(ValueError, match="sealed test split"):
        module.validate_split("test")


def test_dev_selection_uses_locked_safety_then_lead_then_latency_order() -> None:
    module = _load_module()
    rows = [
        {
            "candidate_id": "unsafe-high-recall",
            "eligible_for_fusion": False,
            "event_recall": 1.0,
            "false_warning_increase_relative": 0.01,
            "warning_lead_frames": 9.0,
            "runtime_p95_ms": 1.0,
        },
        {
            "candidate_id": "slower",
            "event_recall": 0.8,
            "false_warning_increase_relative": 0.05,
            "warning_lead_frames": 4.0,
            "runtime_p95_ms": 3.0,
        },
        {
            "candidate_id": "winner",
            "event_recall": 0.8,
            "false_warning_increase_relative": 0.05,
            "warning_lead_frames": 4.0,
            "runtime_p95_ms": 2.0,
        },
    ]

    selected = module.select_dev_candidate(rows, false_warning_cap_relative=0.10)

    assert selected["candidate_id"] == "winner"


def test_synthetic_run_writes_complete_evidence_bundle(tmp_path: Path) -> None:
    module = _load_module()
    config_path = _small_config(tmp_path)

    run_dir = module.run_experiment(
        source="synthetic",
        split="dev",
        run_id="unit-synthetic",
        artifact_root=tmp_path / "artifacts",
        config_path=config_path,
        runtime_warmup_frames=1,
        runtime_measured_frames=3,
        runtime_repeats=2,
        quick_smoke=True,
    )

    expected_files = {
        "config.json",
        "data_manifest.json",
        "predictions.jsonl",
        "metrics.json",
        "ablations.json",
        "runtime.json",
        "final_summary.json",
    }
    assert expected_files <= {path.name for path in run_dir.iterdir()}
    assert (run_dir / "failure_cases").is_dir()
    assert (run_dir / "failure_cases" / "ego_motion.json").is_file()
    assert (run_dir / "failure_cases" / "partial_occlusion.md").is_file()

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "dev"
    assert summary["f1b_quantitative_ttc"]["status"] == "incomplete"
    assert summary["conclusion"] in {"reject", "qualitative_only"}
    assert summary["source_hashes"]["config_sha256"]
    assert summary["source_hashes"]["looming_module_sha256"]
    assert summary["event_metrics"]
    assert summary["runtime"]["protocol"]["measured_frames"] == 3

    ablations = json.loads((run_dir / "ablations.json").read_text(encoding="utf-8"))
    assert {row["name"] for row in ablations["runs"]} == {
        "no_multiplicative_integration",
        "no_population_voting",
        "no_gf_temporal_accumulation",
        "no_local_surround_normalization",
        "emd_replaced_by_optical_flow_divergence",
        "global_vs_per_track",
        "fusion_without_ego_path_gate",
    }


def test_manifest_without_verified_timebase_reports_frames_not_seconds(tmp_path: Path) -> None:
    module = _load_module()
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {
            "dataset": "KITTI Tracking",
            "sequence_id": "0000",
            "frame_id": f"{index:06d}",
            "frame_index": index,
            "split": "val",
            "image": f"missing/{index:06d}.png",
            "timestamp_seconds": None,
            "timestamp_status": "not_in_downloaded_package",
        }
        for index in range(2)
    ]
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    frozen = tmp_path / "frozen.json"
    config_path = _small_config(tmp_path)
    frozen.write_text(
        json.dumps(
            {
                "schema": "fly_looming_frozen_parameters",
                "status": "complete",
                "source": "manifest",
                "selection_split": "dev",
                "parameters": {
                    "receptive_field_radius_normalized": 0.04,
                    "gf_decay_seconds": 0.15,
                    "persistence_frames": 3,
                    "warning_score_threshold": 0.5,
                    "minimum_confidence_threshold": 0.5,
                },
                "dev_data_hash": "a" * 64,
                "config_sha256": module._sha256_file(config_path),
                "core_sha256": module._sha256_file(
                    ROOT / "src" / "adas_baselines" / "depth" / "looming.py"
                ),
                "evaluator_sha256": module._sha256_file(SCRIPT),
                "revision": module._git_revision(),
            }
        ),
        encoding="utf-8",
    )

    run_dir = module.run_experiment(
        source="manifest",
        split="val",
        run_id="unit-manifest",
        artifact_root=tmp_path / "artifacts",
        config_path=config_path,
        manifest_path=manifest,
        frozen_parameters_path=frozen,
        runtime_warmup_frames=0,
        runtime_measured_frames=1,
        runtime_repeats=1,
        quick_smoke=True,
    )

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "warning_lead_time_seconds" not in metrics
    assert metrics["warning_lead_frames"] is None
    assert metrics["coverage"]["evaluable_event_fraction"] == 0.0
    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {row["fused_warning"] for row in predictions} == {"unknown"}
    assert all("ttc_seconds" not in row for row in predictions)


def test_invalid_val_request_does_not_leave_partial_run_directory(tmp_path: Path) -> None:
    module = _load_module()

    with pytest.raises(ValueError, match="requires --frozen-parameters"):
        module.run_experiment(
            source="synthetic",
            split="val",
            run_id="invalid-val",
            artifact_root=tmp_path / "artifacts",
            config_path=_small_config(tmp_path),
            runtime_warmup_frames=0,
            runtime_measured_frames=1,
            runtime_repeats=1,
            quick_smoke=True,
        )

    assert not (tmp_path / "artifacts" / "invalid-val").exists()


def test_orchestrated_run_can_reuse_only_launcher_owned_files(tmp_path: Path) -> None:
    module = _load_module()
    config_path = _small_config(tmp_path)
    artifact_root = tmp_path / "artifacts"
    run_dir = artifact_root / "orchestrated"
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    (logs / "run.log").write_text("worker_started\n", encoding="utf-8")
    (run_dir / "launcher_metadata.json").write_text("{}\n", encoding="utf-8")
    (run_dir / "run_status.json").write_text("{}\n", encoding="utf-8")
    (run_dir / "worker.lock").write_text("locked\n", encoding="utf-8")

    result = module.run_experiment(
        source="synthetic",
        split="dev",
        run_id="orchestrated",
        artifact_root=artifact_root,
        config_path=config_path,
        runtime_warmup_frames=0,
        runtime_measured_frames=1,
        runtime_repeats=1,
        quick_smoke=True,
        allow_orchestrated_run_dir=True,
    )

    assert result == run_dir
    assert (run_dir / "final_summary.json").is_file()
    assert (logs / "run.log").read_text(encoding="utf-8") == "worker_started\n"


def test_orchestrated_run_rejects_unknown_existing_content(tmp_path: Path) -> None:
    module = _load_module()
    config_path = _small_config(tmp_path)
    artifact_root = tmp_path / "artifacts"
    run_dir = artifact_root / "orchestrated"
    run_dir.mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text("stale\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="unexpected existing content"):
        module.run_experiment(
            source="synthetic",
            split="dev",
            run_id="orchestrated",
            artifact_root=artifact_root,
            config_path=config_path,
            runtime_warmup_frames=0,
            runtime_measured_frames=1,
            runtime_repeats=1,
            quick_smoke=True,
            allow_orchestrated_run_dir=True,
        )


def test_frozen_parameters_can_be_loaded_from_dev_config_artifact(tmp_path: Path) -> None:
    module = _load_module()
    selected = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }
    artifact = tmp_path / "config.json"
    artifact.write_text(json.dumps({"selected_parameters": selected}), encoding="utf-8")

    assert module._load_frozen_parameters(artifact) == selected


def test_synthetic_dev_and_val_sequence_ids_are_disjoint() -> None:
    module = _load_module()

    dev = module._build_synthetic_corpus(32, 24, split="dev")
    val = module._build_synthetic_corpus(32, 24, split="val")

    assert {item.name for item in dev}.isdisjoint({item.name for item in val})


def test_f0_gate_checks_named_controls_not_only_aggregate_recall() -> None:
    module = _load_module()
    metrics = {
        "variants": {"B3": {"event_recall": 1.0, "false_warning_events": 0}},
        "synthetic_cases": {"present": {}},
        "synthetic_response_summary": {
            "dev:approaching_square": {"dangerous_event": True, "max_score": 0.8},
            "dev:lateral_translation": {"dangerous_event": False, "max_score": 0.1},
            "dev:camera_rotation_and_shake": {"dangerous_event": False, "max_score": 0.2},
        },
        "event_outcome_by_sequence": {
            "dev:receding_object": {"B3": False},
            "dev:brightness_flicker": {"B3": True},
        },
    }

    assert module._f0_gate_passed(metrics) is False


def test_f0_can_pass_without_event_warning_recall() -> None:
    module = _load_module()
    metrics = {
        "variants": {"B3": {"event_recall": 0.0, "false_warning_events": 0}},
        "synthetic_cases": {"present": {}},
        "synthetic_response_summary": {
            "dev:approaching_square": {"dangerous_event": True, "max_score": 0.8},
            "dev:lateral_translation": {"dangerous_event": False, "max_score": 0.1},
            "dev:camera_rotation_and_shake": {"dangerous_event": False, "max_score": 0.2},
        },
        "event_outcome_by_sequence": {
            "dev:receding_object": {"B3": False},
            "dev:brightness_flicker": {"B3": False},
        },
        "two_object_differential": {
            "dev:two_approaching_objects": {"faster_exceeds_slower": True}
        },
    }

    assert module._f0_gate_passed(metrics) is True


def test_f0_two_speed_differential_is_diagnostic_not_hard_gate() -> None:
    module = _load_module()
    metrics = {
        "variants": {"B3": {"event_recall": 0.0, "false_warning_events": 0}},
        "synthetic_cases": {"present": {}},
        "synthetic_response_summary": {
            "dev:approaching_square": {"dangerous_event": True, "max_score": 0.8},
            "dev:lateral_translation": {"dangerous_event": False, "max_score": 0.1},
            "dev:camera_rotation_and_shake": {"dangerous_event": False, "max_score": 0.2},
        },
        "event_outcome_by_sequence": {
            "dev:receding_object": {"B3": False},
            "dev:brightness_flicker": {"B3": False},
        },
        "two_object_differential": {
            "dev:two_approaching_objects": {"faster_exceeds_slower": False}
        },
    }

    assert module._f0_gate_passed(metrics) is True


def test_synthetic_dev_freeze_is_complete_and_accepted_by_val(tmp_path: Path) -> None:
    module = _load_module()
    config_path = _small_config(tmp_path)
    dev_dir = module.run_experiment(
        source="synthetic",
        split="dev",
        run_id="dev",
        artifact_root=tmp_path / "artifacts",
        config_path=config_path,
        runtime_warmup_frames=0,
        runtime_measured_frames=1,
        runtime_repeats=1,
        quick_smoke=True,
    )
    frozen = json.loads((dev_dir / "frozen_parameters.json").read_text(encoding="utf-8"))

    assert frozen["status"] == "complete"
    assert frozen["selection_variant"] in {"B1", "B2"}
    val_dir = module.run_experiment(
        source="synthetic",
        split="val",
        run_id="val",
        artifact_root=tmp_path / "artifacts",
        config_path=config_path,
        frozen_parameters_path=dev_dir / "frozen_parameters.json",
        runtime_warmup_frames=0,
        runtime_measured_frames=1,
        runtime_repeats=1,
        quick_smoke=True,
    )
    assert (val_dir / "final_summary.json").is_file()


def test_manifest_ablation_row_uses_b3_metrics_without_name_error() -> None:
    module = _load_module()
    metrics = {"variants": {"B3": {
        "event_recall": 0.5, "false_warning_events": 1,
        "warning_lead_frames": 2.0, "coverage": 0.8,
    }}}
    row = module._manifest_ablation_row("x", metrics, [], 1.2, {})
    assert row["event_recall"] == 0.5


def test_zero_recall_synthetic_f1a_rejects_despite_f0_pass() -> None:
    module = _load_module()
    metrics = {
        "variants": {
            "B2": {"event_recall": 0.0, "false_warning_events": 0, "coverage": 1.0},
            "B3": {"event_recall": 0.0, "false_warning_events": 0, "coverage": 1.0},
        },
        "coverage": {"evaluable_event_fraction": 1.0},
    }
    assert module._synthetic_f1a_status(metrics) == "failed"


def test_manifest_b1_is_global_ungated_and_never_forward_warning(tmp_path: Path) -> None:
    module = _load_module()
    image = tmp_path / "frame.pgm"
    image.write_text("P2\n4 4\n255\n" + "0 0 0 0\n" * 4, encoding="ascii")
    params = {
        "receptive_field_radius_normalized": 0.04, "gf_decay_seconds": 0.15,
        "persistence_frames": 3, "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }
    predictions, _, _ = module._evaluate_manifest_rows(
        [{"split": "dev", "sequence_id": "s", "frame_index": 0, "frame_id": "0", "image": "frame.pgm"}],
        parameters=params, manifest_path=tmp_path / "manifest.jsonl",
    )
    b1 = next(row for row in predictions if row["variant"] == "B1")
    assert b1["observation"]["in_ego_path"] is None
    assert b1["fused_warning"] == "unknown"
    assert "ungated_global_research_cue" in b1["reason_codes"]


def test_detector_only_runtime_does_not_complete_f1d() -> None:
    module = _load_module()
    params = {
        "receptive_field_radius_normalized": 0.04, "gf_decay_seconds": 0.15,
        "persistence_frames": 3, "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }
    runtime = module._benchmark_runtime(params, warmup=0, measured=1, repeats=1)
    assert runtime["detector_only_gate"]["passed"] in {True, False}
    assert runtime["full_f1d_gate"]["status"] == "incomplete"


@pytest.mark.parametrize(
    ("fresh", "association_stable", "in_ego_path"),
    [
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ],
)
def test_manifest_association_evidence_requires_fresh_stable_in_path_track(
    tmp_path: Path,
    fresh: bool,
    association_stable: bool,
    in_ego_path: bool,
) -> None:
    module = _load_module()
    image = tmp_path / "frame.pgm"
    image.write_text("P2\n4 4\n255\n" + "0 0 0 0\n" * 4, encoding="ascii")
    params = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }

    _, _, evidence = module._evaluate_manifest_rows(
        [{
            "split": "dev",
            "sequence_id": "s",
            "frame_id": "0",
            "frame_index": 0,
            "image": "frame.pgm",
            "tracks": [{
                "track_id": "lead",
                "bbox": [0, 0, 4, 4],
                "fresh": fresh,
                "association_stable": association_stable,
                "in_ego_path": in_ego_path,
            }],
        }],
        parameters=params,
        manifest_path=tmp_path / "manifest.jsonl",
    )

    assert evidence["track_frame_count"] == 0
    assert evidence["valid_association_sample_count"] == 0
    assert evidence["track_incremental_latency_p95_ms"] is None
    assert evidence["association_benchmark_status"] == "incomplete"


def test_full_f1d_gate_uses_combined_latency_and_all_resource_gates() -> None:
    module = _load_module()
    runtime = {
        "total_latency_ms": {
            "p95": 9.5,
            "includes_track_scoring": False,
        },
        "median_drift_fraction": 0.05,
        "process_rss_mb": {"peak_incremental": 20.0},
        "detector_only_gate": {"passed": True},
    }
    evidence = {
        "association_benchmark_status": "complete",
        "track_frame_count": 2,
        "decoded_frame_count": 2,
        "valid_association_sample_count": 2,
        "track_incremental_latency_p95_ms": 1.0,
    }

    gate = module._full_f1d_runtime_gate(runtime, evidence)

    assert gate["combined_end_to_end_p95_ms"] == pytest.approx(10.5)
    assert gate["status"] == "failed"
    assert gate["latency_gate_passed"] is False
    assert gate["rss_gate_passed"] is True
    assert gate["stability_gate_passed"] is True


def test_full_f1d_gate_does_not_double_count_included_track_scoring() -> None:
    module = _load_module()
    runtime = {
        "total_latency_ms": {
            "p95": 9.5,
            "includes_track_scoring": True,
        },
        "median_drift_fraction": 0.05,
        "process_rss_mb": {"peak_incremental": 20.0},
        "detector_only_gate": {"passed": True},
    }
    evidence = {
        "association_benchmark_status": "complete",
        "track_frame_count": 2,
        "decoded_frame_count": 2,
        "valid_association_sample_count": 2,
        "track_incremental_latency_p95_ms": 1.0,
    }

    gate = module._full_f1d_runtime_gate(runtime, evidence)

    assert gate["combined_end_to_end_p95_ms"] == pytest.approx(9.5)
    assert gate["status"] == "passed"
    assert gate["association_latency_added_to_total"] is False


def test_full_f1d_gate_is_incomplete_without_valid_association_evidence() -> None:
    module = _load_module()
    runtime = {
        "total_latency_ms": {"p95": 1.0, "includes_track_scoring": True},
        "median_drift_fraction": 0.01,
        "process_rss_mb": {"peak_incremental": 1.0},
        "detector_only_gate": {"passed": True},
    }
    evidence = {
        "association_benchmark_status": "incomplete",
        "track_frame_count": 0,
        "decoded_frame_count": 1,
        "valid_association_sample_count": 0,
        "track_incremental_latency_p95_ms": None,
    }

    gate = module._full_f1d_runtime_gate(runtime, evidence)

    assert gate["status"] == "incomplete"
    assert gate["combined_end_to_end_p95_ms"] is None


def test_manifest_validation_checks_all_rows_before_sampling(tmp_path: Path) -> None:
    module = _load_module()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"split": "dev", "sequence_id": "a", "frame_id": "0"})
        + "\n"
        + json.dumps({"split": "test", "sequence_id": "sealed", "frame_id": "0"})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sealed test split"):
        module._load_manifest(manifest, split="dev", max_records=1)


def test_video_manifest_rows_use_video_identity_for_duplicate_checks(tmp_path: Path) -> None:
    module = _load_module()
    manifest = tmp_path / "videos.jsonl"
    manifest.write_text(
        json.dumps({"split": "val", "video_id": "1", "video": "a.mp4"})
        + "\n"
        + json.dumps({"split": "val", "video_id": "2", "video": "b.mp4"})
        + "\n",
        encoding="utf-8",
    )

    assert len(module._load_manifest(manifest, split="val", max_records=None)) == 2


def test_manifest_image_and_tracks_drive_b0_b1_b2_b3(tmp_path: Path) -> None:
    module = _load_module()
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for index, size in enumerate((4, 6, 8, 10, 12, 14)):
        pixels = [[0] * 32 for _ in range(24)]
        left, top = 16 - size // 2, 12 - size // 2
        for y in range(top, min(24, top + size)):
            for x in range(left, min(32, left + size)):
                pixels[y][x] = 255
        path = image_dir / f"{index}.pgm"
        path.write_text(
            "P2\n32 24\n255\n" + "\n".join(" ".join(map(str, row)) for row in pixels),
            encoding="ascii",
        )

    rows = [
        {
            "split": "dev",
            "dataset": "enriched",
            "sequence_id": "seq",
            "frame_id": str(index),
            "frame_index": index,
            "image": str(Path("images") / f"{index}.pgm"),
            "base_warning": "caution",
            "dangerous_event": True,
            "tracks": [
                {
                    "track_id": "lead",
                    "bbox": [16 - size // 2, 12 - size // 2, 16 + size // 2, 12 + size // 2],
                    "fresh": True,
                    "association_stable": True,
                    "in_ego_path": True,
                }
            ],
        }
        for index, size in enumerate((4, 6, 8, 10, 12, 14))
    ]
    params = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.1,
        "minimum_confidence_threshold": 0.1,
    }

    predictions, metrics, evidence = module._evaluate_manifest_rows(
        rows,
        parameters=params,
        manifest_path=tmp_path / "manifest.jsonl",
    )

    final_rows = [row for row in predictions if row["frame_index"] == 5]
    assert {row["variant"] for row in final_rows} == {"B0", "B1", "B2", "B3"}
    assert next(row for row in final_rows if row["variant"] == "B0")["fused_warning"] == "caution"
    assert next(row for row in final_rows if row["variant"] == "B1")["observation"]
    assert next(row for row in final_rows if row["variant"] == "B2")["track_observations"]
    assert next(row for row in final_rows if row["variant"] == "B3")["base_warning"] == "caution"
    assert evidence["decoded_frame_count"] == 6
    assert evidence["track_frame_count"] == 6
    assert evidence["valid_association_sample_count"] == 6
    assert evidence["track_incremental_latency_p95_ms"] is not None
    assert evidence["association_benchmark_status"] == "complete"
    assert metrics["coverage"]["decoded_frame_fraction"] == 1.0


def test_manifest_without_base_warning_keeps_b0_and_b3_unevaluable(tmp_path: Path) -> None:
    module = _load_module()
    image = tmp_path / "frame.pgm"
    image.write_text("P2\n4 4\n255\n" + "0 0 0 0\n" * 4, encoding="ascii")
    params = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }
    predictions, _, _ = module._evaluate_manifest_rows(
        [{"split": "dev", "sequence_id": "s", "frame_id": "0", "frame_index": 0, "image": "frame.pgm"}],
        parameters=params,
        manifest_path=tmp_path / "manifest.jsonl",
    )

    by_variant = {row["variant"]: row for row in predictions}
    assert by_variant["B0"]["fused_warning"] == "unknown"
    assert "base_warning_unavailable" in by_variant["B0"]["reason_codes"]
    assert by_variant["B3"]["fused_warning"] == "unknown"
    assert "base_warning_unavailable" in by_variant["B3"]["reason_codes"]


def test_b3_preserves_baseline_when_auxiliary_evidence_is_missing(tmp_path: Path) -> None:
    module = _load_module()
    params = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }
    predictions, _, _ = module._evaluate_manifest_rows(
        [{
            "split": "dev",
            "sequence_id": "s",
            "frame_id": "0",
            "frame_index": 0,
            "image": "missing.png",
            "base_warning": "warning",
            "dangerous_event": True,
        }],
        parameters=params,
        manifest_path=tmp_path / "manifest.jsonl",
    )

    by_variant = {row["variant"]: row for row in predictions}
    assert by_variant["B0"]["fused_warning"] == "warning"
    assert by_variant["B3"]["fused_warning"] == "warning"
    assert "auxiliary_cue_unknown" in by_variant["B3"]["reason_codes"]


def test_generic_label_is_not_treated_as_collision_event() -> None:
    module = _load_module()

    assert module._record_dangerous_event(
        {"label": 1}, {"frame_index": 0}
    ) is None
    assert module._record_dangerous_event(
        {"collision": True}, {"frame_index": 0}
    ) is True


def test_warning_after_event_onset_does_not_count_as_detection() -> None:
    module = _load_module()
    predictions = []
    for frame_index, dangerous in enumerate((False, True, True)):
        for variant in module.VARIANTS:
            predictions.append({
                "sequence_id": "s",
                "frame_index": frame_index,
                "variant": variant,
                "dangerous_event": dangerous,
                "fused_warning": "warning" if frame_index == 2 else "safe",
                "timestamp_seconds": None,
            })

    metrics = module._manifest_event_metrics(predictions)

    assert metrics["variants"]["B3"]["event_recall"] == 0.0
    assert metrics["variants"]["B3"]["warning_lead_frames"] is None


def test_timebase_requires_explicit_provenance_and_monotonic_sequences() -> None:
    module = _load_module()
    rows = [
        {"sequence_id": "s", "timestamp_seconds": 0.0, "timestamp_status": "verified"},
        {"sequence_id": "s", "timestamp_seconds": 0.1, "timestamp_status": "verified"},
    ]
    assert module._timestamps_verified(rows) is True
    assert module._timestamps_verified([{**rows[0], "timestamp_status": ""}, rows[1]]) is False
    assert module._timestamps_verified([rows[1], rows[0]]) is False


def test_short_runtime_protocol_requires_explicit_quick_smoke(tmp_path: Path) -> None:
    module = _load_module()
    config_path = tmp_path / "canonical.json"
    config_path.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(ValueError, match="quick-smoke"):
        module.run_experiment(
            source="synthetic",
            split="dev",
            run_id="too-short",
            artifact_root=tmp_path / "artifacts",
            config_path=config_path,
            runtime_warmup_frames=0,
            runtime_measured_frames=1,
            runtime_repeats=1,
        )


def test_ablation_ids_match_frozen_config() -> None:
    module = _load_module()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    assert tuple(config["phases"]["F1C"]["ablations"]) == module.ABLATION_NAMES


def test_val_rejects_frozen_bundle_with_wrong_config_linkage(tmp_path: Path) -> None:
    module = _load_module()
    config_path = _small_config(tmp_path)
    bundle = {
        "schema": "fly_looming_frozen_parameters",
        "status": "complete",
        "source": "manifest",
        "selection_split": "dev",
        "parameters": {
            "receptive_field_radius_normalized": 0.04,
            "gf_decay_seconds": 0.15,
            "persistence_frames": 3,
            "warning_score_threshold": 0.5,
            "minimum_confidence_threshold": 0.5,
        },
        "dev_data_hash": "a" * 64,
        "config_sha256": "b" * 64,
        "revision": module._git_revision(),
    }
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ValueError, match="config hash"):
        module._load_and_validate_frozen_bundle(
            path,
            source="manifest",
            config_path=config_path,
        )


def test_receptive_field_grid_does_not_change_emd_search_radius() -> None:
    module = _load_module()
    base = {
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }
    small = module._make_detector_config(
        {**base, "receptive_field_radius_normalized": 0.04}, 200, 150
    )
    large = module._make_detector_config(
        {**base, "receptive_field_radius_normalized": 0.12}, 200, 150
    )

    assert small.motion_search_radius == large.motion_search_radius == 4
    assert small.receptive_field_radius_normalized == 0.04
    assert large.receptive_field_radius_normalized == 0.12


def test_false_warning_relative_increase_is_computed_against_b0() -> None:
    module = _load_module()
    predictions = []
    for sequence, b0, b3 in (("a", True, True), ("b", True, True), ("c", False, True)):
        for variant, positive in (("B0", b0), ("B1", False), ("B2", False), ("B3", b3)):
            predictions.append(
                {
                    "sequence_id": sequence,
                    "frame_index": 0,
                    "variant": variant,
                    "dangerous_event": False,
                    "fused_warning": "warning" if positive else "safe",
                    "timestamp_seconds": None,
                }
            )

    metrics = module._manifest_event_metrics(predictions)

    assert metrics["variants"]["B3"]["false_warning_events"] == 3
    assert metrics["variants"]["B3"]["false_warning_increase_relative_vs_b0"] == 0.5


@pytest.mark.skipif(sys.platform != "win32", reason="Windows RSS implementation")
def test_windows_rss_probe_returns_measured_memory() -> None:
    module = _load_module()

    rss = module._rss_mb()

    assert rss is not None
    assert rss > 0


def test_f1a_requires_real_safety_improvement_not_only_non_regression() -> None:
    module = _load_module()
    common = {
        "coverage": {
            "decoded_frame_fraction": 1.0,
            "evaluable_event_fraction": 1.0,
        },
        "variants": {
            "B0": {"coverage": 1.0, "event_recall": 0.8, "missed_danger_rate": 0.2, "warning_lead_frames": 2.0},
            "B3": {
                "coverage": 1.0,
                "event_recall": 0.8,
                "missed_danger_rate": 0.2,
                "warning_lead_frames": 2.0,
                "false_warning_increase_relative_vs_b0": 0.0,
                "baseline_warning_suppression_count": 0,
            },
        },
    }
    manifest = {"evaluation_evidence": {"track_frame_count": 10, "decoded_frame_count": 10}}

    assert module._manifest_f1a_status(common, manifest) == "failed"
    improved = json.loads(json.dumps(common))
    improved["variants"]["B3"]["event_recall"] = 0.9
    improved["variants"]["B3"]["missed_danger_rate"] = 0.1
    assert module._manifest_f1a_status(improved, manifest) == "passed"


def test_track_coverage_counts_only_explicit_safety_metadata() -> None:
    module = _load_module()
    assert module._parse_tracks({"tracks": [{"track_id": "x", "bbox": [0, 0, 10, 10]}]}) == []
    parsed = module._parse_tracks({
        "tracks": [{
            "track_id": "x",
            "bbox": [0, 0, 10, 10],
            "in_ego_path": True,
            "fresh": False,
            "association_stable": True,
        }]
    })
    assert len(parsed) == 1
    assert parsed[0]["fresh"] is False


def test_runtime_association_is_null_when_no_association_work() -> None:
    module = _load_module()
    params = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.5,
        "minimum_confidence_threshold": 0.5,
    }
    result = module._benchmark_runtime(params, warmup=0, measured=1, repeats=1)
    assert result["stage_latency_ms"]["association_mean"] is None
    assert result["stage_latency_ms"]["association_status"] == "not_applicable"


def test_gallery_cannot_claim_complete_without_structured_failure_media(tmp_path: Path) -> None:
    module = _load_module()
    fake_media = tmp_path / "frame.png"
    fake_media.write_bytes(b"not-used")
    predictions = [{
        "sequence_id": "camera_rotation_and_shake",
        "frame_id": "1",
        "variant": "B3",
        "dangerous_event": False,
        "fused_warning": "safe",
        "media_path": str(fake_media),
        "failure_tags": [],
    }]

    result = module._write_failure_taxonomy(tmp_path / "gallery", predictions)

    assert result["complete"] is False
    assert result["gallery_images_available"] is False
    assert all(row["image_file"] is None for row in result["required_categories"])


def test_complete_gallery_has_media_and_no_contradictory_flag(tmp_path: Path) -> None:
    module = _load_module()
    categories = (
        "ego_motion", "curve", "overtaking", "cross_traffic", "shadows",
        "glare", "textureless_object", "track_switch", "partial_occlusion",
    )
    predictions = []
    for index, category in enumerate(categories):
        media = tmp_path / f"{category}.png"
        media.write_bytes(b"real-fixture")
        predictions.append({
            "sequence_id": "s",
            "frame_id": str(index),
            "variant": "B3",
            "dangerous_event": False,
            "fused_warning": "warning",
            "media_path": str(media),
            "failure_tags": [category],
        })

    result = module._write_failure_taxonomy(tmp_path / "gallery", predictions)

    assert result["complete"] is True
    assert result["gallery_images_available"] is True
    assert all(row["image_file"] for row in result["required_categories"])


def test_cli_path_output_is_safe_for_cp1252_console() -> None:
    module = _load_module()
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")

    module._print_path_safely(Path("E:/Đồ án/artifacts/run"), stream=stream)
    stream.flush()

    assert b"artifacts" in raw.getvalue()
    assert b"\\u0110" in raw.getvalue()


def test_v2_config_uses_exact_locked_grid_and_is_version_aware() -> None:
    module = _load_module()
    v1 = json.loads(CONFIG.read_text(encoding="utf-8"))
    v2 = json.loads(V2_CONFIG.read_text(encoding="utf-8"))

    module._validate_experiment_config(v1)
    module._validate_experiment_config(v2)

    assert module._protocol_version(v1) == "v1"
    assert module._protocol_version(v2) == "v2"
    assert v2["confidence_model"]["id"] == "residual_directional_v2"
    assert v2["development_grid"] == {
        "receptive_field_radii_normalized": [0.04, 0.08, 0.12],
        "gf_decay_seconds": [0.15, 0.30, 0.60],
        "persistence_frames": [2, 3, 5],
        "warning_score_thresholds": [0.08, 0.12, 0.18, 0.25, 0.35],
        "minimum_confidence_thresholds": [0.15, 0.30, 0.50],
    }


def test_v2_physical_corpus_has_24_frames_15_fps_and_disjoint_parameters() -> None:
    module = _load_module()
    dev = module._build_synthetic_corpus(80, 60, split="dev", protocol_version="v2")
    val = module._build_synthetic_corpus(80, 60, split="val", protocol_version="v2")

    assert {sequence.name for sequence in dev}.isdisjoint(sequence.name for sequence in val)
    assert all(len(sequence.frames) == 24 for sequence in (*dev, *val))
    assert all(
        timestamp_b - timestamp_a == pytest.approx(1 / 15)
        for sequence in (*dev, *val)
        for timestamp_a, timestamp_b in zip(sequence.timestamps, sequence.timestamps[1:])
    )
    assert dev[0].synthetic_seed == 17
    assert val[0].synthetic_seed == 29
    assert {sequence.initial_distance_m for sequence in dev if sequence.dangerous_event} != {
        sequence.initial_distance_m for sequence in val if sequence.dangerous_event
    }


def test_v2_projected_approach_uses_physical_ttc_and_records_event_onset() -> None:
    module = _load_module()
    sequences = module._build_synthetic_corpus(120, 90, split="dev", protocol_version="v2")
    approach = next(
        sequence for sequence in sequences
        if ":approaching_square:" in sequence.name and sequence.event_onset_frame is not None
    )
    widths = [box[2] - box[0] for box in approach.boxes]

    assert all(later >= earlier for earlier, later in zip(widths, widths[1:]))
    assert approach.event_onset_frame is not None
    assert approach.synthetic_ttc_seconds[approach.event_onset_frame] <= 3.0
    if approach.event_onset_frame:
        assert approach.synthetic_ttc_seconds[approach.event_onset_frame - 1] > 3.0
    assert approach.trajectory_model == "constant_approach"


def test_v2_corpus_covers_required_cases_and_approach_then_recession() -> None:
    module = _load_module()
    sequences = module._build_synthetic_corpus(200, 150, split="dev", protocol_version="v2")
    names = {sequence.name.split(":")[1] for sequence in sequences}

    assert {
        "approaching_square",
        "approaching_circle",
        "textured_approach",
        "textureless_approach",
        "two_objects_approaching_different_speeds",
        "receding_object",
        "lateral_translation",
        "camera_rotation_and_shake",
        "global_brightness_flicker",
        "approach_then_recession",
    } <= names
    reversal = next(
        sequence for sequence in sequences if ":approach_then_recession:" in sequence.name
    )
    reversal_frame = json.loads(V2_CONFIG.read_text(encoding="utf-8"))["synthetic_v2"][
        "scenario_expansion"
    ]["case_definitions"]["approach_then_recession"]["trajectory"]["reversal_frame"]
    assert reversal.recession_onset_frame == reversal_frame
    widths = [box[2] - box[0] for box in reversal.boxes]
    onset = reversal.recession_onset_frame
    assert widths[onset] >= widths[onset - 1]
    assert all(a >= b for a, b in zip(widths[onset:], widths[onset + 1:]))


def test_v2_corpus_expands_26_indexed_scenarios_with_locked_case_semantics() -> None:
    module = _load_module()
    sequences = module._build_synthetic_corpus(80, 60, split="dev", protocol_version="v2")

    assert len(sequences) == 26
    assert len({sequence.name for sequence in sequences}) == 26
    assert all(sequence.name == f"dev:{sequence.name.split(':')[1]}:{sequence.scenario_index:02d}"
               for sequence in sequences)
    textureless = [sequence for sequence in sequences if ":textureless_approach:" in sequence.name]
    textured = [sequence for sequence in sequences if ":textured_approach:" in sequence.name]
    rotation = next(sequence for sequence in sequences if ":camera_rotation_and_shake:" in sequence.name)
    dual = [sequence for sequence in sequences if ":two_objects_approaching_different_speeds:" in sequence.name]
    assert all(sequence.texture_id == "__textureless_uniform__" for sequence in textureless)
    assert all(sequence.texture_id.startswith("dev_") for sequence in textured)
    assert rotation.camera_motion_id == "dev_rotation_shake"
    split_speeds = set(
        json.loads(V2_CONFIG.read_text(encoding="utf-8"))["synthetic_v2"]["splits"]["dev"][
            "closing_speed_mps"
        ]
    )
    assert all(sequence.closing_speed_mps in split_speeds for sequence in dual)
    assert all(sequence.event_onset_frame is not None for sequence in dual)
    assert all(sequence.synthetic_ttc_seconds[sequence.event_onset_frame] <= 3.0 for sequence in dual)


def test_v2_corpus_manifest_hash_covers_pixels_and_event_domain_metadata() -> None:
    module = _load_module()
    first = module._build_synthetic_corpus(80, 60, split="dev", protocol_version="v2")
    second = module._build_synthetic_corpus(80, 60, split="dev", protocol_version="v2")

    first_manifest = module._synthetic_manifest(first, "dev")
    second_manifest = module._synthetic_manifest(second, "dev")
    assert first_manifest["manifest_sha256"] == second_manifest["manifest_sha256"]
    assert first_manifest["sequence_count"] == 26
    first_row = first_manifest["sequences"][0]
    assert len(first_row["frames_sha256"]) == 64
    assert "event_onset_frame" in first_row
    assert "recession_onset_frame" in first_row
    assert "closing_speed_mps" in first_row

    changed_frame = tuple(
        tuple((pixel + 1) % 256 if y == 0 and x == 0 else pixel for x, pixel in enumerate(row))
        for y, row in enumerate(first[0].frames[0])
    )
    changed_sequence = first[0]._replace(frames=(changed_frame, *first[0].frames[1:]))
    changed_manifest = module._synthetic_manifest((changed_sequence, *first[1:]), "dev")
    assert changed_manifest["manifest_sha256"] != first_manifest["manifest_sha256"]


def test_v2_dual_object_event_recall_uses_fast_track_not_slow_track() -> None:
    module = _load_module()
    sequence = next(
        sequence
        for sequence in module._build_synthetic_corpus(80, 60, split="dev", protocol_version="v2")
        if ":two_objects_approaching_different_speeds:" in sequence.name
    )
    parameters = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.60,
        "persistence_frames": 3,
        "warning_score_threshold": 0.08,
        "minimum_confidence_threshold": 0.15,
        "confidence_model": "residual_directional_v2",
    }

    def score_track(detector, bounds, *, track_id, **_kwargs):
        slow_track = track_id.endswith(":primary")
        return module.LoomingObservation(
            timestamp_seconds=detector._timestamp,
            track_id=track_id,
            looming_score=0.9 if slow_track else 0.0,
            confidence=0.9,
            angular_expansion_rate=1.0 if slow_track else 0.0,
            in_ego_path=True,
            reason="looming_persistent" if slow_track else "no_looming",
        )

    with patch.object(module.LoomingDetector, "score_region", autospec=True, side_effect=score_track):
        predictions, metrics, signal_cache = module._evaluate_synthetic([sequence], parameters)

    assert metrics["event_outcome_by_sequence"][sequence.name]["B2"] is False
    assert metrics["variants"]["B2"]["event_recall"] == 0.0
    assert metrics["synthetic_cases"][sequence.name]["event_target_role"] == "secondary_fast"
    assert any(
        row["variant"] == "B2"
        and row["fused_warning"] == "rapid_approach"
        and row["event_target_role"] == "secondary_fast"
        for row in predictions
    )
    cached_metrics = module._metrics_from_signal_cache(signal_cache, [sequence], parameters)
    assert cached_metrics["event_recall"] == 0.0


def test_zero_recall_candidate_cannot_be_frozen_as_usable() -> None:
    module = _load_module()
    rows = [{
        "candidate_id": "zero",
        "eligible_for_fusion": True,
        "event_recall": 0.0,
        "false_warning_increase_relative": 0.0,
        "warning_lead_frames": None,
        "runtime_p95_ms": 1.0,
    }]

    with pytest.raises(ValueError, match="positive development recall"):
        module.select_dev_candidate(rows)


def test_v2_dev_selection_saves_every_grid_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_module()
    config = json.loads(V2_CONFIG.read_text(encoding="utf-8"))
    dummy_sequence = object()
    monkeypatch.setattr(module, "_build_synthetic_corpus", lambda *args, **kwargs: (dummy_sequence,))
    monkeypatch.setattr(module, "_collect_track_signals", lambda *args, **kwargs: {"s": []})
    monkeypatch.setattr(module, "_percentile", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(
        module,
        "_metrics_from_signal_cache",
        lambda *args, **kwargs: {
            "event_recall": 1.0,
            "false_warning_increase_relative": 0.0,
            "false_warning_events": 0,
            "warning_lead_frames": 3.0,
        },
    )

    parameters, evidence = module._select_on_development(config)

    assert evidence[0]["selection_status"] == "complete"
    assert len(evidence[1:]) == 3 * 3 * 3 * 5 * 3
    assert parameters["confidence_model"] == "residual_directional_v2"
    assert all(row["protocol_version"] == "v2" for row in evidence[1:])


def test_v2_frozen_bundle_requires_protocol_confidence_and_selection_provenance(
    tmp_path: Path,
) -> None:
    module = _load_module()
    config_path = _small_v2_config(tmp_path)
    parameters = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.08,
        "minimum_confidence_threshold": 0.15,
        "confidence_model": "residual_directional_v2",
    }
    bundle = {
        "schema": "fly_looming_frozen_parameters",
        "schema_version": 2,
        "status": "complete",
        "source": "synthetic",
        "selection_split": "dev",
        "parameters": parameters,
        "dev_data_hash": "d" * 64,
        "config_sha256": module._sha256_file(config_path),
        "core_sha256": module._sha256_file(ROOT / "src/adas_baselines/depth/looming.py"),
        "evaluator_sha256": module._sha256_file(SCRIPT),
        "revision": module._git_revision(),
        "protocol_version": "v2",
        "confidence_model": "residual_directional_v2",
        "selected_candidate_id": "candidate",
    }
    path = tmp_path / "frozen_parameters.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")

    loaded, loaded_bundle = module._load_and_validate_frozen_bundle(
        path, source="synthetic", config_path=config_path
    )

    assert loaded["confidence_model"] == "residual_directional_v2"
    assert loaded_bundle["protocol_version"] == "v2"
    del bundle["confidence_model"]
    path.write_text(json.dumps(bundle), encoding="utf-8")
    with pytest.raises(ValueError, match="confidence model provenance"):
        module._load_and_validate_frozen_bundle(path, source="synthetic", config_path=config_path)


def test_v2_prediction_rows_include_protocol_and_score_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_module()
    sequences = module._build_synthetic_corpus(40, 30, split="dev", protocol_version="v2")
    parameters = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.15,
        "persistence_frames": 3,
        "warning_score_threshold": 0.08,
        "minimum_confidence_threshold": 0.15,
        "confidence_model": "residual_directional_v2",
    }

    predictions, metrics, _ = module._evaluate_synthetic(sequences[:1], parameters)

    assert predictions
    assert all(row["protocol_version"] == "v2" for row in predictions)
    assert all(row["confidence_model"] == "residual_directional_v2" for row in predictions)
    observed = [row for row in predictions if row.get("observation")]
    assert observed
    assert all("score_diagnostics" in row for row in observed)
    diagnostic_rows = [row["score_diagnostics"] for row in observed if row["score_diagnostics"]]
    assert diagnostic_rows
    assert all("raw_residual_expansion" in row for row in diagnostic_rows)
    assert all("normalized_gf_drive" in row for row in diagnostic_rows)
    assert metrics["score_distributions"]["approaching"]["score"]["count"] > 0


def test_v2_validation_gate_requires_exact_safety_and_runtime_conditions() -> None:
    module = _load_module()
    metrics = {
        "v2_gate_evidence": {
            "approaching_sequence_count": 5,
            "detected_approaching_sequence_count": 5,
            "control_warning_count": 0,
            "post_recession_warning_count": 0,
            "post_warmup_coverage": 1.0,
            "warning_lead_frames": [1, 3, 5, 4, 3],
            "b0_suppression_count": 0,
        }
    }
    runtime = {
        "protocol": {"warmup_frames": 50, "measured_frames": 1000, "repeats": 3},
        "detector_only_gate": {"passed": True},
        "total_latency_ms": {"p95": 9.0},
        "process_rss_mb": {"peak_incremental": 10.0},
        "median_drift_fraction": 0.05,
    }

    passed = module._v2_validation_gate(metrics, runtime)

    assert passed["status"] == "passed"
    assert passed["conclusion"] == "qualitative_only"
    metrics["v2_gate_evidence"]["control_warning_count"] = 1
    failed = module._v2_validation_gate(metrics, runtime)
    assert failed["status"] == "failed"
    assert failed["conclusion"] == "reject"


def test_v2_comparison_outputs_json_and_markdown_without_overwriting_v1(tmp_path: Path) -> None:
    module = _load_module()
    v1_path = tmp_path / "v1" / "final_summary.json"
    v1_path.parent.mkdir()
    v1_payload = {
        "protocol_version": "v1",
        "event_metrics": {"B2": {"event_recall": 0.0, "false_warning_events": 0}},
        "runtime": {"total_latency_ms": {"p95": 4.0}},
        "conclusion": "reject",
    }
    v1_path.write_text(json.dumps(v1_payload), encoding="utf-8")
    original = v1_path.read_bytes()
    v2_payload = {
        "protocol_version": "v2",
        "event_metrics": {"B2": {"event_recall": 1.0, "false_warning_events": 0}},
        "runtime": {"total_latency_ms": {"p95": 5.0}},
        "conclusion": "qualitative_only",
    }
    output = tmp_path / "v2"
    output.mkdir()

    result = module._write_v1_v2_comparison(v1_path, v2_payload, output)

    assert result["v1"]["event_recall"] == 0.0
    assert result["v2"]["event_recall"] == 1.0
    assert (output / "v1_v2_comparison.json").is_file()
    assert (output / "v1_v2_comparison.md").is_file()
    assert v1_path.read_bytes() == original


def test_v2_manifest_stress_requires_a_passed_frozen_validation_summary(tmp_path: Path) -> None:
    module = _load_module()
    summary = tmp_path / "val_summary.json"
    summary.write_text(json.dumps({
        "protocol_version": "v2",
        "split": "val",
        "v2_validation_gate": {"status": "failed"},
        "conclusion": "reject",
    }), encoding="utf-8")

    with pytest.raises(ValueError, match="passed V2-C validation"):
        module._validate_v2_stress_prerequisite(summary)

    summary.write_text(json.dumps({
        "protocol_version": "v2",
        "split": "val",
        "v2_validation_gate": {"status": "passed"},
        "conclusion": "qualitative_only",
        "source_hashes": {"config_sha256": "a" * 64},
    }), encoding="utf-8")
    evidence = module._validate_v2_stress_prerequisite(summary)
    assert evidence["status"] == "passed"


def test_v2_dev_run_writes_versioned_diagnostics_and_never_claims_qualitative_pass(
    tmp_path: Path,
) -> None:
    module = _load_module()
    config_path = _small_v2_config(tmp_path)

    run_dir = module.run_experiment(
        source="synthetic",
        split="dev",
        run_id="v2-dev",
        artifact_root=tmp_path / "artifacts",
        config_path=config_path,
        runtime_warmup_frames=0,
        runtime_measured_frames=1,
        runtime_repeats=1,
        quick_smoke=True,
    )

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    frozen = json.loads((run_dir / "frozen_parameters.json").read_text(encoding="utf-8"))
    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert summary["protocol_version"] == "v2"
    assert summary["confidence_model"] == "residual_directional_v2"
    assert summary["conclusion"] == "reject"
    assert summary["v2_validation_gate"] is None
    assert frozen["protocol_version"] == "v2"
    diagnostics = json.loads(
        (run_dir / "diagnostic_distributions.json").read_text(encoding="utf-8")
    )
    assert diagnostics["schema"] == "fly_looming_diagnostic_distributions"
    assert diagnostics["per_frame"]
    assert {"interior_score", "surround_score", "looming_score", "confidence"} <= set(
        diagnostics["per_frame"][0]
    )
    assert diagnostics["per_sequence"]
    assert diagnostics["response_class"]["approaching"]["score"]["count"] > 0
    assert all(row["protocol_version"] == "v2" for row in predictions)
    assert all(row["confidence_model"] == "residual_directional_v2" for row in predictions)


def test_v2_validation_is_one_shot_for_the_same_frozen_bundle(tmp_path: Path) -> None:
    module = _load_module()
    artifact_root = tmp_path / "looming_v2"
    prior = artifact_root / "prior"
    prior.mkdir(parents=True)
    (prior / "final_summary.json").write_text(json.dumps({
        "protocol_version": "v2",
        "source": "synthetic",
        "split": "val",
        "frozen_dev_data_hash": "d" * 64,
        "source_hashes": {"config_sha256": "c" * 64},
    }), encoding="utf-8")
    bundle = {
        "dev_data_hash": "d" * 64,
        "config_sha256": "c" * 64,
    }

    with pytest.raises(ValueError, match="one-shot"):
        module._enforce_one_shot_v2_validation(artifact_root, bundle)


def test_v2_two_object_sequence_scores_both_tracks_and_uses_most_severe() -> None:
    module = _load_module()
    sequence = next(
        sequence
        for sequence in module._build_synthetic_corpus(
            80, 60, split="dev", protocol_version="v2"
        )
        if sequence.name == "dev:two_objects_approaching_different_speeds:01"
    )
    parameters = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.60,
        "persistence_frames": 3,
        "warning_score_threshold": 0.08,
        "minimum_confidence_threshold": 0.15,
        "confidence_model": "residual_directional_v2",
    }

    predictions, metrics, cache = module._evaluate_synthetic((sequence,), parameters)

    b2_rows = [row for row in predictions if row["variant"] == "B2"]
    assert all(len(row["track_observations"]) == 2 for row in b2_rows)
    assert all(
        {item["track_role"] for item in row["track_observations"]} == {"primary_slow", "secondary_fast"}
        for row in b2_rows
    )
    assert all(len(row["track_signals"]) == 2 for row in cache[sequence.name])
    differential = metrics["two_object_differential"][sequence.name]
    assert differential["faster_object_mean_score"] >= differential["slower_object_mean_score"]


def test_v2_camera_rotation_uses_center_roi_with_surround_not_full_frame_region() -> None:
    module = _load_module()
    sequences = module._build_synthetic_corpus(80, 60, split="dev", protocol_version="v2")
    approaching = next(sequence for sequence in sequences if sequence.name == "dev:approaching_square:01")
    rotation = next(sequence for sequence in sequences if sequence.name == "dev:camera_rotation_and_shake:00")
    parameters = {
        "receptive_field_radius_normalized": 0.04,
        "gf_decay_seconds": 0.60,
        "persistence_frames": 3,
        "warning_score_threshold": 0.08,
        "minimum_confidence_threshold": 0.15,
        "confidence_model": "residual_directional_v2",
    }

    _, metrics, signal_cache = module._evaluate_synthetic((approaching, rotation), parameters)

    responses = metrics["synthetic_response_summary"]
    approaching_score = responses[approaching.name]["max_score"]
    rotation_score = responses[rotation.name]["max_score"]
    assert approaching_score > 0.0
    assert rotation_score < approaching_score
    rotation_signals = signal_cache[rotation.name]
    assert all(
        row["track_signals"][0]["track_role"] == "global_center_roi"
        for row in rotation_signals
    )
    assert any(
        row["score_diagnostics"]["surround_expansion"] > 0.0
        for row in rotation_signals
        if row["score_diagnostics"] is not None
    )
    assert metrics["event_outcome_by_sequence"][rotation.name]["B2"] is False
