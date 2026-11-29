import json
from pathlib import Path

from adas_baselines.lane.quan_artifacts import (
    normalize_quan_lane_run,
    quan_summary_path,
    resolve_quan_notebook_roots,
    write_quan_lane_summary,
)
from adas_baselines.lane.comparison import validate_lane_baseline_summary


SCENARIOS = (
    "normal",
    "crowd",
    "highlight",
    "shadow",
    "no_line",
    "arrow",
    "curve",
    "crossroad",
    "night",
)


def _official_metrics(f1: float) -> dict:
    scenarios = {
        name: {
            "precision": 0.8 if name != "crossroad" else 0.0,
            "recall": 0.7 if name != "crossroad" else None,
            "f_measure": 0.75 if name != "crossroad" else None,
            "true_positives": 10 if name != "crossroad" else 0,
            "false_positives": 2,
            "false_negatives": 3 if name != "crossroad" else 0,
        }
        for name in SCENARIOS
    }
    return {
        "aggregate": {
            "precision": 0.8,
            "recall": 0.7,
            "f_measure": f1,
            "true_positives": 90,
            "false_positives": 18,
            "false_negatives": 27,
        },
        "scenarios": scenarios,
    }


def test_resolve_roots_uses_environment_without_machine_specific_defaults(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "project"
    data = tmp_path / "data"
    artifacts = tmp_path / "quan-artifacts"
    for path in (project, data, artifacts):
        path.mkdir()
    monkeypatch.setenv("ADAS_PROJECT_ROOT", str(project))
    monkeypatch.setenv("ADAS_DATA_ROOT", str(data))
    monkeypatch.setenv("ADAS_QUAN_ARTIFACT_ROOT", str(artifacts))

    roots = resolve_quan_notebook_roots()

    assert roots.project_root == project.resolve()
    assert roots.data_root == data.resolve()
    assert roots.artifact_root == artifacts.resolve()


def test_laneatt_existing_finalization_is_incomplete_when_runtime_or_selection_is_not_locked(
    tmp_path: Path,
) -> None:
    run_id = "laneatt_screen_seed17"
    source = (
        tmp_path
        / "experiments"
        / run_id
        / "finalization"
        / "laneatt_final_summary.json"
    )
    source.parent.mkdir(parents=True)
    source.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model": {"name": "LaneATT", "variant": "ResNet-18", "epoch": 15},
                "dataset": {
                    "name": "CULane",
                    "test_records": 34680,
                    "test_list_sha256": "a" * 64,
                },
                "artifacts": {
                    "checkpoint_sha256": "b" * 64,
                    "config_sha256": "c" * 64,
                    "prediction_files": 34680,
                },
                "git_revision": "d" * 40,
                "official_culane": _official_metrics(0.7490834524327348),
                "runtime": {
                    "batch_size": 1,
                    "warmup_runs": 20,
                    "frames": 200,
                    "disk_io_included": False,
                    "gpu": "NVIDIA GeForce RTX 5060 Ti",
                    "total_ms": {"p95": 16.1},
                    "fps": 113.9,
                    "peak_vram_allocated_mb": 120.9,
                    "benchmark_scope": "development_non_final_hardware",
                },
            }
        ),
        encoding="utf-8",
    )

    summary = normalize_quan_lane_run(
        model="laneatt",
        run_id=run_id,
        artifact_root=tmp_path,
        primary=True,
    )

    assert summary["status"] == "incomplete"
    assert summary["identity"]["primary"] is True
    assert summary["evaluator"]["overall"]["f1"] == 0.7490834524327348
    assert summary["dataset"]["evaluated_samples"] == 34680
    assert "checkpoint_selection" in summary["run"]["gaps"]
    assert "runtime_protocol" in summary["run"]["gaps"]


def test_ufld_metrics_come_from_artifact_and_official_checkpoint_is_reference(
    tmp_path: Path,
) -> None:
    run_id = "ufld_official_checkpoint"
    source = tmp_path / "experiments" / run_id / "evaluations" / "culane_18" / "summary.json"
    source.parent.mkdir(parents=True)
    source.write_text(
        json.dumps(
            {
                "overall": {
                    "precision": 0.70,
                    "recall": 0.69,
                    "f1": 0.6965803138675262,
                    "tp": 72,
                    "fp": 30,
                    "fn": 32,
                },
                "scenarios": {
                    name: {
                        "precision": 0.8 if name != "crossroad" else 0.0,
                        "recall": 0.7 if name != "crossroad" else None,
                        "f1": 0.75 if name != "crossroad" else None,
                        "tp": 10 if name != "crossroad" else 0,
                        "fp": 2,
                        "fn": 3 if name != "crossroad" else 0,
                    }
                    for name in SCENARIOS
                },
            }
        ),
        encoding="utf-8",
    )

    summary = normalize_quan_lane_run(
        model="ufld",
        run_id=run_id,
        artifact_root=tmp_path,
        primary=False,
    )

    assert summary["identity"]["primary"] is False
    assert summary["identity"]["role"] == "reference"
    assert summary["evaluator"]["overall"]["f1"] == 0.6965803138675262
    assert summary["status"] == "incomplete"


def test_writer_uses_the_normalized_model_run_path(tmp_path: Path) -> None:
    summary = {
        "schema": "lane-baseline-summary-v1",
        "status": "incomplete",
        "identity": {
            "baseline_id": "quan-ufld-seed17",
            "primary": True,
            "display_name": "UFLD seed 17",
            "role": "candidate",
        },
        "model": {"name": "ufld"},
        "run": {"run_id": "ufld_screen_seed17", "gaps": ["evaluation"]},
        "checkpoint": {},
        "dataset": {},
        "evaluator": {},
        "runtime": {},
        "provenance": {},
    }

    output = write_quan_lane_summary(summary, artifact_root=tmp_path)

    assert output == quan_summary_path(tmp_path, "ufld", "ufld_screen_seed17")
    assert json.loads(output.read_text(encoding="utf-8")) == summary


def test_primary_run_becomes_complete_only_with_freeze_test_and_two_runtime_repeats(
    tmp_path: Path,
) -> None:
    run_id = "ufld_screen_seed17"
    run_root = tmp_path / "experiments" / run_id
    checkpoint = run_root / "output" / "ep049.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    request = {
        "created_at": "2026-09-15T00:00:00+00:00",
        "git_revision": "d" * 40,
        "repository": "external/lane/ufld",
        "seed": 17,
        "command": ["python", "train.py"],
    }
    (run_root / "run_request.json").write_text(json.dumps(request), encoding="utf-8")
    selection = {
        "status": "FROZEN",
        "selection_split": "validation",
        "test_used_for_selection": False,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": "b" * 64,
        "created_at": "2026-09-16T00:00:00+00:00",
        "evaluator": {"sha256": "e" * 64},
    }
    selection_path = run_root / "validation" / "checkpoint_selection.json"
    selection_path.parent.mkdir(parents=True)
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    final_report = {
        "created_at": "2026-09-17T00:00:00+00:00",
        "git_revision": "d" * 40,
        "command": ["python", "finalize.py"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": "b" * 64,
        "expected_predictions": 34680,
        "prediction_files": 34680,
        "dataset": {"test_records": 34680, "test_list_sha256": "a" * 64},
        "evaluator": {"sha256": "e" * 64},
        "official_culane": _official_metrics(0.70),
    }
    final_path = run_root / "finalization" / "test_evaluation_report.json"
    final_path.parent.mkdir(parents=True)
    final_path.write_text(json.dumps(final_report), encoding="utf-8")
    runtime = {
        "batch_size": 1,
        "warmup_iterations": 20,
        "measured_iterations": 200,
        "disk_io_included": False,
        "isolated_process": True,
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "input_resolution": {"width": 800, "height": 288},
        "parameter_count": 100,
        "fps": 100.0,
        "peak_vram_allocated_mb": 100.0,
        "process_peak_rss_mb": 200.0,
        "preprocess_ms": {"mean": 1.0, "median": 1.0, "p95": 1.1},
        "inference_ms": {"mean": 7.0, "median": 7.0, "p95": 8.0},
        "postprocess_ms": {"mean": 2.0, "median": 2.0, "p95": 2.2},
        "total_ms": {"mean": 10.0, "median": 10.0, "p95": 11.0},
        "repeat_count": 2,
        "repeat_median_relative_delta": 0.05,
        "stability_warning": False,
    }
    runtime_path = run_root / "finalization" / "runtime" / "ufld_runtime.json"
    runtime_path.parent.mkdir(parents=True)
    runtime_path.write_text(json.dumps(runtime), encoding="utf-8")

    summary = normalize_quan_lane_run(
        model="ufld", run_id=run_id, artifact_root=tmp_path, primary=True
    )

    assert summary["status"] == "complete"
    assert summary["run"]["gaps"] == []
    assert summary["checkpoint"]["frozen"] is True
    assert summary["dataset"]["evaluated_samples"] == 34680
    assert summary["runtime"]["benchmark_iterations"] == 200
    assert summary["model"]["architecture"] == "UFLD-R18"
    assert validate_lane_baseline_summary(summary)["status"] == "complete"
