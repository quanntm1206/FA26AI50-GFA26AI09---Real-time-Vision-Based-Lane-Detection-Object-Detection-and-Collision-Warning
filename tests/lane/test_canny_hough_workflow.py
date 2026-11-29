import importlib.util
import json
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_canny_hough_culane.py"


def _module():
    spec = importlib.util.spec_from_file_location("run_canny_hough_culane", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canny_sweep_grid_matches_frozen_protocol() -> None:
    module = _module()
    grid = module.parameter_grid()

    assert len(grid) == 12
    assert {item["roi_top"] for item in grid} == {0.55, 0.60, 0.65}
    assert {(item["canny_low"], item["canny_high"]) for item in grid} == {(50, 150), (75, 200)}
    assert {item["hough_threshold"] for item in grid} == {20, 30}
    assert {item["min_line_length"] for item in grid} == {20}
    assert {item["max_line_gap"] for item in grid} == {30}


def test_evenly_spaced_indices_are_deterministic_and_cover_endpoints() -> None:
    module = _module()

    indices = module.evenly_spaced_indices(10_000, 1_200)

    assert len(indices) == 1_200
    assert indices[0] == 0
    assert indices[-1] == 9_999
    assert indices == sorted(set(indices))


def test_summary_is_incomplete_without_measured_coverage_runtime_and_hashes(tmp_path: Path) -> None:
    module = _module()
    sweep = tmp_path / "sweep.json"
    sweep.write_text(
        '{"frozen_config":{"roi_top":0.6},"coverage":{"val_subset":1200,"val_full":9675}}',
        encoding="utf-8",
    )

    summary = module.build_summary(run_root=tmp_path)

    assert summary["schema_version"] == "lane-baseline-summary-v1"
    assert summary["status"] == "incomplete"
    assert "runtime" in summary["missing"]
    assert "artifact_hashes" in summary["missing"]
    assert summary["metrics"]["test"] is None


def test_completed_final_test_cannot_be_run_twice(tmp_path: Path) -> None:
    module = _module()
    final_path = tmp_path / "final_test.json"
    final_path.write_text("{}", encoding="utf-8")

    try:
        module.ensure_final_test_not_completed(final_path)
    except RuntimeError as exc:
        assert "already completed" in str(exc)
    else:
        raise AssertionError("a completed final test must not be repeatable")


def test_evaluator_list_strips_val_labels_and_presence_flags(tmp_path: Path) -> None:
    module = _module()
    target = tmp_path / "val_images.txt"

    module.write_evaluator_list(
        [
            "/driver/a.jpg /laneseg/a.png 1 1 0 0",
            "/driver/b.jpg /laneseg/b.png 1 0 0 0",
        ],
        target,
    )

    assert target.read_text(encoding="utf-8").splitlines() == ["/driver/a.jpg", "/driver/b.jpg"]


def test_official_evaluator_directory_arguments_have_trailing_slashes(tmp_path: Path) -> None:
    module = _module()
    evaluator = tmp_path / "evaluate"
    evaluator.write_text("binary", encoding="utf-8")
    output = tmp_path / "official.txt"

    def fake_run(command, **kwargs):
        assert command[command.index("-a") + 1].endswith("/")
        assert command[command.index("-d") + 1].endswith("/")
        assert command[command.index("-i") + 1].endswith("/")
        output.write_text(
            "tp: 1 fp: 2 fn: 3\nprecision: 0.333333\nrecall: 0.25\nFmeasure: 0.285714\n",
            encoding="utf-8",
        )

    with patch.object(module.subprocess, "run", side_effect=fake_run):
        result = module.run_official_evaluator(
            evaluator=evaluator,
            culane_root=tmp_path / "CULane",
            prediction_root=tmp_path / "predictions",
            list_path=tmp_path / "scenario.txt",
            output_path=output,
        )

    assert result["f_measure"] == 0.285714


def test_summary_prefers_non_destructive_repaired_final_evaluation(tmp_path: Path) -> None:
    module = _module()
    original = {
        "coverage": {"test": 34_680},
        "metrics": {"aggregate": {"f_measure": 0.1}, "scenarios": {}},
        "artifact_hashes": {"test_list_sha256": "a" * 64, "evaluator_sha256": "b" * 64},
    }
    repaired = {
        **original,
        "metrics": {"aggregate": {"f_measure": 0.2}, "scenarios": {}},
        "supersedes": "final_test.json",
    }
    (tmp_path / "final_test.json").write_text(json.dumps(original), encoding="utf-8")
    (tmp_path / "final_test_repaired.json").write_text(json.dumps(repaired), encoding="utf-8")

    summary = module.build_summary(run_root=tmp_path)

    assert summary["metrics"]["test"]["aggregate"]["f_measure"] == 0.2
