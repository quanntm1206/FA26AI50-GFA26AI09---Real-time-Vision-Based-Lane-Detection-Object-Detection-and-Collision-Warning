import csv
import hashlib
import json
from pathlib import Path

import pytest

from adas_baselines.lane.ego_path_analysis import (
    EgoPathAnalysisError,
    analyze_culane_validation_predictions,
    parse_culane_prediction_text,
    write_qu09_report,
)


def _write_prediction(root: Path, image_path: str, lines: list[list[tuple[float, float]]]) -> None:
    output = root / Path(image_path.lstrip("/")).with_suffix(".lines.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(
            " ".join(f"{x:.2f} {y:.2f}" for x, y in lane)
            for lane in lines
        ),
        encoding="utf-8",
    )


def _validation_fixture(tmp_path: Path) -> tuple[Path, Path]:
    images = [
        "/driver/clip/00020.jpg",
        "/driver/clip/00050.jpg",
        "/driver/clip/00080.jpg",
        "/driver/clip/00110.jpg",
    ]
    image_list = tmp_path / "val_images.txt"
    image_list.write_text("\n".join(images) + "\n", encoding="utf-8")
    predictions = tmp_path / "predictions"
    _write_prediction(
        predictions,
        images[0],
        [[(600.0, 540.0), (600.0, 580.0)], [(1000.0, 540.0), (1000.0, 580.0)]],
    )
    _write_prediction(
        predictions,
        images[1],
        [[(610.0, 540.0), (610.0, 580.0)], [(990.0, 540.0), (990.0, 580.0)]],
    )
    _write_prediction(
        predictions,
        images[2],
        [[(620.0, 540.0), (620.0, 580.0)]],
    )
    _write_prediction(predictions, images[3], [])
    return image_list, predictions


def test_parse_culane_prediction_rejects_odd_coordinate_count() -> None:
    with pytest.raises(EgoPathAnalysisError, match="even number"):
        parse_culane_prediction_text("1 2 3\n")


def test_validation_analysis_reports_availability_continuity_jitter_and_unknown(tmp_path: Path) -> None:
    image_list, predictions = _validation_fixture(tmp_path)

    records, summary = analyze_culane_validation_predictions(
        image_list_path=image_list,
        predictions_root=predictions,
        image_width=1640,
        image_height=590,
        reference_y_ratio=0.95,
        expected_count=4,
    )

    assert len(records) == 4
    assert summary["claim_scope"] == "structural_downstream_proxy"
    assert summary["coverage"] == {"expected": 4, "observed": 4, "rate": 1.0}
    assert summary["availability"]["both_count"] == 2
    assert summary["availability"]["one_count"] == 1
    assert summary["availability"]["none_count"] == 1
    assert summary["downstream"]["valid_count"] == 3
    assert summary["downstream"]["unknown_count"] == 1
    assert summary["continuity"]["adjacent_pairs"] == 3
    assert summary["continuity"]["left_available_in_both_count"] == 2
    assert summary["continuity"]["right_available_in_both_count"] == 1
    assert summary["jitter_px"]["left"]["p50"] == pytest.approx(10.0)
    assert summary["jitter_px"]["left"]["p95"] == pytest.approx(10.0)
    assert summary["jitter_px"]["right"]["p50"] == pytest.approx(10.0)
    assert summary["reason_code_counts"]["RIGHT_BOUNDARY_UNAVAILABLE"] == 2
    assert summary["reason_code_counts"]["LANE_BOUNDARIES_UNAVAILABLE"] == 1
    assert records[2]["availability"] == "ONE_BOUNDARY"
    assert records[3]["downstream_state"] == "UNKNOWN"


def test_validation_analysis_marks_missing_prediction_as_unknown(tmp_path: Path) -> None:
    image_list = tmp_path / "val_images.txt"
    image_list.write_text("/driver/clip/00020.jpg\n", encoding="utf-8")
    predictions = tmp_path / "predictions"
    predictions.mkdir()

    records, summary = analyze_culane_validation_predictions(
        image_list_path=image_list,
        predictions_root=predictions,
        image_width=1640,
        image_height=590,
        expected_count=1,
    )

    assert records[0]["reason_codes"] == ["PREDICTION_FILE_MISSING"]
    assert summary["coverage"]["observed"] == 0
    assert summary["downstream"]["unknown_rate"] == 1.0


def test_qu09_report_preserves_validation_provenance_and_writes_machine_readable_artifacts(
    tmp_path: Path,
) -> None:
    image_list, predictions = _validation_fixture(tmp_path)
    validation_root = predictions.parent
    official = validation_root / "official"
    official.mkdir()
    evaluator_output = official / "validation.txt"
    evaluator_output.write_text("Fmeasure: 0.8\n", encoding="utf-8")
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    config = tmp_path / "config.py"
    config.write_text("seed = 17\n", encoding="utf-8")
    config_sha256 = hashlib.sha256(config.read_bytes()).hexdigest()
    comparison = tmp_path / "lane_model_comparison.json"
    comparison.write_text(
        json.dumps(
            {
                "selection_split": "validation",
                "test_used_for_selection": False,
                "confirmation_runs": [
                    {
                        "run_id": "clrnet_confirm_seed17",
                        "model_id": "clrnet-r18",
                        "display_name": "CLRNet-R18",
                        "seed": 17,
                        "split": "validation",
                        "selection_split": "validation",
                        "test_used_for_selection": False,
                        "evidence_pass": True,
                        "checkpoint": str(checkpoint),
                        "checkpoint_sha256": checkpoint_sha256,
                        "config": str(config),
                        "config_sha256": config_sha256,
                        "code_revision": "abc123",
                        "raw_evaluator_output": str(evaluator_output),
                        "coverage": 4,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "qu09"

    report = write_qu09_report(
        comparison_path=comparison,
        output_root=output,
        model_ids=("clrnet-r18",),
        image_width=1640,
        image_height=590,
        reference_y_ratio=0.95,
        expected_count=4,
        command=("python", "scripts/analyze_quan_ego_path.py"),
    )

    assert report["status"] == "complete"
    assert report["test_used_for_analysis"] is False
    assert report["command"] == ["python", "scripts/analyze_quan_ego_path.py"]
    assert report["runs"][0]["checkpoint_sha256"] == checkpoint_sha256
    assert report["runs"][0]["summary"]["downstream"]["valid_count"] == 3
    assert (output / "qu09_ego_path_report.json").is_file()
    assert (output / "qu09_ego_path_runs.csv").is_file()
    frame_csv = output / "runs" / "clrnet_confirm_seed17" / "ego_path_frames.csv"
    assert frame_csv.is_file()
    with frame_csv.open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4


def test_qu09_report_rejects_test_split(tmp_path: Path) -> None:
    comparison = tmp_path / "lane_model_comparison.json"
    comparison.write_text(
        json.dumps(
            {
                "selection_split": "test",
                "test_used_for_selection": True,
                "confirmation_runs": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(EgoPathAnalysisError, match="validation-only"):
        write_qu09_report(
            comparison_path=comparison,
            output_root=tmp_path / "out",
            model_ids=("clrnet-r18",),
        )
