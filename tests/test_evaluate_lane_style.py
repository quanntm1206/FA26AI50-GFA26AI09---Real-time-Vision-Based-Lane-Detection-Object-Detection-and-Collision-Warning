import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.evaluate_lane_style import evaluate_lane_style, summarize_style_predictions


def test_summary_reports_classification_calibration_temporal_and_warning_metrics() -> None:
    samples = [
        {
            "ground_truth": "solid",
            "frame_prediction": "solid",
            "temporal_prediction": "solid",
            "confidence": 0.9,
            "sequence_id": "s1",
            "timestamp_s": 0.0,
            "time_to_stable_s": 0.4,
            "ground_truth_warning": "lane_departure",
            "predicted_warning": "lane_departure",
        },
        {
            "ground_truth": "dashed",
            "frame_prediction": "unknown",
            "temporal_prediction": "dashed",
            "confidence": 0.3,
            "sequence_id": "s1",
            "timestamp_s": 1.0,
            "time_to_stable_s": 0.6,
            "ground_truth_warning": "none",
            "predicted_warning": "lane_departure",
        },
        {
            "ground_truth": "dashed",
            "frame_prediction": "solid",
            "temporal_prediction": "dashed",
            "confidence": 0.7,
            "sequence_id": "s1",
            "timestamp_s": 2.0,
            "time_to_stable_s": None,
            "ground_truth_warning": "none",
            "predicted_warning": "none",
        },
    ]

    report = summarize_style_predictions(samples, prediction_field="frame_prediction", reliability_bins=5)

    assert report["support"] == {"dashed": 2, "solid": 1}
    assert report["unknown_coverage"] == pytest.approx(1 / 3)
    assert set(report["per_class"]) == {"dashed", "solid"}
    assert 0 <= report["macro_f1"] <= 1
    assert len(report["reliability_bins"]) == 5
    assert report["reliability_evaluated"] == 2
    assert report["reliability_scope"] == "accepted_non_unknown"
    assert 0 <= report["ece"] <= 1
    assert report["temporal"]["toggle_rate_per_minute"] == pytest.approx(30.0)
    assert report["temporal"]["mean_time_to_stable_s"] == pytest.approx(0.5)
    assert report["legal_warning"]["evaluated"] == 3
    assert report["legal_warning"]["false_warning_rate"] == pytest.approx(1 / 2)
    assert report["legal_warning"]["false_warning_fraction"] == pytest.approx(1 / 3)


def test_temporal_summary_uses_temporal_warning_hook_instead_of_frame_warning() -> None:
    samples = [
        {
            "ground_truth": "dashed",
            "frame_prediction": "solid",
            "temporal_prediction": "dashed",
            "confidence": 0.8,
            "ground_truth_warning": "none",
            "predicted_warning": "lane_departure",
            "temporal_predicted_warning": "none",
            "sequence_id": "s1:lane-left",
            "timestamp_s": 0.0,
        }
    ]

    report = summarize_style_predictions(samples, prediction_field="temporal_prediction")

    assert report["legal_warning"]["false_warnings"] == 0
    assert report["legal_warning"]["false_warning_rate"] == 0


def _approved_record(image_path: str, *, image_id: str, style: str, annotation_status: str = "approved") -> dict:
    return {
        "image_id": image_id,
        "image_path": image_path,
        "width": 160,
        "height": 240,
        "split": "val",
        "scene_cluster": "road-1",
        "annotation_status": annotation_status,
        "markings": [
            {
                "marking_id": "left",
                "boundary_group_id": "g-left",
                "polyline_px": [[80.0, 220.0], [80.0, 25.0]],
                "color": "white",
                "style": style,
                "occluded": False,
                "truncated": False,
                "review_status": "approved",
                "visible_marking_polygon_px": None,
                "near_edge_polyline_px": None,
                "far_edge_polyline_px": None,
            }
        ],
        "boundary_groups": [
            {
                "boundary_group_id": "g-left",
                "marking_ids": ["left"],
                "multiplicity": "single",
                "ego_relation": "left_boundary",
                "ego_side_marking_id": "left",
                "direction_role": "same_direction_separator",
            }
        ],
    }


def _write_lane(path: Path, *, dashed: bool) -> None:
    image = np.zeros((240, 160, 3), dtype=np.uint8)
    if dashed:
        for y0 in range(215, 35, -36):
            cv2.line(image, (80, y0), (80, max(25, y0 - 18)), (255, 255, 255), 9)
    else:
        cv2.line(image, (80, 220), (80, 25), (255, 255, 255), 9)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)


def test_evaluator_writes_raw_predictions_and_complete_validation_report(tmp_path: Path) -> None:
    _write_lane(tmp_path / "solid.png", dashed=False)
    _write_lane(tmp_path / "dashed.png", dashed=True)
    manifest = tmp_path / "approved.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                _approved_record("solid.png", image_id="v1", style="solid"),
                _approved_record("dashed.png", image_id="v2", style="dashed"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "run"

    report = evaluate_lane_style(manifest, data_root=tmp_path, output_dir=output, split="val")

    assert report["status"] == "complete"
    assert report["evaluated_markings"] == 2
    assert report["frame_h0"]["macro_f1"] == pytest.approx(1.0)
    assert report["data_provenance"]["manifest_sha256"]
    assert (output / "predictions.jsonl").is_file()
    assert (output / "evaluation_report.json").is_file()


def test_evaluator_is_explicitly_incomplete_without_approved_validation_labels(tmp_path: Path) -> None:
    _write_lane(tmp_path / "pending.png", dashed=False)
    row = _approved_record("pending.png", image_id="v1", style="solid", annotation_status="pending")
    manifest = tmp_path / "pending.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    report = evaluate_lane_style(manifest, data_root=tmp_path, output_dir=tmp_path / "run", split="val")

    assert report["status"] == "incomplete"
    assert report["evaluated_markings"] == 0
    assert report["blockers"] == ["no human-approved val markings"]
    assert "frame_h0" not in report


def test_evaluator_refuses_to_open_the_sealed_test_split(tmp_path: Path) -> None:
    manifest = tmp_path / "empty.jsonl"
    manifest.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="sealed test"):
        evaluate_lane_style(manifest, data_root=tmp_path, output_dir=tmp_path / "run", split="test")
