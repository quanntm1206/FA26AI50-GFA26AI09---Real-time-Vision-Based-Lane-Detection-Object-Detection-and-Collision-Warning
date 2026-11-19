import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import export_quan_lane_onnx


def test_export_cli_uses_static_batch_one_and_validation_candidates() -> None:
    args = export_quan_lane_onnx.build_parser().parse_args(
        [
            "--model",
            "laneatt",
            "--project-root",
            "project",
            "--data-root",
            "data",
            "--comparison-json",
            "comparison.json",
            "--output-root",
            "artifacts/export/laneatt",
        ]
    )

    assert args.opset == 18
    assert args.fixtures == 5
    assert args.batch_size == 1


def test_linux_path_conversion_handles_windows_artifact_paths() -> None:
    converted = export_quan_lane_onnx.linux_path(
        r"E:\FA26AI71_Quan\artifacts\experiments\model.pth",
        platform_name="posix",
    )

    assert converted == Path("/mnt/e/FA26AI71_Quan/artifacts/experiments/model.pth")


def test_select_export_candidate_uses_highest_validation_f1(tmp_path: Path) -> None:
    comparison = tmp_path / "comparison.json"
    comparison.write_text(
        json.dumps(
            {
                "selection_split": "validation",
                "test_used_for_selection": False,
                "confirmation_runs": [
                    {
                        "model_id": "laneatt-r18",
                        "run_id": "seed17",
                        "seed": 17,
                        "f1": 0.75,
                        "split": "validation",
                        "selection_split": "validation",
                        "test_used_for_selection": False,
                        "evidence_pass": True,
                    },
                    {
                        "model_id": "laneatt-r18",
                        "run_id": "seed43",
                        "seed": 43,
                        "f1": 0.78,
                        "split": "validation",
                        "selection_split": "validation",
                        "test_used_for_selection": False,
                        "evidence_pass": True,
                    },
                ],
                "seed17_screening": [],
            }
        ),
        encoding="utf-8",
    )

    candidate = export_quan_lane_onnx.select_export_candidate(comparison, "laneatt")

    assert candidate["run_id"] == "seed43"
    assert candidate["seed"] == 43


def test_select_export_candidate_rejects_test_based_comparison(tmp_path: Path) -> None:
    comparison = tmp_path / "comparison.json"
    comparison.write_text(
        json.dumps(
            {
                "selection_split": "test",
                "test_used_for_selection": True,
                "confirmation_runs": [],
                "seed17_screening": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="validation-only"):
        export_quan_lane_onnx.select_export_candidate(comparison, "clrnet")


def test_parity_statistics_report_threshold_decision() -> None:
    reference = [np.asarray([[1.0, 2.0]], dtype=np.float32)]
    close = [np.asarray([[1.00001, 2.00001]], dtype=np.float32)]
    far = [np.asarray([[1.1, 2.0]], dtype=np.float32)]

    passing = export_quan_lane_onnx.parity_statistics(reference, close, atol=1e-4, rtol=1e-3)
    failing = export_quan_lane_onnx.parity_statistics(reference, far, atol=1e-4, rtol=1e-3)

    assert passing["allclose"] is True
    assert passing["max_abs_error"] < 1e-4
    assert failing["allclose"] is False
    assert failing["max_abs_error"] == pytest.approx(0.1)


def test_ufld_checkpoint_allows_only_unused_auxiliary_head_keys() -> None:
    export_quan_lane_onnx.validate_ufld_checkpoint_keys(
        missing_keys=[],
        unexpected_keys=["aux_header2.0.conv.weight", "aux_combine.4.bias"],
    )

    with pytest.raises(ValueError, match="missing"):
        export_quan_lane_onnx.validate_ufld_checkpoint_keys(
            missing_keys=["cls.0.weight"],
            unexpected_keys=[],
        )
    with pytest.raises(ValueError, match="unexpected"):
        export_quan_lane_onnx.validate_ufld_checkpoint_keys(
            missing_keys=[],
            unexpected_keys=["model.layer1.0.conv1.weight"],
        )


def test_export_device_matches_onnxruntime_cpu_for_numeric_parity() -> None:
    assert export_quan_lane_onnx.export_device_for_model("ufld") == "cpu"
    assert export_quan_lane_onnx.export_device_for_model("clrnet") == "cpu"
    assert export_quan_lane_onnx.export_device_for_model("laneatt") == "cpu"


def test_clrnet_culane_sampling_matches_official_dataset_writer() -> None:
    class ConstantLane:
        def __call__(self, ys: np.ndarray) -> np.ndarray:
            values = np.full_like(ys, 0.5, dtype=np.float64)
            values[0] = -2.0
            return values

    cfg = SimpleNamespace(cut_height=270, ori_img_h=590, ori_img_w=1640)

    points = export_quan_lane_onnx.sample_clrnet_culane_lane(ConstantLane(), cfg)

    assert points[0].tolist() == pytest.approx([820.0, 582.0])
    assert points[-1].tolist() == pytest.approx([820.0, 278.0])
    assert np.all(np.diff(points[:, 1]) == -8.0)
