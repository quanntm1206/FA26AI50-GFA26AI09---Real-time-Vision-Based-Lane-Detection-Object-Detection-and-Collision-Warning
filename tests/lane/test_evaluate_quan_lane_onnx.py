import pytest

from scripts import evaluate_quan_lane_onnx


def test_onnx_validation_cli_locks_validation_only_protocol() -> None:
    args = evaluate_quan_lane_onnx.build_parser().parse_args(
        [
            "--export-report",
            "export_report.json",
            "--project-root",
            "project",
            "--data-root",
            "data",
            "--output-root",
            "output",
        ]
    )

    assert args.expected_count == 9675
    assert args.max_f1_delta_percentage_point == 0.5
    assert args.provider == "CUDAExecutionProvider"


def test_f1_delta_gate_uses_percentage_points() -> None:
    passing = evaluate_quan_lane_onnx.f1_delta_gate(0.803, 0.799, 0.5)
    failing = evaluate_quan_lane_onnx.f1_delta_gate(0.803, 0.797, 0.5)

    assert passing["delta_percentage_point"] == pytest.approx(-0.4)
    assert passing["pass"] is True
    assert failing["delta_percentage_point"] == pytest.approx(-0.6)
    assert failing["pass"] is False
