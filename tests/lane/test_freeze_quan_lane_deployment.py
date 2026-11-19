import json
from pathlib import Path

from scripts import freeze_quan_lane_deployment


def _write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_manifest_freezes_desktop_and_fallback_but_waits_for_a73(tmp_path: Path) -> None:
    rows = []
    reports = []
    for model, model_id, f1 in (
        ("clrnet", "clrnet-r18", 0.80),
        ("laneatt", "laneatt-r18", 0.77),
        ("ufld", "ufld-r18", 0.74),
    ):
        checkpoint = tmp_path / f"{model}.pth"
        config = tmp_path / f"{model}.py"
        onnx = tmp_path / f"{model}.onnx"
        checkpoint.write_bytes(model.encode())
        config.write_text(model, encoding="utf-8")
        onnx.write_bytes((model + "-onnx").encode())
        rows.append(
            {
                "model_id": model_id,
                "run_id": f"{model}-run",
                "seed": 17,
                "f1": f1,
                "split": "validation",
                "selection_split": "validation",
                "test_used_for_selection": False,
                "evidence_pass": True,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": freeze_quan_lane_deployment.sha256(checkpoint),
                "config": str(config),
                "config_sha256": freeze_quan_lane_deployment.sha256(config),
                "p50_latency_ms": 10.0,
                "p95_latency_ms": 12.0,
                "fps": 100.0,
                "peak_vram_mb": 128.0,
            }
        )
        export = _write(
            tmp_path / f"{model}-export.json",
            {
                "model": model,
                "model_id": model_id,
                "status": "success",
                "source_revision": "abc123",
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": freeze_quan_lane_deployment.sha256(checkpoint),
                "config": str(config),
                "config_sha256": freeze_quan_lane_deployment.sha256(config),
                "export": {"onnx_path": str(onnx), "onnx_sha256": freeze_quan_lane_deployment.sha256(onnx)},
                "preprocess_decoder_contract": {"input_resolution": {"width": 800, "height": 320}},
                "environment": {"python": "3.11", "onnxruntime": "1.23.2"},
                "fixtures": [{"decoded_lanes_sha256": "a" * 64}],
            },
        )
        validation = _write(
            tmp_path / f"{model}-validation.json",
            {
                "model": model,
                "status": "pass",
                "coverage": {"observed": 9675},
                "f1_delta_gate": {"pass": True, "onnx_f1": f1, "delta_percentage_point": 0.0},
            },
        )
        reports.append((export, validation))
    comparison = _write(
        tmp_path / "comparison.json",
        {
            "selection_split": "validation",
            "test_used_for_selection": False,
            "confirmation_runs": rows[:2],
            "seed17_screening": [
                rows[2],
                {**rows[0], "run_id": "clrnet-screening", "f1": 0.99},
            ],
        },
    )

    manifest = freeze_quan_lane_deployment.build_manifest(
        comparison_path=comparison,
        export_reports=[pair[0] for pair in reports],
        validation_reports=[pair[1] for pair in reports],
        a73_timing_report=None,
    )

    assert manifest["status"] == "blocked_a73_timing"
    assert manifest["roles"]["desktop_accuracy"]["decision"] == "frozen"
    assert manifest["roles"]["desktop_accuracy"]["run_id"] == "clrnet-run"
    assert manifest["roles"]["desktop_accuracy"]["coordinate_fixture_hashes"] == ["a" * 64]
    assert manifest["roles"]["desktop_accuracy"]["environment"]["onnxruntime"] == "1.23.2"
    assert manifest["roles"]["android_balanced"]["decision"] == "pending_device_timing"
    assert manifest["roles"]["fallback"]["decision"] == "frozen"
    assert manifest["test_used_for_selection"] is False


def test_host_path_converts_wsl_mount_on_windows() -> None:
    assert freeze_quan_lane_deployment.host_path(
        "/mnt/e/FA26AI71_Quan/model.onnx",
        platform_name="nt",
    ) == Path("E:/FA26AI71_Quan/model.onnx")

