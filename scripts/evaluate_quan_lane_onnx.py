from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from adas_baselines.lane.culane import parse_culane_evaluator_output
from adas_baselines.lane.laneatt_finalize import build_culane_evaluator_command
from scripts.export_quan_lane_onnx import (
    _load_clrnet,
    _load_laneatt,
    _load_ufld,
    _preprocess_image,
    _read_json,
    _sha256,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run full CULane validation with a frozen ONNX lane export.",
    )
    parser.add_argument("--export-report", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=9675)
    parser.add_argument("--max-f1-delta-percentage-point", type=float, default=0.5)
    parser.add_argument("--provider", default="CUDAExecutionProvider")
    parser.add_argument("--progress-every", type=int, default=250)
    return parser


def f1_delta_gate(
    pytorch_f1: float,
    onnx_f1: float,
    max_delta_percentage_point: float,
) -> dict[str, Any]:
    delta = (onnx_f1 - pytorch_f1) * 100.0
    return {
        "pytorch_f1": pytorch_f1,
        "onnx_f1": onnx_f1,
        "delta_percentage_point": delta,
        "max_absolute_delta_percentage_point": max_delta_percentage_point,
        "pass": abs(delta) <= max_delta_percentage_point,
    }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_prediction(path: Path, lanes: Sequence[np.ndarray], model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for lane in lanes:
        points = np.asarray(lane, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            continue
        if model == "ufld":
            lines.append(" ".join(f"{int(x)} {int(y)}" for x, y in points))
        else:
            lines.append(" ".join(f"{x:.5f} {y:.5f}" for x, y in points))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _environment(ort: Any) -> dict[str, Any]:
    import torch

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def run_evaluation(args: argparse.Namespace, command: Sequence[str]) -> dict[str, Any]:
    import onnxruntime as ort

    if os.name != "posix":
        raise RuntimeError("ONNX CULane validation must run inside WSL/Linux")
    report_path = args.export_report.resolve()
    export_report = _read_json(report_path)
    if export_report.get("status") != "success":
        raise ValueError("export report must have status=success")
    candidate = export_report.get("candidate_selection")
    if not isinstance(candidate, dict) or candidate.get("test_used_for_selection") is not False:
        raise ValueError("export report is not frozen validation-only evidence")
    if args.provider not in ort.get_available_providers():
        raise RuntimeError(
            f"requested provider {args.provider} unavailable: {ort.get_available_providers()}"
        )

    model = str(export_report["model"])
    project_root = args.project_root.resolve()
    data_root = args.data_root.resolve()
    culane_root = data_root / "canonical" / "CULane"
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    predictions_root = output_root / "predictions"
    onnx_path = Path(str(export_report["export"]["onnx_path"]))
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    if _sha256(onnx_path) != export_report["export"]["onnx_sha256"]:
        raise ValueError("ONNX artifact hash mismatch")
    checkpoint = Path(str(export_report["checkpoint"]))
    config = Path(str(export_report["config"]))

    if model == "ufld":
        export_model, _, _, decode, metadata = _load_ufld(project_root, checkpoint, config)
    elif model == "clrnet":
        export_model, _, _, decode, metadata = _load_clrnet(
            project_root, data_root, checkpoint, config
        )
    elif model == "laneatt":
        export_model, _, _, decode, metadata = _load_laneatt(project_root, checkpoint, config)
    else:
        raise ValueError(f"unsupported export model: {model}")
    del export_model

    session = ort.InferenceSession(str(onnx_path), providers=[args.provider, "CPUExecutionProvider"])
    if session.get_providers()[0] != args.provider:
        raise RuntimeError(f"ONNX Runtime did not activate {args.provider}: {session.get_providers()}")
    input_name = session.get_inputs()[0].name

    run_id = str(candidate["run_id"])

    # The validation list is canonical and has an explicit image-only form in every frozen run.
    split_list = culane_root / "list" / "val.txt"
    if not split_list.is_file():
        raise FileNotFoundError(split_list)
    records = [
        line.split()[0]
        for line in split_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != args.expected_count:
        raise ValueError(
            f"validation count mismatch: expected {args.expected_count}, observed {len(records)}"
        )
    image_only_list = output_root / "val_images.txt"
    image_only_list.write_text("\n".join(records) + "\n", encoding="utf-8")

    started = time.perf_counter()
    generated = 0
    resumed = 0
    for index, image_record in enumerate(records, start=1):
        relative = image_record.lstrip("/\\")
        image_path = culane_root / relative
        output_path = predictions_root / Path(relative).with_suffix(".lines.txt")
        if output_path.is_file():
            resumed += 1
        else:
            tensor = _preprocess_image(model, image_path, metadata)
            outputs = session.run(None, {input_name: tensor})
            lanes = decode(outputs)
            _write_prediction(output_path, lanes, model)
            generated += 1
        if index == len(records) or index % args.progress_every == 0:
            elapsed = time.perf_counter() - started
            print(
                f"{model}: {index}/{len(records)} frames; generated={generated}; "
                f"resumed={resumed}; elapsed_s={elapsed:.1f}",
                flush=True,
            )

    prediction_count = sum(1 for _ in predictions_root.rglob("*.lines.txt"))
    if prediction_count != args.expected_count:
        raise RuntimeError(
            f"prediction coverage mismatch: expected {args.expected_count}, observed {prediction_count}"
        )
    evaluator = project_root / "external" / "lane" / "ufld" / "evaluation" / "culane" / "evaluate"
    evaluator_output = output_root / "official" / "validation.txt"
    evaluator_output.parent.mkdir(parents=True, exist_ok=True)
    evaluator_command = build_culane_evaluator_command(
        executable=evaluator,
        culane_root=culane_root,
        predictions=predictions_root,
        split_file=image_only_list,
        output_file=evaluator_output,
    )
    import subprocess

    completed = subprocess.run(evaluator_command, check=True, capture_output=True, text=True)
    if not evaluator_output.is_file():
        raise RuntimeError(
            f"official evaluator did not create output; stdout={completed.stdout}; stderr={completed.stderr}"
        )
    metrics = parse_culane_evaluator_output(
        evaluator_output.read_text(encoding="utf-8")
    ).to_dict()
    if metrics["f_measure"] is None:
        raise RuntimeError("official evaluator output is missing Fmeasure")
    gate = f1_delta_gate(
        float(candidate["validation_f1"]),
        float(metrics["f_measure"]),
        args.max_f1_delta_percentage_point,
    )
    result = {
        "schema": "quan-lane-onnx-culane-validation-v1",
        "status": "pass" if gate["pass"] else "rejected_f1_delta",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "command": list(command),
        "selection_split": "validation",
        "test_used_for_selection": False,
        "model": model,
        "model_id": export_report["model_id"],
        "run_id": run_id,
        "seed": candidate["seed"],
        "export_report": str(report_path),
        "export_report_sha256": _sha256(report_path),
        "onnx_path": str(onnx_path),
        "onnx_sha256": export_report["export"]["onnx_sha256"],
        "environment": _environment(ort),
        "runtime_provider": session.get_providers(),
        "preprocess_decoder_contract": metadata,
        "coverage": {
            "expected": args.expected_count,
            "observed": prediction_count,
            "generated_this_run": generated,
            "resumed_existing": resumed,
        },
        "split_list": str(image_only_list),
        "split_list_sha256": _sha256(image_only_list),
        "predictions_root": str(predictions_root),
        "evaluator": str(evaluator),
        "evaluator_sha256": _sha256(evaluator),
        "evaluator_command": evaluator_command,
        "evaluator_output": str(evaluator_output),
        "evaluator_output_sha256": _sha256(evaluator_output),
        "metrics": metrics,
        "f1_delta_gate": gate,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write_json(output_root / "validation_report.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command_args = sys.argv[1:] if argv is None else argv
    command = (sys.executable, str(Path(__file__).resolve()), *command_args)
    output_root = args.output_root.resolve()
    try:
        result = run_evaluation(args, command)
    except Exception as exc:
        output_root.mkdir(parents=True, exist_ok=True)
        result = {
            "schema": "quan-lane-onnx-culane-validation-v1",
            "status": "evaluation_failed",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "command": list(command),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json(output_root / "validation_report.json", result)
    print(
        json.dumps(
            {"status": result["status"], "report": str(output_root / "validation_report.json")},
            indent=2,
        )
    )
    return 0 if result["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
