"""Official CULane evaluation, runtime benchmark, and artifact export for LaneATT."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable, Mapping, Sequence

from .culane import (
    CULANE_OFFICIAL_TEST_SPLITS,
    CULaneEvaluatorResult,
    parse_culane_evaluator_output,
)


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class LaneATTRunArtifacts:
    run_root: Path
    upstream_root: Path
    checkpoint: Path
    config: Path
    predictions: Path
    upstream_metrics: Path
    training_log: Path
    finalization_dir: Path


def resolve_laneatt_run_artifacts(
    bundle_root: str | Path,
    run_id: str,
    *,
    epoch: int = 15,
) -> LaneATTRunArtifacts:
    """Resolve and validate the artifacts produced by the official LaneATT run."""
    bundle = Path(bundle_root).resolve()
    run_root = bundle / "artifacts" / "experiments" / run_id
    upstream = run_root / "output" / "experiments" / run_id
    checkpoint = upstream / "models" / f"model_{epoch:04d}.pt"
    config = checkpoint.parent.parent / "config.yaml"
    result_root = upstream / "results" / f"epoch_{epoch:04d}"
    predictions = result_root / "test_predictions"
    upstream_metrics = result_root / "test_metrics.json"
    training_log = run_root / "output" / "train.log"

    required_files = {
        "checkpoint": checkpoint,
        "config": config,
        "training log": training_log,
    }
    missing = [f"{name}: {path}" for name, path in required_files.items() if not path.is_file()]
    if not predictions.is_dir():
        missing.append(f"predictions: {predictions}")
    if missing:
        raise FileNotFoundError("LaneATT run chưa đủ artifacts:\n- " + "\n- ".join(missing))

    return LaneATTRunArtifacts(
        run_root=run_root,
        upstream_root=upstream,
        checkpoint=checkpoint,
        config=config,
        predictions=predictions,
        upstream_metrics=upstream_metrics,
        training_log=training_log,
        finalization_dir=run_root / "finalization",
    )


def build_culane_evaluator_command(
    *,
    executable: str | Path,
    culane_root: str | Path,
    predictions: str | Path,
    split_file: str | Path,
    output_file: str | Path,
) -> list[str]:
    """Build the official evaluator command without shell interpolation."""
    # The official C++ evaluator concatenates directory strings directly with
    # relative scenario paths, so all three directory arguments require "/".
    dataset_dir = str(culane_root).rstrip("/\\") + "/"
    prediction_dir = str(predictions).rstrip("/\\") + "/"
    return [
        str(executable),
        "-a",
        dataset_dir,
        "-d",
        prediction_dir,
        "-i",
        dataset_dir,
        "-l",
        str(split_file),
        "-w",
        "30",
        "-t",
        "0.5",
        "-c",
        "1640",
        "-r",
        "590",
        "-f",
        "1",
        "-o",
        str(output_file),
    ]


def build_culane_evaluator_command_sized(
    *,
    executable: str | Path,
    anno_dir: str | Path,
    predictions: str | Path,
    image_dir: str | Path,
    split_file: str | Path,
    output_file: str | Path,
    width: int,
    height: int,
    lane_width: int = 30,
    iou_threshold: float = 0.5,
) -> list[str]:
    """Like ``build_culane_evaluator_command`` but with explicit image size / lane width.

    Official CULane defaults remain in ``build_culane_evaluator_command`` (1640x590, w=30).
    Use this for BDD (1280x720) and lane-width sensitivity (e.g. w=15).
    """
    anno = str(anno_dir).rstrip("/\\") + "/"
    pred = str(predictions).rstrip("/\\") + "/"
    images = str(image_dir).rstrip("/\\") + "/"
    return [
        str(executable),
        "-a",
        anno,
        "-d",
        pred,
        "-i",
        images,
        "-l",
        str(split_file),
        "-w",
        str(int(lane_width)),
        "-t",
        str(float(iou_threshold)),
        "-c",
        str(int(width)),
        "-r",
        str(int(height)),
        "-f",
        "1",
        "-o",
        str(output_file),
    ]


def validate_official_scenario_result(name: str, result: CULaneEvaluatorResult) -> None:
    """Reject the silent 0/0/0 result produced when evaluator paths are invalid."""
    counts = (result.true_positives, result.false_positives, result.false_negatives)
    if name != "crossroad" and counts == (0, 0, 0):
        raise RuntimeError(
            f"{name}: official evaluator returned TP=FP=FN=0. "
            "Đây thường là lỗi evaluator không mở được dataset/prediction paths, không phải metric hợp lệ."
        )


def aggregate_culane_results(
    scenarios: Mapping[str, CULaneEvaluatorResult],
) -> CULaneEvaluatorResult:
    """Reproduce the official UFLD wrapper's overall count aggregation."""
    if not scenarios:
        raise ValueError("at least one CULane scenario result is required")

    counts: list[tuple[int, int, int]] = []
    for name, result in scenarios.items():
        values = (result.true_positives, result.false_positives, result.false_negatives)
        if any(value is None for value in values):
            raise ValueError(f"official evaluator did not emit TP/FP/FN for scenario {name}")
        counts.append((int(values[0]), int(values[1]), int(values[2])))

    true_positives = sum(value[0] for value in counts)
    false_positives = sum(value[1] for value in counts)
    false_negatives = sum(value[2] for value in counts)
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else None
    recall = true_positives / recall_denominator if recall_denominator else None
    f_measure = None
    if precision is not None and recall is not None and precision + recall:
        f_measure = 2 * precision * recall / (precision + recall)

    raw = (
        "Aggregate derived from official per-scenario TP/FP/FN using the official UFLD wrapper formula.\n"
        f"tp: {true_positives} fp: {false_positives} fn: {false_negatives}\n"
        f"precision: {precision}\nrecall: {recall}\nFmeasure: {f_measure}\n"
    )
    return CULaneEvaluatorResult(
        precision=precision,
        recall=recall,
        f_measure=f_measure,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        raw_output=raw,
    )


def _write_official_csv(payload: Mapping[str, Any], path: Path) -> None:
    fields = ["scenario", "precision", "recall", "f1", "tp", "fp", "fn"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        rows = [("aggregate", payload["aggregate"]), *payload["scenarios"].items()]
        for name, metrics in rows:
            writer.writerow(
                {
                    "scenario": name,
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f_measure"),
                    "tp": metrics.get("true_positives"),
                    "fp": metrics.get("false_positives"),
                    "fn": metrics.get("false_negatives"),
                }
            )


def run_official_culane_evaluation(
    *,
    project_root: str | Path,
    culane_root: str | Path,
    predictions: str | Path,
    output_dir: str | Path,
    progress: ProgressCallback = print,
) -> dict[str, Any]:
    """Run the official CULane C++ evaluator for all nine official scenarios."""
    project = Path(project_root).resolve()
    dataset = Path(culane_root).resolve()
    prediction_root = Path(predictions).resolve()
    target = Path(output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    executable = project / "external" / "lane" / "ufld" / "evaluation" / "culane" / "evaluate"

    if os.name != "posix":
        raise RuntimeError("Official CULane evaluation phải chạy trong WSL/Linux.")
    if not executable.is_file():
        raise FileNotFoundError(f"Không tìm thấy official CULane evaluator: {executable}")
    if not os.access(executable, os.X_OK):
        raise PermissionError(f"Official CULane evaluator chưa có quyền execute: {executable}")

    scenarios: dict[str, CULaneEvaluatorResult] = {}
    commands: dict[str, list[str]] = {}
    for index, (name, relative_split) in enumerate(CULANE_OFFICIAL_TEST_SPLITS.items()):
        split_file = dataset / relative_split
        if not split_file.is_file():
            raise FileNotFoundError(f"Thiếu official scenario split: {split_file}")
        raw_output = target / f"out{index}_{name}.txt"
        command = build_culane_evaluator_command(
            executable=executable,
            culane_root=dataset,
            predictions=prediction_root,
            split_file=split_file,
            output_file=raw_output,
        )
        commands[name] = command
        progress(f"  [{index + 1}/9] Official CULane: {name}")
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        if not raw_output.is_file():
            raise RuntimeError(
                f"Official evaluator không tạo output cho {name}.\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )
        result = parse_culane_evaluator_output(raw_output.read_text(encoding="utf-8"))
        validate_official_scenario_result(name, result)
        scenarios[name] = result

    aggregate = aggregate_culane_results(scenarios)
    payload = {
        "protocol": {
            "evaluator": str(executable),
            "lane_width_px": 30,
            "iou_threshold": 0.5,
            "image_width": 1640,
            "image_height": 590,
            "official_splits": {name: str(dataset / path) for name, path in CULANE_OFFICIAL_TEST_SPLITS.items()},
            "aggregate_method": "sum official scenario TP/FP/FN, then compute P/R/F1 as in UFLD eval_wrapper.py",
        },
        "aggregate": aggregate.to_dict(),
        "scenarios": {name: result.to_dict() for name, result in scenarios.items()},
        "commands": commands,
    }
    json_path = target / "official_culane_summary.json"
    csv_path = target / "official_culane_summary.csv"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_official_csv(payload, csv_path)
    payload["artifact_paths"] = {"json": str(json_path), "csv": str(csv_path), "raw_outputs": str(target)}
    return payload


def _nearest_rank(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("runtime samples cannot be empty")
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def _stage_summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "median": median(values),
        "p95": _nearest_rank(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def summarize_runtime_samples(
    *,
    preprocess_ms: Sequence[float],
    inference_ms: Sequence[float],
    postprocess_ms: Sequence[float],
    peak_allocated_mb: float,
    peak_reserved_mb: float,
) -> dict[str, Any]:
    """Summarize synchronized batch-1 latency samples."""
    lengths = {len(preprocess_ms), len(inference_ms), len(postprocess_ms)}
    if lengths != {len(preprocess_ms)} or not preprocess_ms:
        raise ValueError("preprocess/inference/postprocess samples must be non-empty and have equal length")
    total_ms = [sum(values) for values in zip(preprocess_ms, inference_ms, postprocess_ms)]
    total = _stage_summary(total_ms)
    return {
        "frames": len(total_ms),
        "preprocess_ms": _stage_summary(preprocess_ms),
        "inference_ms": _stage_summary(inference_ms),
        "postprocess_ms": _stage_summary(postprocess_ms),
        "total_ms": total,
        "fps": 1000.0 / total["mean"],
        "peak_vram_allocated_mb": float(peak_allocated_mb),
        "peak_vram_reserved_mb": float(peak_reserved_mb),
    }


def _evenly_spaced(items: Sequence[Path], count: int) -> list[Path]:
    if count <= 0:
        raise ValueError("benchmark frame count must be positive")
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[0]]
    return [items[round(index * (len(items) - 1) / (count - 1))] for index in range(count)]


def benchmark_laneatt_runtime(
    *,
    project_root: str | Path,
    culane_root: str | Path,
    checkpoint: str | Path,
    config: str | Path,
    frames: int = 200,
    warmup_runs: int = 20,
    progress: ProgressCallback = print,
) -> dict[str, Any]:
    """Benchmark LaneATT batch-1 preprocess, inference, decode/NMS, and peak VRAM."""
    if os.name != "posix":
        raise RuntimeError("LaneATT runtime benchmark phải chạy trong WSL/Linux.")

    import cv2
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng; không chạy CPU fallback cho runtime benchmark.")

    project = Path(project_root).resolve()
    dataset = Path(culane_root).resolve()
    checkpoint_path = Path(checkpoint).resolve()
    config_path = Path(config).resolve()
    repo = project / "external" / "lane" / "laneatt"
    test_list = dataset / "list" / "test.txt"
    relative_images = [line.split()[0].lstrip("/\\") for line in test_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    images = [dataset / relative for relative in relative_images]
    selected = _evenly_spaced(images, min(frames, len(images)))

    previous_cwd = Path.cwd()
    added_paths = [str(repo / "lib" / "nms" / "src"), str(repo)]
    try:
        os.chdir(repo)
        for entry in reversed(added_paths):
            if entry not in sys.path:
                sys.path.insert(0, entry)
        from lib.config import Config

        laneatt_config = Config(str(config_path))
        model = laneatt_config.get_model(pretrained_backbone=False)
        checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint_payload["model"] if isinstance(checkpoint_payload, dict) and "model" in checkpoint_payload else checkpoint_payload
        model.load_state_dict(state, strict=True)
        model = model.cuda().eval()
        test_parameters = laneatt_config.get_test_parameters()
        model_parameters = laneatt_config["model"]["parameters"]
        image_height = int(model_parameters["img_h"])
        image_width = int(model_parameters["img_w"])

        first = cv2.imread(str(selected[0]))
        if first is None:
            raise FileNotFoundError(f"Không đọc được benchmark image: {selected[0]}")

        progress(f"  Warmup: {warmup_runs} runs")
        with torch.inference_mode():
            for _ in range(warmup_runs):
                resized = cv2.resize(first, (image_width, image_height)).astype(np.float32) / 255.0
                tensor = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).cuda()
                raw_output = model(tensor, **test_parameters)
                model.decode(raw_output, as_lanes=True)
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            preprocess_samples: list[float] = []
            inference_samples: list[float] = []
            postprocess_samples: list[float] = []
            for index, image_path in enumerate(selected, start=1):
                raw = cv2.imread(str(image_path))
                if raw is None:
                    raise FileNotFoundError(f"Không đọc được benchmark image: {image_path}")

                torch.cuda.synchronize()
                started = time.perf_counter()
                resized = cv2.resize(raw, (image_width, image_height)).astype(np.float32) / 255.0
                tensor = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).cuda()
                torch.cuda.synchronize()
                after_preprocess = time.perf_counter()

                raw_output = model(tensor, **test_parameters)
                torch.cuda.synchronize()
                after_inference = time.perf_counter()

                lanes = model.decode(raw_output, as_lanes=True)[0]
                torch.cuda.synchronize()
                finished = time.perf_counter()

                preprocess_samples.append((after_preprocess - started) * 1000.0)
                inference_samples.append((after_inference - after_preprocess) * 1000.0)
                postprocess_samples.append((finished - after_inference) * 1000.0)
                del tensor, raw_output, lanes
                if index == len(selected) or index % 25 == 0:
                    progress(f"  Runtime benchmark: {index}/{len(selected)} frames")

        peak_allocated = torch.cuda.max_memory_allocated() / (1024**2)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024**2)
        summary = summarize_runtime_samples(
            preprocess_ms=preprocess_samples,
            inference_ms=inference_samples,
            postprocess_ms=postprocess_samples,
            peak_allocated_mb=peak_allocated,
            peak_reserved_mb=peak_reserved,
        )
        gpu_name = torch.cuda.get_device_name(0)
        summary.update(
            {
                "model": "LaneATT-R18",
                "batch_size": 1,
                "warmup_runs": warmup_runs,
                "input_resolution": {"width": image_width, "height": image_height},
                "disk_io_included": False,
                "preprocess_scope": "resize + float conversion + CHW tensor + CPU-to-GPU transfer",
                "postprocess_scope": "official LaneATT decode + NMS",
                "gpu": gpu_name,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "platform": platform.platform(),
                "benchmark_scope": "final_rtx5060_ti"
                if gpu_name.strip().upper() == "NVIDIA GEFORCE RTX 5060 TI"
                else "development_non_final_hardware",
            }
        )
        return summary
    finally:
        os.chdir(previous_cwd)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(project_root: Path) -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() or None


def export_finalization_artifacts(report: Mapping[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Write the combined machine-readable JSON and flat comparison CSV."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "laneatt_final_summary.json"
    csv_path = target / "laneatt_final_summary.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fields = [
        "section",
        "name",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "fn",
        "fps",
        "p95_latency_ms",
        "peak_vram_allocated_mb",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        official = report.get("official_culane", {})
        rows = [("aggregate", official.get("aggregate", {})), *official.get("scenarios", {}).items()]
        for name, metrics in rows:
            writer.writerow(
                {
                    "section": "official_culane",
                    "name": name,
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f_measure"),
                    "tp": metrics.get("true_positives"),
                    "fp": metrics.get("false_positives"),
                    "fn": metrics.get("false_negatives"),
                }
            )
        runtime = report.get("runtime", {})
        writer.writerow(
            {
                "section": "runtime",
                "name": runtime.get("benchmark_scope", "runtime"),
                "fps": runtime.get("fps"),
                "p95_latency_ms": runtime.get("total_ms", {}).get("p95"),
                "peak_vram_allocated_mb": runtime.get("peak_vram_allocated_mb"),
            }
        )
    return {"json": json_path, "csv": csv_path}


def finalize_laneatt_run(
    *,
    bundle_root: str | Path,
    project_root: str | Path,
    culane_root: str | Path,
    run_id: str = "laneatt_screen_seed17",
    epoch: int = 15,
    benchmark_frames: int = 200,
    warmup_runs: int = 20,
    progress: ProgressCallback = print,
) -> dict[str, Any]:
    """Finalize a completed LaneATT run without repeating training or inference."""
    bundle = Path(bundle_root).resolve()
    project = Path(project_root).resolve()
    dataset = Path(culane_root).resolve()
    artifacts = resolve_laneatt_run_artifacts(bundle, run_id, epoch=epoch)
    test_list = dataset / "list" / "test.txt"
    if not test_list.is_file():
        raise FileNotFoundError(f"Thiếu CULane official test list: {test_list}")

    expected_predictions = sum(1 for line in test_list.read_text(encoding="utf-8").splitlines() if line.strip())
    actual_predictions = sum(1 for _ in artifacts.predictions.rglob("*.lines.txt"))
    if actual_predictions != expected_predictions:
        raise RuntimeError(
            f"Prediction count không khớp official test split: {actual_predictions} != {expected_predictions}"
        )

    progress("[1/3] Chạy official CULane C++ evaluator trên predictions đã lưu")
    official = run_official_culane_evaluation(
        project_root=project,
        culane_root=dataset,
        predictions=artifacts.predictions,
        output_dir=artifacts.finalization_dir / "official_culane",
        progress=progress,
    )

    progress("[2/3] Benchmark LaneATT runtime: batch=1, synchronized CUDA")
    runtime = benchmark_laneatt_runtime(
        project_root=project,
        culane_root=dataset,
        checkpoint=artifacts.checkpoint,
        config=artifacts.config,
        frames=benchmark_frames,
        warmup_runs=warmup_runs,
        progress=progress,
    )
    runtime_dir = artifacts.finalization_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = runtime_dir / "laneatt_runtime.json"
    runtime_path.write_text(json.dumps(runtime, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    progress("[3/3] Ghi summary JSON/CSV và provenance")
    report: dict[str, Any] = {
        "schema_version": "laneatt-finalization-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "model": {"name": "LaneATT", "variant": "ResNet-18", "epoch": epoch},
        "dataset": {
            "name": "CULane",
            "split": "official test scenarios",
            "test_records": expected_predictions,
            "test_list": str(test_list),
            "test_list_sha256": _sha256(test_list),
        },
        "artifacts": {
            "checkpoint": str(artifacts.checkpoint),
            "checkpoint_sha256": _sha256(artifacts.checkpoint),
            "config": str(artifacts.config),
            "config_sha256": _sha256(artifacts.config),
            "predictions": str(artifacts.predictions),
            "prediction_files": actual_predictions,
            "training_log": str(artifacts.training_log),
            "upstream_metrics": str(artifacts.upstream_metrics) if artifacts.upstream_metrics.is_file() else None,
            "runtime_json": str(runtime_path),
        },
        "git_revision": _git_revision(project),
        "official_culane": official,
        "runtime": runtime,
        "limitations": [
            "Upstream training F1 is diagnostic; report the shared official CULane result stored here.",
            "Runtime is final only when benchmark_scope is final_rtx5060_ti; other GPUs are development evidence.",
            "Disk image loading is excluded; preprocess, GPU inference, decode/NMS, and transfer are included as documented.",
        ],
    }
    paths = export_finalization_artifacts(report, artifacts.finalization_dir)
    report["final_artifact_paths"] = {name: str(path) for name, path in paths.items()}
    paths["json"].write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    progress(f"Hoàn tất: {paths['json']}")
    return report


__all__ = [
    "LaneATTRunArtifacts",
    "aggregate_culane_results",
    "benchmark_laneatt_runtime",
    "build_culane_evaluator_command",
    "export_finalization_artifacts",
    "finalize_laneatt_run",
    "resolve_laneatt_run_artifacts",
    "run_official_culane_evaluation",
    "summarize_runtime_samples",
    "validate_official_scenario_result",
]
