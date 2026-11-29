#!/usr/bin/env python3
"""Run the frozen Canny-ROI-Hough CULane selection and reporting protocol."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SWEEP_SAMPLE_COUNT = 1_200
FULL_VAL_FINALISTS = 3
RUNTIME_WARMUP = 20
RUNTIME_SAMPLE_COUNT = 200


def parameter_grid() -> tuple[dict[str, int | float], ...]:
    return tuple(
        {
            "roi_top": roi_top,
            "canny_low": canny_low,
            "canny_high": canny_high,
            "hough_threshold": hough_threshold,
            "min_line_length": 20,
            "max_line_gap": 30,
        }
        for roi_top, (canny_low, canny_high), hough_threshold in itertools.product(
            (0.55, 0.60, 0.65), ((50, 150), (75, 200)), (20, 30)
        )
    )


def evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        raise ValueError("total and count must be positive")
    if count > total:
        raise ValueError(f"cannot select {count} unique samples from {total} rows")
    if count == 1:
        return [0]
    indices = [round(index * (total - 1) / (count - 1)) for index in range(count)]
    if len(set(indices)) != count:
        raise RuntimeError("even spacing produced duplicate indices")
    return indices


def ensure_final_test_not_completed(path: Path) -> None:
    if path.is_file():
        raise RuntimeError(f"final test already completed: {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def _mtime_iso(path: Path) -> str | None:
    if not path.is_file():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _gpu_name() -> str | None:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.splitlines()[0].strip() if completed.stdout.strip() else None


def _peak_rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().peak_wset / (1024**2)
    except (ImportError, AttributeError):
        try:
            import resource

            divisor = 1024.0 if sys.platform != "darwin" else 1024.0**2
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
        except (ImportError, AttributeError):
            return None


def _json_read(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _json_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rows(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"official list is empty: {path}")
    return rows


def write_evaluator_list(rows: Sequence[str], target: Path) -> int:
    image_paths = [row.split()[0] for row in rows]
    if any(not path for path in image_paths):
        raise ValueError("CULane evaluator rows must contain an image path")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(image_paths) + "\n", encoding="utf-8")
    return len(image_paths)


def _config_id(config: dict[str, int | float]) -> str:
    return (
        f"roi{int(round(float(config['roi_top']) * 100)):02d}"
        f"_c{config['canny_low']}-{config['canny_high']}"
        f"_h{config['hough_threshold']}"
    )


def _prediction_path(output_root: Path, image_field: str) -> Path:
    relative = Path(image_field.lstrip("/\\"))
    return output_root / relative.with_suffix(".lines.txt")


def _write_lane_prediction(path: Path, record: Any, *, width: int, height: int) -> None:
    lines: list[str] = []
    for points in (record.lanes.left, record.lanes.right):
        if len(points) < 2:
            continue
        values: list[str] = []
        for point in points:
            values.extend((str(round(point.x * (width - 1))), str(round(point.y * (height - 1)))))
        lines.append(" ".join(values))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def generate_predictions(
    *, rows: Sequence[str], culane_root: Path, prediction_root: Path, config: dict[str, int | float]
) -> int:
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise RuntimeError("Canny prediction requires opencv-python") from exc
    from adas_baselines.lane.canny_hough import CannyRoiHoughAdapter

    adapter = CannyRoiHoughAdapter(**config)
    written = 0
    with adapter:
        for index, row in enumerate(rows):
            image_field = row.split()[0]
            image_path = culane_root / image_field.lstrip("/\\")
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(f"failed to decode CULane image: {image_path}")
            record = adapter.predict(frame, frame_id=image_field, timestamp_seconds=float(index))
            _write_lane_prediction(
                _prediction_path(prediction_root, image_field),
                record,
                width=int(frame.shape[1]),
                height=int(frame.shape[0]),
            )
            written += 1
    return written


def run_official_evaluator(
    *, evaluator: Path, culane_root: Path, prediction_root: Path, list_path: Path, output_path: Path
) -> dict[str, Any]:
    from adas_baselines.lane.culane import parse_culane_evaluator_output

    if not evaluator.is_file():
        raise FileNotFoundError(evaluator)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_dir = str(culane_root).rstrip("/\\") + "/"
    prediction_dir = str(prediction_root).rstrip("/\\") + "/"
    command = [
        str(evaluator),
        "-a",
        dataset_dir,
        "-d",
        prediction_dir,
        "-i",
        dataset_dir,
        "-l",
        str(list_path),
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
        str(output_path),
    ]
    subprocess.run(command, check=True)
    return parse_culane_evaluator_output(output_path.read_text(encoding="utf-8")).to_dict()


def _evaluate_config(
    *,
    rows: Sequence[str],
    list_path: Path,
    culane_root: Path,
    evaluator: Path,
    result_root: Path,
    config: dict[str, int | float],
) -> dict[str, Any]:
    result_path = result_root / "result.json"
    existing = _json_read(result_path)
    if existing is not None:
        if existing.get("config") != config or existing.get("coverage", {}).get("images") != len(rows):
            raise RuntimeError(f"existing result does not match requested protocol: {result_path}")
        return existing
    prediction_root = result_root / "predictions"
    count = generate_predictions(rows=rows, culane_root=culane_root, prediction_root=prediction_root, config=config)
    metrics = run_official_evaluator(
        evaluator=evaluator,
        culane_root=culane_root,
        prediction_root=prediction_root,
        list_path=list_path,
        output_path=result_root / "official.txt",
    )
    result = {"config": config, "coverage": {"images": count}, "metrics": metrics}
    _json_write(result_path, result)
    return result


def run_sweep(*, culane_root: Path, evaluator: Path, run_root: Path) -> dict[str, Any]:
    val_list = culane_root / "list" / "val.txt"
    val_rows = _rows(val_list)
    indices = evenly_spaced_indices(len(val_rows), SWEEP_SAMPLE_COUNT)
    subset_rows = [val_rows[index] for index in indices]
    subset_rows_path = run_root / "protocol" / "val_even_1200_rows.txt"
    subset_rows_path.parent.mkdir(parents=True, exist_ok=True)
    subset_rows_path.write_text("\n".join(subset_rows) + "\n", encoding="utf-8")
    subset_list = run_root / "protocol" / "val_even_1200_images.txt"
    write_evaluator_list(subset_rows, subset_list)
    full_val_list = run_root / "protocol" / "val_full_images.txt"
    write_evaluator_list(val_rows, full_val_list)

    subset_results = []
    for config in parameter_grid():
        subset_results.append(
            _evaluate_config(
                rows=subset_rows,
                list_path=subset_list,
                culane_root=culane_root,
                evaluator=evaluator,
                result_root=run_root / "sweep" / "subset" / _config_id(config),
                config=config,
            )
        )
    ranked = sorted(
        subset_results,
        key=lambda item: float(item["metrics"]["f_measure"] if item["metrics"]["f_measure"] is not None else -1),
        reverse=True,
    )
    finalists = ranked[:FULL_VAL_FINALISTS]
    full_results = []
    for item in finalists:
        config = item["config"]
        full_results.append(
            _evaluate_config(
                rows=val_rows,
                list_path=full_val_list,
                culane_root=culane_root,
                evaluator=evaluator,
                result_root=run_root / "sweep" / "full_val" / _config_id(config),
                config=config,
            )
        )
    best = max(
        full_results,
        key=lambda item: float(item["metrics"]["f_measure"] if item["metrics"]["f_measure"] is not None else -1),
    )
    frozen_path = run_root / "frozen_config.json"
    frozen_existing = _json_read(frozen_path)
    if frozen_existing is not None and frozen_existing != best["config"]:
        raise RuntimeError(f"validation config is already frozen to a different value: {frozen_path}")
    _json_write(frozen_path, best["config"])
    result = {
        "schema_version": "canny-hough-sweep-v1",
        "protocol": {
            "selection_split": "val",
            "subset_sampling": "evenly_spaced",
            "subset_count": SWEEP_SAMPLE_COUNT,
            "full_val_finalists": FULL_VAL_FINALISTS,
            "test_used": False,
        },
        "coverage": {"val_subset": len(subset_rows), "val_full": len(val_rows)},
        "subset_results": subset_results,
        "full_val_results": full_results,
        "frozen_config": best["config"],
        "artifact_hashes": {
            "val_list_sha256": _sha256(val_list),
            "subset_list_sha256": _sha256(subset_list),
            "subset_rows_sha256": _sha256(subset_rows_path),
            "full_val_evaluator_list_sha256": _sha256(full_val_list),
            "evaluator_sha256": _sha256(evaluator),
            "frozen_config_sha256": _sha256(frozen_path),
        },
    }
    _json_write(run_root / "sweep.json", result)
    return result


def run_final_test(*, culane_root: Path, evaluator: Path, run_root: Path) -> dict[str, Any]:
    final_path = run_root / "final_test.json"
    ensure_final_test_not_completed(final_path)
    config = _json_read(run_root / "frozen_config.json")
    if config is None:
        raise FileNotFoundError("validation config is not frozen; run the validation-only sweep first")
    test_list = culane_root / "list" / "test.txt"
    test_rows = _rows(test_list)
    test_evaluator_list = run_root / "protocol" / "test_images.txt"
    write_evaluator_list(test_rows, test_evaluator_list)
    prediction_root = run_root / "final_test" / "predictions"
    count = generate_predictions(rows=test_rows, culane_root=culane_root, prediction_root=prediction_root, config=config)
    aggregate = run_official_evaluator(
        evaluator=evaluator,
        culane_root=culane_root,
        prediction_root=prediction_root,
        list_path=test_evaluator_list,
        output_path=run_root / "final_test" / "official" / "aggregate.txt",
    )
    from adas_baselines.lane.culane import CULANE_OFFICIAL_TEST_SPLITS

    scenarios = {}
    for name, relative_list in CULANE_OFFICIAL_TEST_SPLITS.items():
        scenarios[name] = run_official_evaluator(
            evaluator=evaluator,
            culane_root=culane_root,
            prediction_root=prediction_root,
            list_path=culane_root / relative_list,
            output_path=run_root / "final_test" / "official" / f"{name}.txt",
        )
    result = {
        "schema_version": "canny-hough-final-test-v1",
        "manual_only": True,
        "completed_once": True,
        "config": config,
        "coverage": {"test": count},
        "metrics": {"aggregate": aggregate, "scenarios": scenarios},
        "artifact_hashes": {
            "test_list_sha256": _sha256(test_list),
            "test_evaluator_list_sha256": _sha256(test_evaluator_list),
            "evaluator_sha256": _sha256(evaluator),
            "frozen_config_sha256": _sha256(run_root / "frozen_config.json"),
        },
    }
    _json_write(final_path, result)
    return result


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot summarize an empty timing sequence")
    ordered = sorted(values)
    rank = math.ceil(fraction * len(ordered)) - 1
    return ordered[max(0, min(rank, len(ordered) - 1))]


def _timing_summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": _percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def _runtime_worker(*, culane_root: Path, config_path: Path) -> dict[str, Any]:
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise RuntimeError("runtime measurement requires opencv-python") from exc
    from adas_baselines.lane.canny_hough import CannyRoiHoughAdapter

    config = _json_read(config_path)
    if config is None:
        raise FileNotFoundError(config_path)
    test_rows = _rows(culane_root / "list" / "test.txt")
    selected = [test_rows[index] for index in evenly_spaced_indices(len(test_rows), RUNTIME_SAMPLE_COUNT)]
    stage_values = {name: [] for name in ("preprocess", "inference", "postprocess", "total")}
    with CannyRoiHoughAdapter(**config) as adapter:
        for index in range(RUNTIME_WARMUP):
            image_field = selected[index % len(selected)].split()[0]
            frame = cv2.imread(str(culane_root / image_field.lstrip("/\\")), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(image_field)
            adapter.predict(frame, frame_id=image_field, timestamp_seconds=0.0)
        for index, row in enumerate(selected):
            image_field = row.split()[0]
            frame = cv2.imread(str(culane_root / image_field.lstrip("/\\")), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(image_field)
            start = perf_counter()
            record = adapter.predict(frame, frame_id=image_field, timestamp_seconds=float(index))
            stage_values["total"].append((perf_counter() - start) * 1000)
            stage_values["preprocess"].append(record.timing.preprocess_ms)
            stage_values["inference"].append(record.timing.inference_ms)
            stage_values["postprocess"].append(record.timing.postprocess_ms)
    timings = {name: _timing_summary(values) for name, values in stage_values.items()}
    return {
        "batch_size": 1,
        "warmup_iterations": RUNTIME_WARMUP,
        "measured_iterations": len(selected),
        "sampling": "evenly_spaced_culane_test",
        "input_resolution": "native",
        "isolated_process": True,
        "disk_io_included": False,
        "preprocess_ms": timings["preprocess"],
        "inference_ms": timings["inference"],
        "postprocess_ms": timings["postprocess"],
        "total_ms": timings["total"],
        "fps": 1000.0 / timings["total"]["mean"],
        "gpu": _gpu_name(),
        "peak_vram_allocated_mb": 0.0,
        "process_peak_rss_mb": _peak_rss_mb(),
        "coverage": {"test_images": len(selected)},
        "stage_timings": timings,
    }


def run_runtime(*, culane_root: Path, run_root: Path) -> dict[str, Any]:
    config_path = run_root / "frozen_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_runtime-worker",
        "--culane-root",
        str(culane_root),
        "--config",
        str(config_path),
    ]
    reports = []
    for _ in range(2):
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        reports.append(json.loads(completed.stdout))
    medians = [float(report["total_ms"]["median"]) for report in reports]
    lower = min(medians)
    result = dict(reports[0])
    result.update(
        {
            "repeat_count": 2,
            "repeat_total_median_ms": medians,
            "repeat_median_relative_delta": (max(medians) - lower) / lower if lower else math.inf,
            "stability_warning": ((max(medians) - lower) / lower if lower else math.inf) > 0.10,
            "repeat_reports": reports,
        }
    )
    result["schema_version"] = "lane-runtime-v1"
    result["artifact_hashes"] = {
        "test_list_sha256": _sha256(culane_root / "list" / "test.txt"),
        "frozen_config_sha256": _sha256(config_path),
        "runner_sha256": _sha256(Path(__file__).resolve()),
    }
    _json_write(run_root / "runtime.json", result)
    return result


def build_summary(*, run_root: Path) -> dict[str, Any]:
    sweep = _json_read(run_root / "sweep.json")
    repaired_final_path = run_root / "final_test_repaired.json"
    original_final_path = run_root / "final_test.json"
    final_path = repaired_final_path if repaired_final_path.is_file() else original_final_path
    final_test = _json_read(final_path)
    runtime = _json_read(run_root / "runtime.json")
    missing: list[str] = []
    if not sweep or not sweep.get("coverage"):
        missing.append("validation_coverage")
    if not final_test or not final_test.get("coverage"):
        missing.append("test_coverage")
    if not final_test or not final_test.get("metrics"):
        missing.append("test_metrics")
    if not runtime or not runtime.get("stage_timings"):
        missing.append("runtime")
    if not runtime or runtime.get("repeat_count", 0) < 2:
        missing.append("runtime_repeats")
    if not runtime or runtime.get("gpu") != "NVIDIA GeForce RTX 5060 Ti":
        missing.append("runtime_gpu")
    for field in ("fps", "peak_vram_allocated_mb", "process_peak_rss_mb", "input_resolution"):
        if not runtime or runtime.get(field) is None:
            missing.append(f"runtime_{field}")
    if not final_test or final_test.get("coverage", {}).get("test") != 34_680:
        missing.append("test_full_coverage")
    hashes = {}
    for artifact in (sweep, final_test, runtime):
        if artifact:
            hashes.update(artifact.get("artifact_hashes", {}))
    if not hashes:
        missing.append("artifact_hashes")
    frozen_path = run_root / "frozen_config.json"
    runtime_path = run_root / "runtime.json"
    sweep_path = run_root / "sweep.json"
    source_paths = [
        path
        for path in (sweep_path, frozen_path, original_final_path, repaired_final_path, runtime_path)
        if path.is_file()
    ]
    aggregate = (final_test or {}).get("metrics", {}).get("aggregate") or {}
    scenarios = (final_test or {}).get("metrics", {}).get("scenarios") or {}

    def metric_block(raw: Mapping[str, Any] | None, *, crossroad: bool = False) -> dict[str, Any]:
        value = raw or {}
        if crossroad:
            return {
                "precision": None,
                "recall": None,
                "f1": None,
                "true_positives": None,
                "false_positives": value.get("false_positives", value.get("fp")),
                "false_negatives": None,
            }
        return {
            "precision": value.get("precision"),
            "recall": value.get("recall"),
            "f1": value.get("f_measure", value.get("f1")),
            "true_positives": value.get("true_positives", value.get("tp")),
            "false_positives": value.get("false_positives", value.get("fp")),
            "false_negatives": value.get("false_negatives", value.get("fn")),
        }

    normalized_runtime = {
        "batch_size": None if runtime is None else runtime.get("batch_size"),
        "warmup_iterations": None if runtime is None else runtime.get("warmup_iterations"),
        "benchmark_iterations": None if runtime is None else runtime.get("measured_iterations"),
        "disk_io_included": None if runtime is None else runtime.get("disk_io_included"),
        "isolated_process": None if runtime is None else runtime.get("isolated_process"),
        "gpu": None if runtime is None else runtime.get("gpu"),
        "input_resolution": None if runtime is None else runtime.get("input_resolution"),
        "preprocess_ms": None if runtime is None else runtime.get("preprocess_ms"),
        "inference_ms": None if runtime is None else runtime.get("inference_ms"),
        "postprocess_ms": None if runtime is None else runtime.get("postprocess_ms"),
        "total_latency_ms": {
            "mean": None if runtime is None else runtime.get("total_ms", {}).get("mean"),
            "p50": None if runtime is None else runtime.get("total_ms", {}).get("median"),
            "p95": None if runtime is None else runtime.get("total_ms", {}).get("p95"),
        },
        "fps": None if runtime is None else runtime.get("fps"),
        "peak_vram_mb": None if runtime is None else runtime.get("peak_vram_allocated_mb"),
        "process_peak_rss_mb": None if runtime is None else runtime.get("process_peak_rss_mb"),
        "repeat_count": None if runtime is None else runtime.get("repeat_count"),
        "repeat_median_relative_delta": None if runtime is None else runtime.get("repeat_median_relative_delta"),
        "stability_warning": None if runtime is None else runtime.get("stability_warning"),
    }
    summary = {
        "schema": "lane-baseline-summary-v1",
        "schema_version": "lane-baseline-summary-v1",
        "status": "complete" if not missing else "incomplete",
        "identity": {
            "baseline_id": "canny-hough-seed17",
            "display_name": "Canny-ROI-Hough",
            "primary": True,
        },
        "model": {
            "name": "canny_hough",
            "architecture": "Canny-ROI-Hough",
            "repository": "in-repo classical baseline",
            "revision": _git_revision(),
            "input_resolution": normalized_runtime.get("input_resolution"),
            "parameter_count": 0,
            "checkpoint_size_bytes": frozen_path.stat().st_size if frozen_path.is_file() else None,
        },
        "run": {
            "run_id": "canny_hough_seed17",
            "seed": 17,
            "started_at": _mtime_iso(sweep_path),
            "completed_at": _mtime_iso(final_path),
            "gaps": list(dict.fromkeys(missing)),
        },
        "checkpoint": {
            "frozen": frozen_path.is_file() and sweep is not None,
            "selection_split": "validation" if sweep else None,
            "test_used_for_selection": False if sweep else None,
            "path": str(frozen_path) if frozen_path.is_file() else None,
            "sha256": _sha256(frozen_path) if frozen_path.is_file() else None,
        },
        "dataset": {
            "name": "CULane",
            "split": "test",
            "expected_samples": 34_680,
            "evaluated_samples": None if final_test is None else final_test.get("coverage", {}).get("test"),
            "split_manifest_sha256": None
            if final_test is None
            else final_test.get("artifact_hashes", {}).get("test_list_sha256"),
        },
        "evaluator": {
            "name": "Official CULane evaluator",
            "official": True,
            "revision": None
            if final_test is None
            else f"sha256:{final_test.get('artifact_hashes', {}).get('evaluator_sha256')}",
            "raw_output": str(final_path) if final_path.is_file() else None,
            "raw_output_sha256": _sha256(final_path) if final_path.is_file() else None,
            "overall": metric_block(aggregate),
            "scenarios": {name: metric_block(scenarios.get(name), crossroad=name == "crossroad") for name in (
                "normal", "crowd", "highlight", "shadow", "no_line", "arrow", "curve", "crossroad", "night"
            )},
        },
        "runtime": normalized_runtime,
        "provenance": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "code_revision": _git_revision(),
            "command": [sys.executable, str(Path(__file__).resolve()), "summary", "--run-root", str(run_root)],
            "source_artifacts": [str(path) for path in source_paths],
            "hashes": {str(path): _sha256(path) for path in source_paths},
        },
        "missing": list(dict.fromkeys(missing)),
        "protocol": None if sweep is None else sweep.get("protocol"),
        "frozen_config": None if sweep is None else sweep.get("frozen_config"),
        "coverage": {
            "validation": None if sweep is None else sweep.get("coverage"),
            "test": None if final_test is None else final_test.get("coverage"),
            "runtime": None if runtime is None else runtime.get("coverage"),
        },
        "metrics": {
            "validation": None if sweep is None else sweep.get("full_val_results"),
            "test": None if final_test is None else final_test.get("metrics"),
        },
        "artifact_hashes": hashes or None,
    }
    return summary


def write_summary(*, run_root: Path) -> dict[str, Any]:
    summary = build_summary(run_root=run_root)
    from adas_baselines.lane.comparison import validate_lane_baseline_summary

    summary = validate_lane_baseline_summary(summary)
    _json_write(run_root / "lane_baseline_summary.json", summary)
    _json_write(run_root / "final_summary.json", summary)
    return summary


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return None if not value else Path(value).expanduser().resolve()


def _required_path(value: Path | None, env_name: str) -> Path:
    if value is None:
        value = _env_path(env_name)
    if value is None:
        raise ValueError(f"provide the argument or set {env_name}")
    return value.resolve()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--culane-root", type=Path)
    common.add_argument("--run-root", type=Path)
    evaluated = argparse.ArgumentParser(add_help=False, parents=[common])
    evaluated.add_argument("--evaluator", type=Path, required=True)
    sub.add_parser("sweep", parents=[evaluated])
    sub.add_parser("final-test", parents=[evaluated])
    sub.add_parser("runtime", parents=[common])
    sub.add_parser("summary").add_argument("--run-root", type=Path)
    worker = sub.add_parser("_runtime-worker")
    worker.add_argument("--culane-root", type=Path, required=True)
    worker.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "_runtime-worker":
        print(json.dumps(_runtime_worker(culane_root=args.culane_root.resolve(), config_path=args.config.resolve())))
        return 0
    run_root = _required_path(args.run_root, "ADAS_QUAN_ARTIFACT_ROOT")
    if args.run_root is None:
        run_root = run_root / "lane" / "canny_hough_seed17"
    if args.command == "summary":
        result = write_summary(run_root=run_root)
    else:
        data_root = _required_path(args.culane_root, "ADAS_DATA_ROOT")
        culane_root = data_root if args.culane_root is not None else data_root / "canonical" / "CULane"
        if args.command == "sweep":
            result = run_sweep(culane_root=culane_root, evaluator=args.evaluator.resolve(), run_root=run_root)
        elif args.command == "final-test":
            result = run_final_test(culane_root=culane_root, evaluator=args.evaluator.resolve(), run_root=run_root)
        else:
            result = run_runtime(culane_root=culane_root, run_root=run_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
