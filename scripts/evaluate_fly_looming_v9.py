#!/usr/bin/env python3
"""Evaluate V9 conservative fusion on nuScenes research Dev."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import psutil


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from adas_baselines.depth.looming_ttc_public import (  # noqa: E402
    PublicTtcSample,
    evaluate_ttc_predictions,
)
from adas_baselines.depth.ttc import TTC_METHODS  # noqa: E402
from scripts.evaluate_fly_looming_nuscenes import (  # noqa: E402
    _git_revision,
    _quantile,
    _read_json,
    _read_jsonl,
    _sha256,
    _verify_sha256,
    _write_failures,
    _write_json,
    _write_jsonl,
)
from scripts.evaluate_fly_looming_ttc import (  # noqa: E402
    _calibration_reports,
    _cluster_bootstrap_improvement,
    _safety_comparison,
    evaluate_dev_gate,
)


RowPredictor = Callable[[Mapping[str, Any], float], float | None]


def conservative_hybrid_prediction(
    row: Mapping[str, Any], *, alpha: float, baseline_method: str
) -> float | None:
    weight = float(alpha)
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("alpha must be finite and within [0, 1]")
    baseline = _baseline_value(row, baseline_method)
    if baseline is None:
        return None
    looming_raw = row.get("experimental_ttc_seconds")
    if looming_raw is None:
        return baseline
    looming = float(looming_raw)
    if not math.isfinite(looming) or looming <= 0.0 or looming >= baseline:
        return baseline
    return baseline - weight * (baseline - looming)


def baseline_scale_prediction(
    row: Mapping[str, Any], *, scale: float, baseline_method: str
) -> float | None:
    factor = float(scale)
    if not math.isfinite(factor) or not 0.0 < factor <= 1.0:
        raise ValueError("scale must be finite and within (0, 1]")
    baseline = _baseline_value(row, baseline_method)
    return None if baseline is None else baseline * factor


def select_parameter_by_sequence_cv(
    rows: Sequence[Mapping[str, Any]],
    *,
    parameters: Sequence[float],
    predictor: RowPredictor,
) -> dict[str, Any]:
    sequences = sorted({str(row["sequence_id"]) for row in rows})
    if len(sequences) < 2:
        raise ValueError("sequence cross-validation requires at least two sequences")
    if not parameters:
        raise ValueError("at least one parameter is required")
    prediction_by_index: dict[int, float | None] = {}
    folds: list[dict[str, Any]] = []
    for held_out in sequences:
        train_indices = [
            index for index, row in enumerate(rows) if str(row["sequence_id"]) != held_out
        ]
        held_indices = [
            index for index, row in enumerate(rows) if str(row["sequence_id"]) == held_out
        ]
        candidates: list[dict[str, Any]] = []
        for parameter_index, parameter in enumerate(parameters):
            train_predictions = [predictor(rows[index], float(parameter)) for index in train_indices]
            metrics = _row_metrics([rows[index] for index in train_indices], train_predictions)
            candidates.append(
                {
                    "parameter": float(parameter),
                    "parameter_index": parameter_index,
                    "metrics": metrics,
                }
            )
        selected = min(
            candidates,
            key=lambda item: (
                math.inf if item["metrics"]["mae_seconds"] is None else item["metrics"]["mae_seconds"],
                math.inf if item["metrics"]["rmse_seconds"] is None else item["metrics"]["rmse_seconds"],
                item["parameter_index"],
            ),
        )
        held_predictions = [
            predictor(rows[index], float(selected["parameter"])) for index in held_indices
        ]
        for index, prediction in zip(held_indices, held_predictions, strict=True):
            prediction_by_index[index] = prediction
        folds.append(
            {
                "held_out_sequence": held_out,
                "fit_sequences": [sequence for sequence in sequences if sequence != held_out],
                "fit_sample_count": len(train_indices),
                "selected_parameter": selected["parameter"],
                "training_metrics": selected["metrics"],
            }
        )
    predictions = [prediction_by_index.get(index) for index in range(len(rows))]
    metrics = _row_metrics(rows, predictions)
    return {**metrics, "predictions": predictions, "folds": folds}


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v9":
        raise ValueError("V9 evaluator requires protocol_version v9")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")
    source = config["source_v8"]
    for key in ("ttc_predictions", "final_summary"):
        _verify_sha256(ROOT / source[key], source[f"{key}_sha256"])
    source_summary = _read_json(ROOT / source["final_summary"])
    if source_summary.get("protocol_version") != "v8" or source_summary.get("conclusion") != "reject":
        raise ValueError("V9 requires the frozen rejected V8 research_dev run")

    rows = list(_read_jsonl(ROOT / source["ttc_predictions"]))
    baseline_method = str(config["controlled_change"]["baseline_method"])
    if baseline_method not in TTC_METHODS:
        raise ValueError("V9 baseline method must remain in the locked TTC registry")
    samples = tuple(_sample_from_row(row) for row in rows)
    baseline_predictions = [_baseline_value(row, baseline_method) for row in rows]
    baseline_metrics = evaluate_ttc_predictions(samples, baseline_predictions)

    hybrid = select_parameter_by_sequence_cv(
        rows,
        parameters=tuple(float(value) for value in config["selection"]["alpha_grid"]),
        predictor=lambda row, alpha: conservative_hybrid_prediction(
            row, alpha=alpha, baseline_method=baseline_method
        ),
    )
    predictions = list(hybrid.pop("predictions"))
    candidate_metrics = evaluate_ttc_predictions(samples, predictions)
    baseline_only = select_parameter_by_sequence_cv(
        rows,
        parameters=tuple(
            float(value) for value in config["attribution_ablation"]["scale_grid"]
        ),
        predictor=lambda row, scale: baseline_scale_prediction(
            row, scale=scale, baseline_method=baseline_method
        ),
    )
    baseline_only_predictions = list(baseline_only.pop("predictions"))
    baseline_only_metrics = evaluate_ttc_predictions(samples, baseline_only_predictions)

    bootstrap = _cluster_bootstrap_improvement(
        samples,
        predictions,
        baseline_predictions,
        repetitions=int(config["calibration"]["bootstrap"]["repetitions"]),
        seed=int(config["calibration"]["bootstrap"]["seed"]),
    )
    safety = _safety_comparison(
        samples,
        predictions,
        baseline_predictions,
        dangerous_ttc=float(config["warning_protocol"]["dangerous_ttc_seconds"]),
        warning_ttc=float(config["warning_protocol"]["warning_ttc_seconds"]),
    )
    reports = _calibration_reports(samples, predictions)
    runtime = _benchmark_hybrid(rows, config=config, baseline_method=baseline_method)
    gate = evaluate_dev_gate(
        candidate_metrics=candidate_metrics,
        baseline_metrics=baseline_metrics,
        sequence_count=len({sample.sequence_id for sample in samples}),
        bootstrap=bootstrap,
        safety=safety,
        gates=config["gates"],
        reports_present=all(
            reports.get(name) is not None
            for name in ("calibration_curve", "reliability", "uncertainty", "abstention")
        ),
    )
    attribution = (
        float(candidate_metrics["mae_seconds"]) < float(baseline_only_metrics["mae_seconds"])
        and float(candidate_metrics["rmse_seconds"])
        < float(baseline_only_metrics["rmse_seconds"])
    )
    gate.update(
        looming_attribution=attribution,
        detector_p95=runtime["total_latency_ms"]["p95"]
        <= float(config["gates"]["detector_p95_ms_max"]),
        incremental_rss=runtime["peak_incremental_rss_mb"]
        <= float(config["gates"]["incremental_rss_mb_max"]),
        runtime_stability=runtime["median_drift_fraction"]
        <= float(config["gates"]["runtime_median_drift_fraction_max"]),
    )
    gate["passed"] = all(value for key, value in gate.items() if key != "passed")
    improvement = {
        "mae_fraction": (
            float(baseline_metrics["mae_seconds"]) - float(candidate_metrics["mae_seconds"])
        )
        / float(baseline_metrics["mae_seconds"]),
        "rmse_fraction": (
            float(baseline_metrics["rmse_seconds"]) - float(candidate_metrics["rmse_seconds"])
        )
        / float(baseline_metrics["rmse_seconds"]),
        **bootstrap,
    }
    output = ROOT / config["artifact_root"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "failure_cases").mkdir()
    data_manifest = {
        "dataset": "nuScenes v1.0-trainval CAM_FRONT",
        "split": "research_dev",
        "scene_count": len({sample.sequence_id for sample in samples}),
        "sample_count": len(samples),
        "sealed_validation_consumed": False,
        "source_v8_ttc_predictions_sha256": source["ttc_predictions_sha256"],
    }
    metrics = {
        "candidate": candidate_metrics,
        "baseline": baseline_metrics,
        "baseline_method": baseline_method,
        "improvement": improvement,
        "safety": safety,
        "gate": gate,
    }
    ablations = {
        "baseline_only_multiplicative_recalibration": {
            "metrics": baseline_only_metrics,
            "selection": baseline_only,
            "attribution_passed": attribution,
        }
    }
    summary = {
        "schema": "fly_looming_public_ttc_final_summary",
        "schema_version": 1,
        "status": "complete",
        "protocol_version": "v9",
        "split": "research_dev",
        "run_id": run_id,
        "revision": _git_revision(),
        "experimental_method_id": config["experimental_method_id"],
        "registered_in_ttc_methods": config["experimental_method_id"] in TTC_METHODS,
        "conclusion": "pending_validation" if gate["passed"] else "reject",
        "hypothesis": config["hypothesis"],
        "scene_count": len({sample.sequence_id for sample in samples}),
        "finite_event_count": candidate_metrics["finite_count"],
        "coverage": candidate_metrics["coverage"],
        "candidate_metrics": candidate_metrics,
        "best_existing_method": baseline_method,
        "best_existing_metrics": baseline_metrics,
        "baseline_only_recalibration_metrics": baseline_only_metrics,
        "improvement": improvement,
        "safety": safety,
        "gate": gate,
        "runtime": runtime,
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "v8_ttc_predictions_sha256": source["ttc_predictions_sha256"],
        },
        "limitations": [
            "V9 reuses V8 out-of-fold looming TTC and does not retrain image features",
            "hybrid alpha and baseline-only scale are selected with leave-one-scene-out Dev folds",
            "sealed validation remains unopened unless every Dev gate passes",
        ],
    }
    prediction_rows = [
        {
            **dict(row),
            "v9_hybrid_ttc_seconds": prediction,
            "v9_baseline_only_ttc_seconds": baseline_only_prediction,
        }
        for row, prediction, baseline_only_prediction in zip(
            rows, predictions, baseline_only_predictions, strict=True
        )
    ]
    _write_json(output / "config.json", config)
    _write_json(output / "hypothesis.json", config["hypothesis"])
    _write_json(output / "data_manifest.json", data_manifest)
    _write_jsonl(output / "predictions.jsonl", prediction_rows)
    _write_jsonl(output / "ttc_predictions.jsonl", prediction_rows)
    _write_json(output / "metrics.json", metrics)
    _write_json(
        output / "calibration.json",
        {"hybrid_selection": hybrid, "reports": reports, "frozen": bool(gate["passed"])},
    )
    _write_json(output / "ablations.json", ablations)
    _write_json(output / "runtime.json", runtime)
    metadata = [
        {"annotation_token": row["annotation_token"], "sample_token": row["sample_token"]}
        for row in rows
    ]
    _write_failures(
        output / "failure_cases", samples, metadata, predictions, baseline_predictions
    )
    _write_json(output / "final_summary.json", summary)
    return output


def _sample_from_row(row: Mapping[str, Any]) -> PublicTtcSample:
    baseline = {method: row["baseline_ttc_seconds"].get(method) for method in TTC_METHODS}
    return PublicTtcSample(
        sequence_id=str(row["sequence_id"]),
        frame_index=int(row["frame_index"]),
        track_id=str(row["track_id"]),
        object_type=str(row["object_type"]),
        distance_m=float(row["distance_m"]),
        oracle_ttc_seconds=float(row["oracle_ttc_seconds"]),
        angular_expansion_rate=(
            None if row.get("angular_expansion_rate") is None else float(row["angular_expansion_rate"])
        ),
        looming_score=float(row.get("looming_score", 0.0)),
        confidence=float(row.get("confidence", 0.0)),
        observation_reason=str(row.get("observation_reason", "unknown")),
        baseline_ttc_seconds=baseline,
        history_first_frame=int(row["history_first_frame"]),
        history_last_frame=int(row["history_last_frame"]),
        oracle_first_frame=int(row["oracle_first_frame"]),
        oracle_last_frame=int(row["oracle_last_frame"]),
    )


def _baseline_value(row: Mapping[str, Any], method: str) -> float | None:
    raw = row["baseline_ttc_seconds"].get(method)
    if raw is None:
        return None
    value = float(raw)
    return value if math.isfinite(value) and value > 0.0 else None


def _row_metrics(
    rows: Sequence[Mapping[str, Any]], predictions: Sequence[float | None]
) -> dict[str, float | int | None]:
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions must have identical lengths")
    errors = [
        float(prediction) - float(row["oracle_ttc_seconds"])
        for row, prediction in zip(rows, predictions, strict=True)
        if prediction is not None and math.isfinite(float(prediction)) and float(prediction) > 0.0
    ]
    return {
        "count": len(rows),
        "finite_count": len(errors),
        "coverage": len(errors) / len(rows) if rows else 0.0,
        "bias_seconds": statistics.fmean(errors) if errors else None,
        "mae_seconds": statistics.fmean(abs(error) for error in errors) if errors else None,
        "rmse_seconds": (
            math.sqrt(statistics.fmean(error * error for error in errors)) if errors else None
        ),
    }


def _benchmark_hybrid(
    rows: Sequence[Mapping[str, Any]], *, config: Mapping[str, Any], baseline_method: str
) -> dict[str, Any]:
    runtime_config = config["runtime"]
    selected = list(rows[: int(runtime_config["warmup_rows"]) + int(runtime_config["measured_rows"])])
    alpha = 0.5
    process = psutil.Process()
    before_rss = process.memory_info().rss
    peak_rss = before_rss
    repeat_medians: list[float] = []
    all_timings: list[float] = []
    for _ in range(int(runtime_config["repeats"])):
        timings: list[float] = []
        for index, row in enumerate(selected):
            started = time.perf_counter_ns()
            conservative_hybrid_prediction(row, alpha=alpha, baseline_method=baseline_method)
            elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
            if index >= int(runtime_config["warmup_rows"]):
                timings.append(elapsed)
            peak_rss = max(peak_rss, process.memory_info().rss)
        repeat_medians.append(statistics.median(timings))
        all_timings.extend(timings)
    hybrid_median = statistics.median(repeat_medians)
    hybrid_drift = (
        (max(repeat_medians) - min(repeat_medians)) / hybrid_median
        if hybrid_median > 0.0
        else math.inf
    )
    inherited = _read_json(ROOT / runtime_config["inherited_detector_runtime"])
    hybrid_p95 = _quantile(all_timings, 0.95)
    inherited_total = inherited["total_latency_ms"]
    return {
        "protocol": {
            "component": "inherited V7 detector plus V9 conservative fusion",
            "warmup_rows": runtime_config["warmup_rows"],
            "measured_rows": min(
                int(runtime_config["measured_rows"]),
                max(0, len(selected) - int(runtime_config["warmup_rows"])),
            ),
            "repeats": runtime_config["repeats"],
            "batch_size": 1,
            "disk_io_excluded_from_timing": True,
        },
        "inherited_detector_runtime": inherited,
        "hybrid_only": {
            "repeat_medians_ms": repeat_medians,
            "median_drift_fraction": hybrid_drift,
            "p95_ms": hybrid_p95,
        },
        "median_drift_fraction": max(
            float(inherited["median_drift_fraction"]), hybrid_drift
        ),
        "peak_incremental_rss_mb": float(inherited["peak_incremental_rss_mb"])
        + (peak_rss - before_rss) / (1024.0 * 1024.0),
        "total_latency_ms": {
            "mean": float(inherited_total["mean"]) + statistics.fmean(all_timings),
            "p50": float(inherited_total["p50"]) + _quantile(all_timings, 0.5),
            "p95": float(inherited_total["p95"]) + hybrid_p95,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/depth/fly_looming_v9.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="research_dev", choices=("research_dev",))
    args = parser.parse_args()
    output = run_evaluation(config_path=args.config, run_id=args.run_id)
    summary = _read_json(output / "final_summary.json")
    print(json.dumps({"run": output.as_posix(), "conclusion": summary["conclusion"], "gate": summary["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
