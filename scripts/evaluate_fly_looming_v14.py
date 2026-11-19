#!/usr/bin/env python3
"""Evaluate V14 continuous-L1 fusion of V12 height TTC with finite_difference."""

from __future__ import annotations

import argparse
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

from adas_baselines.depth.looming_ttc_public import evaluate_ttc_predictions  # noqa: E402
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
from scripts.evaluate_fly_looming_v9 import (  # noqa: E402
    _baseline_value,
    _row_metrics,
    _sample_from_row,
    baseline_scale_prediction,
    conservative_hybrid_prediction,
)


ParameterFitter = Callable[[Sequence[Mapping[str, Any]]], float]
RowPredictor = Callable[[Mapping[str, Any], float], float | None]


def fit_clipped_median_alpha(
    rows: Sequence[Mapping[str, Any]], *, baseline_method: str
) -> float:
    """Fit the preregistered V14 conservative fusion weight."""
    ratios: list[float] = []
    for row in rows:
        baseline = _baseline_value(row, baseline_method)
        looming_raw = row.get("experimental_ttc_seconds")
        oracle_raw = row.get("oracle_ttc_seconds")
        if baseline is None or looming_raw is None or oracle_raw is None:
            continue
        looming = float(looming_raw)
        oracle = float(oracle_raw)
        gap = baseline - looming
        if not math.isfinite(looming) or not math.isfinite(oracle) or looming <= 0.0 or gap <= 0.0:
            continue
        ratios.append((baseline - oracle) / gap)
    if not ratios:
        raise ValueError("cannot fit alpha without active finite height-TTC rows")
    return min(1.0, max(0.0, float(statistics.median(ratios))))


def fit_clipped_median_baseline_scale(
    rows: Sequence[Mapping[str, Any]], *, baseline_method: str
) -> float:
    """Fit the continuous baseline-only attribution ablation."""
    ratios: list[float] = []
    for row in rows:
        baseline = _baseline_value(row, baseline_method)
        oracle_raw = row.get("oracle_ttc_seconds")
        if baseline is None or oracle_raw is None:
            continue
        oracle = float(oracle_raw)
        if math.isfinite(oracle) and oracle > 0.0:
            ratios.append(oracle / baseline)
    if not ratios:
        raise ValueError("cannot fit baseline scale without finite positive TTC rows")
    return min(1.0, max(sys.float_info.epsilon, float(statistics.median(ratios))))


def select_continuous_parameter_by_sequence_cv(
    rows: Sequence[Mapping[str, Any]],
    *,
    fitter: ParameterFitter,
    predictor: RowPredictor,
    parameter_name: str,
) -> dict[str, Any]:
    """Fit one scalar on training scenes and predict each held-out scene."""
    sequences = sorted({str(row["sequence_id"]) for row in rows})
    if len(sequences) < 2:
        raise ValueError("sequence cross-validation requires at least two sequences")
    prediction_by_index: dict[int, float | None] = {}
    folds: list[dict[str, Any]] = []
    for held_out in sequences:
        train_indices = [
            index for index, row in enumerate(rows) if str(row["sequence_id"]) != held_out
        ]
        held_indices = [
            index for index, row in enumerate(rows) if str(row["sequence_id"]) == held_out
        ]
        train_rows = [rows[index] for index in train_indices]
        parameter = float(fitter(train_rows))
        train_predictions = [predictor(row, parameter) for row in train_rows]
        held_predictions = [predictor(rows[index], parameter) for index in held_indices]
        for index, prediction in zip(held_indices, held_predictions, strict=True):
            prediction_by_index[index] = prediction
        folds.append(
            {
                "held_out_sequence": held_out,
                "fit_sequences": [sequence for sequence in sequences if sequence != held_out],
                "fit_sample_count": len(train_indices),
                "parameter_name": parameter_name,
                "selected_parameter": parameter,
                "training_metrics": _row_metrics(train_rows, train_predictions),
            }
        )
    predictions = [prediction_by_index.get(index) for index in range(len(rows))]
    metrics = _row_metrics(rows, predictions)
    return {**metrics, "predictions": predictions, "folds": folds}


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v14":
        raise ValueError("V14 evaluator requires protocol_version v14")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")
    source = config["source_v12"]
    for key in ("ttc_predictions", "final_summary", "runtime"):
        _verify_sha256(ROOT / source[key], source[f"{key}_sha256"])
    source_summary = _read_json(ROOT / source["final_summary"])
    if source_summary.get("protocol_version") != "v12" or source_summary.get("conclusion") != "reject":
        raise ValueError("V14 requires the frozen rejected V12 research_dev run")

    rows = list(_read_jsonl(ROOT / source["ttc_predictions"]))
    samples = tuple(_sample_from_row(row) for row in rows)
    baseline_method = str(config["controlled_change"]["baseline_method"])
    baseline_predictions = [_baseline_value(row, baseline_method) for row in rows]
    baseline_metrics = evaluate_ttc_predictions(samples, baseline_predictions)
    hybrid = select_continuous_parameter_by_sequence_cv(
        rows,
        fitter=lambda train_rows: fit_clipped_median_alpha(
            train_rows, baseline_method=baseline_method
        ),
        predictor=lambda row, alpha: conservative_hybrid_prediction(
            row, alpha=alpha, baseline_method=baseline_method
        ),
        parameter_name="alpha",
    )
    predictions = list(hybrid.pop("predictions"))
    candidate_metrics = evaluate_ttc_predictions(samples, predictions)
    baseline_only = select_continuous_parameter_by_sequence_cv(
        rows,
        fitter=lambda train_rows: fit_clipped_median_baseline_scale(
            train_rows, baseline_method=baseline_method
        ),
        predictor=lambda row, scale: baseline_scale_prediction(
            row, scale=scale, baseline_method=baseline_method
        ),
        parameter_name="scale",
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
    full_dev_alpha = fit_clipped_median_alpha(rows, baseline_method=baseline_method)
    full_dev_baseline_scale = fit_clipped_median_baseline_scale(
        rows, baseline_method=baseline_method
    )
    runtime = _benchmark_fusion(
        rows, config=config, baseline_method=baseline_method, alpha=full_dev_alpha
    )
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
        "source_v12_ttc_predictions_sha256": source["ttc_predictions_sha256"],
    }
    metrics = {
        "candidate": candidate_metrics,
        "baseline": baseline_metrics,
        "baseline_method": baseline_method,
        "improvement": improvement,
        "safety": safety,
        "gate": gate,
    }
    summary = {
        "schema": "fly_looming_public_ttc_final_summary",
        "schema_version": 1,
        "status": "complete",
        "protocol_version": "v14",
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
        "frozen_dev_parameters": {
            "height_ttc_source": "v12_leave_one_scene_out_predictions",
            "alpha": full_dev_alpha,
            "baseline_only_scale": full_dev_baseline_scale,
            "frozen": bool(gate["passed"]),
        },
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "v12_ttc_predictions_sha256": source["ttc_predictions_sha256"],
        },
        "limitations": [
            "V14 reuses V12 out-of-fold height TTC and projected ground-truth boxes",
            "alpha is fitted with leave-one-scene-out research Dev folds",
            "sealed validation remains unopened unless every Dev gate passes",
        ],
    }
    prediction_rows = [
        {
            **dict(row),
            "v14_hybrid_ttc_seconds": prediction,
            "v14_baseline_only_ttc_seconds": baseline_only_prediction,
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
        {
            "hybrid_selection": hybrid,
            "reports": reports,
            "full_dev_parameters": {
                "alpha": full_dev_alpha,
                "baseline_only_scale": full_dev_baseline_scale,
            },
            "frozen": bool(gate["passed"]),
        },
    )
    _write_json(
        output / "ablations.json",
        {
            "baseline_only_continuous_l1_recalibration": {
                "metrics": baseline_only_metrics,
                "selection": baseline_only,
                "attribution_passed": attribution,
            }
        },
    )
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


def _benchmark_fusion(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    baseline_method: str,
    alpha: float,
) -> dict[str, Any]:
    runtime_config = config["runtime"]
    selected = list(rows[: int(runtime_config["warmup_rows"]) + int(runtime_config["measured_rows"])])
    process = psutil.Process()
    before_rss = process.memory_info().rss
    peak_rss = before_rss
    repeats: list[float] = []
    for _ in range(int(runtime_config["repeats"])):
        started = time.perf_counter_ns()
        for _inner in range(int(runtime_config["inner_loops"])):
            for row in selected:
                conservative_hybrid_prediction(
                    row, alpha=alpha, baseline_method=baseline_method
                )
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        repeats.append(elapsed_ms / (len(selected) * int(runtime_config["inner_loops"])))
        peak_rss = max(peak_rss, process.memory_info().rss)
    fusion_median = statistics.median(repeats)
    fusion_drift = (max(repeats) - min(repeats)) / fusion_median if fusion_median > 0 else math.inf
    inherited = _read_json(ROOT / config["source_v12"]["runtime"])
    inherited_total = inherited["total_latency_ms"]
    return {
        "protocol": dict(runtime_config),
        "inherited_height_runtime": inherited,
        "fusion_only": {
            "repeat_medians_ms": repeats,
            "median_drift_fraction": fusion_drift,
        },
        "median_drift_fraction": max(float(inherited["median_drift_fraction"]), fusion_drift),
        "peak_incremental_rss_mb": float(inherited["peak_incremental_rss_mb"])
        + (peak_rss - before_rss) / (1024.0 * 1024.0),
        "total_latency_ms": {
            "mean": float(inherited_total["mean"]) + statistics.fmean(repeats),
            "p50": float(inherited_total["p50"]) + statistics.median(repeats),
            "p95": float(inherited_total["p95"]) + _quantile(repeats, 0.95),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/depth/fly_looming_v14.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="research_dev", choices=("research_dev",))
    args = parser.parse_args()
    output = run_evaluation(config_path=args.config, run_id=args.run_id)
    summary = _read_json(output / "final_summary.json")
    print(json.dumps({"run": output.as_posix(), "conclusion": summary["conclusion"], "gate": summary["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
