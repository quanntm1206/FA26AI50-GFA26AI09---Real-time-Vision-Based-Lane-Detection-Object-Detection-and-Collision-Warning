#!/usr/bin/env python3
"""Evaluate V13 conservative fusion of V12 height TTC with finite_difference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Mapping, Sequence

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
    _sample_from_row,
    baseline_scale_prediction,
    conservative_hybrid_prediction,
    select_parameter_by_sequence_cv,
)


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v13":
        raise ValueError("V13 evaluator requires protocol_version v13")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")
    source = config["source_v12"]
    for key in ("ttc_predictions", "final_summary", "runtime"):
        _verify_sha256(ROOT / source[key], source[f"{key}_sha256"])
    source_summary = _read_json(ROOT / source["final_summary"])
    if source_summary.get("protocol_version") != "v12" or source_summary.get("conclusion") != "reject":
        raise ValueError("V13 requires the frozen rejected V12 research_dev run")

    rows = list(_read_jsonl(ROOT / source["ttc_predictions"]))
    samples = tuple(_sample_from_row(row) for row in rows)
    baseline_method = str(config["controlled_change"]["baseline_method"])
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
        parameters=tuple(float(value) for value in config["attribution_ablation"]["scale_grid"]),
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
    runtime = _benchmark_fusion(rows, config=config, baseline_method=baseline_method)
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
        "protocol_version": "v13",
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
            "v12_ttc_predictions_sha256": source["ttc_predictions_sha256"],
        },
        "limitations": [
            "V13 reuses V12 out-of-fold height TTC and projected ground-truth boxes",
            "alpha is selected with leave-one-scene-out research Dev folds",
            "sealed validation remains unopened unless every Dev gate passes",
        ],
    }
    prediction_rows = [
        {
            **dict(row),
            "v13_hybrid_ttc_seconds": prediction,
            "v13_baseline_only_ttc_seconds": baseline_only_prediction,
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
    _write_json(
        output / "ablations.json",
        {
            "baseline_only_multiplicative_recalibration": {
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
    rows: Sequence[Mapping[str, Any]], *, config: Mapping[str, Any], baseline_method: str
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
                    row, alpha=0.25, baseline_method=baseline_method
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs/depth/fly_looming_v13.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="research_dev", choices=("research_dev",))
    args = parser.parse_args()
    output = run_evaluation(config_path=args.config, run_id=args.run_id)
    summary = _read_json(output / "final_summary.json")
    print(json.dumps({"run": output.as_posix(), "conclusion": summary["conclusion"], "gate": summary["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
