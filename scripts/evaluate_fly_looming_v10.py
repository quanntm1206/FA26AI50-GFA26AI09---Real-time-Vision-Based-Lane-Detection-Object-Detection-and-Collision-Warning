#!/usr/bin/env python3
"""Evaluate terminal V10 bounded conservative fusion on research Dev."""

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
    select_parameter_by_sequence_cv,
)


def bounded_hybrid_prediction(
    row: Mapping[str, Any],
    *,
    alpha: float,
    baseline_method: str,
    maximum_correction_seconds: float,
) -> float | None:
    weight = float(alpha)
    maximum = float(maximum_correction_seconds)
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("alpha must be finite and within [0, 1]")
    if not math.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("maximum_correction_seconds must be finite and positive")
    baseline = _baseline_value(row, baseline_method)
    if baseline is None:
        return None
    looming_raw = row.get("experimental_ttc_seconds")
    if looming_raw is None:
        return baseline
    looming = float(looming_raw)
    if not math.isfinite(looming) or looming <= 0.0 or looming >= baseline:
        return baseline
    correction = min(weight * (baseline - looming), maximum)
    return baseline - correction


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v10":
        raise ValueError("V10 evaluator requires protocol_version v10")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")
    for section_name in ("source_v8", "lineage_v9"):
        section = config[section_name]
        for key in ("ttc_predictions", "final_summary") if section_name == "source_v8" else ("final_summary",):
            _verify_sha256(ROOT / section[key], section[f"{key}_sha256"])
    if _read_json(ROOT / config["lineage_v9"]["final_summary"])["conclusion"] != "reject":
        raise ValueError("V10 requires rejected V9 lineage")

    rows = list(_read_jsonl(ROOT / config["source_v8"]["ttc_predictions"]))
    samples = tuple(_sample_from_row(row) for row in rows)
    controlled = config["controlled_change"]
    baseline_method = str(controlled["baseline_method"])
    maximum = float(controlled["maximum_correction_seconds"])
    baseline_predictions = [_baseline_value(row, baseline_method) for row in rows]
    baseline_metrics = evaluate_ttc_predictions(samples, baseline_predictions)
    hybrid = select_parameter_by_sequence_cv(
        rows,
        parameters=tuple(float(value) for value in config["selection"]["alpha_grid"]),
        predictor=lambda row, alpha: bounded_hybrid_prediction(
            row,
            alpha=alpha,
            baseline_method=baseline_method,
            maximum_correction_seconds=maximum,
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
    runtime = _benchmark(rows, config=config, baseline_method=baseline_method, maximum=maximum)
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
        "source_v8_ttc_predictions_sha256": config["source_v8"]["ttc_predictions_sha256"],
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
        "protocol_version": "v10",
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
            "v8_ttc_predictions_sha256": config["source_v8"]["ttc_predictions_sha256"],
        },
        "limitations": [
            "V10 is the terminal preregistered combination and introduces no new image feature",
            "the correction is bounded to one nuScenes keyframe interval and never increases baseline TTC",
            "sealed validation remains unopened because Dev must pass first",
        ],
    }
    prediction_rows = [
        {
            **dict(row),
            "v10_hybrid_ttc_seconds": prediction,
            "v10_baseline_only_ttc_seconds": baseline_only_prediction,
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


def _benchmark(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    baseline_method: str,
    maximum: float,
) -> dict[str, Any]:
    runtime_config = config["runtime"]
    selected = list(rows[: int(runtime_config["warmup_rows"]) + int(runtime_config["measured_rows"])])
    process = psutil.Process()
    before_rss = process.memory_info().rss
    peak_rss = before_rss
    repeat_medians: list[float] = []
    all_timings: list[float] = []
    for _ in range(int(runtime_config["repeats"])):
        timings: list[float] = []
        for index, row in enumerate(selected):
            started = time.perf_counter_ns()
            bounded_hybrid_prediction(
                row,
                alpha=0.5,
                baseline_method=baseline_method,
                maximum_correction_seconds=maximum,
            )
            elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
            if index >= int(runtime_config["warmup_rows"]):
                timings.append(elapsed)
            peak_rss = max(peak_rss, process.memory_info().rss)
        repeat_medians.append(statistics.median(timings))
        all_timings.extend(timings)
    median = statistics.median(repeat_medians)
    hybrid_drift = (max(repeat_medians) - min(repeat_medians)) / median if median > 0 else math.inf
    inherited = _read_json(ROOT / runtime_config["inherited_detector_runtime"])
    inherited_total = inherited["total_latency_ms"]
    hybrid_p95 = _quantile(all_timings, 0.95)
    return {
        "protocol": {
            "component": "inherited V7 detector plus bounded V10 fusion",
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
        "median_drift_fraction": max(float(inherited["median_drift_fraction"]), hybrid_drift),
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs/depth/fly_looming_v10.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="research_dev", choices=("research_dev",))
    args = parser.parse_args()
    output = run_evaluation(config_path=args.config, run_id=args.run_id)
    summary = _read_json(output / "final_summary.json")
    print(json.dumps({"run": output.as_posix(), "conclusion": summary["conclusion"], "gate": summary["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
