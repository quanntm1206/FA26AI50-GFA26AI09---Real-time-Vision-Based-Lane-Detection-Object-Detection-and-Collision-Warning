#!/usr/bin/env python3
"""Evaluate V8 causal smoothing of bbox looming on nuScenes research Dev."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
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

from adas_baselines.depth.looming_ttc_public import (  # noqa: E402
    evaluate_ttc_predictions,
    fit_calibration,
)
from adas_baselines.depth.nuscenes_ttc_public import (  # noqa: E402
    causal_robust_expansion,
)
from adas_baselines.depth.ttc import TTC_METHODS  # noqa: E402
from scripts.evaluate_fly_looming_nuscenes import (  # noqa: E402
    _build_samples,
    _git_revision,
    _hash_json,
    _quantile,
    _read_json,
    _read_jsonl,
    _sha256,
    _verify_sha256,
    _write_failures,
    _write_json,
    _write_jsonl,
    _write_ttc_predictions,
)
from scripts.evaluate_fly_looming_ttc import (  # noqa: E402
    _calibration_reports,
    _cluster_bootstrap_improvement,
    _safety_comparison,
    evaluate_dev_gate,
    select_calibration_by_sequence_cv,
)


def apply_causal_smoothing(
    features: Sequence[Mapping[str, Any]],
    *,
    horizon_seconds: float,
    decay_seconds: float,
    minimum_support: int,
    maximum_relative_mad: float,
) -> list[dict[str, Any]]:
    """Attach V8 estimates using only current and earlier rows from each track."""
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in features:
        grouped[(str(row["scene_token"]), str(row["instance_token"]))].append(row)

    output: list[dict[str, Any]] = []
    for key in sorted(grouped):
        history: list[tuple[float, float | None]] = []
        rows = sorted(grouped[key], key=lambda item: float(item["timestamp_seconds"]))
        for row in rows:
            timestamp = float(row["timestamp_seconds"])
            raw_rate = row.get("bbox_rate")
            history.append(
                (timestamp, None if raw_rate is None else float(raw_rate))
            )
            estimate = causal_robust_expansion(
                history,
                horizon_seconds=horizon_seconds,
                decay_seconds=decay_seconds,
                minimum_support=minimum_support,
                maximum_relative_mad=maximum_relative_mad,
            )
            output.append(
                {
                    **dict(row),
                    "v8_bbox_rate": estimate.rate,
                    "v8_uncertainty": estimate.uncertainty,
                    "v8_support": estimate.support,
                    "v8_reason": estimate.reason,
                }
            )
    output.sort(
        key=lambda row: (
            str(row["scene_token"]),
            float(row["timestamp_seconds"]),
            str(row["instance_token"]),
        )
    )
    return output


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v8":
        raise ValueError("V8 evaluator requires protocol_version v8")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")

    dataset = config["dataset"]
    for key in ("protocol_audit", "keyframe_tracks", "oracle_events"):
        _verify_sha256(ROOT / dataset[key], dataset[f"{key}_sha256"])
    audit = _read_json(ROOT / dataset["protocol_audit"])
    if audit.get("sealed_validation_consumed"):
        raise ValueError("sealed nuScenes validation is already marked consumed")
    dev_scenes = set(audit["research_dev_scene_tokens"])

    source = config["source_v7"]
    for key in ("predictions", "final_summary"):
        _verify_sha256(ROOT / source[key], source[f"{key}_sha256"])
    v7_summary = _read_json(ROOT / source["final_summary"])
    if v7_summary.get("protocol_version") != "v7" or v7_summary.get("conclusion") != "reject":
        raise ValueError("V8 requires the frozen rejected V7 research_dev run")

    raw_features = list(_read_jsonl(ROOT / source["predictions"]))
    track_rows = [
        row
        for row in _read_jsonl(ROOT / dataset["keyframe_tracks"])
        if row["scene_token"] in dev_scenes
    ]
    oracle_events = [
        row
        for row in _read_jsonl(ROOT / dataset["oracle_events"])
        if row["scene_token"] in dev_scenes
    ]
    output = ROOT / config["artifact_root"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "failure_cases").mkdir()

    grid_results: list[dict[str, Any]] = []
    candidate_payloads: list[dict[str, Any]] = []
    for candidate_index, parameters in enumerate(_parameter_grid(config["smoothing_grid"])):
        smoothed = apply_causal_smoothing(raw_features, **parameters)
        features_by_annotation = {row["annotation_token"]: row for row in smoothed}
        samples, metadata = _build_samples(
            oracle_events=oracle_events,
            track_rows=track_rows,
            features_by_annotation=features_by_annotation,
            feature_name="v8_bbox_rate",
            history_frames=int(config["oracle"]["baseline_history_frames"]),
            closing_epsilon=float(config["oracle"]["closing_epsilon_mps"]),
        )
        selection = select_calibration_by_sequence_cv(
            samples,
            transforms=tuple(config["calibration"]["candidate_transforms"]),
            ridge=float(config["calibration"]["ridge"]),
        )
        predictions = list(selection.pop("predictions"))
        record = {
            "candidate_index": candidate_index,
            "parameters": parameters,
            "selected_transform": selection["selected_transform"],
            "metrics": selection["metrics"],
        }
        grid_results.append(record)
        candidate_payloads.append(
            {
                "record": record,
                "features": smoothed,
                "samples": samples,
                "metadata": metadata,
                "selection": selection,
                "predictions": predictions,
            }
        )

    selected = min(
        candidate_payloads,
        key=lambda payload: _candidate_rank(
            payload["record"],
            minimum_coverage=float(config["gates"]["minimum_coverage"]),
        ),
    )
    samples = selected["samples"]
    metadata = selected["metadata"]
    predictions = selected["predictions"]
    candidate_metrics = selected["record"]["metrics"]
    baseline_predictions = {
        method: [sample.baseline_ttc_seconds[method] for sample in samples]
        for method in TTC_METHODS
    }
    baseline_metrics = {
        method: evaluate_ttc_predictions(samples, values)
        for method, values in baseline_predictions.items()
    }
    best_baseline = min(
        TTC_METHODS,
        key=lambda method: (
            float(baseline_metrics[method]["mae_seconds"]),
            float(baseline_metrics[method]["rmse_seconds"]),
        ),
    )
    best_metrics = baseline_metrics[best_baseline]
    final_calibration = fit_calibration(
        samples,
        transform=selected["selection"]["selected_transform"],
        ridge=float(config["calibration"]["ridge"]),
    )
    bootstrap = _cluster_bootstrap_improvement(
        samples,
        predictions,
        baseline_predictions[best_baseline],
        repetitions=int(config["calibration"]["bootstrap"]["repetitions"]),
        seed=int(config["calibration"]["bootstrap"]["seed"]),
    )
    safety = _safety_comparison(
        samples,
        predictions,
        baseline_predictions[best_baseline],
        dangerous_ttc=float(config["warning_protocol"]["dangerous_ttc_seconds"]),
        warning_ttc=float(config["warning_protocol"]["warning_ttc_seconds"]),
    )
    reports = _calibration_reports(samples, predictions)
    runtime = _benchmark_smoothing(
        raw_features,
        selected["record"]["parameters"],
        repeats=int(config["runtime"]["repeats"]),
        warmup_rows=int(config["runtime"]["warmup_rows"]),
        measured_rows=int(config["runtime"]["measured_rows"]),
    )
    gate = evaluate_dev_gate(
        candidate_metrics=candidate_metrics,
        baseline_metrics=best_metrics,
        sequence_count=len({sample.sequence_id for sample in samples}),
        bootstrap=bootstrap,
        safety=safety,
        gates=config["gates"],
        reports_present=all(
            reports.get(name) is not None
            for name in ("calibration_curve", "reliability", "uncertainty", "abstention")
        ),
    )
    gate.update(
        detector_p95=runtime["total_latency_ms"]["p95"]
        <= float(config["gates"]["detector_p95_ms_max"]),
        incremental_rss=runtime["peak_incremental_rss_mb"]
        <= float(config["gates"]["incremental_rss_mb_max"]),
        runtime_stability=runtime["median_drift_fraction"]
        <= float(config["gates"]["runtime_median_drift_fraction_max"]),
    )
    gate["passed"] = all(value for key, value in gate.items() if key != "passed")

    raw_samples, _ = _build_samples(
        oracle_events=oracle_events,
        track_rows=track_rows,
        features_by_annotation={row["annotation_token"]: row for row in raw_features},
        feature_name="bbox_rate",
        history_frames=int(config["oracle"]["baseline_history_frames"]),
        closing_epsilon=float(config["oracle"]["closing_epsilon_mps"]),
    )
    raw_selection = select_calibration_by_sequence_cv(
        raw_samples,
        transforms=tuple(config["calibration"]["candidate_transforms"]),
        ridge=float(config["calibration"]["ridge"]),
    )
    ablations = {
        "raw_bbox_rate_v7": {
            "selected_transform": raw_selection["selected_transform"],
            "metrics": raw_selection["metrics"],
        },
        "grid_candidates": grid_results,
    }
    improvement = {
        "mae_fraction": (
            float(best_metrics["mae_seconds"]) - float(candidate_metrics["mae_seconds"])
        )
        / float(best_metrics["mae_seconds"]),
        "rmse_fraction": (
            float(best_metrics["rmse_seconds"]) - float(candidate_metrics["rmse_seconds"])
        )
        / float(best_metrics["rmse_seconds"]),
        **bootstrap,
    }
    conclusion = "pending_validation" if gate["passed"] else "reject"
    data_manifest = {
        "dataset": dataset["id"],
        "split": "research_dev",
        "scene_tokens": sorted(dev_scenes),
        "scene_count": len(dev_scenes),
        "oracle_event_count": len(oracle_events),
        "evaluated_sample_count": len(samples),
        "sealed_validation_consumed": False,
        "source_v7_predictions_sha256": source["predictions_sha256"],
    }
    metrics = {
        "candidate": candidate_metrics,
        "baselines": baseline_metrics,
        "best_existing_method": best_baseline,
        "best_existing_metrics": best_metrics,
        "improvement": improvement,
        "safety": safety,
        "gate": gate,
    }
    calibration = {
        "selected_smoothing": selected["record"],
        "selected_transform": final_calibration.transform,
        "coefficients": list(final_calibration.coefficients),
        "ridge": final_calibration.ridge,
        "fitted_count": final_calibration.fitted_count,
        "fitted_sequence_count": final_calibration.fitted_sequence_count,
        "selection": selected["selection"],
        "reports": reports,
        "frozen": bool(gate["passed"]),
    }
    summary = {
        "schema": "fly_looming_public_ttc_final_summary",
        "schema_version": 1,
        "status": "complete",
        "protocol_version": "v8",
        "split": "research_dev",
        "run_id": run_id,
        "revision": _git_revision(),
        "experimental_method_id": config["experimental_method_id"],
        "registered_in_ttc_methods": config["experimental_method_id"] in TTC_METHODS,
        "conclusion": conclusion,
        "hypothesis": config["hypothesis"],
        "scene_count": len({sample.sequence_id for sample in samples}),
        "finite_event_count": candidate_metrics["finite_count"],
        "coverage": candidate_metrics["coverage"],
        "candidate_metrics": candidate_metrics,
        "best_existing_method": best_baseline,
        "best_existing_metrics": best_metrics,
        "improvement": improvement,
        "safety": safety,
        "gate": gate,
        "runtime": runtime,
        "selected_smoothing": selected["record"],
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "nuscenes_module_sha256": _sha256(
                SRC / "adas_baselines" / "depth" / "nuscenes_ttc_public.py"
            ),
            "data_manifest_sha256": _hash_json(data_manifest),
            "v7_predictions_sha256": source["predictions_sha256"],
        },
        "limitations": [
            "V8 uses projected GT boxes for research association and bbox angular expansion",
            "all smoothing and prediction features are causal; oracle centered derivatives remain evaluation-only",
            "sealed validation remains unopened unless every Dev gate passes",
        ],
    }

    _write_json(output / "config.json", config)
    _write_json(output / "hypothesis.json", config["hypothesis"])
    _write_json(output / "data_manifest.json", data_manifest)
    _write_jsonl(output / "predictions.jsonl", selected["features"])
    _write_ttc_predictions(
        output / "ttc_predictions.jsonl",
        samples,
        metadata,
        predictions,
        baseline_predictions,
    )
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "calibration.json", calibration)
    _write_json(output / "ablations.json", ablations)
    _write_json(output / "runtime.json", runtime)
    _write_failures(
        output / "failure_cases",
        samples,
        metadata,
        predictions,
        baseline_predictions[best_baseline],
    )
    _write_json(output / "final_summary.json", summary)
    return output


def _parameter_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for horizon in grid["horizon_seconds"]:
        for decay in grid["decay_seconds"]:
            for uncertainty in grid["maximum_relative_mad"]:
                candidates.append(
                    {
                        "horizon_seconds": float(horizon),
                        "decay_seconds": float(decay),
                        "minimum_support": int(grid["minimum_support"]),
                        "maximum_relative_mad": float(uncertainty),
                    }
                )
    return candidates


def _candidate_rank(
    record: Mapping[str, Any], *, minimum_coverage: float
) -> tuple[int, float, float, float, int]:
    metrics = record["metrics"]
    coverage = float(metrics["coverage"])
    mae = metrics["mae_seconds"]
    rmse = metrics["rmse_seconds"]
    return (
        0 if coverage >= minimum_coverage else 1,
        math.inf if mae is None else float(mae),
        math.inf if rmse is None else float(rmse),
        -coverage,
        int(record["candidate_index"]),
    )


def _benchmark_smoothing(
    features: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any],
    *,
    repeats: int,
    warmup_rows: int,
    measured_rows: int,
) -> dict[str, Any]:
    selected = list(features[: warmup_rows + measured_rows])
    process = psutil.Process()
    before_rss = process.memory_info().rss
    peak_rss = before_rss
    repeat_medians: list[float] = []
    all_measured: list[float] = []
    for _ in range(repeats):
        timings: list[float] = []
        grouped: dict[tuple[str, str], list[tuple[float, float | None]]] = defaultdict(list)
        for index, row in enumerate(selected):
            key = (str(row["scene_token"]), str(row["instance_token"]))
            raw_rate = row.get("bbox_rate")
            grouped[key].append(
                (
                    float(row["timestamp_seconds"]),
                    None if raw_rate is None else float(raw_rate),
                )
            )
            started = time.perf_counter_ns()
            causal_robust_expansion(grouped[key], **parameters)
            elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
            if index >= warmup_rows:
                timings.append(elapsed)
            peak_rss = max(peak_rss, process.memory_info().rss)
        repeat_medians.append(statistics.median(timings))
        all_measured.extend(timings)
    median = statistics.median(repeat_medians)
    drift = (max(repeat_medians) - min(repeat_medians)) / median if median > 0 else math.inf
    mean = statistics.fmean(all_measured)
    return {
        "component": "bbox_temporal_smoothing_only",
        "protocol": {
            "warmup_rows": warmup_rows,
            "measured_rows": min(measured_rows, max(0, len(selected) - warmup_rows)),
            "repeats": repeats,
            "batch_size": 1,
            "disk_io_excluded_from_timing": True,
        },
        "repeat_medians_ms": repeat_medians,
        "median_drift_fraction": drift,
        "peak_incremental_rss_mb": (peak_rss - before_rss) / (1024.0 * 1024.0),
        "total_latency_ms": {
            "mean": mean,
            "p50": _quantile(all_measured, 0.5),
            "p95": _quantile(all_measured, 0.95),
            "fps_from_mean": 1000.0 / mean,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/depth/fly_looming_v8.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="research_dev", choices=("research_dev",))
    args = parser.parse_args()
    output = run_evaluation(config_path=args.config, run_id=args.run_id)
    summary = json.loads((output / "final_summary.json").read_text(encoding="utf-8"))
    print(json.dumps({"run": output.as_posix(), "conclusion": summary["conclusion"], "gate": summary["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
