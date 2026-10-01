#!/usr/bin/env python3
"""Evaluate V12 height-only angular expansion on nuScenes research Dev."""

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

from adas_baselines.depth.looming_ttc_public import (  # noqa: E402
    evaluate_ttc_predictions,
    fit_calibration,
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


def causal_bbox_height_expansion(
    *,
    previous_bbox: Sequence[float],
    current_bbox: Sequence[float],
    elapsed_seconds: float,
) -> float:
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError("elapsed_seconds must be finite and positive")
    previous_height = _bbox_height(previous_bbox, "previous_bbox")
    current_height = _bbox_height(current_bbox, "current_bbox")
    return math.log(current_height / previous_height) / elapsed


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v12":
        raise ValueError("V12 evaluator requires protocol_version v12")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")
    for key in ("protocol_audit", "keyframe_tracks", "oracle_events"):
        _verify_sha256(ROOT / config["dataset"][key], config["dataset"][f"{key}_sha256"])
    _verify_sha256(
        ROOT / config["lineage"]["v11_summary"],
        config["lineage"]["v11_summary_sha256"],
    )
    audit = _read_json(ROOT / config["dataset"]["protocol_audit"])
    if audit.get("sealed_validation_consumed"):
        raise ValueError("sealed validation must remain unopened")
    dev_scenes = set(audit["research_dev_scene_tokens"])
    track_rows = [
        row
        for row in _read_jsonl(ROOT / config["dataset"]["keyframe_tracks"])
        if row["scene_token"] in dev_scenes
    ]
    oracle_events = [
        row
        for row in _read_jsonl(ROOT / config["dataset"]["oracle_events"])
        if row["scene_token"] in dev_scenes
    ]
    features = _extract_features(track_rows)
    features_by_annotation = {row["annotation_token"]: row for row in features}
    samples, metadata = _build_samples(
        oracle_events=oracle_events,
        track_rows=track_rows,
        features_by_annotation=features_by_annotation,
        feature_name="height_rate",
        history_frames=int(config["oracle"]["baseline_history_frames"]),
        closing_epsilon=float(config["oracle"]["closing_epsilon_mps"]),
    )
    calibration = config["calibration"]
    selection = select_calibration_by_sequence_cv(
        samples,
        transforms=tuple(calibration["candidate_transforms"]),
        ridge=float(calibration["ridge"]),
    )
    predictions = list(selection.pop("predictions"))
    candidate_metrics = selection["metrics"]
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
        transform=selection["selected_transform"],
        ridge=float(calibration["ridge"]),
    )
    bootstrap = _cluster_bootstrap_improvement(
        samples,
        predictions,
        baseline_predictions[best_baseline],
        repetitions=int(calibration["bootstrap"]["repetitions"]),
        seed=int(calibration["bootstrap"]["seed"]),
    )
    safety = _safety_comparison(
        samples,
        predictions,
        baseline_predictions[best_baseline],
        dangerous_ttc=float(config["warning_protocol"]["dangerous_ttc_seconds"]),
        warning_ttc=float(config["warning_protocol"]["warning_ttc_seconds"]),
    )
    reports = _calibration_reports(samples, predictions)
    runtime = _benchmark_height(features, config["runtime"])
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

    area_samples, _ = _build_samples(
        oracle_events=oracle_events,
        track_rows=track_rows,
        features_by_annotation=features_by_annotation,
        feature_name="area_rate",
        history_frames=int(config["oracle"]["baseline_history_frames"]),
        closing_epsilon=float(config["oracle"]["closing_epsilon_mps"]),
    )
    area_selection = select_calibration_by_sequence_cv(
        area_samples,
        transforms=tuple(calibration["candidate_transforms"]),
        ridge=float(calibration["ridge"]),
    )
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
    output = ROOT / config["artifact_root"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "failure_cases").mkdir()
    data_manifest = {
        "dataset": config["dataset"]["id"],
        "split": "research_dev",
        "scene_tokens": sorted(dev_scenes),
        "scene_count": len(dev_scenes),
        "track_row_count": len(track_rows),
        "oracle_event_count": len(oracle_events),
        "evaluated_sample_count": len(samples),
        "sealed_validation_consumed": False,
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
    calibration_record = {
        "selected_transform": final_calibration.transform,
        "coefficients": list(final_calibration.coefficients),
        "ridge": final_calibration.ridge,
        "fitted_count": final_calibration.fitted_count,
        "fitted_sequence_count": final_calibration.fitted_sequence_count,
        "selection": selection,
        "reports": reports,
        "frozen": bool(gate["passed"]),
    }
    summary = {
        "schema": "fly_looming_public_ttc_final_summary",
        "schema_version": 1,
        "status": "complete",
        "protocol_version": "v12",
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
        "best_existing_method": best_baseline,
        "best_existing_metrics": best_metrics,
        "improvement": improvement,
        "safety": safety,
        "gate": gate,
        "runtime": runtime,
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "data_manifest_sha256": _hash_json(data_manifest),
        },
        "limitations": [
            "projected ground-truth boxes provide research association and height measurements",
            "height expansion and existing TTC baselines are causal; oracle centered derivatives are evaluation-only",
            "runtime covers the incremental height-expansion update, not upstream detector/tracker execution",
            "sealed validation remains unopened unless every Dev gate passes",
        ],
    }
    _write_json(output / "config.json", config)
    _write_json(output / "hypothesis.json", config["hypothesis"])
    _write_json(output / "data_manifest.json", data_manifest)
    _write_jsonl(output / "predictions.jsonl", features)
    _write_ttc_predictions(
        output / "ttc_predictions.jsonl",
        samples,
        metadata,
        predictions,
        baseline_predictions,
    )
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "calibration.json", calibration_record)
    _write_json(
        output / "ablations.json",
        {
            "area_rate_same_source": {
                "selected_transform": area_selection["selected_transform"],
                "metrics": area_selection["metrics"],
            }
        },
    )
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


def _extract_features(track_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in track_rows:
        grouped.setdefault((str(row["scene_token"]), str(row["instance_token"])), []).append(row)
    features: list[dict[str, Any]] = []
    for rows in grouped.values():
        rows.sort(key=lambda item: float(item["timestamp_seconds"]))
        previous: Mapping[str, Any] | None = None
        for row in rows:
            height_rate = None
            area_rate = None
            if previous is not None:
                elapsed = float(row["timestamp_seconds"]) - float(previous["timestamp_seconds"])
                if elapsed > 0.0:
                    height_rate = causal_bbox_height_expansion(
                        previous_bbox=previous["bbox"],
                        current_bbox=row["bbox"],
                        elapsed_seconds=elapsed,
                    )
                    area_rate = _causal_bbox_area_expansion(
                        previous["bbox"], row["bbox"], elapsed
                    )
            features.append(
                {
                    "annotation_token": row["annotation_token"],
                    "scene_token": row["scene_token"],
                    "sample_token": row["sample_token"],
                    "instance_token": row["instance_token"],
                    "timestamp_seconds": row["timestamp_seconds"],
                    "height_rate": height_rate,
                    "area_rate": area_rate,
                    "looming_score": 1.0 if height_rate is not None and height_rate > 0.0 else 0.0,
                    "confidence": 1.0 if height_rate is not None else 0.0,
                }
            )
            previous = row
    return features


def _benchmark_height(
    features: Sequence[Mapping[str, Any]], runtime_config: Mapping[str, Any]
) -> dict[str, Any]:
    pairs = [
        (20.0, 20.0 * math.exp(float(row["height_rate"]) * 0.5))
        for row in features
        if row["height_rate"] is not None
    ][: int(runtime_config["warmup_rows"]) + int(runtime_config["measured_rows"])]
    process = psutil.Process()
    before_rss = process.memory_info().rss
    peak_rss = before_rss
    repeat_values: list[float] = []
    for _ in range(int(runtime_config["repeats"])):
        started = time.perf_counter_ns()
        for _inner in range(int(runtime_config["inner_loops"])):
            for previous_height, current_height in pairs:
                math.log(current_height / previous_height) / 0.5
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        per_row_ms = elapsed_ms / (len(pairs) * int(runtime_config["inner_loops"]))
        repeat_values.append(per_row_ms)
        peak_rss = max(peak_rss, process.memory_info().rss)
    median = statistics.median(repeat_values)
    drift = (max(repeat_values) - min(repeat_values)) / median if median > 0.0 else math.inf
    return {
        "protocol": dict(runtime_config),
        "repeat_medians_ms": repeat_values,
        "median_drift_fraction": drift,
        "peak_incremental_rss_mb": (peak_rss - before_rss) / (1024.0 * 1024.0),
        "total_latency_ms": {
            "mean": statistics.fmean(repeat_values),
            "p50": median,
            "p95": _quantile(repeat_values, 0.95),
        },
    }


def _bbox_height(bbox: Sequence[float], name: str) -> float:
    if len(bbox) != 4:
        raise ValueError(f"{name} must contain four values")
    height = float(bbox[3]) - float(bbox[1])
    if not math.isfinite(height) or height <= 0.0:
        raise ValueError(f"{name} height must be finite and positive")
    return height


def _causal_bbox_area_expansion(
    previous_bbox: Sequence[float], current_bbox: Sequence[float], elapsed: float
) -> float:
    previous_area = _bbox_height(previous_bbox, "previous_bbox") * (
        float(previous_bbox[2]) - float(previous_bbox[0])
    )
    current_area = _bbox_height(current_bbox, "current_bbox") * (
        float(current_bbox[2]) - float(current_bbox[0])
    )
    return 0.5 * math.log(current_area / previous_area) / elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/depth/fly_looming_v12.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="research_dev", choices=("research_dev",))
    args = parser.parse_args()
    output = run_evaluation(config_path=args.config, run_id=args.run_id)
    summary = _read_json(output / "final_summary.json")
    print(json.dumps({"run": output.as_posix(), "conclusion": summary["conclusion"], "gate": summary["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
