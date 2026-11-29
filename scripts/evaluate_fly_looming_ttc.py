#!/usr/bin/env python3
"""Evaluate experimental fly-looming TTC on public KITTI Tracking ground truth."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adas_baselines.depth.looming import LoomingConfig, LoomingDetector  # noqa: E402
from adas_baselines.depth.looming_ttc_public import (  # noqa: E402
    PublicTtcSample,
    TtcCalibration,
    build_oracle_samples,
    evaluate_ttc_predictions,
    fit_calibration,
    load_public_ttc_protocol,
    parse_kitti_tracking_label_line,
    predict_calibrated_ttc,
)
from adas_baselines.depth.ttc import TTC_METHODS  # noqa: E402


def select_calibration_by_sequence_cv(
    samples: Sequence[PublicTtcSample],
    *,
    transforms: Sequence[str],
    ridge: float,
) -> dict[str, Any]:
    """Select one transform from leave-one-sequence-out predictions."""
    sequences = sorted({sample.sequence_id for sample in samples})
    if len(sequences) < 2:
        raise ValueError("sequence cross-validation requires at least two sequences")
    candidates: list[dict[str, Any]] = []
    for transform_index, transform in enumerate(transforms):
        prediction_by_index: dict[int, float | None] = {}
        folds: list[dict[str, Any]] = []
        for held_out in sequences:
            fit_indices = [
                index for index, sample in enumerate(samples) if sample.sequence_id != held_out
            ]
            held_indices = [
                index for index, sample in enumerate(samples) if sample.sequence_id == held_out
            ]
            fit_samples = [samples[index] for index in fit_indices]
            try:
                calibration = fit_calibration(fit_samples, transform=transform, ridge=ridge)
                held_predictions = [
                    predict_calibrated_ttc(calibration, samples[index]) for index in held_indices
                ]
                coefficients: list[float] | None = list(calibration.coefficients)
            except ValueError:
                held_predictions = [None for _ in held_indices]
                coefficients = None
            for index, prediction in zip(held_indices, held_predictions, strict=True):
                prediction_by_index[index] = prediction
            fold_metrics = evaluate_ttc_predictions(
                [samples[index] for index in held_indices], held_predictions
            )
            folds.append(
                {
                    "held_out_sequence": held_out,
                    "fit_sequences": [item for item in sequences if item != held_out],
                    "fit_sample_count": len(fit_samples),
                    "coefficients": coefficients,
                    "metrics": fold_metrics,
                }
            )
        predictions = [prediction_by_index.get(index) for index in range(len(samples))]
        metrics = evaluate_ttc_predictions(samples, predictions)
        candidates.append(
            {
                "transform": transform,
                "transform_index": transform_index,
                "metrics": metrics,
                "predictions": predictions,
                "folds": folds,
            }
        )

    def ranking_key(candidate: Mapping[str, Any]) -> tuple[float, float, float, int]:
        metrics = candidate["metrics"]
        mae = metrics["mae_seconds"]
        rmse = metrics["rmse_seconds"]
        return (
            math.inf if mae is None else round(float(mae), 12),
            math.inf if rmse is None else round(float(rmse), 12),
            -float(metrics["coverage"]),
            int(candidate["transform_index"]),
        )

    selected = min(candidates, key=ranking_key)
    return {
        "selected_transform": selected["transform"],
        "metrics": selected["metrics"],
        "predictions": selected["predictions"],
        "folds": selected["folds"],
        "held_out_sequences": sequences,
        "candidates": [
            {
                "transform": candidate["transform"],
                "metrics": candidate["metrics"],
                "folds": candidate["folds"],
            }
            for candidate in candidates
        ],
    }


def evaluate_dev_gate(
    *,
    candidate_metrics: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    sequence_count: int,
    bootstrap: Mapping[str, Any],
    safety: Mapping[str, Any],
    gates: Mapping[str, Any],
    reports_present: bool,
) -> dict[str, bool]:
    candidate_mae = _required_metric(candidate_metrics, "mae_seconds")
    candidate_rmse = _required_metric(candidate_metrics, "rmse_seconds")
    baseline_mae = _required_metric(baseline_metrics, "mae_seconds")
    baseline_rmse = _required_metric(baseline_metrics, "rmse_seconds")
    mae_improvement = (baseline_mae - candidate_mae) / baseline_mae
    rmse_improvement = (baseline_rmse - candidate_rmse) / baseline_rmse
    ci_floor = float(gates["bootstrap_improvement_lower_bound"])
    checks = {
        "minimum_finite_events": int(candidate_metrics["finite_count"])
        >= int(gates["minimum_finite_events"]),
        "minimum_sequences": sequence_count >= int(gates["minimum_sequences"]),
        "coverage": float(candidate_metrics["coverage"]) >= float(gates["minimum_coverage"]),
        "mae_improvement": mae_improvement
        >= float(gates["minimum_mae_improvement_fraction"]),
        "rmse_improvement": rmse_improvement
        >= float(gates["minimum_rmse_improvement_fraction"]),
        "bootstrap_mae_improvement": float(bootstrap["mae_improvement_ci95"][0])
        > ci_floor,
        "bootstrap_rmse_improvement": float(bootstrap["rmse_improvement_ci95"][0])
        > ci_floor,
        "dangerous_recall": float(safety["dangerous_recall_regression_pp"])
        <= float(gates["maximum_dangerous_recall_regression_pp"]),
        "false_warnings": float(safety["false_warning_relative_increase"])
        <= float(gates["maximum_false_warning_relative_increase"]),
        "subgroup_missed_danger": float(
            safety["maximum_subgroup_missed_danger_regression_pp"]
        )
        <= float(gates["maximum_subgroup_missed_danger_regression_pp"]),
        "reports_present": bool(reports_present),
    }
    checks["passed"] = all(checks.values())
    return checks


def run_evaluation(
    *, config_path: Path, split: str, run_id: str, artifact_root: Path | None
) -> Path:
    protocol = load_public_ttc_protocol(config_path)
    config = dict(protocol.config)
    if split != "research_dev":
        raise ValueError("this evaluator run is restricted to research_dev")
    dataset = dict(config["dataset"])
    oracle_config = dict(config["oracle"])
    exclusions = dict(oracle_config["exclusions"])
    root = Path(str(dataset["local_root"]))
    if not root.is_dir():
        raise FileNotFoundError(f"KITTI Tracking root not found: {root}")
    output_root = artifact_root or ROOT / str(config["artifact_root"])
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "failure_cases").mkdir()

    frozen_parameters_path = ROOT / str(config["looming_source"]["frozen_parameters_path"])
    frozen_parameters = _read_json(frozen_parameters_path)
    _verify_sha256(
        frozen_parameters_path, str(config["looming_source"]["frozen_parameters_sha256"])
    )
    parameters = dict(frozen_parameters["parameters"])
    sequences = protocol.research_dev_sequences
    extraction_started = time.perf_counter()
    feature_rows, runtime_samples, source_files = _extract_kitti_features(
        root=root,
        sequences=sequences,
        exclusions=exclusions,
        parameters=parameters,
        dt_seconds=protocol.dt_seconds,
    )
    extraction_seconds = time.perf_counter() - extraction_started
    samples = build_oracle_samples(
        feature_rows,
        dt_seconds=protocol.dt_seconds,
        oracle_half_window=int(oracle_config["oracle_half_window_frames"]),
        baseline_history_frames=int(oracle_config["baseline_history_frames"]),
        maximum_ttc_seconds=float(oracle_config["maximum_ttc_seconds"]),
        ego_path_half_width_m=float(exclusions["ego_path_half_width_m"]),
        closing_epsilon_mps=float(oracle_config["closing_epsilon_mps"]),
    )
    if not samples:
        raise ValueError("no finite KITTI TTC oracle samples were produced")

    calibration_config = dict(config["calibration"])
    selection = select_calibration_by_sequence_cv(
        samples,
        transforms=tuple(calibration_config["candidate_transforms"]),
        ridge=float(calibration_config["ridge"]),
    )
    candidate_predictions = list(selection.pop("predictions"))
    candidate_metrics = dict(selection["metrics"])
    baseline_metrics: dict[str, dict[str, Any]] = {}
    baseline_predictions: dict[str, list[float | None]] = {}
    for method in TTC_METHODS:
        predictions = [sample.baseline_ttc_seconds[method] for sample in samples]
        baseline_predictions[method] = predictions
        baseline_metrics[method] = evaluate_ttc_predictions(samples, predictions)
    best_baseline = min(
        TTC_METHODS,
        key=lambda method: (
            _metric_or_inf(baseline_metrics[method], "mae_seconds"),
            _metric_or_inf(baseline_metrics[method], "rmse_seconds"),
        ),
    )
    best_metrics = baseline_metrics[best_baseline]

    final_calibration = fit_calibration(
        samples,
        transform=str(selection["selected_transform"]),
        ridge=float(calibration_config["ridge"]),
    )
    bootstrap = _cluster_bootstrap_improvement(
        samples,
        candidate_predictions,
        baseline_predictions[best_baseline],
        repetitions=int(calibration_config["bootstrap"]["repetitions"]),
        seed=int(calibration_config["bootstrap"]["seed"]),
    )
    warning_config = dict(config["warning_protocol"])
    safety = _safety_comparison(
        samples,
        candidate_predictions,
        baseline_predictions[best_baseline],
        dangerous_ttc=float(warning_config["dangerous_ttc_seconds"]),
        warning_ttc=float(warning_config["warning_ttc_seconds"]),
    )
    reports = _calibration_reports(samples, candidate_predictions)
    gate_checks = evaluate_dev_gate(
        candidate_metrics=candidate_metrics,
        baseline_metrics=best_metrics,
        sequence_count=len({sample.sequence_id for sample in samples}),
        bootstrap=bootstrap,
        safety=safety,
        gates=dict(config["gates"]),
        reports_present=all(
            reports.get(name)
            for name in ("calibration_curve", "reliability", "uncertainty", "abstention")
        ),
    )
    mae_improvement = (
        float(best_metrics["mae_seconds"]) - float(candidate_metrics["mae_seconds"])
    ) / float(best_metrics["mae_seconds"])
    rmse_improvement = (
        float(best_metrics["rmse_seconds"]) - float(candidate_metrics["rmse_seconds"])
    ) / float(best_metrics["rmse_seconds"])

    source_hashes = {str(path): _sha256(path) for path in sorted(set(source_files))}
    data_manifest = {
        "schema": "fly_looming_public_ttc_data_manifest",
        "split": split,
        "dataset": dataset["id"],
        "sequence_ids": list(sequences),
        "sequence_count": len(sequences),
        "feature_row_count": len(feature_rows),
        "oracle_sample_count": len(samples),
        "source_hashes": source_hashes,
        "manifest_sha256": _hash_json(source_hashes),
        "no_sequence_leakage": set(protocol.research_dev_sequences).isdisjoint(
            protocol.sealed_validation_sequences
        ),
        "official_sources": list(protocol.official_sources),
    }
    runtime = _runtime_report(runtime_samples, extraction_seconds, len(feature_rows))
    calibration_record = {
        "schema": "fly_looming_ttc_calibration",
        "protocol_version": protocol.protocol_version,
        "experimental_method_id": config["experimental_method_id"],
        "selected_transform": final_calibration.transform,
        "coefficients": list(final_calibration.coefficients),
        "ridge": final_calibration.ridge,
        "fitted_count": final_calibration.fitted_count,
        "fitted_sequence_count": final_calibration.fitted_sequence_count,
        "selection": selection,
        "reports": reports,
        "frozen": bool(gate_checks["passed"]),
    }
    metrics = {
        "candidate": candidate_metrics,
        "baselines": baseline_metrics,
        "best_existing_method": best_baseline,
        "best_existing_metrics": best_metrics,
        "improvement": {
            "mae_fraction": mae_improvement,
            "rmse_fraction": rmse_improvement,
            **bootstrap,
        },
        "safety": safety,
        "gate": gate_checks,
    }
    conclusion = "pending_validation" if gate_checks["passed"] else "reject"
    summary = {
        "schema": "fly_looming_public_ttc_final_summary",
        "schema_version": 1,
        "status": "complete",
        "protocol_version": protocol.protocol_version,
        "split": split,
        "run_id": run_id,
        "revision": _git_revision(),
        "experimental_method_id": config["experimental_method_id"],
        "registered_in_ttc_methods": config["experimental_method_id"] in TTC_METHODS,
        "conclusion": conclusion,
        "hypothesis": config["hypothesis"],
        "coverage": candidate_metrics["coverage"],
        "finite_event_count": candidate_metrics["finite_count"],
        "sequence_count": len({sample.sequence_id for sample in samples}),
        "best_existing_method": best_baseline,
        "candidate_metrics": candidate_metrics,
        "best_existing_metrics": best_metrics,
        "improvement": metrics["improvement"],
        "safety": safety,
        "gate": gate_checks,
        "calibration": {
            "transform": final_calibration.transform,
            "coefficients": list(final_calibration.coefficients),
        },
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "frozen_parameters_sha256": _sha256(frozen_parameters_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "public_ttc_module_sha256": _sha256(
                SRC / "adas_baselines" / "depth" / "looming_ttc_public.py"
            ),
            "data_manifest_sha256": _hash_json(data_manifest),
        },
        "runtime": runtime,
        "limitations": [
            "KITTI camera-coordinate z is object position, not bumper clearance",
            "centered ground-truth derivative is oracle-only and unavailable online",
            "sealed validation remains unopened unless every Dev gate passes",
        ],
    }

    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "hypothesis.json", config["hypothesis"])
    _write_json(run_dir / "data_manifest.json", data_manifest)
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "calibration.json", calibration_record)
    _write_json(run_dir / "ablations.json", {"status": "not_applicable_v6_single_hypothesis"})
    _write_json(run_dir / "runtime.json", runtime)
    _write_json(run_dir / "final_summary.json", summary)
    _write_jsonl(run_dir / "predictions.jsonl", feature_rows)
    _write_ttc_predictions(
        run_dir / "ttc_predictions.jsonl",
        samples,
        candidate_predictions,
        baseline_predictions,
    )
    _write_failure_cases(
        run_dir / "failure_cases",
        samples,
        candidate_predictions,
        baseline_predictions[best_baseline],
    )
    return run_dir


def _extract_kitti_features(
    *,
    root: Path,
    sequences: Sequence[str],
    exclusions: Mapping[str, Any],
    parameters: Mapping[str, Any],
    dt_seconds: float,
) -> tuple[list[dict[str, Any]], list[float], list[Path]]:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("opencv-python is required for KITTI image evaluation") from exc
    accepted_types = set(str(item) for item in exclusions["object_types"])
    feature_rows: list[dict[str, Any]] = []
    runtime_samples: list[float] = []
    source_files: list[Path] = []
    for sequence_id in sequences:
        label_path = root / "training" / "label_02" / f"{sequence_id}.txt"
        calibration_path = root / "training" / "calib" / f"{sequence_id}.txt"
        image_dir = root / "training" / "image_02" / sequence_id
        for required in (label_path, calibration_path, image_dir):
            if not required.exists():
                raise FileNotFoundError(f"required KITTI source is missing: {required}")
        source_files.extend((label_path, calibration_path))
        rows_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for line in label_path.read_text(encoding="utf-8").splitlines():
            row = parse_kitti_tracking_label_line(line, sequence_id=sequence_id)
            if row is None or not _passes_filters(row, exclusions, accepted_types):
                continue
            rows_by_frame[int(row["frame_index"])].append(row)
        image_paths = sorted(image_dir.glob("*.png"))
        if not image_paths:
            raise FileNotFoundError(f"no KITTI images found in {image_dir}")
        source_files.append(image_paths[0])
        source_files.append(image_paths[-1])
        detector = LoomingDetector(_detector_config(parameters))
        for image_path in image_paths:
            frame_index = int(image_path.stem)
            frame = _read_image_grayscale(image_path)
            started = time.perf_counter_ns()
            detector.update(frame, frame_index * dt_seconds, in_ego_path=True)
            current_rows = rows_by_frame.get(frame_index, [])
            if current_rows:
                regions = {row["track_id"]: row["bbox"] for row in current_rows}
                truth = {row["track_id"]: True for row in current_rows}
                observations = detector.score_regions(
                    regions,
                    in_ego_path=truth,
                    fresh=truth,
                    association_stable=truth,
                )
                for row in current_rows:
                    observation = observations[row["track_id"]]
                    diagnostic = detector.score_diagnostics(row["track_id"])
                    feature_rows.append(
                        {
                            **row,
                            "timestamp_seconds": frame_index * dt_seconds,
                            "angular_expansion_rate": observation.angular_expansion_rate,
                            "looming_score": observation.looming_score,
                            "confidence": observation.confidence,
                            "observation_reason": observation.reason,
                            "diagnostics": asdict(diagnostic) if diagnostic is not None else None,
                        }
                    )
            runtime_samples.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return feature_rows, runtime_samples, source_files


def _read_image_grayscale(path: Path) -> Any:
    """Decode via bytes so OpenCV works with Unicode paths on Windows."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("opencv-python and numpy are required") from exc
    payload = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed to decode image: {path}")
    return image


def _passes_filters(
    row: Mapping[str, Any], exclusions: Mapping[str, Any], accepted_types: set[str]
) -> bool:
    return (
        row["object_type"] in accepted_types
        and float(row["truncation"]) <= float(exclusions["maximum_truncation"])
        and int(row["occlusion"]) <= int(exclusions["maximum_occlusion"])
        and float(row["bbox_height_px"]) >= float(exclusions["minimum_bbox_height_px"])
        and float(row["distance_m"]) > float(exclusions["minimum_forward_distance_m"])
        and abs(float(row["lateral_m"])) <= float(exclusions["ego_path_half_width_m"])
    )


def _detector_config(parameters: Mapping[str, Any]) -> LoomingConfig:
    return LoomingConfig(
        width=200,
        height=150,
        motion_search_radius=4,
        emd_response_threshold=float(parameters["emd_response_threshold"]),
        receptive_field_radius_normalized=float(
            parameters["receptive_field_radius_normalized"]
        ),
        high_score_threshold=float(parameters["warning_score_threshold"]),
        minimum_confidence=max(1e-6, float(parameters["minimum_confidence_threshold"])),
        confidence_model=str(parameters["confidence_model"]),
        photometric_normalization=str(parameters["photometric_normalization"]),
        photometric_static_tolerance=float(parameters["photometric_static_tolerance"]),
        photometric_minimum_shift=float(parameters["photometric_minimum_shift"]),
        persistence_window=5,
        persistence_required=int(parameters["persistence_frames"]),
        accumulator_decay_per_second=1.0 / float(parameters["gf_decay_seconds"]),
        refractory_seconds=1.0,
        max_frame_gap_seconds=0.75,
    )


def _cluster_bootstrap_improvement(
    samples: Sequence[PublicTtcSample],
    candidate: Sequence[float | None],
    baseline: Sequence[float | None],
    *,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    by_sequence: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        by_sequence[sample.sequence_id].append(index)
    sequences = sorted(by_sequence)
    randomizer = random.Random(seed)
    mae_differences: list[float] = []
    rmse_differences: list[float] = []
    for _ in range(repetitions):
        sampled = [randomizer.choice(sequences) for _ in sequences]
        indices = [index for sequence in sampled for index in by_sequence[sequence]]
        pairs = [
            (samples[index].oracle_ttc_seconds, candidate[index], baseline[index])
            for index in indices
            if candidate[index] is not None and baseline[index] is not None
        ]
        if not pairs:
            continue
        candidate_errors = [float(predicted) - oracle for oracle, predicted, _ in pairs]
        baseline_errors = [float(predicted) - oracle for oracle, _, predicted in pairs]
        candidate_mae = statistics.fmean(abs(error) for error in candidate_errors)
        baseline_mae = statistics.fmean(abs(error) for error in baseline_errors)
        candidate_rmse = math.sqrt(statistics.fmean(error * error for error in candidate_errors))
        baseline_rmse = math.sqrt(statistics.fmean(error * error for error in baseline_errors))
        mae_differences.append(baseline_mae - candidate_mae)
        rmse_differences.append(baseline_rmse - candidate_rmse)
    return {
        "unit": "sequence",
        "repetitions_requested": repetitions,
        "repetitions_finite": len(mae_differences),
        "seed": seed,
        "mae_improvement_ci95": _quantile_interval(mae_differences),
        "rmse_improvement_ci95": _quantile_interval(rmse_differences),
    }


def _safety_comparison(
    samples: Sequence[PublicTtcSample],
    candidate: Sequence[float | None],
    baseline: Sequence[float | None],
    *,
    dangerous_ttc: float,
    warning_ttc: float,
) -> dict[str, Any]:
    dangerous = [index for index, sample in enumerate(samples) if sample.oracle_ttc_seconds <= dangerous_ttc]

    def recall(predictions: Sequence[float | None], indices: Sequence[int]) -> float:
        if not indices:
            return 1.0
        return sum(
            predictions[index] is not None and float(predictions[index]) <= dangerous_ttc
            for index in indices
        ) / len(indices)

    def false_warnings(predictions: Sequence[float | None]) -> int:
        return sum(
            prediction is not None
            and float(prediction) <= warning_ttc
            and sample.oracle_ttc_seconds > dangerous_ttc
            for sample, prediction in zip(samples, predictions, strict=True)
        )

    candidate_recall = recall(candidate, dangerous)
    baseline_recall = recall(baseline, dangerous)
    candidate_false = false_warnings(candidate)
    baseline_false = false_warnings(baseline)
    if baseline_false == 0:
        relative_false_increase = 0.0 if candidate_false == 0 else math.inf
    else:
        relative_false_increase = max(0.0, (candidate_false - baseline_false) / baseline_false)
    subgroup: dict[str, Any] = {}
    maximum_regression = 0.0
    for object_type in sorted({sample.object_type for sample in samples}):
        indices = [
            index
            for index in dangerous
            if samples[index].object_type == object_type
        ]
        candidate_subgroup_recall = recall(candidate, indices)
        baseline_subgroup_recall = recall(baseline, indices)
        regression_pp = max(0.0, (baseline_subgroup_recall - candidate_subgroup_recall) * 100.0)
        maximum_regression = max(maximum_regression, regression_pp)
        subgroup[object_type] = {
            "dangerous_count": len(indices),
            "candidate_recall": candidate_subgroup_recall,
            "baseline_recall": baseline_subgroup_recall,
            "missed_danger_regression_pp": regression_pp,
        }
    return {
        "dangerous_event_count": len(dangerous),
        "candidate_dangerous_recall": candidate_recall,
        "baseline_dangerous_recall": baseline_recall,
        "dangerous_recall_regression_pp": max(
            0.0, (baseline_recall - candidate_recall) * 100.0
        ),
        "candidate_false_warnings": candidate_false,
        "baseline_false_warnings": baseline_false,
        "false_warning_relative_increase": relative_false_increase,
        "subgroups": subgroup,
        "maximum_subgroup_missed_danger_regression_pp": maximum_regression,
    }


def _calibration_reports(
    samples: Sequence[PublicTtcSample], predictions: Sequence[float | None]
) -> dict[str, Any]:
    finite = sorted(
        (
            float(prediction),
            sample.oracle_ttc_seconds,
            sample.confidence,
            sample.observation_reason,
        )
        for sample, prediction in zip(samples, predictions, strict=True)
        if prediction is not None and math.isfinite(float(prediction))
    )
    bins: list[dict[str, Any]] = []
    if finite:
        for bin_index in range(5):
            start = len(finite) * bin_index // 5
            end = len(finite) * (bin_index + 1) // 5
            group = finite[start:end]
            if not group:
                continue
            bins.append(
                {
                    "count": len(group),
                    "mean_predicted_ttc": statistics.fmean(item[0] for item in group),
                    "mean_oracle_ttc": statistics.fmean(item[1] for item in group),
                    "mae_seconds": statistics.fmean(abs(item[0] - item[1]) for item in group),
                }
            )
    residuals = sorted(abs(predicted - oracle) for predicted, oracle, _, _ in finite)
    reasons: dict[str, int] = defaultdict(int)
    for sample, prediction in zip(samples, predictions, strict=True):
        if prediction is None:
            reasons[sample.observation_reason] += 1
    return {
        "calibration_curve": bins,
        "reliability": {
            "bin_count": len(bins),
            "expected_absolute_calibration_error": (
                statistics.fmean(
                    abs(item["mean_predicted_ttc"] - item["mean_oracle_ttc"])
                    for item in bins
                )
                if bins
                else None
            ),
        },
        "uncertainty": {
            "absolute_residual_p50": _quantile(residuals, 0.5),
            "absolute_residual_p90": _quantile(residuals, 0.9),
            "absolute_residual_p95": _quantile(residuals, 0.95),
        },
        "abstention": {
            "total_count": len(samples),
            "abstained_count": len(samples) - len(finite),
            "abstention_rate": (len(samples) - len(finite)) / len(samples) if samples else 0.0,
            "reasons": dict(sorted(reasons.items())),
        },
    }


def _runtime_report(samples_ms: Sequence[float], wall_seconds: float, feature_count: int) -> dict[str, Any]:
    ordered = sorted(samples_ms)
    return {
        "frame_count": len(samples_ms),
        "feature_count": feature_count,
        "wall_seconds": wall_seconds,
        "latency_ms": {
            "mean": statistics.fmean(ordered) if ordered else None,
            "p50": _quantile(ordered, 0.5),
            "p95": _quantile(ordered, 0.95),
        },
        "fps_from_mean": 1000.0 / statistics.fmean(ordered) if ordered else None,
        "includes_disk_io": True,
        "note": "public-data extraction runtime is diagnostic; the protected detector-only synthetic benchmark remains the runtime gate",
    }


def _write_ttc_predictions(
    path: Path,
    samples: Sequence[PublicTtcSample],
    candidate: Sequence[float | None],
    baselines: Mapping[str, Sequence[float | None]],
) -> None:
    records = []
    for index, sample in enumerate(samples):
        records.append(
            {
                **asdict(sample),
                "experimental_ttc_seconds": candidate[index],
                "baseline_ttc_seconds": {
                    method: baselines[method][index] for method in TTC_METHODS
                },
            }
        )
    _write_jsonl(path, records)


def _write_failure_cases(
    root: Path,
    samples: Sequence[PublicTtcSample],
    candidate: Sequence[float | None],
    baseline: Sequence[float | None],
) -> None:
    cases = []
    for sample, candidate_value, baseline_value in zip(
        samples, candidate, baseline, strict=True
    ):
        candidate_error = (
            None
            if candidate_value is None
            else abs(float(candidate_value) - sample.oracle_ttc_seconds)
        )
        cases.append(
            {
                "sequence_id": sample.sequence_id,
                "frame_index": sample.frame_index,
                "track_id": sample.track_id,
                "object_type": sample.object_type,
                "oracle_ttc_seconds": sample.oracle_ttc_seconds,
                "experimental_ttc_seconds": candidate_value,
                "baseline_ttc_seconds": baseline_value,
                "experimental_absolute_error": candidate_error,
                "observation_reason": sample.observation_reason,
            }
        )
    cases.sort(
        key=lambda item: math.inf
        if item["experimental_absolute_error"] is None
        else float(item["experimental_absolute_error"]),
        reverse=True,
    )
    _write_json(root / "largest_errors.json", {"cases": cases[:100]})
    _write_json(
        root / "taxonomy.json",
        {
            "abstention": sum(item["experimental_ttc_seconds"] is None for item in cases),
            "finite_large_error_over_2s": sum(
                item["experimental_absolute_error"] is not None
                and float(item["experimental_absolute_error"]) > 2.0
                for item in cases
            ),
            "by_reason": _counts(item["observation_reason"] for item in cases),
        },
    )


def _counts(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    return dict(sorted(counts.items()))


def _required_metric(metrics: Mapping[str, Any], name: str) -> float:
    value = metrics.get(name)
    if value is None:
        return math.inf
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return math.inf
    return number


def _metric_or_inf(metrics: Mapping[str, Any], name: str) -> float:
    value = metrics.get(name)
    return math.inf if value is None else float(value)


def _quantile_interval(values: Sequence[float]) -> list[float | None]:
    if not values:
        return [None, None]
    ordered = sorted(values)
    return [_quantile(ordered, 0.025), _quantile(ordered, 0.975)]


def _quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    position = probability * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    fraction = position - lower
    return float(values[lower] * (1.0 - fraction) + values[upper] * fraction)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(payload.encode("ascii")).hexdigest()


def _verify_sha256(path: Path, expected: str) -> None:
    observed = _sha256(path)
    if observed != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, observed {observed}")


def _git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def _write_path_safely(path: str | Path, *, stream: Any = None) -> None:
    target = sys.stdout if stream is None else stream
    value = str(path)
    try:
        target.write(value + "\n")
    except UnicodeEncodeError:
        encoding = getattr(target, "encoding", None) or "ascii"
        escaped = value.encode(encoding, errors="backslashreplace").decode(encoding)
        target.write(escaped + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "depth" / "fly_looming_v6.yaml",
    )
    parser.add_argument("--split", choices=("research_dev",), default="research_dev")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--artifact-root", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run_dir = run_evaluation(
            config_path=args.config,
            split=args.split,
            run_id=args.run_id,
            artifact_root=args.artifact_root,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    _write_path_safely(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
