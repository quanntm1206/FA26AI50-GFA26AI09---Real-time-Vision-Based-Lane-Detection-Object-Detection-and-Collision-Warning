#!/usr/bin/env python3
"""Evaluate Fly-Looming V7 on scene-disjoint nuScenes research Dev."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import psutil


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adas_baselines.depth.looming import LoomingConfig, LoomingDetector  # noqa: E402
from adas_baselines.depth.looming_ttc_public import (  # noqa: E402
    PublicTtcSample,
    evaluate_ttc_predictions,
    fit_calibration,
)
from adas_baselines.depth.nuscenes_ttc_public import (  # noqa: E402
    aggregate_multiscale_expansion,
    causal_bbox_angular_expansion,
)
from adas_baselines.depth.ttc import (  # noqa: E402
    DistanceObservation,
    TTC_METHODS,
    estimate_ttc,
)
from scripts.evaluate_fly_looming_ttc import (  # noqa: E402
    _calibration_reports,
    _cluster_bootstrap_improvement,
    _read_image_grayscale,
    _safety_comparison,
    _write_path_safely,
    evaluate_dev_gate,
    predict_calibrated_ttc,
    select_calibration_by_sequence_cv,
)


def scale_bbox(
    bbox: Sequence[float], scale: float, image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise ValueError("bbox must contain four values")
    scale_value = float(scale)
    if not math.isfinite(scale_value) or scale_value <= 0.0:
        raise ValueError("scale must be finite and positive")
    left, top, right, bottom = (float(value) for value in bbox)
    if right <= left or bottom <= top:
        raise ValueError("bbox must have positive area")
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    half_width = (right - left) * scale_value / 2.0
    half_height = (bottom - top) * scale_value / 2.0
    return (
        max(0.0, center_x - half_width),
        max(0.0, center_y - half_height),
        min(float(image_width), center_x + half_width),
        min(float(image_height), center_y + half_height),
    )


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v7":
        raise ValueError("nuScenes evaluator requires protocol_version v7")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")
    dataset = config["dataset"]
    for key in (
        "preparation_manifest",
        "protocol_audit",
        "front_sample_data",
        "keyframe_tracks",
        "oracle_events",
    ):
        path = ROOT / dataset[key]
        expected = dataset[f"{key}_sha256"]
        _verify_sha256(path, expected)
    audit = _read_json(ROOT / dataset["protocol_audit"])
    if audit.get("sealed_validation_consumed"):
        raise ValueError("sealed nuScenes validation is already marked consumed")
    dev_scenes = set(audit["research_dev_scene_tokens"])
    if len(dev_scenes) < int(config["gates"]["minimum_sequences"]):
        raise ValueError("research_dev does not meet the minimum scene gate")

    frozen_path = ROOT / config["looming_source"]["frozen_parameters_path"]
    _verify_sha256(frozen_path, config["looming_source"]["frozen_parameters_sha256"])
    parameters = _read_json(frozen_path)["parameters"]
    dataset_root = Path(dataset["local_root"])
    front_rows = [
        row
        for row in _read_jsonl(ROOT / dataset["front_sample_data"])
        if row["scene_token"] in dev_scenes
    ]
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

    extraction_started = time.perf_counter()
    features, extraction_runtime = _extract_features(
        dataset_root=dataset_root,
        front_rows=front_rows,
        track_rows=track_rows,
        parameters=parameters,
        scales=tuple(float(value) for value in config["controlled_change"]["bbox_scales"]),
    )
    extraction_seconds = time.perf_counter() - extraction_started
    features_by_annotation = {row["annotation_token"]: row for row in features}
    samples, sample_metadata = _build_samples(
        oracle_events=oracle_events,
        track_rows=track_rows,
        features_by_annotation=features_by_annotation,
        feature_name="combined_rate",
        history_frames=int(config["oracle"]["baseline_history_frames"]),
        closing_epsilon=float(config["oracle"]["closing_epsilon_mps"]),
    )
    if not samples:
        raise ValueError("no V7 TTC samples were produced")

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
    runtime = _benchmark_runtime(
        dataset_root=dataset_root,
        front_rows=front_rows,
        track_rows=track_rows,
        parameters=parameters,
        scales=tuple(float(value) for value in config["controlled_change"]["bbox_scales"]),
        repeats=3,
        warmup_frames=50,
        measured_frames=1000,
    )
    gates = config["gates"]
    gate = evaluate_dev_gate(
        candidate_metrics=candidate_metrics,
        baseline_metrics=best_metrics,
        sequence_count=len({sample.sequence_id for sample in samples}),
        bootstrap=bootstrap,
        safety=safety,
        gates=gates,
        reports_present=all(
            reports.get(name)
            for name in ("calibration_curve", "reliability", "uncertainty", "abstention")
        ),
    )
    gate.update(
        detector_p95=runtime["total_latency_ms"]["p95"]
        <= float(gates["detector_p95_ms_max"]),
        incremental_rss=runtime["peak_incremental_rss_mb"]
        <= float(gates["incremental_rss_mb_max"]),
        runtime_stability=runtime["median_drift_fraction"]
        <= float(gates["runtime_median_drift_fraction_max"]),
    )
    gate["passed"] = all(value for key, value in gate.items() if key != "passed")

    ablations: dict[str, Any] = {}
    for feature_name in ("detector_rate", "bbox_rate"):
        ablation_samples, _ = _build_samples(
            oracle_events=oracle_events,
            track_rows=track_rows,
            features_by_annotation=features_by_annotation,
            feature_name=feature_name,
            history_frames=int(config["oracle"]["baseline_history_frames"]),
            closing_epsilon=float(config["oracle"]["closing_epsilon_mps"]),
        )
        ablation_selection = select_calibration_by_sequence_cv(
            ablation_samples,
            transforms=tuple(calibration["candidate_transforms"]),
            ridge=float(calibration["ridge"]),
        )
        ablations[feature_name] = {
            "selected_transform": ablation_selection["selected_transform"],
            "metrics": ablation_selection["metrics"],
        }

    mae_improvement = (
        float(best_metrics["mae_seconds"]) - float(candidate_metrics["mae_seconds"])
    ) / float(best_metrics["mae_seconds"])
    rmse_improvement = (
        float(best_metrics["rmse_seconds"]) - float(candidate_metrics["rmse_seconds"])
    ) / float(best_metrics["rmse_seconds"])
    conclusion = "pending_validation" if gate["passed"] else "reject"
    data_manifest = {
        "dataset": dataset["id"],
        "split": "research_dev",
        "scene_tokens": sorted(dev_scenes),
        "scene_count": len(dev_scenes),
        "front_frame_count": len(front_rows),
        "track_row_count": len(track_rows),
        "oracle_event_count": len(oracle_events),
        "evaluated_sample_count": len(samples),
        "sealed_validation_consumed": False,
        "source_hashes": {
            key: dataset[f"{key}_sha256"]
            for key in (
                "preparation_manifest",
                "protocol_audit",
                "front_sample_data",
                "keyframe_tracks",
                "oracle_events",
            )
        },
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
        "protocol_version": "v7",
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
        "improvement": metrics["improvement"],
        "safety": safety,
        "gate": gate,
        "runtime": runtime,
        "extraction_runtime": {
            **extraction_runtime,
            "wall_seconds": extraction_seconds,
        },
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "nuscenes_module_sha256": _sha256(
                SRC / "adas_baselines" / "depth" / "nuscenes_ttc_public.py"
            ),
            "data_manifest_sha256": _hash_json(data_manifest),
        },
        "limitations": [
            "GT 3-D boxes provide research association and projected track regions",
            "oracle uses centered future GT only for evaluation; features and baselines remain causal",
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
        sample_metadata,
        predictions,
        baseline_predictions,
    )
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "calibration.json", calibration_record)
    _write_json(output / "ablations.json", ablations)
    _write_json(output / "runtime.json", runtime)
    _write_failures(
        output / "failure_cases",
        samples,
        sample_metadata,
        predictions,
        baseline_predictions[best_baseline],
    )
    _write_json(output / "final_summary.json", summary)
    return output


def _extract_features(
    *,
    dataset_root: Path,
    front_rows: Sequence[Mapping[str, Any]],
    track_rows: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any],
    scales: Sequence[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tracks_by_sample_data: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in track_rows:
        if abs(float(row["lateral_distance_m"])) <= 2.5 and float(row["bbox_height_px"]) >= 25.0:
            tracks_by_sample_data[row["sample_data_token"]].append(row)
    frames_by_scene: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in front_rows:
        frames_by_scene[row["scene_token"]].append(row)
    features: list[dict[str, Any]] = []
    frame_timings: list[float] = []
    scored_track_count = 0
    for scene_index, scene_token in enumerate(sorted(frames_by_scene), start=1):
        detector = LoomingDetector(_detector_config(parameters))
        previous_track: dict[str, tuple[float, Sequence[float]]] = {}
        scene_frames = sorted(
            frames_by_scene[scene_token], key=lambda row: row["timestamp_microseconds"]
        )
        for frame_row in scene_frames:
            image = _read_image_grayscale(dataset_root / frame_row["filename"])
            started = time.perf_counter_ns()
            detector.update(image, float(frame_row["timestamp_seconds"]), in_ego_path=None)
            current_tracks = tracks_by_sample_data.get(frame_row["token"], [])
            if current_tracks:
                regions: dict[str, tuple[float, float, float, float]] = {}
                truth: dict[str, bool] = {}
                for track in current_tracks:
                    for scale in scales:
                        key = f"{track['instance_token']}@{scale:.3f}"
                        regions[key] = scale_bbox(
                            track["bbox"], scale, int(frame_row["width"]), int(frame_row["height"])
                        )
                        truth[key] = True
                observations = detector.score_regions(
                    regions,
                    in_ego_path=truth,
                    fresh=truth,
                    association_stable=truth,
                )
                for track in current_tracks:
                    rates = [
                        observations[f"{track['instance_token']}@{scale:.3f}"].angular_expansion_rate
                        for scale in scales
                    ]
                    positive_detector = [
                        float(value)
                        for value in rates
                        if value is not None and math.isfinite(float(value)) and float(value) > 1e-9
                    ]
                    detector_rate = (
                        statistics.median(positive_detector) if positive_detector else None
                    )
                    previous = previous_track.get(track["instance_token"])
                    bbox_rate = None
                    if previous is not None:
                        elapsed = float(track["timestamp_seconds"]) - previous[0]
                        if elapsed > 0.0:
                            bbox_rate = causal_bbox_angular_expansion(
                                previous_bbox=previous[1],
                                current_bbox=track["bbox"],
                                elapsed_seconds=elapsed,
                            )
                    previous_track[track["instance_token"]] = (
                        float(track["timestamp_seconds"]),
                        track["bbox"],
                    )
                    observations_for_track = [
                        observations[f"{track['instance_token']}@{scale:.3f}"]
                        for scale in scales
                    ]
                    combined = aggregate_multiscale_expansion(rates, bbox_rate=bbox_rate)
                    features.append(
                        {
                            "annotation_token": track["annotation_token"],
                            "scene_token": track["scene_token"],
                            "sample_token": track["sample_token"],
                            "instance_token": track["instance_token"],
                            "timestamp_seconds": track["timestamp_seconds"],
                            "detector_rates": rates,
                            "detector_rate": detector_rate,
                            "bbox_rate": bbox_rate,
                            "combined_rate": combined,
                            "looming_score": max(
                                observation.looming_score for observation in observations_for_track
                            ),
                            "confidence": max(
                                observation.confidence for observation in observations_for_track
                            ),
                            "reasons": [
                                observation.reason for observation in observations_for_track
                            ],
                        }
                    )
                    scored_track_count += 1
            frame_timings.append((time.perf_counter_ns() - started) / 1_000_000.0)
        print(
            f"V7 feature extraction scene {scene_index}/{len(frames_by_scene)} "
            f"frames={len(scene_frames)} features={len(features)}",
            flush=True,
        )
    return features, {
        "frame_count": len(front_rows),
        "scored_track_count": scored_track_count,
        "mean_ms": statistics.fmean(frame_timings),
        "p50_ms": _quantile(frame_timings, 0.5),
        "p95_ms": _quantile(frame_timings, 0.95),
    }


def _build_samples(
    *,
    oracle_events: Sequence[Mapping[str, Any]],
    track_rows: Sequence[Mapping[str, Any]],
    features_by_annotation: Mapping[str, Mapping[str, Any]],
    feature_name: str,
    history_frames: int,
    closing_epsilon: float,
) -> tuple[tuple[PublicTtcSample, ...], list[dict[str, Any]]]:
    tracks: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in track_rows:
        tracks[(row["scene_token"], row["instance_token"])].append(row)
    index_by_annotation: dict[str, tuple[list[Mapping[str, Any]], int]] = {}
    ordinal_by_sample: dict[tuple[str, str, str], int] = {}
    for key, rows in tracks.items():
        rows.sort(key=lambda row: row["timestamp_seconds"])
        for index, row in enumerate(rows):
            index_by_annotation[row["annotation_token"]] = (rows, index)
            ordinal_by_sample[(key[0], key[1], row["sample_token"])] = index
    samples: list[PublicTtcSample] = []
    metadata: list[dict[str, Any]] = []
    for event in oracle_events:
        location = index_by_annotation.get(event["annotation_token"])
        if location is None:
            continue
        rows, index = location
        history = rows[max(0, index - history_frames + 1) : index + 1]
        if len(history) < 2:
            continue
        base_time = float(history[0]["timestamp_seconds"])
        observations = tuple(
            DistanceObservation(
                timestamp_seconds=float(row["timestamp_seconds"]) - base_time,
                distance_m=float(row["longitudinal_distance_m"]),
            )
            for row in history
        )
        if any(
            current.timestamp_seconds <= previous.timestamp_seconds
            for previous, current in zip(observations, observations[1:])
        ):
            continue
        baseline: dict[str, float | None] = {}
        for method in TTC_METHODS:
            baseline[method] = estimate_ttc(
                observations,
                method=method,
                closing_epsilon_mps=closing_epsilon,
            ).ttc_seconds
        feature = features_by_annotation.get(event["annotation_token"])
        rate = None if feature is None else feature.get(feature_name)
        previous_ordinal = ordinal_by_sample.get(
            (
                event["scene_token"],
                event["instance_token"],
                event["oracle_first_sample_token"],
            ),
            max(0, index - 1),
        )
        next_ordinal = ordinal_by_sample.get(
            (
                event["scene_token"],
                event["instance_token"],
                event["oracle_last_sample_token"],
            ),
            index + 1,
        )
        sample = PublicTtcSample(
            sequence_id=str(event["scene_token"]),
            frame_index=index,
            track_id=str(event["instance_token"]),
            object_type=str(event["object_type"]),
            distance_m=float(event["longitudinal_distance_m"]),
            oracle_ttc_seconds=float(event["oracle_ttc_seconds"]),
            angular_expansion_rate=None if rate is None else float(rate),
            looming_score=0.0 if feature is None else float(feature["looming_score"]),
            confidence=0.0 if feature is None else float(feature["confidence"]),
            observation_reason=(
                "missing_feature"
                if feature is None
                else "positive_expansion"
                if rate is not None and float(rate) > 0.0
                else "no_positive_expansion"
            ),
            baseline_ttc_seconds=baseline,
            history_first_frame=index - len(history) + 1,
            history_last_frame=index,
            oracle_first_frame=previous_ordinal,
            oracle_last_frame=next_ordinal,
        )
        samples.append(sample)
        metadata.append(
            {
                "annotation_token": event["annotation_token"],
                "sample_token": event["sample_token"],
                "scene_name": event["scene_name"],
                "feature_name": feature_name,
            }
        )
    return tuple(samples), metadata


def _benchmark_runtime(
    *,
    dataset_root: Path,
    front_rows: Sequence[Mapping[str, Any]],
    track_rows: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any],
    scales: Sequence[float],
    repeats: int,
    warmup_frames: int,
    measured_frames: int,
) -> dict[str, Any]:
    tracks_by_sample_data: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in track_rows:
        if abs(float(row["lateral_distance_m"])) <= 2.5 and float(row["bbox_height_px"]) >= 25.0:
            tracks_by_sample_data[row["sample_data_token"]].append(row)
    selected = list(front_rows[: warmup_frames + measured_frames])
    process = psutil.Process()
    before_rss = process.memory_info().rss
    peak_rss = before_rss
    repeat_medians: list[float] = []
    all_measured: list[float] = []
    for _ in range(repeats):
        detector: LoomingDetector | None = None
        active_scene = None
        timings: list[float] = []
        for index, row in enumerate(selected):
            if row["scene_token"] != active_scene:
                detector = LoomingDetector(_detector_config(parameters))
                active_scene = row["scene_token"]
            assert detector is not None
            image = _read_image_grayscale(dataset_root / row["filename"])
            started = time.perf_counter_ns()
            detector.update(image, float(row["timestamp_seconds"]), in_ego_path=None)
            current_tracks = tracks_by_sample_data.get(row["token"], [])
            if current_tracks:
                regions = {}
                truth = {}
                for track in current_tracks:
                    for scale in scales:
                        key = f"{track['instance_token']}@{scale:.3f}"
                        regions[key] = scale_bbox(
                            track["bbox"], scale, int(row["width"]), int(row["height"])
                        )
                        truth[key] = True
                detector.score_regions(
                    regions,
                    in_ego_path=truth,
                    fresh=truth,
                    association_stable=truth,
                )
            elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
            if index >= warmup_frames:
                timings.append(elapsed)
            peak_rss = max(peak_rss, process.memory_info().rss)
        repeat_medians.append(statistics.median(timings))
        all_measured.extend(timings)
    median_of_repeats = statistics.median(repeat_medians)
    drift = (
        (max(repeat_medians) - min(repeat_medians)) / median_of_repeats
        if median_of_repeats > 0.0
        else math.inf
    )
    return {
        "protocol": {
            "warmup_frames": warmup_frames,
            "measured_frames": min(measured_frames, max(0, len(selected) - warmup_frames)),
            "repeats": repeats,
            "batch_size": 1,
            "disk_io_excluded_from_timing": True,
        },
        "repeat_medians_ms": repeat_medians,
        "median_drift_fraction": drift,
        "peak_incremental_rss_mb": (peak_rss - before_rss) / (1024.0 * 1024.0),
        "total_latency_ms": {
            "mean": statistics.fmean(all_measured),
            "p50": _quantile(all_measured, 0.5),
            "p95": _quantile(all_measured, 0.95),
            "fps_from_mean": 1000.0 / statistics.fmean(all_measured),
        },
    }


def _detector_config(parameters: Mapping[str, Any]) -> LoomingConfig:
    return LoomingConfig(
        width=200,
        height=150,
        motion_search_radius=4,
        emd_response_threshold=float(parameters["emd_response_threshold"]),
        receptive_field_radius_normalized=float(parameters["receptive_field_radius_normalized"]),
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


def _write_ttc_predictions(
    path: Path,
    samples: Sequence[PublicTtcSample],
    metadata: Sequence[Mapping[str, Any]],
    predictions: Sequence[float | None],
    baselines: Mapping[str, Sequence[float | None]],
) -> None:
    _write_jsonl(
        path,
        (
            {
                **asdict(sample),
                **dict(meta),
                "experimental_ttc_seconds": predictions[index],
                "baseline_ttc_seconds": {
                    method: baselines[method][index] for method in TTC_METHODS
                },
            }
            for index, (sample, meta) in enumerate(zip(samples, metadata, strict=True))
        ),
    )


def _write_failures(
    root: Path,
    samples: Sequence[PublicTtcSample],
    metadata: Sequence[Mapping[str, Any]],
    candidate: Sequence[float | None],
    baseline: Sequence[float | None],
) -> None:
    cases = []
    for sample, meta, candidate_value, baseline_value in zip(
        samples, metadata, candidate, baseline, strict=True
    ):
        error = (
            None
            if candidate_value is None
            else abs(float(candidate_value) - sample.oracle_ttc_seconds)
        )
        cases.append(
            {
                **dict(meta),
                "scene_token": sample.sequence_id,
                "instance_token": sample.track_id,
                "object_type": sample.object_type,
                "oracle_ttc_seconds": sample.oracle_ttc_seconds,
                "experimental_ttc_seconds": candidate_value,
                "baseline_ttc_seconds": baseline_value,
                "experimental_absolute_error": error,
                "reason": sample.observation_reason,
            }
        )
    cases.sort(
        key=lambda row: math.inf
        if row["experimental_absolute_error"] is None
        else float(row["experimental_absolute_error"]),
        reverse=True,
    )
    _write_json(root / "largest_errors.json", {"cases": cases[:100]})
    counts: dict[str, int] = defaultdict(int)
    for row in cases:
        counts[row["reason"]] += 1
    _write_json(root / "taxonomy.json", {"by_reason": dict(sorted(counts.items()))})


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(
                json.dumps(_json_safe(dict(row)), sort_keys=True, allow_nan=False) + "\n"
            )


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sha256(path: Path, expected: str) -> None:
    observed = _sha256(path)
    if observed != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, observed {observed}")


def _hash_json(value: Any) -> str:
    payload = json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires values")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _git_revision() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "depth" / "fly_looming_v7.yaml",
    )
    parser.add_argument("--run-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_dir = run_evaluation(config_path=args.config, run_id=args.run_id)
    _write_path_safely(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
