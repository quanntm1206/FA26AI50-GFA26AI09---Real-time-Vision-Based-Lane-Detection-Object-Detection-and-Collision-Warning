#!/usr/bin/env python3
"""Run the one-shot sealed-validation evaluation for Fly-Looming V14."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from adas_baselines.depth.looming_ttc_public import (  # noqa: E402
    TtcCalibration,
    evaluate_ttc_predictions,
    predict_calibrated_ttc,
)
from adas_baselines.depth.ttc import TTC_METHODS  # noqa: E402
from scripts.evaluate_fly_looming_nuscenes import (  # noqa: E402
    _build_samples,
    _git_revision,
    _hash_json,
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
from scripts.evaluate_fly_looming_v12 import _extract_features  # noqa: E402
from scripts.evaluate_fly_looming_v14 import (  # noqa: E402
    baseline_scale_prediction,
    conservative_hybrid_prediction,
)


def claim_validation_once(ledger_path: Path, *, run_id: str) -> None:
    """Atomically mark sealed validation consumed before reading its scene list."""
    ledger = _read_json(ledger_path)
    if ledger.get("validation_consumed"):
        raise ValueError("sealed validation is already consumed")
    versions = ledger.setdefault("versions", {})
    version = versions.setdefault("v14", {})
    version.update(
        {
            "status": "validating",
            "validation_run": run_id,
            "sealed_validation_consumed": True,
        }
    )
    ledger.update(
        {
            "current_version": 14,
            "validation_consumed": True,
            "validation_run_id": run_id,
            "validation_claimed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    temporary = ledger_path.with_name(f".{ledger_path.name}.{os.getpid()}.{run_id}.tmp")
    temporary.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, ledger_path)


def build_frozen_height_calibration(config: Mapping[str, Any]) -> TtcCalibration:
    frozen = config["frozen_parameters"]["height_calibration"]
    return TtcCalibration(
        transform=str(frozen["transform"]),
        coefficients=tuple(float(value) for value in frozen["coefficients"]),
        ridge=float(frozen["ridge"]),
        fitted_count=int(frozen["fitted_count"]),
        fitted_sequence_count=int(frozen["fitted_sequence_count"]),
    )


def run_evaluation(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v14-validation":
        raise ValueError("V14 validation evaluator requires protocol_version v14-validation")
    if config.get("split") != "sealed_validation":
        raise ValueError("V14 validation evaluator only accepts sealed_validation")
    if config["experimental_method_id"] in TTC_METHODS:
        raise ValueError("experimental method must remain outside TTC_METHODS")

    for section in ("dev_source", "dataset"):
        for key, value in config[section].items():
            if key.endswith("_sha256"):
                _verify_sha256(ROOT / config[section][key.removesuffix("_sha256")], value)
    dev_summary = _read_json(ROOT / config["dev_source"]["final_summary"])
    if dev_summary.get("protocol_version") != "v14" or not dev_summary.get("gate", {}).get(
        "passed"
    ):
        raise ValueError("sealed validation requires a frozen V14 Dev pass")
    if dev_summary.get("conclusion") != "pending_validation":
        raise ValueError("V14 Dev conclusion must be pending_validation")

    ledger_path = ROOT / config["goal_ledger"]
    claim_validation_once(ledger_path, run_id=run_id)

    audit = _read_json(ROOT / config["dataset"]["protocol_audit"])
    validation_scenes = set(audit["sealed_validation_scene_tokens"])
    dev_scenes = set(audit["research_dev_scene_tokens"])
    if validation_scenes & dev_scenes:
        raise ValueError("research_dev and sealed_validation scenes overlap")
    if len(validation_scenes) < int(config["gates"]["minimum_sequences"]):
        raise ValueError("sealed validation does not meet the minimum scene gate")

    track_rows = [
        row
        for row in _read_jsonl(ROOT / config["dataset"]["keyframe_tracks"])
        if row["scene_token"] in validation_scenes
    ]
    oracle_events = [
        row
        for row in _read_jsonl(ROOT / config["dataset"]["oracle_events"])
        if row["scene_token"] in validation_scenes
    ]
    features = _extract_features(track_rows)
    features_by_annotation = {row["annotation_token"]: row for row in features}
    oracle_config = config["frozen_parameters"]["oracle"]
    samples, metadata = _build_samples(
        oracle_events=oracle_events,
        track_rows=track_rows,
        features_by_annotation=features_by_annotation,
        feature_name="height_rate",
        history_frames=int(oracle_config["baseline_history_frames"]),
        closing_epsilon=float(oracle_config["closing_epsilon_mps"]),
    )
    if not samples:
        raise ValueError("sealed validation produced no TTC samples")

    height_calibration = build_frozen_height_calibration(config)
    height_predictions = [predict_calibrated_ttc(height_calibration, sample) for sample in samples]
    baseline_method = str(config["frozen_parameters"]["baseline_method"])
    alpha = float(config["frozen_parameters"]["alpha"])
    baseline_scale = float(config["frozen_parameters"]["baseline_only_scale"])
    rows = [
        {
            "sequence_id": sample.sequence_id,
            "frame_index": sample.frame_index,
            "track_id": sample.track_id,
            "object_type": sample.object_type,
            "distance_m": sample.distance_m,
            "oracle_ttc_seconds": sample.oracle_ttc_seconds,
            "baseline_ttc_seconds": dict(sample.baseline_ttc_seconds),
            "experimental_ttc_seconds": height_prediction,
            "angular_expansion_rate": sample.angular_expansion_rate,
            "looming_score": sample.looming_score,
            "confidence": sample.confidence,
            "observation_reason": sample.observation_reason,
            "history_first_frame": sample.history_first_frame,
            "history_last_frame": sample.history_last_frame,
            "oracle_first_frame": sample.oracle_first_frame,
            "oracle_last_frame": sample.oracle_last_frame,
            **dict(meta),
        }
        for sample, meta, height_prediction in zip(samples, metadata, height_predictions, strict=True)
    ]
    baseline_predictions = [sample.baseline_ttc_seconds[baseline_method] for sample in samples]
    candidate_predictions = [
        conservative_hybrid_prediction(row, alpha=alpha, baseline_method=baseline_method)
        for row in rows
    ]
    baseline_only_predictions = [
        baseline_scale_prediction(row, scale=baseline_scale, baseline_method=baseline_method)
        for row in rows
    ]

    candidate_metrics = evaluate_ttc_predictions(samples, candidate_predictions)
    baseline_metrics = evaluate_ttc_predictions(samples, baseline_predictions)
    baseline_only_metrics = evaluate_ttc_predictions(samples, baseline_only_predictions)
    bootstrap = _cluster_bootstrap_improvement(
        samples,
        candidate_predictions,
        baseline_predictions,
        repetitions=int(config["calibration"]["bootstrap"]["repetitions"]),
        seed=int(config["calibration"]["bootstrap"]["seed"]),
    )
    safety = _safety_comparison(
        samples,
        candidate_predictions,
        baseline_predictions,
        dangerous_ttc=float(config["warning_protocol"]["dangerous_ttc_seconds"]),
        warning_ttc=float(config["warning_protocol"]["warning_ttc_seconds"]),
    )
    reports = _calibration_reports(samples, candidate_predictions)
    runtime = _read_json(ROOT / config["dev_source"]["runtime"])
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
        detector_p95=float(runtime["total_latency_ms"]["p95"])
        <= float(config["gates"]["detector_p95_ms_max"]),
        incremental_rss=float(runtime["peak_incremental_rss_mb"])
        <= float(config["gates"]["incremental_rss_mb_max"]),
        runtime_stability=float(runtime["median_drift_fraction"])
        <= float(config["gates"]["runtime_median_drift_fraction_max"]),
    )
    gate["passed"] = all(value for key, value in gate.items() if key != "passed")
    improvement = {
        "mae_fraction": (
            float(baseline_metrics["mae_seconds"]) - float(candidate_metrics["mae_seconds"])
        )
        / float(baseline_metrics["mae_seconds"]),
        "rmse_fraction": (
            float(baseline_metrics["rmse_seconds"])
            - float(candidate_metrics["rmse_seconds"])
        )
        / float(baseline_metrics["rmse_seconds"]),
        **bootstrap,
    }
    conclusion = "eligible_for_ttc_promotion" if gate["passed"] else "reject"

    output = ROOT / config["artifact_root"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "failure_cases").mkdir()
    data_manifest = {
        "dataset": config["dataset"]["id"],
        "split": "sealed_validation",
        "scene_tokens": sorted(validation_scenes),
        "scene_count": len(validation_scenes),
        "track_row_count": len(track_rows),
        "oracle_event_count": len(oracle_events),
        "evaluated_sample_count": len(samples),
        "sealed_validation_consumed": True,
        "sequence_overlap_with_research_dev": 0,
    }
    metrics = {
        "candidate": candidate_metrics,
        "baseline": baseline_metrics,
        "baseline_method": baseline_method,
        "baseline_only_recalibration": baseline_only_metrics,
        "improvement": improvement,
        "safety": safety,
        "gate": gate,
    }
    prediction_rows = [
        {
            **row,
            "v14_height_ttc_seconds": height_prediction,
            "v14_hybrid_ttc_seconds": candidate_prediction,
            "v14_baseline_only_ttc_seconds": baseline_only_prediction,
        }
        for row, height_prediction, candidate_prediction, baseline_only_prediction in zip(
            rows,
            height_predictions,
            candidate_predictions,
            baseline_only_predictions,
            strict=True,
        )
    ]
    summary = {
        "schema": "fly_looming_public_ttc_final_summary",
        "schema_version": 1,
        "status": "complete",
        "protocol_version": "v14-validation",
        "split": "sealed_validation",
        "run_id": run_id,
        "revision": _git_revision(),
        "experimental_method_id": config["experimental_method_id"],
        "registered_in_ttc_methods": config["experimental_method_id"] in TTC_METHODS,
        "conclusion": conclusion,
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
        "frozen_parameters": config["frozen_parameters"],
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "data_manifest_sha256": _hash_json(data_manifest),
            "dev_summary_sha256": config["dev_source"]["final_summary_sha256"],
        },
        "limitations": [
            "projected ground-truth boxes provide research association and height measurements",
            "the one-shot validation uses parameters fitted exclusively on research_dev",
            "runtime is inherited from the frozen V14 research_dev benchmark",
            "promotion still requires a separate integration plan and TTC_METHODS remains unchanged",
        ],
    }
    _write_json(output / "config.json", config)
    _write_json(output / "hypothesis.json", config["hypothesis"])
    _write_json(output / "data_manifest.json", data_manifest)
    _write_jsonl(output / "predictions.jsonl", features)
    _write_jsonl(output / "ttc_predictions.jsonl", prediction_rows)
    _write_json(output / "metrics.json", metrics)
    _write_json(
        output / "calibration.json",
        {
            "height_calibration": config["frozen_parameters"]["height_calibration"],
            "alpha": alpha,
            "baseline_only_scale": baseline_scale,
            "reports": reports,
            "refit_on_validation": False,
        },
    )
    _write_json(
        output / "ablations.json",
        {
            "baseline_only_continuous_l1_recalibration": {
                "metrics": baseline_only_metrics,
                "attribution_passed": attribution,
            }
        },
    )
    _write_json(output / "runtime.json", runtime)
    _write_failures(
        output / "failure_cases", samples, metadata, candidate_predictions, baseline_predictions
    )
    _write_json(output / "final_summary.json", summary)
    _finalize_goal_ledger(ledger_path, output=output, conclusion=conclusion, gate=gate)
    return output


def _finalize_goal_ledger(
    ledger_path: Path, *, output: Path, conclusion: str, gate: Mapping[str, Any]
) -> None:
    ledger = _read_json(ledger_path)
    version = ledger.setdefault("versions", {}).setdefault("v14", {})
    version.update(
        {
            "status": (
                "eligible_for_ttc_promotion"
                if conclusion == "eligible_for_ttc_promotion"
                else "rejected_validation"
            ),
            "conclusion": conclusion,
            "validation_run": output.relative_to(ROOT).as_posix(),
            "sealed_validation_consumed": True,
            "gate": dict(gate),
        }
    )
    ledger.update(
        {
            "current_version": 14,
            "status": "complete",
            "validation_result": output.relative_to(ROOT).as_posix(),
            "validation_gate": dict(gate),
            "next_action": (
                "Create a separate TTC integration plan; do not modify TTC_METHODS yet."
                if conclusion == "eligible_for_ttc_promotion"
                else "Stop research and do not tune from sealed validation."
            ),
        }
    )
    temporary = ledger_path.with_name(f".{ledger_path.name}.{os.getpid()}.final.tmp")
    temporary.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, ledger_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/depth/fly_looming_v14_validation.yaml",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="sealed_validation", choices=("sealed_validation",))
    args = parser.parse_args()
    output = run_evaluation(config_path=args.config, run_id=args.run_id)
    summary = _read_json(output / "final_summary.json")
    print(
        json.dumps(
            {
                "run": output.as_posix(),
                "conclusion": summary["conclusion"],
                "gate": summary["gate"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
