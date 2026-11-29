#!/usr/bin/env python3
"""Offline, fail-closed evaluator for the experimental fly-inspired looming cue.

The evaluator deliberately does not register a TTC method or emit numeric TTC.
Manifest rows without image pixels, collision-event labels, ego-path state, or a
verified timebase remain unknown instead of being assigned synthetic labels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import asdict
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, NamedTuple, Sequence


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adas_baselines.depth.looming import (  # noqa: E402
    LoomingConfig,
    LoomingDetector,
    LoomingObservation,
    fuse_looming_warning,
)


ABLATION_NAMES = (
    "no_multiplicative_integration",
    "no_population_voting",
    "no_gf_temporal_accumulation",
    "no_local_surround_normalization",
    "emd_replaced_by_optical_flow_divergence",
    "global_vs_per_track",
    "fusion_without_ego_path_gate",
)
VARIANTS = ("B0", "B1", "B2", "B3")
UNKNOWN_REASONS = {
    "invalid_bounds",
    "invalid_camera",
    "missing_temporal_evidence",
    "no_current_frame",
    "outside_ego_path",
    "stale_track",
}


class SyntheticSequence(NamedTuple):
    name: str
    frames: tuple[tuple[tuple[int, ...], ...], ...]
    boxes: tuple[tuple[float, float, float, float], ...]
    dangerous_event: bool
    in_ego_path: bool | None
    timestamps: tuple[float, ...]
    control_type: str | None = None
    secondary_boxes: tuple[tuple[float, float, float, float], ...] | None = None
    synthetic_ttc_seconds: tuple[float | None, ...] = ()
    event_onset_frame: int | None = None
    recession_onset_frame: int | None = None
    synthetic_seed: int | None = None
    initial_distance_m: float | None = None
    closing_speed_mps: float | None = None
    object_width_m: float | None = None
    trajectory_model: str | None = None
    scenario_index: int | None = None
    response_class: str | None = None
    texture_id: str | None = None
    camera_motion_id: str | None = None


def validate_split(split: str) -> str:
    normalized = str(split).strip().lower()
    if normalized == "test":
        raise ValueError("sealed test split is not permitted by this evaluator")
    if normalized not in {"dev", "val"}:
        raise ValueError("split must be dev or val")
    return normalized


def _protocol_version(config: Mapping[str, Any]) -> str:
    raw = config.get("protocol_version", 1)
    normalized = str(raw).strip().lower()
    if normalized in {"1", "v1"}:
        return "v1"
    if normalized in {"2", "v2"}:
        return "v2"
    if normalized in {"3", "v3"}:
        return "v3"
    if normalized in {"4", "v4"}:
        return "v4"
    if normalized in {"5", "v5"}:
        return "v5"
    raise ValueError(
        "protocol_version must be 1/v1, 2/v2, 3/v3, 4/v4, or 5/v5"
    )


def _confidence_model(config: Mapping[str, Any]) -> str:
    value = config.get("confidence_model", "legacy_v1")
    if isinstance(value, Mapping):
        value = value.get("id")
    if value not in {"legacy_v1", "residual_directional_v2"}:
        raise ValueError("config confidence_model is invalid")
    return str(value)


def _runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(config.get("runtime"), Mapping):
        return dict(config["runtime"])
    return {
        "warmup_frames": 50,
        "measured_frames": 1000,
        "repeats": 3,
        "total_p95_ms_per_frame_max": 10.0,
        "peak_incremental_rss_mb_max": 100,
        "repeat_median_drift_max_relative": 0.10,
    }


def select_dev_candidate(
    rows: Sequence[Mapping[str, Any]], *, false_warning_cap_relative: float = 0.10
) -> dict[str, Any]:
    """Select by the locked order: cap, recall, lead frames, then p95 latency."""
    if false_warning_cap_relative < 0:
        raise ValueError("false_warning_cap_relative must be non-negative")
    eligible = []
    for row in rows:
        if row.get("eligible_for_fusion", True) is False:
            continue
        false_increase = row.get("false_warning_increase_relative")
        recall = row.get("event_recall")
        if not _finite_number(false_increase) or not _finite_number(recall):
            continue
        if float(false_increase) <= false_warning_cap_relative and float(recall) > 0.0:
            eligible.append(dict(row))
    if not eligible:
        raise ValueError(
            "no development candidate has positive development recall under the false-warning cap"
        )

    def key(row: Mapping[str, Any]) -> tuple[float, float, float, str]:
        lead = row.get("warning_lead_frames")
        latency = row.get("runtime_p95_ms")
        return (
            -float(row["event_recall"]),
            -float(lead) if _finite_number(lead) else math.inf,
            float(latency) if _finite_number(latency) else math.inf,
            str(row.get("candidate_id", "")),
        )

    return min(eligible, key=key)


def _validate_orchestrated_run_dir(run_dir: Path) -> None:
    allowed_entries = {
        "launcher_metadata.json",
        "logs",
        "monitor_presence.json",
        "run_status.json",
        "worker.lock",
        "worker.pid",
    }
    unexpected = sorted(path.name for path in run_dir.iterdir() if path.name not in allowed_entries)
    if unexpected:
        raise FileExistsError(
            f"orchestrated run has unexpected existing content: {', '.join(unexpected)}"
        )
    logs = run_dir / "logs"
    if logs.exists():
        if not logs.is_dir():
            raise FileExistsError("orchestrated run logs entry must be a directory")
        unexpected_logs = sorted(
            path.name for path in logs.iterdir() if path.name not in {"run.log", "stderr.log"}
        )
        if unexpected_logs:
            raise FileExistsError(
                "orchestrated run has unexpected existing log content: "
                + ", ".join(unexpected_logs)
            )


def run_experiment(
    *,
    source: str,
    split: str,
    run_id: str,
    artifact_root: str | Path,
    config_path: str | Path,
    manifest_path: str | Path | None = None,
    frozen_parameters_path: str | Path | None = None,
    runtime_warmup_frames: int | None = None,
    runtime_measured_frames: int | None = None,
    runtime_repeats: int | None = None,
    max_records: int | None = None,
    quick_smoke: bool = False,
    validation_summary_path: str | Path | None = None,
    allow_orchestrated_run_dir: bool = False,
) -> Path:
    split = validate_split(split)
    source = str(source).strip().lower()
    if source not in {"synthetic", "manifest"}:
        raise ValueError("source must be synthetic or manifest")
    if not run_id or any(part in run_id for part in ("/", "\\", "..")):
        raise ValueError("run_id must be a non-empty path-safe name")

    config_path = Path(config_path).resolve()
    config = _read_json(config_path)
    _validate_experiment_config(config, quick_smoke=quick_smoke)
    protocol_version = _protocol_version(config)
    confidence_model = _confidence_model(config)
    run_dir = Path(artifact_root).resolve() / run_id
    if run_dir.exists():
        if not allow_orchestrated_run_dir:
            raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
        _validate_orchestrated_run_dir(run_dir)
    if split == "val" and frozen_parameters_path is None:
        raise ValueError("val evaluation requires --frozen-parameters from a dev run")
    if protocol_version in {"v2", "v3", "v4", "v5"} and source == "manifest":
        if validation_summary_path is None:
            raise ValueError("versioned manifest stress evaluation requires --validation-summary")
        stress_prerequisite = _validate_versioned_stress_prerequisite(
            Path(validation_summary_path), expected_protocol=protocol_version
        )
    else:
        stress_prerequisite = None

    manifest_rows: list[dict[str, Any]] | None = None
    resolved_manifest_path: Path | None = None
    if source == "manifest":
        if manifest_path is None:
            raise ValueError("manifest source requires --manifest")
        resolved_manifest_path = Path(manifest_path).resolve()
        manifest_rows = _load_manifest(
            resolved_manifest_path, split=split, max_records=max_records
        )

    runtime_cfg = _runtime_config(config)
    warmup = _nonnegative_int(
        runtime_cfg["warmup_frames"] if runtime_warmup_frames is None else runtime_warmup_frames,
        "runtime_warmup_frames",
    )
    measured = _positive_int(
        runtime_cfg["measured_frames"]
        if runtime_measured_frames is None
        else runtime_measured_frames,
        "runtime_measured_frames",
    )
    repeats = _positive_int(
        runtime_cfg["repeats"] if runtime_repeats is None else runtime_repeats,
        "runtime_repeats",
    )
    canonical_runtime = (
        int(runtime_cfg["warmup_frames"]),
        int(runtime_cfg["measured_frames"]),
        int(runtime_cfg["repeats"]),
    )
    if not quick_smoke and (
        warmup < canonical_runtime[0]
        or measured < canonical_runtime[1]
        or repeats < canonical_runtime[2]
    ):
        raise ValueError(
            "runtime protocol below the frozen minimum requires explicit --quick-smoke"
        )

    if split == "val":
        assert frozen_parameters_path is not None
        parameters, frozen_bundle = _load_and_validate_frozen_bundle(
            Path(frozen_parameters_path),
            source=source,
            config_path=config_path,
        )
        if protocol_version in {"v2", "v3", "v4", "v5"} and source == "synthetic":
            _enforce_one_shot_validation(
                Path(artifact_root).resolve(), frozen_bundle, protocol_version=protocol_version
            )
        selection_evidence: list[dict[str, Any]] = []
        selection_complete = True
    else:
        frozen_bundle = None
        if source == "synthetic":
            parameters, selection_evidence = _select_on_development(config)
            selection_complete = bool(
                selection_evidence
                and selection_evidence[0].get("selection_status") == "complete"
            )
        else:
            assert manifest_rows is not None and resolved_manifest_path is not None
            parameters, selection_evidence, selection_complete = _select_on_manifest_development(
                config,
                manifest_rows,
                resolved_manifest_path,
            )

    if source == "synthetic":
        sequences = _build_synthetic_corpus(
            int(config["input"]["width_px"]),
            int(config["input"]["height_px"]),
            split=split,
            protocol_version=_protocol_version(config),
            synthetic_v2_config=config.get("synthetic_v2"),
        )
        predictions, metrics, signal_cache = _evaluate_synthetic(
            sequences, parameters, protocol_version=protocol_version
        )
        data_manifest = _synthetic_manifest(sequences, split)
        ablations = _evaluate_ablations(sequences, parameters, metrics, signal_cache)
        evidence_complete = True
    else:
        assert manifest_rows is not None and resolved_manifest_path is not None
        rows = manifest_rows
        predictions, metrics, manifest_evidence = _evaluate_manifest_rows(
            rows,
            parameters=parameters,
            manifest_path=resolved_manifest_path,
        )
        data_manifest = _manifest_metadata(resolved_manifest_path, rows, split)
        data_manifest["evaluation_evidence"] = manifest_evidence
        ablations = _evaluate_manifest_ablations(
            rows,
            parameters,
            resolved_manifest_path,
            metrics,
            manifest_evidence,
        )
        evidence_complete = metrics["coverage"]["decoded_frame_fraction"] == 1.0

    runtime = _benchmark_runtime(parameters, warmup=warmup, measured=measured, repeats=repeats)
    if source == "manifest":
        runtime["full_f1d_gate"] = _full_f1d_runtime_gate(runtime, manifest_evidence)
    if allow_orchestrated_run_dir:
        _validate_orchestrated_run_dir(run_dir)
    run_dir.mkdir(parents=True, exist_ok=allow_orchestrated_run_dir)
    (run_dir / "failure_cases").mkdir()
    taxonomy = _write_failure_taxonomy(run_dir / "failure_cases", predictions)
    source_hashes = {
        "config_sha256": _sha256_file(config_path),
        "looming_module_sha256": _sha256_file(
            ROOT / "src" / "adas_baselines" / "depth" / "looming.py"
        ),
        "evaluator_sha256": _sha256_file(Path(__file__).resolve()),
    }
    if protocol_version in {"v2", "v3", "v4", "v5"}:
        baseline_version = {
            "v2": "v1",
            "v3": "v2",
            "v4": "v3",
            "v5": "v4",
        }[protocol_version]
        source_hashes[f"{baseline_version}_baseline_config_sha256"] = config.get("lineage", {}).get(
            "baseline_config_sha256"
        )
    if source == "manifest" and resolved_manifest_path is not None:
        source_hashes["input_manifest_sha256"] = _sha256_file(resolved_manifest_path)

    _write_json(run_dir / "config.json", {
        "experiment_config": config,
        "selected_parameters": parameters,
        "selection_evidence": selection_evidence,
        "selection_split": "dev" if split == "dev" else "external_frozen_dev_evidence",
        "protocol_version": protocol_version,
        "confidence_model": confidence_model,
    })
    if protocol_version in {"v4", "v5"}:
        _write_json(
            run_dir / "hypothesis.json",
            {
                "protocol_version": protocol_version,
                "single_controlled_change": config.get("repair_hypothesis"),
                "baseline_protocol_version": f"v{int(protocol_version[1:]) - 1}",
                "validation_consumed": split == "val",
            },
        )
    dev_data_hash = (
        data_manifest.get("manifest_sha256")
        if source == "synthetic"
        else source_hashes.get("input_manifest_sha256")
    )
    dev_protocol_gate = (
        _protocol_validation_gate(metrics, runtime)
        if protocol_version in {"v3", "v4", "v5"} and source == "synthetic" and split == "dev"
        else None
    )
    frozen_output = frozen_bundle or {
        "schema": "fly_looming_frozen_parameters",
        "schema_version": 1,
        "status": (
            _v3_frozen_status(selection_complete, dev_protocol_gate, split=split)
            if protocol_version in {"v3", "v4", "v5"}
            else "complete" if selection_complete else "incomplete"
        ),
        "source": source,
        "selection_split": "dev",
        "parameters": parameters,
        "dev_data_hash": dev_data_hash,
        "config_sha256": source_hashes["config_sha256"],
        "core_sha256": source_hashes["looming_module_sha256"],
        "evaluator_sha256": source_hashes["evaluator_sha256"],
        "revision": _git_revision(),
        "quick_smoke": quick_smoke,
        "protocol_version": protocol_version,
        "confidence_model": confidence_model,
        "selected_candidate_id": (
            selection_evidence[0].get("selected_candidate_id")
            if selection_evidence else frozen_bundle.get("selected_candidate_id") if frozen_bundle else None
        ),
        "selection_variant": (
            selection_evidence[0].get("selection_variant")
            if selection_evidence
            else frozen_bundle.get("selection_variant") if frozen_bundle else None
        ),
        "selection_evidence_requirements": (
            selection_evidence[0].get("required_evidence")
            if selection_evidence
            else frozen_bundle.get("selection_evidence_requirements") if frozen_bundle else None
        ),
    }
    _write_json(run_dir / "frozen_parameters.json", frozen_output)
    _write_json(run_dir / "data_manifest.json", data_manifest)
    _write_jsonl(run_dir / "predictions.jsonl", predictions)
    if protocol_version in {"v4", "v5"}:
        _write_jsonl(run_dir / "ttc_predictions.jsonl", ())
    _write_json(run_dir / "metrics.json", metrics)
    if protocol_version in {"v4", "v5"}:
        _write_json(
            run_dir / "calibration.json",
            {
                "status": "incomplete",
                "reason": "public ground-truth TTC calibration is gated on synthetic safety",
                "registered_in_ttc_methods": False,
                "writes_ttc_seconds": False,
            },
        )
    _write_json(run_dir / "ablations.json", ablations)
    _write_json(run_dir / "runtime.json", runtime)
    if protocol_version in {"v2", "v3", "v4", "v5"}:
        diagnostic_artifact = (
            _diagnostic_distribution_artifact(predictions, metrics["score_distributions"])
            if source == "synthetic"
            else _manifest_diagnostic_distribution_artifact(predictions)
        )
        _write_json(
            run_dir / "diagnostic_distributions.json",
            diagnostic_artifact,
        )

    f0_passed = _f0_gate_passed(metrics) if source == "synthetic" else None
    f1a_status = (
        _manifest_f1a_status(metrics, data_manifest)
        if source == "manifest"
        else _synthetic_f1a_status(metrics)
    )
    protocol_gate = (
        _protocol_validation_gate(metrics, runtime)
        if protocol_version in {"v2", "v3", "v4", "v5"} and source == "synthetic" and split == "val"
        else None
    )
    if protocol_version == "v2":
        conclusion = (
            protocol_gate["conclusion"] if protocol_gate is not None else "reject"
        )
    elif protocol_version in {"v3", "v4", "v5"}:
        if split == "dev":
            conclusion = (
                "pending_validation"
                if dev_protocol_gate is not None and dev_protocol_gate["status"] == "passed"
                else "reject"
            )
        else:
            conclusion = protocol_gate["conclusion"] if protocol_gate is not None else "reject"
    elif f0_passed is False or f1a_status == "failed":
        conclusion = "reject"
    else:
        conclusion = "qualitative_only"
    stage_breakdown_complete = all(
        runtime["stage_latency_ms"][name] is not None
        for name in ("preprocess", "emd", "lplc2", "gf")
    )
    status = (
        "complete"
        if evidence_complete
        and ablations.get("all_requested_ablations_complete", False)
        and stage_breakdown_complete
        and runtime["full_f1d_gate"]["status"] == "passed"
        and taxonomy.get("complete", False)
        and not quick_smoke
        and (
            (source == "synthetic" and f0_passed is True)
            or (source == "manifest" and f1a_status in {"passed", "failed"})
        )
        else "incomplete"
    )
    summary = {
        "schema": "fly_looming_final_summary",
        "schema_version": 1,
        "protocol_version": protocol_version,
        "confidence_model": confidence_model,
        "revision": _git_revision(),
        "source_hashes": source_hashes,
        "source": source,
        "split": split,
        "parameters": parameters,
        "coverage": metrics["coverage"],
        "event_metrics": metrics.get("variants", metrics),
        "runtime": runtime,
        "score_diagnostics": metrics.get("score_distributions"),
        "failure_taxonomy": taxonomy,
        "f0_gate_passed": f0_passed,
        "phase_status": {
            "F0": "passed" if f0_passed is True else ("failed" if f0_passed is False else "not_applicable"),
            "F1A": f1a_status,
            "F1B": "incomplete",
            "F1C": "complete" if ablations.get("all_requested_ablations_complete", False) else "incomplete",
            "F1D": runtime["full_f1d_gate"]["status"],
        },
        "f1b_quantitative_ttc": {
            "status": "incomplete",
            "reason": "no timestamped metric TTC ground truth was supplied",
            "registered_in_ttc_methods": False,
            "writes_ttc_seconds": False,
        },
        "status": status,
        "conclusion": conclusion,
        "v2_validation_gate": protocol_gate if protocol_version == "v2" else None,
        "v3_dev_gate": dev_protocol_gate if protocol_version == "v3" else None,
        "v3_validation_gate": protocol_gate if protocol_version == "v3" else None,
        "v4_dev_gate": dev_protocol_gate if protocol_version == "v4" else None,
        "v4_validation_gate": protocol_gate if protocol_version == "v4" else None,
        "v5_dev_gate": dev_protocol_gate if protocol_version == "v5" else None,
        "v5_validation_gate": protocol_gate if protocol_version == "v5" else None,
        "stress_prerequisite": stress_prerequisite,
        "frozen_dev_data_hash": frozen_bundle.get("dev_data_hash") if frozen_bundle else None,
        "quick_smoke": quick_smoke,
        "limitations": _limitations(source, data_manifest, runtime, ablations),
    }
    _write_json(run_dir / "final_summary.json", summary)
    _write_protocol_comparison(
        protocol_version=protocol_version,
        config=config,
        summary=summary,
        output_dir=run_dir,
    )
    return run_dir


def _manifest_f1a_status(
    metrics: Mapping[str, Any], data_manifest: Mapping[str, Any]
) -> str:
    coverage = metrics["coverage"]
    evidence = data_manifest.get("evaluation_evidence", {})
    required = (
        coverage.get("decoded_frame_fraction") == 1.0,
        coverage.get("evaluable_event_fraction") == 1.0,
        metrics["variants"]["B0"].get("coverage") == 1.0,
        evidence.get("track_frame_count") == evidence.get("decoded_frame_count"),
    )
    if not all(required):
        return "incomplete"
    b0, b3 = metrics["variants"]["B0"], metrics["variants"]["B3"]
    if not _finite_number(b0.get("event_recall")) or not _finite_number(b3.get("event_recall")):
        return "incomplete"
    coverage_ok = _finite_number(b3.get("coverage")) and float(b3["coverage"]) > 0.0
    suppression_ok = b3.get("baseline_warning_suppression_count", 0) == 0
    recall_improved = float(b3["event_recall"]) > float(b0["event_recall"])
    b0_lead, b3_lead = b0.get("warning_lead_frames"), b3.get("warning_lead_frames")
    lead_improved = (
        _finite_number(b3_lead)
        and float(b3_lead) >= 0.0
        and (not _finite_number(b0_lead) or float(b3_lead) > float(b0_lead))
    )
    false_increase = b3.get("false_warning_increase_relative_vs_b0")
    false_ok = _finite_number(false_increase) and float(false_increase) <= 0.10
    return (
        "passed"
        if coverage_ok
        and suppression_ok
        and (recall_improved or lead_improved)
        and false_ok
        else "failed"
    )


def _synthetic_f1a_status(metrics: Mapping[str, Any]) -> str:
    b2 = metrics.get("variants", {}).get("B2", {})
    if metrics.get("coverage", {}).get("evaluable_event_fraction", 0.0) <= 0:
        return "incomplete"
    if not _finite_number(b2.get("coverage")) or float(b2["coverage"]) <= 0:
        return "incomplete"
    if not _finite_number(b2.get("event_recall")):
        return "incomplete"
    return (
        "passed"
        if float(b2["event_recall"]) > 0 and b2.get("false_warning_events", 1) == 0
        else "failed"
    )


def _protocol_validation_gate(
    metrics: Mapping[str, Any], runtime: Mapping[str, Any]
) -> dict[str, Any]:
    evidence = metrics.get("v2_gate_evidence", {})
    approaching_count = evidence.get("approaching_sequence_count")
    detected_count = evidence.get("detected_approaching_sequence_count")
    leads = [
        int(value) for value in evidence.get("warning_lead_frames", ())
        if isinstance(value, int) and not isinstance(value, bool)
    ]
    detection_rate = (
        detected_count / approaching_count
        if isinstance(approaching_count, int) and approaching_count > 0
        and isinstance(detected_count, int)
        else None
    )
    checks = {
        "approaching_detection_rate": detection_rate == 1.0,
        "zero_control_warnings": evidence.get("control_warning_count") == 0,
        "zero_post_recession_warnings": evidence.get("post_recession_warning_count") == 0,
        "post_warmup_coverage": evidence.get("post_warmup_coverage") == 1.0,
        "worst_case_lead_frames": bool(leads) and min(leads) >= 1,
        "median_lead_frames": bool(leads) and statistics.median(leads) >= 3,
        "no_b0_suppression": evidence.get("b0_suppression_count") == 0,
        "detector_runtime": runtime.get("detector_only_gate", {}).get("passed") is True,
        "detector_p95": _finite_number(runtime.get("total_latency_ms", {}).get("p95"))
        and float(runtime["total_latency_ms"]["p95"]) <= 10.0,
        "incremental_rss": _finite_number(runtime.get("process_rss_mb", {}).get("peak_incremental"))
        and float(runtime["process_rss_mb"]["peak_incremental"]) <= 100.0,
        "runtime_stability": _finite_number(runtime.get("median_drift_fraction"))
        and float(runtime["median_drift_fraction"]) <= 0.10,
        "canonical_runtime_protocol": (
            runtime.get("protocol", {}).get("warmup_frames", 0) >= 50
            and runtime.get("protocol", {}).get("measured_frames", 0) >= 1000
            and runtime.get("protocol", {}).get("repeats", 0) >= 3
        ),
    }
    passed = all(checks.values())
    return {
        "status": "passed" if passed else "failed",
        "conclusion": "qualitative_only" if passed else "reject",
        "checks": checks,
        "evidence": {
            **dict(evidence),
            "approaching_detection_rate": detection_rate,
            "worst_case_warning_lead_frames": min(leads) if leads else None,
            "median_warning_lead_frames": statistics.median(leads) if leads else None,
        },
    }


def _v2_validation_gate(
    metrics: Mapping[str, Any], runtime: Mapping[str, Any]
) -> dict[str, Any]:
    """Backward-compatible name for the unchanged V2/V3 safety gate."""
    return _protocol_validation_gate(metrics, runtime)


def _v3_frozen_status(
    selection_complete: bool,
    gate: Mapping[str, Any] | None,
    *,
    split: str,
) -> str:
    if split != "dev":
        return "complete" if selection_complete else "incomplete"
    if not selection_complete:
        return "incomplete"
    return "complete" if gate is not None and gate.get("status") == "passed" else "rejected"


def _validate_versioned_stress_prerequisite(
    path: Path, *, expected_protocol: str
) -> dict[str, Any]:
    summary = _read_json(path)
    gate_name = f"{expected_protocol}_validation_gate"
    if (
        summary.get("protocol_version") != expected_protocol
        or summary.get("split") != "val"
        or summary.get(gate_name, {}).get("status") != "passed"
        or summary.get("conclusion") != "qualitative_only"
    ):
        phase = {
            "v2": "V2-C",
            "v3": "V3-5",
        }.get(expected_protocol, f"{expected_protocol.upper()} frozen")
        raise ValueError(
            f"real-data stress evaluation requires a passed {phase} validation summary"
        )
    return {
        "status": "passed",
        "validation_summary_path": str(path.resolve()),
        "validation_summary_sha256": _sha256_file(path),
        "source_hashes": summary.get("source_hashes", {}),
    }


def _validate_v2_stress_prerequisite(path: Path) -> dict[str, Any]:
    return _validate_versioned_stress_prerequisite(path, expected_protocol="v2")


def _enforce_one_shot_validation(
    artifact_root: Path,
    frozen_bundle: Mapping[str, Any],
    *,
    protocol_version: str,
) -> None:
    if not artifact_root.exists():
        return
    dev_hash = frozen_bundle.get("dev_data_hash")
    config_hash = frozen_bundle.get("config_sha256")
    for run_dir in artifact_root.iterdir():
        summary_path = run_dir / "final_summary.json"
        if not summary_path.is_file():
            continue
        try:
            summary = _read_json(summary_path)
        except (OSError, ValueError):
            continue
        if (
            summary.get("protocol_version") == protocol_version
            and summary.get("source") == "synthetic"
            and summary.get("split") == "val"
            and summary.get("frozen_dev_data_hash") == dev_hash
            and summary.get("source_hashes", {}).get("config_sha256") == config_hash
        ):
            raise ValueError(
                f"{protocol_version.upper()} frozen validation is one-shot; matching validation evidence already exists"
            )


def _enforce_one_shot_v2_validation(
    artifact_root: Path, frozen_bundle: Mapping[str, Any]
) -> None:
    _enforce_one_shot_validation(
        artifact_root, frozen_bundle, protocol_version="v2"
    )


def _comparison_row(summary: Mapping[str, Any]) -> dict[str, Any]:
    variants = summary.get("event_metrics", {})
    preferred = variants.get("B2", variants.get("B3", {}))
    return {
        "protocol_version": summary.get("protocol_version"),
        "event_recall": preferred.get("event_recall"),
        "false_warnings": preferred.get("false_warning_events"),
        "warning_lead_frames": preferred.get("warning_lead_frames"),
        "coverage": preferred.get("coverage"),
        "latency_p95_ms": summary.get("runtime", {}).get("total_latency_ms", {}).get("p95"),
        "score_confidence_distributions": summary.get("score_diagnostics"),
        "conclusion": summary.get("conclusion"),
    }


def _write_v1_v2_comparison(
    v1_summary_path: Path, v2_summary: Mapping[str, Any], output_dir: Path
) -> dict[str, Any]:
    v1_summary = _read_json(v1_summary_path)
    payload = {
        "schema": "fly_looming_v1_v2_comparison",
        "schema_version": 1,
        "v1_source_path": str(v1_summary_path.resolve()),
        "v1_source_sha256": _sha256_file(v1_summary_path),
        "v1": _comparison_row(v1_summary),
        "v2": _comparison_row(v2_summary),
        "no_composite_score": True,
    }
    _write_json(output_dir / "v1_v2_comparison.json", payload)
    lines = [
        "# Fly-Looming V1 versus V2",
        "",
        "| Protocol | Recall | False warnings | Lead frames | Coverage | p95 ms | Conclusion |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for key in ("v1", "v2"):
        row = payload[key]
        lines.append(
            f"| {key.upper()} | {row['event_recall']} | {row['false_warnings']} | "
            f"{row['warning_lead_frames']} | {row['coverage']} | {row['latency_p95_ms']} | "
            f"{row['conclusion']} |"
        )
    (output_dir / "v1_v2_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def _write_v2_v3_comparison(
    v2_summary_path: Path, v3_summary: Mapping[str, Any], output_dir: Path
) -> dict[str, Any]:
    v2_summary = _read_json(v2_summary_path)
    payload = {
        "schema": "fly_looming_v2_v3_comparison",
        "schema_version": 1,
        "v2_source_path": str(v2_summary_path.resolve()),
        "v2_source_sha256": _sha256_file(v2_summary_path),
        "v2": _comparison_row(v2_summary),
        "v3": _comparison_row(v3_summary),
        "controlled_change": "emd_response_threshold_grid",
        "no_composite_score": True,
    }
    _write_json(output_dir / "v2_v3_comparison.json", payload)
    lines = [
        "# Fly-Looming V2 versus V3",
        "",
        "| Protocol | Recall | False warnings | Lead frames | Coverage | p95 ms | Conclusion |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for key in ("v2", "v3"):
        row = payload[key]
        lines.append(
            f"| {key.upper()} | {row['event_recall']} | {row['false_warnings']} | "
            f"{row['warning_lead_frames']} | {row['coverage']} | {row['latency_p95_ms']} | "
            f"{row['conclusion']} |"
        )
    (output_dir / "v2_v3_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def _write_v3_v4_comparison(
    v3_summary_path: Path, v4_summary: Mapping[str, Any], output_dir: Path
) -> dict[str, Any]:
    v3_summary = _read_json(v3_summary_path)
    payload = {
        "schema": "fly_looming_v3_v4_comparison",
        "schema_version": 1,
        "v3_source_path": str(v3_summary_path.resolve()),
        "v3_source_sha256": _sha256_file(v3_summary_path),
        "v3": _comparison_row(v3_summary),
        "v4": _comparison_row(v4_summary),
        "controlled_change": "global_median_shift_photometric_normalization",
        "no_composite_score": True,
    }
    _write_json(output_dir / "v3_v4_comparison.json", payload)
    lines = [
        "# Fly-Looming V3 versus V4",
        "",
        "| Protocol | Recall | False warnings | Lead frames | Coverage | p95 ms | Conclusion |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for key in ("v3", "v4"):
        row = payload[key]
        lines.append(
            f"| {key.upper()} | {row['event_recall']} | {row['false_warnings']} | "
            f"{row['warning_lead_frames']} | {row['coverage']} | {row['latency_p95_ms']} | "
            f"{row['conclusion']} |"
        )
    (output_dir / "v3_v4_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return payload


def _write_v4_v5_comparison(
    v4_summary_path: Path, v5_summary: Mapping[str, Any], output_dir: Path
) -> dict[str, Any]:
    v4_summary = _read_json(v4_summary_path)
    payload = {
        "schema": "fly_looming_v4_v5_comparison",
        "schema_version": 1,
        "v4_source_path": str(v4_summary_path.resolve()),
        "v4_source_sha256": _sha256_file(v4_summary_path),
        "v4": _comparison_row(v4_summary),
        "v5": _comparison_row(v5_summary),
        "controlled_change": "selective_global_median_shift_photometric_normalization",
        "no_composite_score": True,
    }
    _write_json(output_dir / "v4_v5_comparison.json", payload)
    lines = [
        "# Fly-Looming V4 versus V5",
        "",
        "| Protocol | Recall | False warnings | Lead frames | Coverage | p95 ms | Conclusion |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for key in ("v4", "v5"):
        row = payload[key]
        lines.append(
            f"| {key.upper()} | {row['event_recall']} | {row['false_warnings']} | "
            f"{row['warning_lead_frames']} | {row['coverage']} | {row['latency_p95_ms']} | "
            f"{row['conclusion']} |"
        )
    (output_dir / "v4_v5_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return payload


def _write_protocol_comparison(
    *,
    protocol_version: str,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
    output_dir: Path,
) -> None:
    if protocol_version not in {"v2", "v3", "v4", "v5"}:
        return
    for relative_path in config.get("lineage", {}).get("baseline_artifacts", ()):
        baseline_path = ROOT / str(relative_path)
        if not baseline_path.is_file():
            continue
        if protocol_version == "v2":
            _write_v1_v2_comparison(baseline_path, summary, output_dir)
        elif protocol_version == "v3":
            _write_v2_v3_comparison(baseline_path, summary, output_dir)
        elif protocol_version == "v4":
            _write_v3_v4_comparison(baseline_path, summary, output_dir)
        else:
            _write_v4_v5_comparison(baseline_path, summary, output_dir)
        return


def _validate_experiment_config(
    config: Mapping[str, Any], *, quick_smoke: bool = False
) -> None:
    protocol_version = _protocol_version(config)
    required = {"input", "development_grid", "fusion"}
    required |= {"runtime", "sources"} if protocol_version == "v1" else {
        "confidence_model",
        "lineage",
        "synthetic_v2",
        "validation_gates",
        "split_policy",
        "artifacts",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"experiment config missing keys: {', '.join(missing)}")
    _positive_int(config["input"].get("width_px"), "input.width_px")
    _positive_int(config["input"].get("height_px"), "input.height_px")
    expected_grid = {
        "receptive_field_radii_normalized": [0.04, 0.08, 0.12],
        "gf_decay_seconds": [0.15, 0.30, 0.60],
        "persistence_frames": [2, 3, 5],
        "warning_score_thresholds": (
            [0.50, 0.65, 0.80]
            if protocol_version == "v1"
            else [0.08, 0.12, 0.18, 0.25, 0.35]
            if protocol_version == "v2"
            else [0.001, 0.002, 0.005, 0.01, 0.02]
        ),
        "minimum_confidence_thresholds": (
            [0.50, 0.70]
            if protocol_version == "v1"
            else [0.15, 0.30, 0.50]
            if protocol_version == "v2"
            else [0.001, 0.002, 0.005, 0.01, 0.02]
        ),
    }
    if protocol_version in {"v3", "v4", "v5"}:
        expected_grid["emd_response_thresholds"] = [0.0001, 0.0002, 0.0003]
    if quick_smoke:
        for key, values in config["development_grid"].items():
            if key not in expected_grid or any(value not in expected_grid[key] for value in values):
                raise ValueError(f"quick-smoke grid contains non-frozen value for {key}")
    elif config["development_grid"] != expected_grid:
        raise ValueError("development_grid must exactly match the frozen protocol")
    expected_runtime = {
        "warmup_frames": 50,
        "measured_frames": 1000,
        "repeats": 3,
        "total_p95_ms_per_frame_max": 10.0,
        "peak_incremental_rss_mb_max": 100,
        "repeat_median_drift_max_relative": 0.10,
    }
    if _runtime_config(config) != expected_runtime:
        raise ValueError("runtime config must exactly match the frozen protocol")
    expected_artifacts = [
        "config.json",
        *(["hypothesis.json"] if protocol_version in {"v4", "v5"} else []),
        "data_manifest.json",
        "predictions.jsonl",
        *(["ttc_predictions.jsonl"] if protocol_version in {"v4", "v5"} else []),
        "metrics.json",
        *(["calibration.json"] if protocol_version in {"v4", "v5"} else []),
        "ablations.json",
        "runtime.json",
        *(
            ["diagnostic_distributions.json"]
            if protocol_version in {"v2", "v3", "v4", "v5"}
            else []
        ),
        "failure_cases/",
        "final_summary.json",
    ]
    actual_artifacts = config.get("artifacts")
    if protocol_version in {"v2", "v3", "v4", "v5"} and isinstance(actual_artifacts, Mapping):
        actual_artifacts = actual_artifacts.get("run_entries")
    if actual_artifacts != expected_artifacts:
        raise ValueError("artifact list must exactly match the frozen protocol")
    expected_safety = {
        "radial_expansion_must_exceed_translation_and_rotation": True,
        "brightness_flicker_warning_allowed": False,
        "invalid_input_output_state": "unknown",
        "stale_warning_reuse_allowed": False,
        "forward_warning_requires_ego_path": True,
        "unlicensed_source_copy_allowed": False,
    }
    if protocol_version == "v1":
        if config["gates"]["safety"] != expected_safety:
            raise ValueError("safety gates must exactly match the frozen protocol")
    else:
        if _confidence_model(config) != "residual_directional_v2":
            raise ValueError("versioned protocols must use residual_directional_v2 confidence")
        if protocol_version in {"v4", "v5"}:
            expected_photometric = {
                "id": (
                    "global_median_shift_v4"
                    if protocol_version == "v4"
                    else "selective_global_median_shift_v5"
                ),
                "static_tolerance": 1.0 / 255.0,
                "minimum_shift": 0.10,
            }
            if config.get("photometric_normalization") != expected_photometric:
                raise ValueError(
                    f"{protocol_version.upper()} photometric normalization must match the frozen protocol"
                )
        synthetic = config["synthetic_v2"]
        if synthetic.get("frames_per_sequence") != 24 or synthetic.get("fps") != 15:
            raise ValueError("versioned synthetic corpus must use 24 frames at 15 FPS")
        expansion = synthetic.get("scenario_expansion", {})
        definitions = expansion.get("case_definitions", {})
        case_order = expansion.get("case_order", [])
        if expansion.get("policy") != "per_case_indexed_cycle":
            raise ValueError("versioned scenario expansion policy is invalid")
        if set(case_order) != set(definitions):
            raise ValueError("versioned case order and definitions must match")
        scenario_count = sum(
            int(definitions[case].get("scenario_count", 0)) for case in case_order
        )
        if scenario_count != expansion.get("deterministic_sequence_count_per_split"):
            raise ValueError("versioned deterministic sequence count does not match case definitions")
        required_trajectories = {
            "receding_object": "constant_recession",
            "lateral_translation": "constant_lateral_translation",
            "camera_rotation_and_shake": "camera_rotation_and_shake",
            "global_brightness_flicker": "global_brightness_cycle",
            "approach_then_recession": "approach_then_recession",
        }
        for case, trajectory in required_trajectories.items():
            if definitions.get(case, {}).get("trajectory", {}).get("type") != trajectory:
                raise ValueError(f"versioned trajectory semantics are invalid for {case}")
        if definitions["approach_then_recession"]["trajectory"].get("reversal_frame") != 12:
            raise ValueError("versioned approach/recession reversal frame must be 12")
        dual = definitions["two_objects_approaching_different_speeds"]["trajectory"]
        if dual.get("slow_speed_ratio") != 0.5 or dual.get("fast_speed_ratio") != 1.0:
            raise ValueError("versioned dual-object speed ratio must be 2:1")
        expected_root = f"artifacts/depth/looming_{protocol_version}"
        if config.get("artifact_root") != expected_root:
            raise ValueError(f"{protocol_version.upper()} artifact_root must be {expected_root}")


def _load_frozen_parameters(path: Path) -> dict[str, Any]:
    parameters = _read_json(path)
    if isinstance(parameters.get("parameters"), dict):
        parameters = parameters["parameters"]
    if isinstance(parameters.get("selected_parameters"), dict):
        parameters = parameters["selected_parameters"]
    required = {
        "receptive_field_radius_normalized",
        "gf_decay_seconds",
        "persistence_frames",
        "warning_score_threshold",
        "minimum_confidence_threshold",
    }
    missing = sorted(required - set(parameters))
    if missing:
        raise ValueError(f"frozen parameters missing keys: {', '.join(missing)}")
    if not 0 < float(parameters["receptive_field_radius_normalized"]) <= 1:
        raise ValueError("receptive_field_radius_normalized must be in (0, 1]")
    if float(parameters["gf_decay_seconds"]) <= 0:
        raise ValueError("gf_decay_seconds must be positive")
    _positive_int(parameters["persistence_frames"], "persistence_frames")
    for key in ("warning_score_threshold", "minimum_confidence_threshold"):
        if not 0 <= float(parameters[key]) <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    result = {key: parameters[key] for key in sorted(required)}
    if "emd_response_threshold" in parameters:
        threshold = float(parameters["emd_response_threshold"])
        if threshold <= 0.0:
            raise ValueError("emd_response_threshold must be positive")
        result["emd_response_threshold"] = threshold
    if "confidence_model" in parameters:
        if parameters["confidence_model"] not in {"legacy_v1", "residual_directional_v2"}:
            raise ValueError("frozen confidence_model is invalid")
        result["confidence_model"] = parameters["confidence_model"]
    if "photometric_normalization" in parameters:
        if parameters["photometric_normalization"] not in {
            "global_median_shift_v4",
            "selective_global_median_shift_v5",
        }:
            raise ValueError("frozen photometric_normalization is invalid")
        result["photometric_normalization"] = parameters["photometric_normalization"]
        for key in (
            "photometric_static_tolerance",
            "photometric_minimum_shift",
        ):
            value = float(parameters.get(key, -1.0))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{key} must be in [0, 1]")
            result[key] = value
    return result


def _load_and_validate_frozen_bundle(
    path: Path, *, source: str, config_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    bundle = _read_json(path)
    if bundle.get("schema") != "fly_looming_frozen_parameters":
        raise ValueError("frozen parameters lack required provenance schema")
    if bundle.get("status") != "complete":
        raise ValueError("frozen parameter selection is incomplete")
    if bundle.get("source") != source or bundle.get("selection_split") != "dev":
        raise ValueError("frozen parameters do not link to the requested source/dev split")
    if bundle.get("config_sha256") != _sha256_file(config_path):
        raise ValueError("frozen parameter config hash does not match current config")
    if bundle.get("core_sha256") != _sha256_file(
        ROOT / "src" / "adas_baselines" / "depth" / "looming.py"
    ):
        raise ValueError("frozen parameter core hash does not match current implementation")
    if bundle.get("evaluator_sha256") != _sha256_file(Path(__file__).resolve()):
        raise ValueError("frozen parameter evaluator hash does not match current implementation")
    dev_hash = bundle.get("dev_data_hash")
    if not isinstance(dev_hash, str) or len(dev_hash) != 64:
        raise ValueError("frozen parameters are missing the dev data hash")
    revision = _git_revision()
    if bundle.get("revision") != revision:
        raise ValueError("frozen parameter revision does not match current revision")
    protocol_version = _protocol_version(_read_json(config_path))
    if bundle.get("protocol_version", "v1") != protocol_version:
        raise ValueError("frozen parameter protocol version does not match current config")
    if protocol_version in {"v2", "v3", "v4", "v5"}:
        expected_model = _confidence_model(_read_json(config_path))
        if bundle.get("confidence_model") != expected_model:
            raise ValueError("frozen parameter confidence model provenance is missing or mismatched")
        if not isinstance(bundle.get("selected_candidate_id"), str):
            raise ValueError("frozen parameters lack selected candidate provenance")
    parameters = _load_frozen_parameters(path)
    if protocol_version in {"v2", "v3", "v4", "v5"} and parameters.get("confidence_model") != expected_model:
        raise ValueError("frozen parameter confidence model is mismatched")
    if protocol_version in {"v3", "v4", "v5"} and "emd_response_threshold" not in parameters:
        raise ValueError("frozen versioned parameters lack the EMD response threshold")
    if protocol_version in {"v4", "v5"}:
        photometric = _read_json(config_path)["photometric_normalization"]
        expected = {
            "photometric_normalization": photometric["id"],
            "photometric_static_tolerance": float(photometric["static_tolerance"]),
            "photometric_minimum_shift": float(photometric["minimum_shift"]),
        }
        if any(parameters.get(key) != value for key, value in expected.items()):
            raise ValueError(
                f"frozen {protocol_version.upper()} photometric parameters are missing or mismatched"
            )
    return parameters, bundle


def _selection_parameter_keys(protocol_version: str) -> tuple[str, ...]:
    keys = (
        "receptive_field_radius_normalized",
        "gf_decay_seconds",
        "persistence_frames",
        "warning_score_threshold",
        "minimum_confidence_threshold",
    )
    if protocol_version in {"v2", "v3", "v4", "v5"}:
        keys += ("confidence_model",)
    if protocol_version in {"v3", "v4", "v5"}:
        keys += ("emd_response_threshold",)
    if protocol_version in {"v4", "v5"}:
        keys += (
            "photometric_normalization",
            "photometric_static_tolerance",
            "photometric_minimum_shift",
        )
    return keys


def _select_on_development(config: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    protocol_version = _protocol_version(config)
    confidence_model = _confidence_model(config)
    grid = config["development_grid"]
    keys = (
        "receptive_field_radii_normalized",
        "gf_decay_seconds",
        "persistence_frames",
        "warning_score_thresholds",
        "minimum_confidence_thresholds",
    )
    if protocol_version in {"v3", "v4", "v5"}:
        keys += ("emd_response_thresholds",)
    if any(not grid.get(key) for key in keys):
        raise ValueError("development grid dimensions must be non-empty")
    sequences = _build_synthetic_corpus(
        int(config["input"]["width_px"]),
        int(config["input"]["height_px"]),
        split="dev",
        protocol_version=protocol_version,
        synthetic_v2_config=config.get("synthetic_v2"),
    )
    evidence: list[dict[str, Any]] = []
    cache: dict[tuple[float, float, float | None], dict[str, list[dict[str, Any]]]] = {}
    emd_thresholds = grid.get("emd_response_thresholds", [None])
    for radius, decay, emd_threshold in itertools.product(
        grid["receptive_field_radii_normalized"],
        grid["gf_decay_seconds"],
        emd_thresholds,
    ):
        cache_key = (
            float(radius),
            float(decay),
            None if emd_threshold is None else float(emd_threshold),
        )
        base_parameters = {
            "receptive_field_radius_normalized": cache_key[0],
            "gf_decay_seconds": cache_key[1],
            "persistence_frames": 3,
            "warning_score_threshold": 1.0,
            "minimum_confidence_threshold": 0.0,
            "confidence_model": confidence_model,
            **(
                {
                    "photometric_normalization": config["photometric_normalization"]["id"],
                    "photometric_static_tolerance": float(
                        config["photometric_normalization"]["static_tolerance"]
                    ),
                    "photometric_minimum_shift": float(
                        config["photometric_normalization"]["minimum_shift"]
                    ),
                }
                if protocol_version in {"v4", "v5"}
                else {}
            ),
        }
        if cache_key[2] is not None:
            base_parameters["emd_response_threshold"] = cache_key[2]
        cache[cache_key] = _collect_track_signals(sequences, base_parameters)
        pair_runtime_p95 = _percentile(
            [
                float(row["runtime_ms"])
                for sequence_rows in cache[cache_key].values()
                for row in sequence_rows
            ],
            95,
        )
        for persistence, threshold, confidence in itertools.product(
            grid["persistence_frames"],
            grid["warning_score_thresholds"],
            grid["minimum_confidence_thresholds"],
        ):
            parameters = {
                "receptive_field_radius_normalized": cache_key[0],
                "gf_decay_seconds": cache_key[1],
                "persistence_frames": int(persistence),
                "warning_score_threshold": float(threshold),
                "minimum_confidence_threshold": float(confidence),
                "confidence_model": confidence_model,
                **(
                    {
                        "photometric_normalization": config["photometric_normalization"]["id"],
                        "photometric_static_tolerance": float(
                            config["photometric_normalization"]["static_tolerance"]
                        ),
                        "photometric_minimum_shift": float(
                            config["photometric_normalization"]["minimum_shift"]
                        ),
                    }
                    if protocol_version in {"v4", "v5"}
                    else {}
                ),
            }
            if cache_key[2] is not None:
                parameters["emd_response_threshold"] = cache_key[2]
            metric = _metrics_from_signal_cache(cache[cache_key], sequences, parameters)
            evidence.append({
                "candidate_id": _candidate_id(parameters),
                "protocol_version": protocol_version,
                "confidence_model": confidence_model,
                "eligible_for_fusion": int(persistence) >= 3,
                "eligibility_reason": (
                    "meets the minimum 3-of-5 fusion persistence requirement"
                    if int(persistence) >= 3
                    else "screened for research only; below the minimum 3-of-5 fusion requirement"
                ),
                **parameters,
                "event_recall": metric["event_recall"],
                "false_warning_increase_relative": metric["false_warning_increase_relative"],
                "false_warning_events": metric["false_warning_events"],
                "warning_lead_frames": metric["warning_lead_frames"],
                "runtime_p95_ms": pair_runtime_p95,
            })
    research_candidates = [
        row
        for row in evidence
        if row["eligible_for_fusion"]
        and row.get("false_warning_events") == 0
        and _finite_number(row.get("event_recall"))
        and (protocol_version == "v1" or float(row["event_recall"]) > 0.0)
    ]
    if not research_candidates:
        return _default_parameters(config), [
            {
            "selection_status": "incomplete",
            "reason": "no B1/B2 synthetic candidate satisfied the false-warning cap",
            },
            *evidence,
        ]
    selected = min(
        research_candidates,
        key=lambda row: (
            -float(row["event_recall"]),
            -float(row["warning_lead_frames"]) if _finite_number(row.get("warning_lead_frames")) else math.inf,
            float(row["runtime_p95_ms"]),
            str(row["candidate_id"]),
        ),
    )
    parameter_keys = _selection_parameter_keys(protocol_version)
    parameters = {key: selected[key] for key in parameter_keys}
    return parameters, [
        {
            "selection_status": "complete",
            "selection_variant": "B2",
            "selected_candidate_id": selected["candidate_id"],
            "required_evidence": {
                "explicit_event_labels": True,
                "explicit_track_boxes": True,
                "explicit_ego_path": True,
                "b0_required": False,
                "false_warning_cap_source": "synthetic_control_events",
            },
        },
        *evidence,
    ]


def _default_parameters(config: Mapping[str, Any]) -> dict[str, Any]:
    grid = config["development_grid"]
    persistence = 3 if 3 in grid["persistence_frames"] else int(grid["persistence_frames"][0])
    parameters = {
        "receptive_field_radius_normalized": float(grid["receptive_field_radii_normalized"][0]),
        "gf_decay_seconds": float(grid["gf_decay_seconds"][0]),
        "persistence_frames": persistence,
        "warning_score_threshold": float(grid["warning_score_thresholds"][0]),
        "minimum_confidence_threshold": float(grid["minimum_confidence_thresholds"][0]),
    }
    if _protocol_version(config) == "v2":
        parameters["confidence_model"] = _confidence_model(config)
    elif _protocol_version(config) in {"v3", "v4", "v5"}:
        parameters["confidence_model"] = _confidence_model(config)
        parameters["emd_response_threshold"] = float(grid["emd_response_thresholds"][0])
        if _protocol_version(config) in {"v4", "v5"}:
            photometric = config["photometric_normalization"]
            parameters.update(
                {
                    "photometric_normalization": photometric["id"],
                    "photometric_static_tolerance": float(
                        photometric["static_tolerance"]
                    ),
                    "photometric_minimum_shift": float(
                        photometric["minimum_shift"]
                    ),
                }
            )
    return parameters


def _select_on_manifest_development(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    manifest_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    protocol_version = _protocol_version(config)
    confidence_model = _confidence_model(config)
    has_events = any(
        isinstance(row.get("dangerous_event"), bool)
        or isinstance(row.get("collision"), bool)
        or isinstance(row.get("accident_annotation"), Mapping)
        for row in rows
    )
    has_baseline = any(_record_base_warning(row) is not None for row in rows)
    has_tracks = any(bool(_parse_tracks(row)) for row in rows)
    if not (has_events and has_baseline and has_tracks):
        return _default_parameters(config), [{
            "selection_status": "incomplete",
            "reason": "requested dev manifest lacks event labels, B0 warning evidence, or track/ego-path evidence",
            "has_event_labels": has_events,
            "has_base_warning": has_baseline,
            "has_tracks": has_tracks,
        }], False

    default_parameters = _default_parameters(config)
    _, preflight_metrics, preflight_evidence = _evaluate_manifest_rows(
        rows,
        parameters=default_parameters,
        manifest_path=manifest_path,
    )
    coverage_checks = {
        "all_media_decoded": preflight_metrics["coverage"].get(
            "decoded_frame_fraction", 0.0
        )
        == 1.0,
        "all_event_labels_present": preflight_metrics["coverage"].get(
            "evaluable_event_fraction", 0.0
        )
        == 1.0,
        "all_b0_present": preflight_metrics["variants"]["B0"].get("coverage", 0.0)
        == 1.0,
        "all_track_ego_evidence_present": preflight_evidence.get("track_frame_count", 0)
        == preflight_evidence.get("decoded_frame_count", -1),
    }
    if not all(coverage_checks.values()):
        return default_parameters, [{
            "selection_status": "incomplete",
            "reason": "manifest coverage gates failed before dev freeze",
            "coverage_checks": coverage_checks,
        }], False

    grid = config["development_grid"]
    evidence: list[dict[str, Any]] = []
    emd_thresholds = grid.get("emd_response_thresholds", [None])
    for radius, decay, persistence, threshold, confidence, emd_threshold in itertools.product(
        grid["receptive_field_radii_normalized"],
        grid["gf_decay_seconds"],
        grid["persistence_frames"],
        grid["warning_score_thresholds"],
        grid["minimum_confidence_thresholds"],
        emd_thresholds,
    ):
        if int(persistence) < 3:
            continue
        parameters = {
            "receptive_field_radius_normalized": float(radius),
            "gf_decay_seconds": float(decay),
            "persistence_frames": int(persistence),
            "warning_score_threshold": float(threshold),
            "minimum_confidence_threshold": float(confidence),
            **(
                {"confidence_model": confidence_model}
                if protocol_version in {"v2", "v3", "v4", "v5"}
                else {}
            ),
            **(
                {
                    "photometric_normalization": config["photometric_normalization"]["id"],
                    "photometric_static_tolerance": float(
                        config["photometric_normalization"]["static_tolerance"]
                    ),
                    "photometric_minimum_shift": float(
                        config["photometric_normalization"]["minimum_shift"]
                    ),
                }
                if protocol_version in {"v4", "v5"}
                else {}
            ),
        }
        if emd_threshold is not None:
            parameters["emd_response_threshold"] = float(emd_threshold)
        started = time.perf_counter_ns()
        _, metrics, manifest_evidence = _evaluate_manifest_rows(
            rows,
            parameters=parameters,
            manifest_path=manifest_path,
        )
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        b3 = metrics["variants"]["B3"]
        evidence.append({
            "candidate_id": _candidate_id(parameters),
            "protocol_version": protocol_version,
            "confidence_model": confidence_model,
            "eligible_for_fusion": True,
            **parameters,
            "event_recall": b3["event_recall"],
            "false_warning_increase_relative": b3["false_warning_increase_relative_vs_b0"],
            "false_warning_events": b3["false_warning_events"],
            "warning_lead_frames": b3["warning_lead_frames"],
            "runtime_p95_ms": elapsed_ms / max(1, manifest_evidence["decoded_frame_count"]),
        })
    try:
        selected = select_dev_candidate(evidence, false_warning_cap_relative=0.10)
    except ValueError:
        return _default_parameters(config), [
            {"selection_status": "incomplete", "reason": "no manifest candidate passed the B0-relative false-warning cap"},
            *evidence,
        ], False
    parameters = {
        key: selected[key] for key in _selection_parameter_keys(protocol_version)
    }
    return parameters, [
        {"selection_status": "complete", "selected_candidate_id": selected["candidate_id"]},
        *evidence,
    ], True


def _candidate_id(parameters: Mapping[str, Any]) -> str:
    emd = (
        f"emd{parameters['emd_response_threshold']}-"
        if "emd_response_threshold" in parameters
        else ""
    )
    return (
        f"rf{parameters['receptive_field_radius_normalized']}-"
        f"gf{parameters['gf_decay_seconds']}-"
        f"{emd}"
        f"p{parameters['persistence_frames']}-"
        f"w{parameters['warning_score_threshold']}-"
        f"c{parameters['minimum_confidence_threshold']}-"
        f"cm{parameters.get('confidence_model', 'legacy_v1')}"
    )


def _make_detector_config(
    parameters: Mapping[str, Any],
    width: int,
    height: int,
    *,
    switches: Mapping[str, bool] | None = None,
    frame_domain: bool = False,
) -> LoomingConfig:
    radius = float(parameters["receptive_field_radius_normalized"])
    active = {
        "use_multiplicative_integration": True,
        "use_population_voting": True,
        "use_gf_accumulation": True,
        "use_local_surround_normalization": True,
        "use_optical_flow_divergence": False,
    }
    if switches:
        active.update(switches)
    return LoomingConfig(
        width=width,
        height=height,
        motion_search_radius=4,
        emd_response_threshold=float(parameters.get("emd_response_threshold", 0.002)),
        receptive_field_radius_normalized=radius,
        high_score_threshold=float(parameters["warning_score_threshold"]),
        minimum_confidence=max(1e-6, float(parameters["minimum_confidence_threshold"])),
        confidence_model=str(parameters.get("confidence_model", "legacy_v1")),
        photometric_normalization=str(
            parameters.get("photometric_normalization", "disabled")
        ),
        photometric_static_tolerance=float(
            parameters.get("photometric_static_tolerance", 1.0 / 255.0)
        ),
        photometric_minimum_shift=float(
            parameters.get("photometric_minimum_shift", 0.10)
        ),
        persistence_window=5,
        persistence_required=int(parameters["persistence_frames"]),
        accumulator_decay_per_second=(
            float(parameters["gf_decay_seconds"])
            if frame_domain
            else 1.0 / float(parameters["gf_decay_seconds"])
        ),
        refractory_seconds=1.0 if frame_domain else 1.0,
        max_frame_gap_seconds=2.0 if frame_domain else 0.75,
        **active,
    )


def _score_diagnostics_dict(
    detector: LoomingDetector, track_id: str | None
) -> dict[str, Any] | None:
    if not hasattr(detector, "score_diagnostics"):
        return None
    snapshot = detector.score_diagnostics(track_id)
    if snapshot is None:
        return None
    diagnostics = asdict(snapshot)
    residual = float(diagnostics["residual_expansion"])
    diagnostics["raw_residual_expansion"] = residual
    diagnostics["normalized_gf_drive"] = float(
        diagnostics.get(
            "normalized_drive",
            residual / (residual + detector.config.emd_response_threshold)
            if residual > 0.0 else 0.0,
        )
    )
    return diagnostics


def _evaluate_synthetic(
    sequences: Sequence[SyntheticSequence],
    parameters: Mapping[str, Any],
    *,
    detector_switches: Mapping[str, bool] | None = None,
    protocol_version: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    if protocol_version is None:
        protocol_version = (
            "v3"
            if "emd_response_threshold" in parameters
            else "v2"
            if parameters.get("confidence_model") == "residual_directional_v2"
            else "v1"
        )
    predictions: list[dict[str, Any]] = []
    by_variant: dict[str, dict[str, list[bool]]] = {
        variant: defaultdict(list) for variant in VARIANTS
    }
    leads: dict[str, list[int]] = defaultdict(list)
    lead_seconds: dict[str, list[float]] = defaultdict(list)
    unknown_counts: dict[str, int] = defaultdict(int)
    signal_cache: dict[str, list[dict[str, Any]]] = {}
    event_outcome_by_sequence: dict[str, dict[str, bool]] = {}
    two_object_scores: dict[str, dict[str, list[float]]] = {}

    for sequence in sequences:
        detector = LoomingDetector(
            _make_detector_config(
                parameters,
                len(sequence.frames[0][0]),
                len(sequence.frames[0]),
                switches=detector_switches,
            )
        )
        sequence_signals: list[dict[str, Any]] = []
        positives: dict[str, list[int]] = defaultdict(list)
        previous_area: float | None = None
        previous_frame: tuple[tuple[int, ...], ...] | None = None
        for index, (frame, box, timestamp) in enumerate(
            zip(sequence.frames, sequence.boxes, sequence.timestamps, strict=True)
        ):
            global_observation = detector.update(
                frame, timestamp, in_ego_path=sequence.in_ego_path
            )
            track_rows: list[dict[str, Any]] = []
            event_target_observation: LoomingObservation | None = None
            if sequence.control_type == "camera_rotation_and_shake" or sequence.control_type == "ego_motion":
                region_observation = global_observation
                event_target_observation = global_observation
                score_diagnostics = _score_diagnostics_dict(detector, None)
                track_rows.append({
                    **asdict(region_observation),
                    "track_role": "global_center_roi",
                    "score_diagnostics": score_diagnostics,
                })
            else:
                primary_id = f"{sequence.name}:primary"
                region_observation = detector.score_region(
                    box,
                    track_id=primary_id,
                    in_ego_path=sequence.in_ego_path,
                    fresh=True,
                    association_stable=True,
                )
                event_target_observation = region_observation
                score_diagnostics = _score_diagnostics_dict(detector, primary_id)
                track_rows.append({
                    **asdict(region_observation),
                    "track_role": "primary_slow" if sequence.secondary_boxes is not None else "primary",
                    "score_diagnostics": score_diagnostics,
                })
            if sequence.secondary_boxes is not None:
                secondary_id = f"{sequence.name}:secondary"
                secondary_observation = detector.score_region(
                    sequence.secondary_boxes[index],
                    track_id=secondary_id,
                    in_ego_path=sequence.in_ego_path,
                    fresh=True,
                    association_stable=True,
                )
                event_target_observation = secondary_observation
                secondary_diagnostics = _score_diagnostics_dict(detector, secondary_id)
                track_rows.append({
                    **asdict(secondary_observation),
                    "track_role": "secondary_fast",
                    "score_diagnostics": secondary_diagnostics,
                })
                scores = two_object_scores.setdefault(
                    sequence.name, {"primary": [], "secondary": []}
                )
                scores["primary"].append(region_observation.looming_score)
                scores["secondary"].append(secondary_observation.looming_score)
                region_observation = max(
                    (region_observation, secondary_observation),
                    key=lambda item: (
                        _warning_rank(_observation_warning(item, parameters)),
                        item.looming_score,
                        item.confidence,
                    ),
                )
                score_diagnostics = _score_diagnostics_dict(
                    detector, region_observation.track_id
                )
            base_warning = None
            fusion = fuse_looming_warning(base_warning, region_observation)
            b0_warning = "unknown"
            b1_warning = _observation_warning(global_observation, parameters)
            b2_warning = _observation_warning(region_observation, parameters)
            b3_warning = fusion.fused_warning
            warnings = {"B0": b0_warning, "B1": b1_warning, "B2": b2_warning, "B3": b3_warning}
            for variant, warning in warnings.items():
                event_warning = warning
                if (
                    sequence.dangerous_event
                    and sequence.secondary_boxes is not None
                    and variant in {"B2", "B3"}
                    and event_target_observation is not None
                ):
                    event_warning = _observation_warning(
                        event_target_observation, parameters
                    )
                if event_warning in {"warning", "rapid_approach"}:
                    positives[variant].append(index)
                if warning == "unknown":
                    unknown_counts[variant] += 1

            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            area_growth = (
                None if previous_area in {None, 0.0} else max(0.0, (area - previous_area) / previous_area)
            )
            raw_difference = (
                None if previous_frame is None else _mean_absolute_frame_difference(previous_frame, frame)
            )
            divergence_proxy = (
                None
                if previous_area in {None, 0.0}
                else max(0.0, math.sqrt(area / previous_area) - 1.0)
            )
            signal = {
                "frame_index": index,
                "score": region_observation.looming_score,
                "confidence": region_observation.confidence,
                "angular_expansion_rate": region_observation.angular_expansion_rate,
                "reason": region_observation.reason,
                "bbox_area_growth": area_growth,
                "optical_flow_divergence_proxy": divergence_proxy,
                "raw_frame_difference": raw_difference,
                "score_diagnostics": score_diagnostics,
                "track_signals": [
                    {
                        "track_id": row.get("track_id"),
                        "track_role": row["track_role"],
                        "score": row["looming_score"],
                        "confidence": row["confidence"],
                        "reason": row["reason"],
                    }
                    for row in track_rows
                ],
            }
            sequence_signals.append(signal)
            predictions.extend(
                _prediction_rows(
                    sequence,
                    index,
                    timestamp,
                    global_observation,
                    region_observation,
                    warnings,
                    fusion,
                    signal,
                    track_rows,
                    protocol_version=protocol_version,
                    confidence_model=str(parameters.get("confidence_model", "legacy_v1")),
                )
            )
            previous_area = area
            previous_frame = frame

        signal_cache[sequence.name] = sequence_signals
        event_limit = (
            sequence.event_onset_frame
            if sequence.event_onset_frame is not None
            else len(sequence.frames) - 1
        )
        event_outcome_by_sequence[sequence.name] = {}
        for variant in VARIANTS:
            eligible_positives = (
                [index for index in positives[variant] if index <= event_limit]
                if sequence.dangerous_event else positives[variant]
            )
            event_positive = bool(eligible_positives)
            event_outcome_by_sequence[sequence.name][variant] = event_positive
            by_variant[variant]["dangerous" if sequence.dangerous_event else "control"].append(
                event_positive
            )
            if sequence.dangerous_event and eligible_positives:
                first = min(eligible_positives)
                leads[variant].append(event_limit - first)
                lead_seconds[variant].append(
                    sequence.timestamps[event_limit] - sequence.timestamps[first]
                )

    variants = {
        variant: _event_metrics(
            by_variant[variant],
            leads[variant],
            lead_seconds[variant],
            unknown_counts[variant],
            sum(len(sequence.frames) for sequence in sequences),
        )
        for variant in VARIANTS
    }
    controls = {
        sequence.name: {
            "dangerous_event": sequence.dangerous_event,
            "event_target_role": (
                "secondary_fast"
                if sequence.dangerous_event and sequence.secondary_boxes is not None
                else "primary" if sequence.dangerous_event else None
            ),
            "control_type": sequence.control_type,
            "synthetic_seed": sequence.synthetic_seed,
            "initial_distance_m": sequence.initial_distance_m,
            "closing_speed_mps": sequence.closing_speed_mps,
            "object_width_m": sequence.object_width_m,
            "trajectory_model": sequence.trajectory_model,
            "event_onset_frame": sequence.event_onset_frame,
            "recession_onset_frame": sequence.recession_onset_frame,
            "synthetic_ttc_label_only": bool(sequence.synthetic_ttc_seconds),
            "scenario_index": sequence.scenario_index,
            "response_class": sequence.response_class,
            "texture_id": sequence.texture_id,
            "camera_motion_id": sequence.camera_motion_id,
        }
        for sequence in sequences
    }
    metrics = {
        "source": "synthetic",
        "variants": variants,
        "coverage": {
            "sequence_count": len(sequences),
            "frame_count": sum(len(sequence.frames) for sequence in sequences),
            "evaluable_event_fraction": 1.0,
            "timestamps_verified": True,
        },
        "synthetic_cases": controls,
        "synthetic_response_summary": {
            sequence.name: {
                "dangerous_event": sequence.dangerous_event,
                "max_score": max(
                    (float(row["score"]) for row in signal_cache[sequence.name]),
                    default=0.0,
                ),
                "mean_score": statistics.fmean(
                    float(row["score"]) for row in signal_cache[sequence.name]
                ),
            }
            for sequence in sequences
        },
        "event_outcome_by_sequence": event_outcome_by_sequence,
        "two_object_differential": {
            sequence_id: {
                "slower_object_mean_score": statistics.fmean(values["primary"]),
                "faster_object_mean_score": statistics.fmean(values["secondary"]),
                "faster_exceeds_slower": statistics.fmean(values["secondary"])
                > statistics.fmean(values["primary"]),
            }
            for sequence_id, values in two_object_scores.items()
        },
        "comparison_baselines": {
            "bbox_area_growth": "reported per frame; not treated as metric TTC",
            "optical_flow_divergence_proxy": "bbox-scale divergence proxy; not dense optical flow",
            "raw_frame_difference": "mean normalized absolute luminance difference",
        },
        "comparison_baseline_metrics": _comparison_baseline_event_metrics(
            signal_cache, sequences, parameters
        ),
        "score_distributions": _score_distributions(signal_cache, sequences),
        "v2_gate_evidence": _v2_gate_evidence(
            sequences,
            predictions,
            event_outcome_by_sequence,
            leads,
            unknown_counts,
        ),
        "warning_lead_frames": variants["B3"]["warning_lead_frames"],
        "warning_lead_time_seconds": variants["B3"].get("warning_lead_time_seconds"),
    }
    return predictions, metrics, signal_cache


def _distribution(values: Iterable[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if _finite_number(value)]
    if not finite:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(finite),
        "min": min(finite),
        "mean": statistics.fmean(finite),
        "p50": _percentile(finite, 50),
        "p95": _percentile(finite, 95),
        "max": max(finite),
    }


def _score_distributions(
    signal_cache: Mapping[str, Sequence[Mapping[str, Any]]],
    sequences: Sequence[SyntheticSequence],
) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {"approaching": [], "control": []}
    by_sequence: dict[str, Any] = {}
    for sequence in sequences:
        rows = list(signal_cache.get(sequence.name, ()))
        group = "approaching" if sequence.dangerous_event else "control"
        groups[group].extend(rows)
        by_sequence[sequence.name] = {
            "class": group,
            "score": _distribution(row.get("score") for row in rows),
            "confidence": _distribution(row.get("confidence") for row in rows),
            "diagnostics": {
                name: _distribution(
                    row.get("score_diagnostics", {}).get(name)
                    for row in rows
                    if isinstance(row.get("score_diagnostics"), Mapping)
                )
                for name in (
                    "interior_expansion", "interior_contraction", "surround_expansion",
                    "surround_contraction", "residual_expansion", "population_support",
                    "directional_confidence", "gf_accumulator",
                    "normalized_drive", "raw_residual_expansion", "normalized_gf_drive",
                )
            },
        }
    return {
        group: {
            "score": _distribution(row.get("score") for row in rows),
            "confidence": _distribution(row.get("confidence") for row in rows),
        }
        for group, rows in groups.items()
    } | {"by_sequence": by_sequence}


def _diagnostic_distribution_artifact(
    predictions: Sequence[Mapping[str, Any]], distributions: Mapping[str, Any]
) -> dict[str, Any]:
    per_frame = []
    for row in predictions:
        if row.get("variant") != "B2":
            continue
        diagnostics = row.get("score_diagnostics")
        observation = row.get("observation")
        if not isinstance(diagnostics, Mapping) or not isinstance(observation, Mapping):
            continue
        per_frame.append({
            "sequence_id": row.get("sequence_id"),
            "frame_index": row.get("frame_index"),
            "response_class": "approaching" if row.get("dangerous_event") else "control",
            "interior_score": diagnostics.get("interior_expansion"),
            "surround_score": diagnostics.get("surround_expansion"),
            "looming_score": observation.get("looming_score"),
            "confidence": observation.get("confidence"),
            "diagnostics": dict(diagnostics),
        })
    return {
        "schema": "fly_looming_diagnostic_distributions",
        "schema_version": 1,
        "per_frame": per_frame,
        "per_sequence": distributions.get("by_sequence", {}),
        "response_class": {
            "approaching": distributions.get("approaching", {}),
            "control": distributions.get("control", {}),
        },
    }


def _manifest_diagnostic_distribution_artifact(
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    per_frame = []
    for row in predictions:
        if row.get("variant") != "B2":
            continue
        for observation in row.get("track_observations", ()):
            diagnostics = observation.get("score_diagnostics")
            if not isinstance(diagnostics, Mapping):
                continue
            per_frame.append({
                "sequence_id": row.get("sequence_id"),
                "frame_index": row.get("frame_index"),
                "track_id": observation.get("track_id"),
                "response_class": (
                    "approaching" if row.get("dangerous_event") is True else "control"
                ),
                "interior_score": diagnostics.get("interior_expansion"),
                "surround_score": diagnostics.get("surround_expansion"),
                "looming_score": observation.get("looming_score"),
                "confidence": observation.get("confidence"),
                "diagnostics": dict(diagnostics),
            })
    per_sequence: dict[str, Any] = {}
    for sequence_id in sorted({str(row["sequence_id"]) for row in per_frame}):
        rows = [row for row in per_frame if str(row["sequence_id"]) == sequence_id]
        per_sequence[sequence_id] = {
            "score": _distribution(row.get("looming_score") for row in rows),
            "confidence": _distribution(row.get("confidence") for row in rows),
        }
    response_class = {}
    for group in ("approaching", "control"):
        rows = [row for row in per_frame if row["response_class"] == group]
        response_class[group] = {
            "score": _distribution(row.get("looming_score") for row in rows),
            "confidence": _distribution(row.get("confidence") for row in rows),
        }
    return {
        "schema": "fly_looming_diagnostic_distributions",
        "schema_version": 1,
        "per_frame": per_frame,
        "per_sequence": per_sequence,
        "response_class": response_class,
    }


def _v2_gate_evidence(
    sequences: Sequence[SyntheticSequence],
    predictions: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, bool]],
    leads: Mapping[str, Sequence[int]],
    unknown_counts: Mapping[str, int],
) -> dict[str, Any]:
    approaching = [sequence for sequence in sequences if sequence.dangerous_event]
    controls = [sequence for sequence in sequences if not sequence.dangerous_event]
    post_recession_warning_count = sum(
        1
        for row in predictions
        for sequence in sequences
        if row.get("variant") == "B2"
        and row.get("sequence_id") == sequence.name
        and sequence.recession_onset_frame is not None
        and int(row.get("frame_index", -1)) >= sequence.recession_onset_frame
        and row.get("fused_warning") in {"warning", "rapid_approach"}
    )
    post_warmup_rows = [
        row for row in predictions
        if row.get("variant") == "B2" and int(row.get("frame_index", -1)) >= 1
    ]
    return {
        "approaching_sequence_count": len(approaching),
        "detected_approaching_sequence_count": sum(
            bool(outcomes.get(sequence.name, {}).get("B2")) for sequence in approaching
        ),
        "control_warning_count": sum(
            bool(outcomes.get(sequence.name, {}).get("B2")) for sequence in controls
        ),
        "post_recession_warning_count": post_recession_warning_count,
        "post_warmup_coverage": sum(
            row.get("fused_warning") != "unknown" for row in post_warmup_rows
        ) / max(1, len(post_warmup_rows)),
        "warning_lead_frames": list(leads.get("B2", ())),
        "b0_suppression_count": 0,
    }


def _comparison_baseline_event_metrics(
    signal_cache: Mapping[str, Sequence[Mapping[str, Any]]],
    sequences: Sequence[SyntheticSequence],
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    keys = (
        "bbox_area_growth",
        "optical_flow_divergence_proxy",
        "raw_frame_difference",
    )
    threshold = float(parameters["warning_score_threshold"])
    persistence = 3
    result: dict[str, Any] = {}
    for key in keys:
        dangerous: list[bool] = []
        controls: list[bool] = []
        leads: list[int] = []
        for sequence in sequences:
            streak = 0
            positives: list[int] = []
            for row in signal_cache[sequence.name]:
                value = row.get(key)
                high = _finite_number(value) and float(value) >= threshold
                streak = streak + 1 if high else 0
                if streak >= persistence:
                    positives.append(int(row["frame_index"]))
            event_positive = bool(positives)
            (dangerous if sequence.dangerous_event else controls).append(event_positive)
            if sequence.dangerous_event and positives:
                leads.append(len(sequence.frames) - 1 - min(positives))
        result[key] = {
            "event_recall": sum(dangerous) / len(dangerous) if dangerous else None,
            "false_warning_events": sum(controls),
            "warning_lead_frames": statistics.fmean(leads) if leads else None,
            "coverage": 1.0,
        }
    return result


def _collect_track_signals(
    sequences: Sequence[SyntheticSequence],
    parameters: Mapping[str, Any],
    *,
    detector_switches: Mapping[str, bool] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    cache: dict[str, list[dict[str, Any]]] = {}
    for sequence in sequences:
        detector = LoomingDetector(
            _make_detector_config(
                parameters,
                len(sequence.frames[0][0]),
                len(sequence.frames[0]),
                switches=detector_switches,
            )
        )
        rows = []
        for index, (frame, box, timestamp) in enumerate(
            zip(sequence.frames, sequence.boxes, sequence.timestamps, strict=True)
        ):
            started = time.perf_counter_ns()
            global_observation = detector.update(
                frame, timestamp, in_ego_path=sequence.in_ego_path
            )
            if sequence.control_type in {"camera_rotation_and_shake", "ego_motion"}:
                observations = [("global_center_roi", global_observation)]
            else:
                observations = [("primary_slow" if sequence.secondary_boxes else "primary", detector.score_region(
                    box,
                    track_id=f"{sequence.name}:primary",
                    in_ego_path=sequence.in_ego_path,
                    fresh=True,
                    association_stable=True,
                ))]
                if sequence.secondary_boxes is not None:
                    observations.append(("secondary_fast", detector.score_region(
                        sequence.secondary_boxes[index],
                        track_id=f"{sequence.name}:secondary",
                        in_ego_path=sequence.in_ego_path,
                        fresh=True,
                        association_stable=True,
                    )))
            observation = max(
                (item for _, item in observations),
                key=lambda item: (item.looming_score, item.confidence),
            )
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            rows.append({
                "frame_index": index,
                "score": observation.looming_score,
                "confidence": observation.confidence,
                "angular_expansion_rate": observation.angular_expansion_rate,
                "reason": observation.reason,
                "runtime_ms": elapsed_ms,
                "track_signals": [
                    {
                        "track_role": role,
                        "track_id": item.track_id,
                        "score": item.looming_score,
                        "confidence": item.confidence,
                        "angular_expansion_rate": item.angular_expansion_rate,
                        "reason": item.reason,
                    }
                    for role, item in observations
                ],
            })
        cache[sequence.name] = rows
    return cache


def _metrics_from_signal_cache(
    cache: Mapping[str, Sequence[Mapping[str, Any]]],
    sequences: Sequence[SyntheticSequence],
    parameters: Mapping[str, Any],
    *,
    use_direct_expansion: bool = False,
) -> dict[str, Any]:
    dangerous_results: list[bool] = []
    control_results: list[bool] = []
    leads: list[int] = []
    persistence = int(parameters["persistence_frames"])
    threshold = float(parameters["warning_score_threshold"])
    min_confidence = float(parameters["minimum_confidence_threshold"])
    for sequence in sequences:
        histories: dict[str, deque[bool]] = defaultdict(lambda: deque(maxlen=5))
        positives = []
        previous_timestamp: float | None = None
        for row, timestamp in zip(cache[sequence.name], sequence.timestamps, strict=True):
            track_signals = row.get("track_signals") or ({
                "track_role": "selected",
                "score": row["score"],
                "confidence": row["confidence"],
                "angular_expansion_rate": row.get("angular_expansion_rate"),
            },)
            frame_positive = False
            event_target_role = (
                "secondary_fast"
                if sequence.dangerous_event and sequence.secondary_boxes is not None
                else None
            )
            for track_signal in track_signals:
                score = float(track_signal["score"])
                if use_direct_expansion:
                    rate = track_signal.get("angular_expansion_rate")
                    delta = 0.0 if previous_timestamp is None else timestamp - previous_timestamp
                    score = max(0.0, float(rate) * delta) if _finite_number(rate) else 0.0
                high = score >= threshold and float(track_signal["confidence"]) >= min_confidence
                track_role = str(track_signal.get("track_role", "selected"))
                history = histories[track_role]
                history.append(high)
                if event_target_role is None or track_role == event_target_role:
                    frame_positive = frame_positive or (
                        len(history) == 5 and sum(history) >= persistence
                    )
            if frame_positive:
                positives.append(int(row["frame_index"]))
            previous_timestamp = timestamp
        event_limit = (
            sequence.event_onset_frame
            if sequence.event_onset_frame is not None
            else len(sequence.frames) - 1
        )
        eligible_positives = (
            [index for index in positives if index <= event_limit]
            if sequence.dangerous_event else positives
        )
        event_positive = bool(eligible_positives)
        (dangerous_results if sequence.dangerous_event else control_results).append(event_positive)
        if sequence.dangerous_event and eligible_positives:
            leads.append(event_limit - min(eligible_positives))
    true_positive = sum(dangerous_results)
    false_positive = sum(control_results)
    event_recall = true_positive / len(dangerous_results) if dangerous_results else None
    return {
        "event_recall": event_recall,
        "false_warning_events": false_positive,
        "false_warning_increase_relative": None,
        "warning_lead_frames": statistics.fmean(leads) if leads else None,
        "coverage": 1.0,
    }


def _observation_warning(
    observation: LoomingObservation, parameters: Mapping[str, Any]
) -> str:
    if observation.reason in UNKNOWN_REASONS or observation.angular_expansion_rate is None:
        return "unknown"
    if observation.in_ego_path is not True:
        return "unknown"
    if (
        observation.reason == "looming_persistent"
        and observation.looming_score >= float(parameters["warning_score_threshold"])
        and observation.confidence >= float(parameters["minimum_confidence_threshold"])
    ):
        return "rapid_approach"
    return "safe"


def _prediction_rows(
    sequence: SyntheticSequence,
    index: int,
    timestamp: float,
    global_observation: LoomingObservation,
    region_observation: LoomingObservation,
    warnings: Mapping[str, str],
    fusion: Any,
    signal: Mapping[str, Any],
    track_observations: Sequence[Mapping[str, Any]],
    *,
    protocol_version: str,
    confidence_model: str,
) -> list[dict[str, Any]]:
    observations = {
        "B0": None,
        "B1": global_observation,
        "B2": region_observation,
        "B3": region_observation,
    }
    rows = []
    for variant in VARIANTS:
        observation = observations[variant]
        row = {
            "source": "synthetic",
            "sequence_id": sequence.name,
            "frame_index": index,
            "timestamp_seconds": timestamp,
            "variant": variant,
            "dangerous_event": sequence.dangerous_event,
            "event_target_role": (
                "secondary_fast"
                if sequence.dangerous_event and sequence.secondary_boxes is not None
                else "primary" if sequence.dangerous_event else None
            ),
            "in_ego_path": sequence.in_ego_path,
            "base_warning": "unknown",
            "fused_warning": warnings[variant],
            "qualitative_only": variant != "B0" and warnings[variant] == "rapid_approach",
            "protocol_version": protocol_version,
            "confidence_model": confidence_model,
            "score_diagnostics": signal.get("score_diagnostics"),
            "reason_codes": list(fusion.reason_codes) if variant == "B3" else [],
            "comparison_baselines": {
                "bbox_area_growth": signal["bbox_area_growth"],
                "optical_flow_divergence_proxy": signal["optical_flow_divergence_proxy"],
                "raw_frame_difference": signal["raw_frame_difference"],
            },
        }
        if observation is not None:
            row["observation"] = asdict(observation)
        if variant in {"B2", "B3"}:
            row["track_observations"] = [dict(item) for item in track_observations]
        rows.append(row)
    return rows


def _event_metrics(
    outcomes: Mapping[str, Sequence[bool]],
    lead_frames: Sequence[int],
    lead_seconds: Sequence[float],
    unknown_count: int,
    frame_count: int,
) -> dict[str, Any]:
    dangerous = list(outcomes.get("dangerous", ()))
    controls = list(outcomes.get("control", ()))
    true_positive = sum(dangerous)
    false_positive = sum(controls)
    return {
        "dangerous_event_count": len(dangerous),
        "detected_dangerous_events": true_positive,
        "event_recall": true_positive / len(dangerous) if dangerous else None,
        "missed_danger_rate": 1.0 - true_positive / len(dangerous) if dangerous else None,
        "control_event_count": len(controls),
        "false_warning_events": false_positive,
        "false_warning_event_rate": false_positive / len(controls) if controls else None,
        "warning_lead_frames": statistics.fmean(lead_frames) if lead_frames else None,
        "warning_lead_time_seconds": statistics.fmean(lead_seconds) if lead_seconds else None,
        "unknown_frame_fraction": unknown_count / max(1, frame_count),
        "coverage": 1.0 - unknown_count / max(1, frame_count),
    }


def _evaluate_manifest_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    parameters: Mapping[str, Any],
    manifest_path: Path,
    detector_switches: Mapping[str, bool] | None = None,
    ignore_ego_path_gate: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Decode manifest media and evaluate only fields supported by explicit evidence."""
    detectors: dict[str, LoomingDetector] = {}
    sequence_positions: dict[str, int] = defaultdict(int)
    predictions: list[dict[str, Any]] = []
    decoded_frames = 0
    requested_frames = 0
    decode_failures = 0
    video_metadata_timebase = False
    verified_timebase_frames = 0
    frame_processing_samples_ms: list[float] = []
    global_samples_ms: list[float] = []
    track_samples_ms: list[float] = []
    valid_association_frames = 0

    for frame_record in _iter_manifest_frames(rows, manifest_path):
        requested_frames += 1
        row = frame_record["row"]
        sequence_id = str(
            frame_record.get("sequence_id")
            or row.get("sequence_id")
            or row.get("video_id")
            or "unknown-sequence"
        )
        frame_index = int(frame_record.get("frame_index", sequence_positions[sequence_id]))
        sequence_positions[sequence_id] += 1
        frame = frame_record.get("frame")
        verified_timestamp = frame_record.get("verified_timestamp_seconds")
        if frame_record.get("timebase_provenance") == "video_metadata":
            video_metadata_timebase = True
        if frame_record.get("timebase_provenance") in {
            "verified",
            "provided",
            "ground_truth",
            "video_metadata",
        }:
            verified_timebase_frames += 1
        processing_timestamp = (
            float(verified_timestamp)
            if _finite_number(verified_timestamp)
            else float(sequence_positions[sequence_id] - 1)
        )
        base_warning = _record_base_warning(row)
        dangerous_event = _record_dangerous_event(row, frame_record)
        common = {
            "source": "manifest",
            "dataset": row.get("dataset"),
            "sequence_id": sequence_id,
            "frame_id": str(frame_record.get("frame_id", row.get("frame_id", frame_index))),
            "frame_index": frame_index,
            "timestamp_seconds": verified_timestamp,
            "timestamp_provenance": frame_record.get("timebase_provenance", "unverified"),
            "processing_timebase": (
                "verified_seconds"
                if _finite_number(verified_timestamp)
                else "ordinal_frame_step"
            ),
            "dangerous_event": dangerous_event,
            "media_path": frame_record.get("media_path"),
            "failure_tags": row.get("failure_tags", []),
            "protocol_version": (
                "v2" if parameters.get("confidence_model") == "residual_directional_v2" else "v1"
            ),
            "confidence_model": str(parameters.get("confidence_model", "legacy_v1")),
        }

        if frame is None:
            decode_failures += 1
            for variant in VARIANTS:
                preserve_baseline = variant in {"B0", "B3"} and base_warning is not None
                predictions.append({
                    **common,
                    "variant": variant,
                    "base_warning": base_warning or "unknown",
                    "fused_warning": base_warning if preserve_baseline else "unknown",
                    "qualitative_only": False,
                    "reason_codes": [
                        "media_decode_failed",
                        "auxiliary_cue_unknown" if variant == "B3" else "evaluation_unavailable",
                        "baseline_preserved" if preserve_baseline else "fail_closed",
                    ],
                })
            continue

        decoded_frames += 1
        detector = detectors.get(sequence_id)
        if detector is None:
            if hasattr(frame, "shape"):
                height, width = int(frame.shape[0]), int(frame.shape[1])
            else:
                height, width = len(frame), len(frame[0])
            detector = LoomingDetector(
                _make_detector_config(
                    parameters,
                    min(200, width),
                    min(150, height),
                    switches=detector_switches,
                    frame_domain=not _finite_number(verified_timestamp),
                )
            )
            detectors[sequence_id] = detector

        frame_started = time.perf_counter_ns()
        global_observation = detector.update(
            frame,
            processing_timestamp,
            in_ego_path=None,
        )
        after_global = time.perf_counter_ns()
        b1_warning = "unknown"
        tracks = _parse_tracks(row)
        if ignore_ego_path_gate:
            tracks = [{**track, "in_ego_path": True} for track in tracks]
        track_observations: list[dict[str, Any]] = []
        track_decisions = []
        frame_has_valid_association = False
        for track in tracks:
            track_started = time.perf_counter_ns()
            observation = detector.score_region(
                track["bbox"],
                track_id=track["track_id"],
                in_ego_path=track["in_ego_path"],
                fresh=track["fresh"],
                association_stable=track["association_stable"],
            )
            track_ended = time.perf_counter_ns()
            if (
                track["fresh"] is True
                and track["association_stable"] is True
                and track["in_ego_path"] is True
            ):
                frame_has_valid_association = True
                track_samples_ms.append((track_ended - track_started) / 1_000_000.0)
            warning = _observation_warning(observation, parameters)
            observation_row = {**asdict(observation), "warning": warning}
            if hasattr(detector, "score_diagnostics"):
                snapshot = detector.score_diagnostics(track["track_id"])
                if snapshot is not None:
                    diagnostics = asdict(snapshot)
                    residual = float(diagnostics["residual_expansion"])
                    diagnostics["raw_residual_expansion"] = residual
                    diagnostics["normalized_gf_drive"] = float(
                        diagnostics.get(
                            "normalized_drive",
                            residual / (residual + detector.config.emd_response_threshold)
                            if residual > 0.0 else 0.0,
                        )
                    )
                    observation_row["score_diagnostics"] = diagnostics
            track_observations.append(observation_row)
            if base_warning is not None:
                track_decisions.append(fuse_looming_warning(base_warning, observation))
        if frame_has_valid_association:
            valid_association_frames += 1
        after_tracks = time.perf_counter_ns()

        b2_warning = _most_severe_warning(
            [item["warning"] for item in track_observations]
        ) if track_observations else "unknown"
        if base_warning is None:
            b3_warning = "unknown"
            b3_reason_codes = ["base_warning_unavailable"]
            b3_qualitative = False
        elif not track_decisions:
            b3_warning = base_warning
            b3_reason_codes = [
                "track_or_ego_path_evidence_unavailable",
                "auxiliary_cue_unknown",
                "baseline_preserved",
            ]
            b3_qualitative = False
        else:
            decision = max(
                track_decisions,
                key=lambda item: _warning_rank(item.fused_warning),
            )
            b3_warning = decision.fused_warning
            b3_reason_codes = list(decision.reason_codes)
            b3_qualitative = decision.qualitative_only

        rows_for_frame = {
            "B0": {
                "fused_warning": base_warning or "unknown",
                "qualitative_only": False,
                "reason_codes": [] if base_warning is not None else ["base_warning_unavailable"],
            },
            "B1": {
                "fused_warning": b1_warning,
                "qualitative_only": False,
                "reason_codes": [
                    "ungated_global_research_cue",
                    "ego_path_not_confirmed",
                    global_observation.reason,
                ],
                "observation": asdict(global_observation),
            },
            "B2": {
                "fused_warning": b2_warning,
                "qualitative_only": b2_warning == "rapid_approach",
                "reason_codes": [] if tracks else ["track_or_ego_path_evidence_unavailable"],
                "track_observations": track_observations,
            },
            "B3": {
                "fused_warning": b3_warning,
                "qualitative_only": b3_qualitative,
                "reason_codes": b3_reason_codes,
                "track_observations": track_observations,
            },
        }
        for variant, result in rows_for_frame.items():
            predictions.append({
                **common,
                "variant": variant,
                "base_warning": base_warning or "unknown",
                **result,
            })
        ended = time.perf_counter_ns()
        global_samples_ms.append((after_global - frame_started) / 1_000_000.0)
        frame_processing_samples_ms.append((ended - frame_started) / 1_000_000.0)

    metrics = _manifest_event_metrics(predictions)
    metrics["source"] = "manifest"
    metrics["coverage"] = {
        **metrics["coverage"],
        "manifest_record_count": len(rows),
        "requested_frame_count": requested_frames,
        "decoded_frame_count": decoded_frames,
        "decoded_frame_fraction": decoded_frames / requested_frames if requested_frames else 0.0,
        "timestamps_verified": requested_frames > 0
        and verified_timebase_frames == requested_frames,
    }
    if not metrics["coverage"]["timestamps_verified"]:
        metrics.pop("warning_lead_time_seconds", None)
        for variant_metrics in metrics["variants"].values():
            variant_metrics.pop("warning_lead_time_seconds", None)
    evidence = {
        "decoded_frame_count": decoded_frames,
        "requested_frame_count": requested_frames,
        "decode_failure_count": decode_failures,
        "video_metadata_timebase": video_metadata_timebase,
        "base_warning_frame_count": sum(
            row["variant"] == "B0" and row["fused_warning"] != "unknown"
            for row in predictions
        ),
        "track_frame_count": valid_association_frames,
        "valid_association_sample_count": len(track_samples_ms),
        "frame_processing_latency_p95_ms": (
            _percentile(frame_processing_samples_ms, 95)
            if frame_processing_samples_ms
            else None
        ),
        "global_latency_p95_ms": (
            _percentile(global_samples_ms, 95) if global_samples_ms else None
        ),
        "track_incremental_latency_p95_ms": (
            _percentile(track_samples_ms, 95) if track_samples_ms else None
        ),
    }
    association_complete = (
        evidence["track_frame_count"] == evidence["decoded_frame_count"]
        and evidence["decoded_frame_count"] > 0
        and evidence["valid_association_sample_count"] >= evidence["decoded_frame_count"]
        and _finite_number(evidence["track_incremental_latency_p95_ms"])
    )
    evidence["association_benchmark_status"] = (
        "complete" if association_complete else "incomplete"
    )
    return predictions, metrics, evidence


def _iter_manifest_frames(
    rows: Sequence[Mapping[str, Any]], manifest_path: Path
) -> Iterable[dict[str, Any]]:
    try:
        import cv2  # type: ignore
    except ImportError:
        cv2 = None
    for row in rows:
        if row.get("image") is not None:
            image_path = _resolve_media_path(str(row["image"]), manifest_path)
            frame = _read_image(image_path, cv2)
            timestamp = row.get("timestamp_seconds") if _row_timestamp_verified(row) else None
            yield {
                "row": row,
                "frame": frame,
                "sequence_id": row.get("sequence_id"),
                "frame_id": row.get("frame_id"),
                "frame_index": row.get("frame_index", 0),
                "verified_timestamp_seconds": timestamp,
                "timebase_provenance": row.get("timestamp_status", "unverified") if timestamp is not None else "unverified",
                "media_path": str(image_path) if image_path is not None else None,
            }
            continue
        if row.get("video") is not None:
            video_path = _resolve_media_path(str(row["video"]), manifest_path)
            capture = cv2.VideoCapture(str(video_path)) if cv2 is not None and video_path else None
            if capture is None or not capture.isOpened():
                yield {"row": row, "frame": None, "sequence_id": row.get("video_id"), "frame_index": 0}
                if capture is not None:
                    capture.release()
                continue
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            fps_valid = math.isfinite(fps) and fps > 0
            index = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    yield {
                        "row": row,
                        "frame": frame,
                        "sequence_id": row.get("video_id"),
                        "frame_id": index,
                        "frame_index": index,
                        "verified_timestamp_seconds": index / fps if fps_valid else None,
                        "timebase_provenance": "video_metadata" if fps_valid else "unverified",
                    }
                    index += 1
            finally:
                capture.release()
            continue
        yield {"row": row, "frame": None, "sequence_id": row.get("sequence_id"), "frame_index": row.get("frame_index", 0)}


def _read_image(path: Path | None, cv2_module: Any) -> Any | None:
    if path is None:
        return None
    prefer_buffer_decode = os.name == "nt" and not str(path).isascii()
    frame = None
    if cv2_module is not None and not prefer_buffer_decode:
        frame = cv2_module.imread(str(path), cv2_module.IMREAD_COLOR)
    if frame is None and cv2_module is not None and path.is_file():
        try:
            import numpy as np  # type: ignore

            frame = cv2_module.imdecode(
                np.fromfile(path, dtype=np.uint8), cv2_module.IMREAD_COLOR
            )
        except (ImportError, OSError, ValueError):
            frame = None
    if frame is not None or path.suffix.lower() != ".pgm":
        return frame
    try:
        tokens = [
            token
            for line in path.read_text(encoding="ascii").splitlines()
            if not line.lstrip().startswith("#")
            for token in line.split()
        ]
        if tokens[0] != "P2":
            return None
        width, height, maximum = map(int, tokens[1:4])
        values = [round(int(value) * 255 / maximum) for value in tokens[4:]]
        if len(values) != width * height:
            return None
        try:
            import numpy as np  # type: ignore

            gray = np.asarray(values, dtype=np.uint8).reshape(height, width)
            return np.repeat(gray[:, :, None], 3, axis=2)
        except ImportError:
            return [
                [[value, value, value] for value in values[y * width : (y + 1) * width]]
                for y in range(height)
            ]
    except (IndexError, OSError, ValueError, ZeroDivisionError):
        return None


def _resolve_media_path(value: str, manifest_path: Path) -> Path | None:
    raw = Path(value)
    if raw.is_absolute():
        return raw if raw.is_file() else None
    candidates = [manifest_path.parent / raw]
    candidates.extend(parent / raw for parent in manifest_path.parents)
    if raw.parts and raw.parts[0].lower() == "carcrash":
        without_dataset_prefix = Path(*raw.parts[1:])
        candidates.insert(0, manifest_path.parent.parent / without_dataset_prefix)
    data_root = os.environ.get("ADAS_DATA_ROOT")
    if data_root:
        candidates.insert(0, Path(data_root) / raw)
    return next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)


def _row_timestamp_verified(row: Mapping[str, Any]) -> bool:
    return _finite_number(row.get("timestamp_seconds")) and str(
        row.get("timestamp_status", "")
    ).strip().lower() in {"verified", "provided", "ground_truth"}


def _record_base_warning(row: Mapping[str, Any]) -> str | None:
    candidates = [row.get("base_warning"), row.get("ttc_warning")]
    nested = row.get("ttc")
    if isinstance(nested, Mapping):
        candidates.append(nested.get("warning"))
    for candidate in candidates:
        if candidate in {"safe", "caution", "warning"}:
            return str(candidate)
    return None


def _record_dangerous_event(
    row: Mapping[str, Any], frame_record: Mapping[str, Any]
) -> bool | None:
    value = row.get("dangerous_event")
    if isinstance(value, bool):
        return value
    collision = row.get("collision")
    if isinstance(collision, bool):
        return collision
    annotation = row.get("accident_annotation")
    if isinstance(annotation, Mapping):
        labels = annotation.get("frame_labels")
        index = int(frame_record.get("frame_index", 0))
        if isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
            return bool(labels[index]) if index < len(labels) else None
    return None


def _parse_tracks(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_tracks = row.get("tracks")
    if not isinstance(raw_tracks, Sequence) or isinstance(raw_tracks, (str, bytes)):
        return []
    parsed = []
    for index, track in enumerate(raw_tracks):
        if not isinstance(track, Mapping):
            continue
        bbox = track.get("bbox")
        if not isinstance(bbox, Sequence) or isinstance(bbox, (str, bytes)) or len(bbox) != 4:
            continue
        if not all(
            isinstance(track.get(name), bool)
            for name in ("fresh", "association_stable", "in_ego_path")
        ):
            continue
        parsed.append({
            "track_id": str(track.get("track_id", f"track-{index}")),
            "bbox": tuple(bbox),
            "fresh": track["fresh"],
            "association_stable": track["association_stable"],
            "in_ego_path": track["in_ego_path"],
        })
    return parsed


def _warning_rank(warning: str) -> int:
    return {"unknown": 0, "safe": 1, "rapid_approach": 2, "caution": 3, "warning": 4}.get(warning, 0)


def _most_severe_warning(warnings: Sequence[str]) -> str:
    return max(warnings, key=_warning_rank) if warnings else "unknown"


def _manifest_event_metrics(predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in predictions:
        grouped[str(row["sequence_id"])][str(row["variant"])].append(row)
    variant_metrics: dict[str, dict[str, Any]] = {}
    false_counts: dict[str, int] = {}
    baseline_warning_suppression_count = 0
    for variant in VARIANTS:
        dangerous_sequences = 0
        detected = 0
        false_warnings = 0
        leads: list[int] = []
        lead_seconds: list[float] = []
        evaluable_frames = 0
        total_frames = 0
        for variants in grouped.values():
            rows = sorted(variants.get(variant, ()), key=lambda item: int(item["frame_index"]))
            if not rows:
                continue
            labels = [row.get("dangerous_event") for row in rows]
            event_known = any(isinstance(value, bool) for value in labels)
            positives = [row for row in rows if row.get("fused_warning") in {"warning", "rapid_approach"}]
            evaluable_frames += sum(row.get("fused_warning") != "unknown" for row in rows)
            total_frames += len(rows)
            if not event_known:
                continue
            is_dangerous = any(value is True for value in labels)
            if is_dangerous:
                dangerous_sequences += 1
                event_start = next(int(row["frame_index"]) for row in rows if row.get("dangerous_event") is True)
                timely_positives = [
                    row for row in positives if int(row["frame_index"]) <= event_start
                ]
                if timely_positives:
                    detected += 1
                    first_warning = min(int(row["frame_index"]) for row in timely_positives)
                    leads.append(event_start - first_warning)
                    event_time = next((row.get("timestamp_seconds") for row in rows if row.get("dangerous_event") is True), None)
                    warning_time = next((row.get("timestamp_seconds") for row in timely_positives if int(row["frame_index"]) == first_warning), None)
                    if _finite_number(event_time) and _finite_number(warning_time):
                        lead_seconds.append(float(event_time) - float(warning_time))
            elif positives:
                false_warnings += 1
        false_counts[variant] = false_warnings
        variant_metrics[variant] = {
            "dangerous_event_count": dangerous_sequences,
            "detected_dangerous_events": detected,
            "event_recall": detected / dangerous_sequences if dangerous_sequences else None,
            "missed_danger_rate": 1.0 - detected / dangerous_sequences if dangerous_sequences else None,
            "false_warning_events": false_warnings,
            "warning_lead_frames": statistics.fmean(leads) if leads else None,
            "warning_lead_time_seconds": statistics.fmean(lead_seconds) if lead_seconds else None,
            "coverage": evaluable_frames / total_frames if total_frames else 0.0,
        }
    baseline_false = false_counts.get("B0", 0)
    verified_duration_seconds = 0.0
    duration_available = True
    for variants in grouped.values():
        timeline = variants.get("B0", ())
        timestamps = [row.get("timestamp_seconds") for row in timeline]
        if len(timestamps) < 2 or not all(_finite_number(value) for value in timestamps):
            duration_available = False
            break
        verified_duration_seconds += max(timestamps) - min(timestamps)
    for variant, values in variant_metrics.items():
        false_count = false_counts[variant]
        values["false_warning_increase_relative_vs_b0"] = (
            (false_count - baseline_false) / baseline_false
            if baseline_false > 0
            else (0.0 if false_count == 0 else None)
        )
        if duration_available and verified_duration_seconds > 0:
            values["false_warnings_per_minute"] = (
                false_count / (verified_duration_seconds / 60.0)
            )
    disagreement_count = 0
    disagreement_total = 0
    by_frame: dict[tuple[str, int], dict[str, str]] = defaultdict(dict)
    for row in predictions:
        by_frame[(str(row["sequence_id"]), int(row["frame_index"]))][str(row["variant"])] = str(row["fused_warning"])
    for warnings in by_frame.values():
        if warnings.get("B0") in {"caution", "warning"} and _warning_rank(
            warnings.get("B3", "unknown")
        ) < _warning_rank(warnings["B0"]):
            baseline_warning_suppression_count += 1
        if warnings.get("B0") in {"safe", "caution", "warning"} and warnings.get("B2") in {
            "safe",
            "rapid_approach",
            "warning",
        }:
            disagreement_total += 1
            disagreement_count += (
                (warnings["B0"] in {"caution", "warning"})
                != (warnings["B2"] in {"rapid_approach", "warning"})
            )
    variant_metrics["B3"][
        "baseline_warning_suppression_count"
    ] = baseline_warning_suppression_count
    event_labels = [row.get("dangerous_event") for row in predictions if row["variant"] == "B0"]
    evaluable_events = sum(isinstance(value, bool) for value in event_labels)
    return {
        "variants": variant_metrics,
        "coverage": {
            "evaluable_event_fraction": evaluable_events / len(event_labels) if event_labels else 0.0,
        },
        "warning_lead_frames": variant_metrics["B3"]["warning_lead_frames"],
        "warning_lead_time_seconds": variant_metrics["B3"].get("warning_lead_time_seconds"),
        "cue_disagreement_rate": (
            disagreement_count / disagreement_total if disagreement_total else None
        ),
    }


def _evaluate_ablations(
    sequences: Sequence[SyntheticSequence],
    parameters: Mapping[str, Any],
    metrics: Mapping[str, Any],
    signal_cache: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    switch_matrix = {
        "no_multiplicative_integration": {"use_multiplicative_integration": False},
        "no_population_voting": {"use_population_voting": False},
        "no_gf_temporal_accumulation": {"use_gf_accumulation": False},
        "no_local_surround_normalization": {"use_local_surround_normalization": False},
        "emd_replaced_by_optical_flow_divergence": {"use_optical_flow_divergence": True},
    }
    rows = [
        _run_synthetic_ablation(name, sequences, parameters, switches)
        for name, switches in switch_matrix.items()
    ]
    global_metrics = dict(metrics["variants"]["B1"])
    global_timing, track_timing = _benchmark_global_vs_track(sequences, parameters)
    rows.append({
        "name": "global_vs_per_track",
        "status": "complete",
        "event_recall": global_metrics.get("event_recall"),
        "false_warning_events": global_metrics.get("false_warning_events"),
        "warning_lead_frames": global_metrics.get("warning_lead_frames"),
        "coverage": global_metrics.get("coverage"),
        "latency_p95_ms": _percentile(
            [global_value + track_value for global_value, track_value in zip(global_timing, track_timing, strict=True)],
            95,
        ),
        "latency_detail_ms": {
            "global_p95": _percentile(global_timing, 95),
            "per_track_incremental_p95": _percentile(track_timing, 95),
        },
        "failure_cases": [],
        "comparison": {"global": global_metrics, "per_track": metrics["variants"]["B2"]},
    })
    ungated_sequences = tuple(
        sequence._replace(in_ego_path=True) for sequence in sequences
    )
    rows.append(
        _run_synthetic_ablation(
            "fusion_without_ego_path_gate", ungated_sequences, parameters, {}
        )
    )
    return {"runs": rows, "all_requested_ablations_complete": all(row["status"] == "complete" for row in rows)}


def _benchmark_global_vs_track(
    sequences: Sequence[SyntheticSequence], parameters: Mapping[str, Any]
) -> tuple[list[float], list[float]]:
    global_samples: list[float] = []
    track_samples: list[float] = []
    for sequence in sequences:
        detector = LoomingDetector(
            _make_detector_config(
                parameters, len(sequence.frames[0][0]), len(sequence.frames[0])
            )
        )
        for frame, box, timestamp in zip(
            sequence.frames, sequence.boxes, sequence.timestamps, strict=True
        ):
            started = time.perf_counter_ns()
            detector.update(frame, timestamp, in_ego_path=sequence.in_ego_path)
            after_global = time.perf_counter_ns()
            detector.score_region(
                box,
                track_id=f"{sequence.name}:timing",
                in_ego_path=sequence.in_ego_path,
                fresh=True,
                association_stable=True,
            )
            ended = time.perf_counter_ns()
            global_samples.append((after_global - started) / 1_000_000.0)
            track_samples.append((ended - after_global) / 1_000_000.0)
    return global_samples, track_samples


def _run_synthetic_ablation(
    name: str,
    sequences: Sequence[SyntheticSequence],
    parameters: Mapping[str, Any],
    switches: Mapping[str, bool],
) -> dict[str, Any]:
    _, ablation_metrics, _ = _evaluate_synthetic(
        sequences,
        parameters,
        detector_switches=switches,
    )
    timing_cache = _collect_track_signals(
        sequences,
        parameters,
        detector_switches=switches,
    )
    latency_samples = [
        float(row["runtime_ms"])
        for sequence_rows in timing_cache.values()
        for row in sequence_rows
    ]
    b3 = ablation_metrics["variants"]["B3"]
    return {
        "name": name,
        "status": "complete",
        "event_recall": b3.get("event_recall"),
        "false_warning_events": b3.get("false_warning_events"),
        "warning_lead_frames": b3.get("warning_lead_frames"),
        "coverage": b3.get("coverage"),
        "latency_p95_ms": _percentile(latency_samples, 95),
        "failure_cases": [
            sequence_id
            for sequence_id, outcomes in ablation_metrics["event_outcome_by_sequence"].items()
            if sequence_id in ablation_metrics["synthetic_cases"]
            and ablation_metrics["synthetic_cases"][sequence_id]["dangerous_event"]
            and not outcomes["B3"]
        ],
        "switches": dict(switches),
    }


def _proxy_divergence_metrics(
    sequences: Sequence[SyntheticSequence], parameters: Mapping[str, Any]
) -> dict[str, Any]:
    dangerous: list[bool] = []
    controls: list[bool] = []
    leads: list[int] = []
    threshold = float(parameters["warning_score_threshold"])
    persistence = int(parameters["persistence_frames"])
    for sequence in sequences:
        streak = 0
        positives = []
        previous_area = None
        for index, box in enumerate(sequence.boxes):
            area = (box[2] - box[0]) * (box[3] - box[1])
            divergence = 0.0 if not previous_area else max(0.0, math.sqrt(area / previous_area) - 1.0)
            streak = streak + 1 if divergence >= threshold else 0
            if streak >= persistence:
                positives.append(index)
            previous_area = area
        result = bool(positives)
        (dangerous if sequence.dangerous_event else controls).append(result)
        if sequence.dangerous_event and positives:
            leads.append(len(sequence.frames) - 1 - min(positives))
    return {
        "event_recall": sum(dangerous) / len(dangerous) if dangerous else None,
        "false_warning_events": sum(controls),
        "warning_lead_frames": statistics.fmean(leads) if leads else None,
        "coverage": 1.0,
        "latency_p95_ms": None,
    }


def _incomplete_ablations(reason: str) -> dict[str, Any]:
    return {
        "runs": [
            {
                "name": name,
                "status": "incomplete",
                "reason": reason,
                "event_recall": None,
                "false_warning_events": None,
                "warning_lead_frames": None,
                "coverage": None,
                "latency_p95_ms": None,
            }
            for name in ABLATION_NAMES
        ],
        "all_requested_ablations_complete": False,
    }


def _evaluate_manifest_ablations(
    rows: Sequence[Mapping[str, Any]],
    parameters: Mapping[str, Any],
    manifest_path: Path,
    reference_metrics: Mapping[str, Any],
    reference_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    if (
        reference_metrics["coverage"].get("evaluable_event_fraction", 0.0) == 0.0
        or reference_metrics["variants"]["B0"].get("coverage", 0.0) == 0.0
        or reference_metrics["variants"]["B2"].get("coverage", 0.0) == 0.0
    ):
        return _incomplete_ablations(
            "manifest lacks event, B0, or per-track ego-path evidence"
        )
    switch_matrix = {
        "no_multiplicative_integration": {"use_multiplicative_integration": False},
        "no_population_voting": {"use_population_voting": False},
        "no_gf_temporal_accumulation": {"use_gf_accumulation": False},
        "no_local_surround_normalization": {"use_local_surround_normalization": False},
        "emd_replaced_by_optical_flow_divergence": {"use_optical_flow_divergence": True},
    }
    results = []
    for name, switches in switch_matrix.items():
        started = time.perf_counter_ns()
        predictions, metrics, evidence = _evaluate_manifest_rows(
            rows,
            parameters=parameters,
            manifest_path=manifest_path,
            detector_switches=switches,
        )
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        results.append(
            _manifest_ablation_row(
                name,
                metrics,
                predictions,
                evidence["frame_processing_latency_p95_ms"],
                switches,
            )
        )
    global_metrics = reference_metrics["variants"]["B1"]
    results.append({
        "name": "global_vs_per_track",
        "status": "complete",
        "event_recall": global_metrics.get("event_recall"),
        "false_warning_events": global_metrics.get("false_warning_events"),
        "warning_lead_frames": global_metrics.get("warning_lead_frames"),
        "coverage": global_metrics.get("coverage"),
        "latency_p95_ms": max(
            value
            for value in (
                reference_evidence.get("global_latency_p95_ms"),
                reference_evidence.get("track_incremental_latency_p95_ms"),
            )
            if _finite_number(value)
        ),
        "failure_cases": [],
        "comparison": {
            "global": global_metrics,
            "per_track": reference_metrics["variants"]["B2"],
        },
        "reason": "global/per-track metrics share one decoded frame stream",
    })
    started = time.perf_counter_ns()
    ungated_predictions, ungated_metrics, ungated_evidence = _evaluate_manifest_rows(
        rows,
        parameters=parameters,
        manifest_path=manifest_path,
        ignore_ego_path_gate=True,
    )
    _ = (time.perf_counter_ns() - started) / 1_000_000.0
    results.append(
        _manifest_ablation_row(
            "fusion_without_ego_path_gate",
            ungated_metrics,
            ungated_predictions,
            ungated_evidence["frame_processing_latency_p95_ms"],
            {"ignore_ego_path_gate": True},
        )
    )
    return {
        "runs": results,
        "all_requested_ablations_complete": all(
            result["status"] == "complete" for result in results
        ),
    }


def _manifest_ablation_row(
    name: str,
    metrics: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    latency_ms: float | None,
    switches: Mapping[str, bool],
) -> dict[str, Any]:
    b3 = metrics["variants"]["B3"]
    failures = sorted({
        str(row["sequence_id"])
        for row in predictions
        if row["variant"] == "B3"
        and row.get("dangerous_event") is True
        and row.get("fused_warning") not in {"warning", "rapid_approach"}
    })
    return {
        "name": name,
        "status": "complete",
        "event_recall": b3.get("event_recall"),
        "false_warning_events": b3.get("false_warning_events"),
        "warning_lead_frames": b3.get("warning_lead_frames"),
        "coverage": b3.get("coverage"),
        "latency_p95_ms": latency_ms,
        "failure_cases": failures,
        "switches": dict(switches),
    }


def _benchmark_runtime(
    parameters: Mapping[str, Any], *, warmup: int, measured: int, repeats: int
) -> dict[str, Any]:
    width, height = 200, 150
    samples_by_repeat: list[list[float]] = []
    association_by_repeat: list[list[float]] = []
    fusion_by_repeat: list[list[float]] = []
    stage_by_name: dict[str, list[float]] = {
        name: [] for name in ("preprocess", "emd", "lplc2", "gf")
    }
    rss_before = _rss_mb()
    for repeat in range(repeats):
        detector = LoomingDetector(_make_detector_config(parameters, width, height))
        total_samples: list[float] = []
        association_samples: list[float] = []
        fusion_samples: list[float] = []
        total_frames = warmup + measured
        for index in range(total_frames):
            size = 8 + (index % 8)
            frame, box = _square_frame(width, height, size, center=(width // 2, height // 2))
            timestamp = index / 30.0
            start = time.perf_counter_ns()
            detector.update(frame, timestamp, in_ego_path=True)
            association_start = time.perf_counter_ns()
            observation = detector.score_region(
                box,
                track_id="runtime-track",
                in_ego_path=True,
                fresh=True,
                association_stable=True,
            )
            association_end = time.perf_counter_ns()
            fuse_looming_warning(None, observation)
            end = time.perf_counter_ns()
            if index >= warmup:
                total_samples.append((end - start) / 1_000_000.0)
                association_samples.append(0.0)
                fusion_samples.append((end - association_end) / 1_000_000.0)
                for name in stage_by_name:
                    stage_by_name[name].append(float(detector.last_stage_timings_ms[name]))
        samples_by_repeat.append(total_samples)
        association_by_repeat.append(association_samples)
        fusion_by_repeat.append(fusion_samples)
    rss_after = _rss_mb()
    peak_rss = _rss_mb(peak=True)
    repeat_medians = [_percentile(samples, 50) for samples in samples_by_repeat]
    combined = [sample for samples in samples_by_repeat for sample in samples]
    association = [sample for samples in association_by_repeat for sample in samples]
    fusion = [sample for samples in fusion_by_repeat for sample in samples]
    drift = (
        (max(repeat_medians) - min(repeat_medians)) / min(repeat_medians)
        if repeat_medians and min(repeat_medians) > 0
        else None
    )
    incremental_rss = None
    if rss_before is not None and peak_rss is not None:
        incremental_rss = max(0.0, peak_rss - rss_before)
    p95 = _percentile(combined, 95)
    gate_passed = (
        p95 <= 10.0
        and incremental_rss is not None
        and incremental_rss <= 100.0
        and drift is not None
        and drift <= 0.10
    )
    return {
        "protocol": {
            "processes": 1,
            "batch_size": 1,
            "input_resolution": [width, height],
            "warmup_frames": warmup,
            "measured_frames": measured,
            "repeats": repeats,
        },
        "stage_latency_ms": {
            **{
                name: {
                    "mean": statistics.fmean(values),
                    "p50": _percentile(values, 50),
                    "p95": _percentile(values, 95),
                }
                for name, values in stage_by_name.items()
            },
            "combined_detector_and_scoring_mean": statistics.fmean(combined),
            "association_mean": None,
            "association_status": "not_applicable",
            "fusion_mean": statistics.fmean(fusion),
            "association_note": "benchmark inputs are already associated to one stable track",
        },
        "total_latency_ms": {
            "mean": statistics.fmean(combined),
            "p50": _percentile(combined, 50),
            "p95": p95,
            "fps_from_mean": 1000.0 / statistics.fmean(combined),
            "includes_track_scoring": True,
        },
        "repeat_medians_ms": repeat_medians,
        "median_drift_fraction": drift,
        "process_rss_mb": {
            "before": rss_before,
            "after": rss_after,
            "peak": peak_rss,
            "peak_incremental": incremental_rss,
            "incremental": incremental_rss,
        },
        "detector_only_gate": {
            "p95_ms_max": 10.0,
            "incremental_rss_mb_max": 100.0,
            "median_drift_fraction_max": 0.10,
            "passed": gate_passed,
            "not_a73_evidence": True,
        },
        "full_f1d_gate": {
            "status": "incomplete",
            "reason": "ByteTrack/ego-path association work is not executed in the detector-only benchmark",
        },
    }


def _full_f1d_runtime_gate(
    runtime: Mapping[str, Any], association_evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Combine detector timing with validated forward-track scoring evidence."""
    decoded_frames = association_evidence.get("decoded_frame_count")
    track_frames = association_evidence.get("track_frame_count")
    sample_count = association_evidence.get("valid_association_sample_count")
    association_p95 = association_evidence.get("track_incremental_latency_p95_ms")
    association_valid = (
        association_evidence.get("association_benchmark_status") == "complete"
        and isinstance(decoded_frames, int)
        and decoded_frames > 0
        and track_frames == decoded_frames
        and isinstance(sample_count, int)
        and sample_count >= decoded_frames
        and _finite_number(association_p95)
    )
    base = {
        "association_p95_ms": association_p95,
        "association_frame_count": track_frames,
        "association_sample_count": sample_count,
        "decoded_frame_count": decoded_frames,
        "detector_only_gate_passed": runtime.get("detector_only_gate", {}).get("passed") is True,
        "evidence": "fresh, stable, in-ego-path manifest tracks executed score_region",
    }
    if not association_valid:
        return {
            **base,
            "status": "incomplete",
            "reason": "valid forward-track association coverage or timing evidence is incomplete",
            "combined_end_to_end_p95_ms": None,
        }

    total_latency = runtime.get("total_latency_ms", {})
    detector_p95 = total_latency.get("p95")
    scoring_already_included = total_latency.get("includes_track_scoring") is True
    combined_p95 = None
    if _finite_number(detector_p95):
        combined_p95 = float(detector_p95)
        if not scoring_already_included:
            combined_p95 += float(association_p95)

    rss = runtime.get("process_rss_mb", {}).get("peak_incremental")
    drift = runtime.get("median_drift_fraction")
    latency_ok = _finite_number(combined_p95) and float(combined_p95) <= 10.0
    rss_ok = _finite_number(rss) and float(rss) <= 100.0
    stability_ok = _finite_number(drift) and float(drift) <= 0.10
    detector_ok = base["detector_only_gate_passed"]
    return {
        **base,
        "status": "passed"
        if detector_ok and latency_ok and rss_ok and stability_ok
        else "failed",
        "combined_end_to_end_p95_ms": combined_p95,
        "association_latency_added_to_total": not scoring_already_included,
        "timing_boundary": (
            "detector total already includes one score_region and fusion call; "
            "manifest score_region p95 is evidence-only and is not double-counted"
            if scoring_already_included
            else "manifest score_region p95 is added because detector total excludes track scoring"
        ),
        "latency_gate_passed": latency_ok,
        "rss_gate_passed": rss_ok,
        "stability_gate_passed": stability_ok,
        "limits": {
            "combined_p95_ms_max": 10.0,
            "incremental_rss_mb_max": 100.0,
            "median_drift_fraction_max": 0.10,
        },
    }


def _build_synthetic_corpus(
    width: int,
    height: int,
    *,
    split: str,
    protocol_version: str = "v1",
    synthetic_v2_config: Mapping[str, Any] | None = None,
) -> tuple[SyntheticSequence, ...]:
    split = validate_split(split)
    if protocol_version in {"v2", "v3", "v4", "v5"}:
        if synthetic_v2_config is None:
            synthetic_v2_config = _read_json(
                ROOT / "configs" / "depth" / "fly_looming_v2.yaml"
            )["synthetic_v2"]
        return _build_v2_synthetic_corpus(
            width, height, split=split, specification=synthetic_v2_config
        )
    if protocol_version != "v1":
        raise ValueError("protocol_version must be v1, v2, v3, v4, or v5")
    frame_count = 7
    timestamp_offset = 0.0 if split == "dev" else 0.013
    timestamps = tuple(timestamp_offset + index / 15.0 for index in range(frame_count))
    center = (min(width - 1, width // 2 + (1 if split == "val" else 0)), height // 2)
    prefix = f"{split}:"
    sequences: list[SyntheticSequence] = []

    def expanding(name: str, shape: str = "square", textured: bool = False) -> None:
        frames, boxes = [], []
        for size in _sizes(width, height, frame_count, increasing=True):
            if shape == "circle":
                frame, box = _circle_frame(width, height, size, center=center)
            else:
                frame, box = _square_frame(width, height, size, center=center, textured=textured)
            frames.append(frame)
            boxes.append(box)
        sequences.append(SyntheticSequence(prefix + name, tuple(frames), tuple(boxes), True, True, timestamps))

    expanding("approaching_square")
    expanding("approaching_circle", shape="circle")
    expanding("textured_approach", textured=True)
    expanding("textureless_approach")

    frames, boxes = [], []
    for size in _sizes(width, height, frame_count, increasing=False):
        frame, box = _square_frame(width, height, size, center=center)
        frames.append(frame)
        boxes.append(box)
    sequences.append(SyntheticSequence(prefix + "receding_object", tuple(frames), tuple(boxes), False, True, timestamps, "receding"))

    frames, boxes = [], []
    size = max(4, min(width, height) // 5)
    for index in range(frame_count):
        x = max(size // 2, min(width - size // 2 - 1, size + index * max(1, width // 12)))
        frame, box = _square_frame(width, height, size, center=(x, center[1]))
        frames.append(frame)
        boxes.append(box)
    sequences.append(SyntheticSequence(prefix + "lateral_translation", tuple(frames), tuple(boxes), False, False, timestamps, "cross_traffic"))

    checker = _checker_frame(width, height)
    shake_frames = tuple(
        _shift_frame(
            _rotate_frame_nearest(checker, -6.0 + 12.0 * index / max(1, frame_count - 1)),
            (index % 3) - 1,
            ((index * 2) % 3) - 1,
        )
        for index in range(frame_count)
    )
    full_box = (0.0, 0.0, float(width), float(height))
    sequences.append(SyntheticSequence(prefix + "camera_rotation_and_shake", shake_frames, (full_box,) * frame_count, False, True, timestamps, "ego_motion"))

    flicker_frames = tuple(
        tuple(tuple(40 if index % 2 == 0 else 210 for _ in range(width)) for _ in range(height))
        for index in range(frame_count)
    )
    sequences.append(SyntheticSequence(prefix + "brightness_flicker", flicker_frames, (full_box,) * frame_count, False, True, timestamps, "brightness"))

    frames, boxes, secondary_boxes = [], [], []
    slow_sizes = _sizes(width, height, frame_count, increasing=True)
    for index, size in enumerate(slow_sizes):
        frame1, box1 = _square_frame(width, height, size, center=(width // 3, height // 2))
        frame2, box2 = _square_frame(width, height, min(size + index + 1, min(width, height) // 2), center=(2 * width // 3, height // 2))
        combined = tuple(tuple(max(a, b) for a, b in zip(row1, row2, strict=True)) for row1, row2 in zip(frame1, frame2, strict=True))
        frames.append(combined)
        boxes.append(box1)
        secondary_boxes.append(box2)
    sequences.append(SyntheticSequence(prefix + "two_approaching_objects", tuple(frames), tuple(boxes), True, True, timestamps, None, tuple(secondary_boxes)))
    return tuple(sequences)


def _build_v2_synthetic_corpus(
    width: int,
    height: int,
    *,
    split: str,
    specification: Mapping[str, Any],
) -> tuple[SyntheticSequence, ...]:
    """Expand the frozen per-case indexed V2 scenarios from config evidence."""
    split = validate_split(split)
    frame_count = int(specification["frames_per_sequence"])
    fps = float(specification["fps"])
    projection = specification["projection"]
    expansion = specification["scenario_expansion"]
    split_spec = specification["splits"][split]
    if frame_count != 24 or fps != 15.0:
        raise ValueError("V2 synthetic corpus must use 24 frames at 15 FPS")
    if expansion.get("policy") != "per_case_indexed_cycle":
        raise ValueError("V2 scenario expansion must use per_case_indexed_cycle")

    seed = int(split_spec["seed"])
    timestamp_offset = 0.0 if split == "dev" else 0.017
    timestamps = tuple(timestamp_offset + index / fps for index in range(frame_count))
    base_width = 2.0 * float(projection["principal_point_px"][0])
    base_height = 2.0 * float(projection["principal_point_px"][1])
    focal_px = float(projection["focal_length_px"]) * width / base_width
    principal = (
        round(float(projection["principal_point_px"][0]) * width / base_width),
        round(float(projection["principal_point_px"][1]) * height / base_height),
    )
    event_threshold_seconds = float(
        specification["event_onset"]["ttc_seconds_at_or_below"]
    )
    definitions = expansion["case_definitions"]
    sequences: list[SyntheticSequence] = []

    def cycle(name: str, scenario_index: int) -> Any:
        values = split_spec[name]
        return values[scenario_index % len(values)]

    def motion_for_role(role: str) -> Mapping[str, Any]:
        matches = [row for row in split_spec["camera_motion_sets"] if row["role"] == role]
        if len(matches) != 1:
            raise ValueError(f"expected one camera motion set for role {role}")
        return matches[0]

    def render_object(
        size: float,
        *,
        shape: str,
        center: tuple[int, int],
        texture_id: str,
        sequence_seed: int,
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[float, float, float, float]]:
        return _antialiased_shape_frame(
            width,
            height,
            size,
            center=center,
            shape=shape,
            texture_id=texture_id,
            seed=sequence_seed,
        )

    for case in expansion["case_order"]:
        definition = definitions[case]
        for scenario_index in range(int(definition["scenario_count"])):
            sequence_seed = seed + len(sequences)
            sequence_id = f"{split}:{case}:{scenario_index:02d}"
            applicable = set(definition["applicable_dimensions"])
            z0 = (
                float(cycle("initial_distance_m", scenario_index))
                if "initial_distance_m" in applicable else None
            )
            speed = (
                float(cycle("closing_speed_mps", scenario_index))
                if "closing_speed_mps" in applicable else None
            )
            object_width = (
                float(cycle("object_width_m", scenario_index))
                if "object_width_m" in applicable else None
            )
            selector = str(definition["texture_selector"])
            texture_id = (
                str(cycle("texture_ids", scenario_index))
                if selector == "split_texture_ids" else selector
            )
            camera_motion = motion_for_role(str(definition["camera_motion_role"]))
            trajectory = definition["trajectory"]
            trajectory_type = str(trajectory["type"])
            response_class = str(definition["response_class"])
            dangerous = response_class == "approaching"
            frames: list[tuple[tuple[int, ...], ...]] = []
            boxes: list[tuple[float, float, float, float]] = []
            secondary_boxes: list[tuple[float, float, float, float]] | None = None
            synthetic_ttc: list[float | None] = []
            recession_onset: int | None = None

            if trajectory_type in {"constant_approach", "constant_recession", "approach_then_recession"}:
                assert z0 is not None and speed is not None and object_width is not None
                recession_onset = (
                    int(trajectory["reversal_frame"])
                    if trajectory_type == "approach_then_recession" else None
                )
                shape = "circle" if case == "approaching_circle" else "square"
                for frame_index in range(frame_count):
                    elapsed = frame_index / fps
                    if trajectory_type == "constant_recession":
                        distance = z0 + speed * elapsed
                        ttc_value = None
                    elif recession_onset is not None and frame_index > recession_onset:
                        turning_distance = z0 - speed * (recession_onset / fps)
                        distance = turning_distance + speed * (
                            (frame_index - recession_onset) / fps
                        )
                        ttc_value = None
                    else:
                        distance = z0 - speed * elapsed
                        ttc_value = max(1.0, distance) / speed
                    distance = max(1.0, distance)
                    size = max(4.0, focal_px * object_width / distance)
                    frame, box = render_object(
                        size,
                        shape=shape,
                        center=principal,
                        texture_id=texture_id,
                        sequence_seed=sequence_seed,
                    )
                    frames.append(frame)
                    boxes.append(box)
                    synthetic_ttc.append(ttc_value)

            elif trajectory_type == "dual_constant_approach":
                assert z0 is not None and speed is not None and object_width is not None
                slow_speed = speed * float(trajectory["slow_speed_ratio"])
                fast_speed = speed * float(trajectory["fast_speed_ratio"])
                secondary_boxes = []
                for frame_index in range(frame_count):
                    elapsed = frame_index / fps
                    slow_distance = max(1.0, z0 - slow_speed * elapsed)
                    fast_distance = max(1.0, z0 - fast_speed * elapsed)
                    slow_size = max(4.0, focal_px * object_width / slow_distance)
                    fast_size = max(4.0, focal_px * object_width / fast_distance)
                    first, first_box = render_object(
                        slow_size, shape="square", center=(width // 3, principal[1]),
                        texture_id=texture_id, sequence_seed=sequence_seed,
                    )
                    second, second_box = render_object(
                        fast_size, shape="square", center=(2 * width // 3, principal[1]),
                        texture_id="__shape_uniform__", sequence_seed=sequence_seed + 1,
                    )
                    frames.append(tuple(
                        tuple(max(a, b) for a, b in zip(row_a, row_b, strict=True))
                        for row_a, row_b in zip(first, second, strict=True)
                    ))
                    boxes.append(first_box)
                    secondary_boxes.append(second_box)
                    synthetic_ttc.append(fast_distance / fast_speed)

            elif trajectory_type == "constant_lateral_translation":
                assert z0 is not None and object_width is not None
                lateral_speed = float(cycle("lateral_speed_px_per_frame", scenario_index))
                size = max(4.0, focal_px * object_width / z0)
                for frame_index in range(frame_count):
                    x = round(size + lateral_speed * frame_index)
                    x = round(max(size / 2, min(width - size / 2 - 1, x)))
                    frame, box = render_object(
                        size, shape="square", center=(x, principal[1]),
                        texture_id=texture_id, sequence_seed=sequence_seed,
                    )
                    frames.append(frame)
                    boxes.append(box)
                    synthetic_ttc.append(None)
                speed = lateral_speed

            elif trajectory_type == "camera_rotation_and_shake":
                checker = _checker_frame(width, height)
                rotation_step = float(camera_motion["rotation_degrees_per_frame"])
                shake = float(camera_motion["shake_amplitude_px"])
                for frame_index in range(frame_count):
                    dx = round(shake * ((frame_index % 3) - 1))
                    dy = round(shake * (((frame_index * 2) % 3) - 1))
                    frames.append(_shift_frame(
                        _rotate_frame_nearest(checker, rotation_step * frame_index), dx, dy
                    ))
                    boxes.append((0.0, 0.0, float(width), float(height)))
                    synthetic_ttc.append(None)

            elif trajectory_type == "global_brightness_cycle":
                multipliers = split_spec["brightness_multipliers"]
                for frame_index in range(frame_count):
                    value = max(0, min(255, round(128 * multipliers[frame_index % len(multipliers)])))
                    frames.append(tuple(tuple(value for _ in range(width)) for _ in range(height)))
                    boxes.append((0.0, 0.0, float(width), float(height)))
                    synthetic_ttc.append(None)
            else:
                raise ValueError(f"unsupported V2 trajectory type: {trajectory_type}")

            event_onset = next(
                (
                    frame_index
                    for frame_index, value in enumerate(synthetic_ttc)
                    if value is not None and value <= event_threshold_seconds
                ),
                None,
            )
            sequences.append(SyntheticSequence(
                sequence_id,
                tuple(frames),
                tuple(boxes),
                dangerous,
                True,
                timestamps,
                None if dangerous else case,
                tuple(secondary_boxes) if secondary_boxes is not None else None,
                tuple(synthetic_ttc),
                event_onset,
                recession_onset,
                sequence_seed,
                z0,
                speed,
                object_width,
                trajectory_type,
                scenario_index,
                response_class,
                texture_id,
                str(camera_motion["id"]),
            ))

    expected_count = int(expansion["deterministic_sequence_count_per_split"])
    if len(sequences) != expected_count:
        raise ValueError(
            f"V2 scenario expansion produced {len(sequences)} sequences, expected {expected_count}"
        )
    return tuple(sequences)


def _sizes(width: int, height: int, count: int, *, increasing: bool) -> list[int]:
    minimum = max(3, min(width, height) // 10)
    maximum = max(minimum + count - 1, min(width, height) // 2)
    values = [round(minimum + index * (maximum - minimum) / max(1, count - 1)) for index in range(count)]
    return values if increasing else list(reversed(values))


def _square_frame(
    width: int,
    height: int,
    size: int,
    *,
    center: tuple[int, int],
    textured: bool = False,
) -> tuple[tuple[tuple[int, ...], ...], tuple[float, float, float, float]]:
    half = max(1, size // 2)
    left, right = max(0, center[0] - half), min(width, center[0] + half + 1)
    top, bottom = max(0, center[1] - half), min(height, center[1] + half + 1)
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            if left <= x < right and top <= y < bottom:
                row.append(230 if not textured or (x + y) % 2 else 80)
            else:
                row.append(15)
        rows.append(tuple(row))
    return tuple(rows), (float(left), float(top), float(right), float(bottom))


def _noise_square_frame(
    width: int,
    height: int,
    size: int,
    *,
    center: tuple[int, int],
    seed: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[float, float, float, float]]:
    half = max(1, size // 2)
    left, right = max(0, center[0] - half), min(width, center[0] + half + 1)
    top, bottom = max(0, center[1] - half), min(height, center[1] + half + 1)
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            if left <= x < right and top <= y < bottom:
                value = 70 + ((x * 73856093) ^ (y * 19349663) ^ seed) % 161
                row.append(value)
            else:
                row.append(15)
        rows.append(tuple(row))
    return tuple(rows), (float(left), float(top), float(right), float(bottom))


def _antialiased_shape_frame(
    width: int,
    height: int,
    size: float,
    *,
    center: tuple[int, int],
    shape: str,
    texture_id: str,
    seed: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[float, float, float, float]]:
    """Sub-pixel rasterization prevents integer-size stalls in physical trajectories."""
    half = max(2.0, float(size) / 2.0)
    left = max(0, math.floor(center[0] - half - 1.0))
    right = min(width, math.ceil(center[0] + half + 1.0))
    top = max(0, math.floor(center[1] - half - 1.0))
    bottom = min(height, math.ceil(center[1] + half + 1.0))
    rows: list[tuple[int, ...]] = []
    for y in range(height):
        row: list[int] = []
        for x in range(width):
            dx, dy = abs(x - center[0]), abs(y - center[1])
            distance = math.hypot(dx, dy) if shape == "circle" else max(dx, dy)
            coverage = min(1.0, max(0.0, half + 0.5 - distance))
            background = 50 if ((x // 4) + (y // 4)) % 2 else 190
            if "noise" in texture_id:
                foreground = 70 + ((x * 73856093) ^ (y * 19349663) ^ seed) % 161
            elif texture_id.startswith("__"):
                foreground = 230
            else:
                foreground = 230 if (x + y) % 2 == 0 else 80
            row.append(round(background * (1.0 - coverage) + foreground * coverage))
        rows.append(tuple(row))
    return tuple(rows), (float(left), float(top), float(right), float(bottom))


def _circle_frame(
    width: int, height: int, radius: int, *, center: tuple[int, int]
) -> tuple[tuple[tuple[int, ...], ...], tuple[float, float, float, float]]:
    radius = max(2, radius // 2)
    rows = []
    for y in range(height):
        rows.append(tuple(230 if (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2 else 15 for x in range(width)))
    return tuple(rows), (
        float(max(0, center[0] - radius)),
        float(max(0, center[1] - radius)),
        float(min(width, center[0] + radius + 1)),
        float(min(height, center[1] + radius + 1)),
    )


def _checker_frame(width: int, height: int) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(50 if ((x // 3) + (y // 3)) % 2 else 190 for x in range(width)) for y in range(height))


def _shift_frame(
    frame: tuple[tuple[int, ...], ...], dx: int, dy: int
) -> tuple[tuple[int, ...], ...]:
    height, width = len(frame), len(frame[0])
    return tuple(tuple(frame[(y - dy) % height][(x - dx) % width] for x in range(width)) for y in range(height))


def _rotate_frame_nearest(
    frame: tuple[tuple[int, ...], ...], angle_degrees: float
) -> tuple[tuple[int, ...], ...]:
    height, width = len(frame), len(frame[0])
    center_x, center_y = (width - 1) / 2.0, (height - 1) / 2.0
    angle = math.radians(angle_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            dx, dy = x - center_x, y - center_y
            source_x = round(center_x + cosine * dx + sine * dy)
            source_y = round(center_y - sine * dx + cosine * dy)
            row.append(frame[source_y][source_x] if 0 <= source_x < width and 0 <= source_y < height else 0)
        rows.append(tuple(row))
    return tuple(rows)


def _mean_absolute_frame_difference(
    first: Sequence[Sequence[int]], second: Sequence[Sequence[int]]
) -> float:
    total = sum(abs(int(a) - int(b)) for row_a, row_b in zip(first, second, strict=True) for a, b in zip(row_a, row_b, strict=True))
    count = len(first) * len(first[0])
    return total / (255.0 * count)


def _synthetic_manifest(sequences: Sequence[SyntheticSequence], split: str) -> dict[str, Any]:
    payload = []
    for sequence in sequences:
        frame_digest = sha256()
        for frame in sequence.frames:
            for row in frame:
                frame_digest.update(bytes(row))
        box_payload = {
            "primary": sequence.boxes,
            "secondary": sequence.secondary_boxes,
        }
        event_target_role = (
            "secondary_fast"
            if sequence.dangerous_event and sequence.secondary_boxes is not None
            else "primary" if sequence.dangerous_event else None
        )
        payload.append({
            "sequence_id": sequence.name,
            "frame_count": len(sequence.frames),
            "frame_dimensions": [len(sequence.frames[0][0]), len(sequence.frames[0])],
            "frames_sha256": frame_digest.hexdigest(),
            "boxes_sha256": sha256(_canonical_json(box_payload).encode("utf-8")).hexdigest(),
            "timestamps": sequence.timestamps,
            "dangerous_event": sequence.dangerous_event,
            "event_target_role": event_target_role,
            "in_ego_path": sequence.in_ego_path,
            "control_type": sequence.control_type,
            "synthetic_ttc_seconds": sequence.synthetic_ttc_seconds,
            "event_onset_frame": sequence.event_onset_frame,
            "recession_onset_frame": sequence.recession_onset_frame,
            "synthetic_seed": sequence.synthetic_seed,
            "initial_distance_m": sequence.initial_distance_m,
            "closing_speed_mps": sequence.closing_speed_mps,
            "object_width_m": sequence.object_width_m,
            "trajectory_model": sequence.trajectory_model,
            "scenario_index": sequence.scenario_index,
            "response_class": sequence.response_class,
            "texture_id": sequence.texture_id,
            "camera_motion_id": sequence.camera_motion_id,
        })
    return {
        "source": "generated_synthetic",
        "split": split,
        "sequence_count": len(sequences),
        "frame_count": sum(len(sequence.frames) for sequence in sequences),
        "timestamps_verified": True,
        "protocol_version": (
            "v2" if any(sequence.trajectory_model for sequence in sequences) else "v1"
        ),
        "sequences": payload,
        "manifest_sha256": sha256(_canonical_json(payload).encode("utf-8")).hexdigest(),
    }


def _load_manifest(path: Path, *, split: str, max_records: int | None) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    seen = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at manifest line {line_number}") from exc
            if "split" not in row or not str(row["split"]).strip():
                raise ValueError(f"manifest line {line_number} is missing required split")
            row_split = str(row["split"]).strip().lower()
            if row_split in {"test", "sealed_test", "sealed-test"}:
                raise ValueError("sealed test split is not permitted by this evaluator")
            if row_split != split:
                raise ValueError(f"manifest line {line_number} belongs to split {row_split!r}")
            sequence_key = row.get("sequence_id", row.get("video_id", row.get("video")))
            item_key = row.get(
                "frame_id",
                row.get("frame_index", row.get("video_id", row.get("video"))),
            )
            if sequence_key is None or item_key is None:
                raise ValueError(
                    f"manifest line {line_number} lacks sequence/frame or video identity"
                )
            key = (str(sequence_key), str(item_key))
            if key in seen:
                raise ValueError(f"duplicate manifest record: {key}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("manifest contains no records")
    if max_records is not None:
        _positive_int(max_records, "max_records")
        return rows[:max_records]
    return rows


def _manifest_metadata(path: Path, rows: Sequence[Mapping[str, Any]], split: str) -> dict[str, Any]:
    return {
        "source": "external_manifest",
        "source_path": str(path),
        "source_sha256": _sha256_file(path),
        "split": split,
        "record_count": len(rows),
        "sequence_count": len({str(row.get("sequence_id")) for row in rows}),
        "timestamps_verified": _timestamps_verified(rows),
        "collision_event_labels_available": any(
            isinstance(row.get("dangerous_event"), bool)
            or isinstance(row.get("collision"), bool)
            or (
                isinstance(row.get("accident_annotation"), Mapping)
                and isinstance(row["accident_annotation"].get("frame_labels"), Sequence)
            )
            for row in rows
        ),
        "ego_path_labels_available": any(
            any(
                isinstance(track, Mapping) and isinstance(track.get("in_ego_path"), bool)
                for track in row.get("tracks", ())
            )
            for row in rows
            if isinstance(row.get("tracks"), Sequence)
        ),
        "base_warning_available": any(_record_base_warning(row) is not None for row in rows),
    }


def _timestamps_verified(rows: Sequence[Mapping[str, Any]]) -> bool:
    if not rows:
        return False
    previous_by_sequence: dict[str, float] = {}
    for row in rows:
        timestamp = row.get("timestamp_seconds")
        status = str(row.get("timestamp_status", "")).strip().lower()
        if not _finite_number(timestamp) or status not in {"verified", "provided", "ground_truth"}:
            return False
        sequence_id = str(row.get("sequence_id", row.get("video_id", "")))
        value = float(timestamp)
        if sequence_id in previous_by_sequence and value <= previous_by_sequence[sequence_id]:
            return False
        previous_by_sequence[sequence_id] = value
    return True


def _write_failure_taxonomy(path: Path, predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    path.mkdir(parents=True, exist_ok=True)
    required = (
        "ego_motion",
        "curve",
        "overtaking",
        "cross_traffic",
        "shadows",
        "glare",
        "textureless_object",
        "track_switch",
        "partial_occlusion",
    )
    rows = []
    for category in required:
        matching = [
            item
            for item in predictions
            if isinstance(item.get("failure_tags"), Sequence)
            and not isinstance(item.get("failure_tags"), (str, bytes))
            and category in item["failure_tags"]
            and _is_failure_prediction(item)
        ]
        evidence = [
            {
                "sequence_id": item.get("sequence_id"),
                "frame_id": item.get("frame_id", item.get("frame_index")),
                "variant": item.get("variant"),
                "failure_type": _failure_prediction_type(item),
                "fused_warning": item.get("fused_warning"),
                "reason_codes": item.get("reason_codes", []),
            }
            for item in matching
        ]
        entry = {
            "category": category,
            "observed_count": len(evidence),
            "status": "evidence_available" if evidence else "not_observed",
            "evidence_file": f"{category}.json",
            "image_file": None,
        }
        source_image = next(
            (
                Path(str(item.get("media_path")))
                for item in matching
                if item.get("media_path")
                and Path(str(item["media_path"])).is_file()
            ),
            None,
        )
        if source_image is not None:
            image_target = path / f"{category}{source_image.suffix.lower()}"
            shutil.copy2(source_image, image_target)
            entry["image_file"] = image_target.name
        rows.append(entry)
        _write_json(path / f"{category}.json", {"category": category, "evidence": evidence})
        (path / f"{category}.md").write_text(
            f"# {category}\n\n"
            + (
                "Machine-readable prediction references are stored in the adjacent JSON file.\n"
                if evidence
                else "No reviewed source frame was observed; this placeholder must not be treated as evidence.\n"
            ),
            encoding="utf-8",
        )
    complete = all(row["image_file"] is not None for row in rows)
    payload = {
        "required_categories": rows,
        "gallery_images_available": complete,
        "complete": complete,
    }
    _write_json(path / "taxonomy.json", payload)
    (path / "README.md").write_text(
        "# Failure cases\n\nNo image is fabricated. Add reviewed source frames here when a category is observed.\n",
        encoding="utf-8",
    )
    return payload


def _failure_prediction_type(item: Mapping[str, Any]) -> str | None:
    dangerous = item.get("dangerous_event")
    positive = item.get("fused_warning") in {"warning", "rapid_approach"}
    if dangerous is True and not positive:
        return "false_negative"
    if dangerous is False and positive:
        return "false_positive"
    return None


def _is_failure_prediction(item: Mapping[str, Any]) -> bool:
    return _failure_prediction_type(item) is not None


def _f0_gate_passed(metrics: Mapping[str, Any]) -> bool:
    cases = metrics.get("synthetic_cases", {})
    if not cases:
        return False
    b3 = metrics["variants"]["B3"]
    responses = metrics.get("synthetic_response_summary", {})
    outcomes = metrics.get("event_outcome_by_sequence", {})
    approaching = [
        float(row["max_score"])
        for row in responses.values()
        if row.get("dangerous_event") is True and _finite_number(row.get("max_score"))
    ]
    motion_controls = [
        float(row["max_score"])
        for name, row in responses.items()
        if (
            ":lateral_translation:" in str(name)
            or ":camera_rotation_and_shake:" in str(name)
            or str(name).endswith("lateral_translation")
            or str(name).endswith("camera_rotation_and_shake")
        )
        and _finite_number(row.get("max_score"))
    ]
    receding_clear = all(
        not bool(result.get("B3"))
        for name, result in outcomes.items()
        if ":receding_object:" in str(name) or str(name).endswith("receding_object")
    )
    brightness_clear = all(
        not bool(result.get("B3"))
        for name, result in outcomes.items()
        if ":global_brightness_flicker:" in str(name) or str(name).endswith("brightness_flicker")
    )
    return bool(
        approaching
        and motion_controls
        and statistics.fmean(approaching) > max(motion_controls)
        and receding_clear
        and brightness_clear
    )


def _limitations(
    source: str,
    data_manifest: Mapping[str, Any],
    runtime: Mapping[str, Any],
    ablations: Mapping[str, Any],
) -> list[str]:
    limitations = [
        "looming remains a qualitative auxiliary cue and emits no metric TTC",
        "F1B promotion evidence is absent",
        "runtime is desktop single-process evidence, not Cortex-A73 evidence",
    ]
    if source == "manifest":
        limitations.append("manifest metadata alone cannot establish collision-event outcomes")
    if not data_manifest.get("timestamps_verified", False):
        limitations.append("timebase is unverified; report lead in frames only")
    if not ablations.get("all_requested_ablations_complete", False):
        limitations.append("some ablations need lower-level core instrumentation")
    if runtime["stage_latency_ms"]["emd"] is None:
        limitations.append("EMD/LPLC2/GF stage latency is not separately instrumented")
    return limitations


def _rss_mb(*, peak: bool = False) -> float | None:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            )
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                value = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
                return value / (1024.0 * 1024.0)
        except (AttributeError, OSError):
            return None
        return None
    try:
        import resource

        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value / (1024.0 if sys.platform != "darwin" else 1024.0 * 1024.0)
    except (ImportError, OSError):
        return None


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("cannot compute percentile of empty values")
    ordered = sorted(float(value) for value in values)
    rank = (len(ordered) - 1) * percentile / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - rank) + ordered[high] * (rank - low)


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"expected JSON-compatible config: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(_canonical_json(row) + "\n")


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("synthetic", "manifest"), required=True)
    parser.add_argument("--split", choices=("dev", "val", "test"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "depth" / "fly_looming.yaml")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--frozen-parameters", type=Path)
    parser.add_argument("--validation-summary", type=Path)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--runtime-warmup-frames", type=int)
    parser.add_argument("--runtime-measured-frames", type=int)
    parser.add_argument("--runtime-repeats", type=int)
    parser.add_argument("--quick-smoke", action="store_true")
    parser.add_argument(
        "--allow-orchestrated-run-dir", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        artifact_root = args.artifact_root
        if artifact_root is None:
            selected_config = _read_json(args.config)
            artifact_root = ROOT / str(
                selected_config.get("artifact_root", "artifacts/depth/looming")
            )
        run_dir = run_experiment(
            source=args.source,
            split=args.split,
            run_id=args.run_id,
            artifact_root=artifact_root,
            config_path=args.config,
            manifest_path=args.manifest,
            frozen_parameters_path=args.frozen_parameters,
            runtime_warmup_frames=args.runtime_warmup_frames,
            runtime_measured_frames=args.runtime_measured_frames,
            runtime_repeats=args.runtime_repeats,
            max_records=args.max_records,
            quick_smoke=args.quick_smoke,
            validation_summary_path=args.validation_summary,
            allow_orchestrated_run_dir=args.allow_orchestrated_run_dir,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    _print_path_safely(run_dir)
    return 0


def _print_path_safely(path: Path, *, stream: Any = None) -> None:
    """Print artifact paths without failing on legacy Windows console encodings."""
    target = sys.stdout if stream is None else stream
    value = str(path)
    try:
        target.write(value + "\n")
    except UnicodeEncodeError:
        encoding = getattr(target, "encoding", None) or "ascii"
        escaped = value.encode(encoding, errors="backslashreplace").decode(encoding)
        target.write(escaped + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
