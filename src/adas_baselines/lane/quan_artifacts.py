"""Normalize Quân's UFLD and LaneATT evidence for lane-baseline comparison."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


_SCENARIOS = (
    "normal",
    "crowd",
    "highlight",
    "shadow",
    "no_line",
    "arrow",
    "curve",
    "crossroad",
    "night",
)


@dataclass(frozen=True, slots=True)
class QuanNotebookRoots:
    project_root: Path
    data_root: Path
    artifact_root: Path


def _required_env_path(name: str) -> Path:
    raw = os.environ.get(name)
    if not raw:
        raise EnvironmentError(f"Set {name} to an explicit portable path before running this notebook.")
    return Path(raw).expanduser().resolve()


def resolve_quan_notebook_roots() -> QuanNotebookRoots:
    """Resolve all notebook roots exclusively from the documented environment."""

    return QuanNotebookRoots(
        project_root=_required_env_path("ADAS_PROJECT_ROOT"),
        data_root=_required_env_path("ADAS_DATA_ROOT"),
        artifact_root=_required_env_path("ADAS_QUAN_ARTIFACT_ROOT"),
    )


def quan_summary_path(artifact_root: str | Path, model: str, run_id: str) -> Path:
    return Path(artifact_root).expanduser().resolve() / "lane" / model.lower() / run_id / "final_summary.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _first_existing(candidates: Sequence[Path]) -> Path | None:
    return next((path for path in candidates if path.is_file()), None)


def _source_run_root(artifact_root: Path, run_id: str) -> Path:
    direct = artifact_root / "experiments" / run_id
    return direct if direct.exists() else artifact_root / run_id


def _normalize_metric_record(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    item = raw or {}
    return {
        "precision": item.get("precision"),
        "recall": item.get("recall"),
        "f1": item.get("f1", item.get("f_measure")),
        "true_positives": item.get("tp", item.get("true_positives")),
        "false_positives": item.get("fp", item.get("false_positives")),
        "false_negatives": item.get("fn", item.get("false_negatives")),
    }


def _normalize_evaluator(
    raw: Mapping[str, Any] | None,
    *,
    raw_path: Path | None = None,
    evaluator_sha256: str | None = None,
) -> dict[str, Any]:
    if not raw:
        return {}
    official = raw.get("official_culane", raw)
    overall = official.get("overall", official.get("aggregate"))
    scenarios = official.get("scenarios") or {}
    normalized_scenarios = {
        name: _normalize_metric_record(scenarios.get(name))
        for name in _SCENARIOS
        if name in scenarios
    }
    if "crossroad" in normalized_scenarios:
        crossroad_fp = normalized_scenarios["crossroad"].get("false_positives")
        normalized_scenarios["crossroad"] = {
            "precision": None,
            "recall": None,
            "f1": None,
            "true_positives": None,
            "false_positives": crossroad_fp,
            "false_negatives": None,
        }
    return {
        "name": "official CULane evaluator",
        "official": True,
        "revision": f"sha256:{evaluator_sha256}" if evaluator_sha256 else None,
        "raw_output": str(raw_path) if raw_path else None,
        "raw_output_sha256": _sha256(raw_path) if raw_path and raw_path.is_file() else None,
        "lane_width_px": 30,
        "iou_threshold": 0.5,
        "overall": _normalize_metric_record(overall),
        "scenarios": normalized_scenarios,
    }


def _normalize_runtime(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {}
    total = raw.get("total_latency_ms", raw.get("total_ms")) or {}
    return {
        "batch_size": raw.get("batch_size"),
        "warmup_iterations": raw.get("warmup_iterations", raw.get("warmup_runs")),
        "benchmark_iterations": raw.get(
            "benchmark_iterations", raw.get("measured_iterations", raw.get("frames"))
        ),
        "disk_io_included": raw.get("disk_io_included"),
        "isolated_process": raw.get("isolated_process"),
        "gpu": raw.get("gpu"),
        "fps": raw.get("fps"),
        "total_latency_ms": {
            "mean": total.get("mean"),
            "p50": total.get("p50", total.get("median")),
            "p95": total.get("p95"),
        },
        "preprocess_ms": raw.get("preprocess_ms"),
        "inference_ms": raw.get("inference_ms"),
        "postprocess_ms": raw.get("postprocess_ms"),
        "peak_vram_mb": raw.get("peak_vram_mb", raw.get("peak_vram_allocated_mb")),
        "process_peak_rss_mb": raw.get("process_peak_rss_mb"),
        "input_resolution": raw.get("input_resolution"),
        "parameter_count": raw.get("parameter_count"),
        "repeat_count": raw.get("repeat_count"),
        "repeat_median_relative_delta": raw.get("repeat_median_relative_delta"),
        "stability_warning": raw.get("stability_warning"),
        "benchmark_scope": raw.get("benchmark_scope"),
    }


def _laneatt_source(run_root: Path) -> tuple[dict[str, Any] | None, Path | None]:
    path = _first_existing(
        (
            run_root / "finalization" / "laneatt_final_summary.json",
            run_root / "finalization" / "official_culane" / "official_culane_summary.json",
        )
    )
    return (_read_json(path), path) if path else (None, None)


def _ufld_source(run_root: Path) -> tuple[dict[str, Any] | None, Path | None]:
    summaries = sorted(run_root.glob("evaluations/*/summary.json"))
    path = summaries[-1] if summaries else None
    return (_read_json(path), path) if path else (None, None)


def _standardized_test_source(run_root: Path) -> tuple[dict[str, Any] | None, Path | None]:
    path = run_root / "finalization" / "test_evaluation_report.json"
    return (_read_json(path), path) if path.is_file() else (None, None)


def _selection_source(run_root: Path) -> tuple[dict[str, Any] | None, Path | None]:
    path = run_root / "validation" / "checkpoint_selection.json"
    return (_read_json(path), path) if path.is_file() else (None, None)


def _runtime_source(run_root: Path, model: str) -> tuple[dict[str, Any] | None, Path | None]:
    path = run_root / "finalization" / "runtime" / f"{model}_runtime.json"
    return (_read_json(path), path) if path.is_file() else (None, None)


def normalize_quan_lane_run(
    *,
    model: str,
    run_id: str,
    artifact_root: str | Path,
    primary: bool,
) -> dict[str, Any]:
    """Read existing evidence and return a conservative canonical summary.

    This adapter never synthesizes measurements. Missing protocol evidence is
    surfaced as a gap and prevents a complete status.
    """

    normalized_model = model.lower()
    if normalized_model not in {"ufld", "laneatt"}:
        raise ValueError(f"Unsupported Quân lane model: {model}")
    root = Path(artifact_root).expanduser().resolve()
    run_root = _source_run_root(root, run_id)
    legacy_source, legacy_source_path = (
        _laneatt_source(run_root) if normalized_model == "laneatt" else _ufld_source(run_root)
    )
    standardized_source, standardized_path = _standardized_test_source(run_root)
    source = standardized_source or legacy_source or {}
    source_path = standardized_path or legacy_source_path
    request_path = run_root / "run_request.json"
    request = _read_json(request_path) or {}
    selection, selection_path = _selection_source(run_root)
    selection = selection or {}
    runtime_source, runtime_path = _runtime_source(run_root, normalized_model)

    evidence_paths = (source_path, request_path, selection_path, runtime_path)
    source_artifacts = [str(path) for path in evidence_paths if path and path.is_file()]
    hashes = {str(path): _sha256(path) for path in evidence_paths if path and path.is_file()}
    artifacts = source.get("artifacts") or {}
    dataset = source.get("dataset") or {}
    runtime = _normalize_runtime(runtime_source or source.get("runtime"))
    evaluator_evidence = source.get("evaluator") or selection.get("evaluator") or {}
    evaluator_sha = evaluator_evidence.get("sha256") if isinstance(evaluator_evidence, Mapping) else None
    evaluator = _normalize_evaluator(
        source.get("official_culane", source),
        raw_path=source_path,
        evaluator_sha256=evaluator_sha,
    )

    checkpoint_path = selection.get("checkpoint") or source.get("checkpoint") or artifacts.get("checkpoint")
    checkpoint_sha = selection.get("checkpoint_sha256") or source.get("checkpoint_sha256") or artifacts.get("checkpoint_sha256")
    if normalized_model == "ufld":
        candidates = sorted(run_root.glob("output/**/ep*.pth"))
        if candidates and not checkpoint_path:
            checkpoint_path = str(candidates[-1])

    expected_samples = source.get("expected_predictions", dataset.get("test_records", 34_680))
    evaluated_samples = source.get(
        "prediction_files", dataset.get("test_records", artifacts.get("prediction_files"))
    )
    split_hash = dataset.get("test_list_sha256")
    selection_valid = (
        selection.get("status") == "FROZEN"
        and selection.get("selection_split") == "validation"
        and selection.get("test_used_for_selection") is False
        and selection.get("checkpoint_sha256") == checkpoint_sha
    )

    gaps: list[str] = []
    if evaluator.get("overall", {}).get("f1") is None:
        gaps.append("official_evaluation")
    if len(evaluator.get("scenarios", {})) != len(_SCENARIOS):
        gaps.append("scenario_coverage")
    if expected_samples != 34_680 or evaluated_samples != 34_680:
        gaps.append("test_coverage")
    if not split_hash:
        gaps.append("dataset_provenance")
    if not checkpoint_sha:
        gaps.append("checkpoint_provenance")
    if not selection_valid:
        gaps.append("checkpoint_selection")
    required_runtime = {
        "batch_size": 1,
        "warmup_iterations": 20,
        "benchmark_iterations": 200,
        "disk_io_included": False,
        "isolated_process": True,
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
    }
    if any(runtime.get(key) != value for key, value in required_runtime.items()):
        gaps.append("runtime_protocol")
    if runtime.get("total_latency_ms", {}).get("p95") is None:
        gaps.append("runtime_measurement")
    for field in ("fps", "peak_vram_mb", "process_peak_rss_mb", "input_resolution", "parameter_count"):
        if runtime.get(field) is None:
            gaps.append(f"runtime_{field}")
    if runtime.get("repeat_count") is None or int(runtime.get("repeat_count") or 0) < 2:
        gaps.append("runtime_repeats")
    if not evaluator.get("revision") or not evaluator.get("raw_output_sha256"):
        gaps.append("evaluator_provenance")
    code_revision = source.get("git_revision", request.get("git_revision"))
    if not code_revision:
        gaps.append("code_revision")
    command = source.get("command") or request.get("command", [])
    if not isinstance(command, list) or not command:
        gaps.append("command_provenance")
    if not source_artifacts or not hashes:
        gaps.append("artifact_provenance")

    display_name = "UFLD seed 17" if normalized_model == "ufld" else "LaneATT-R18 seed 17"
    architecture = "UFLD-R18" if normalized_model == "ufld" else "LaneATT-R18"
    role = "candidate" if primary else "reference"
    unique_gaps = list(dict.fromkeys(gaps))
    checkpoint_file = Path(checkpoint_path) if checkpoint_path else None
    summary = {
        "schema": "lane-baseline-summary-v1",
        "status": "complete" if primary and not unique_gaps else "incomplete",
        "identity": {
            "baseline_id": f"quan-{normalized_model}-{run_id}",
            "primary": primary,
            "display_name": display_name,
            "role": role,
        },
        "model": {
            "name": normalized_model,
            "architecture": architecture,
            "repository": request.get("repository", f"external/lane/{normalized_model}"),
            "revision": code_revision,
            "variant": (source.get("model") or {}).get("variant")
            if isinstance(source.get("model"), Mapping)
            else None,
            "input_resolution": runtime.get("input_resolution"),
            "parameter_count": runtime.get("parameter_count"),
            "checkpoint_size_bytes": checkpoint_file.stat().st_size
            if checkpoint_file and checkpoint_file.is_file()
            else None,
        },
        "run": {
            "run_id": run_id,
            "seed": request.get("seed"),
            "started_at": request.get("created_at"),
            "completed_at": source.get("created_at"),
            "gaps": unique_gaps,
        },
        "checkpoint": {
            "path": checkpoint_path,
            "sha256": checkpoint_sha,
            "frozen": selection_valid,
            "selection_split": selection.get("selection_split"),
            "test_used_for_selection": selection.get("test_used_for_selection"),
        },
        "dataset": {
            "name": "CULane",
            "split": "test",
            "expected_samples": 34680,
            "evaluated_samples": evaluated_samples,
            "split_manifest_sha256": split_hash,
        },
        "evaluator": evaluator,
        "runtime": runtime,
        "provenance": {
            "created_at": source.get("created_at")
            or datetime.now(timezone.utc).isoformat(),
            "code_revision": code_revision,
            "command": command,
            "source_artifacts": source_artifacts,
            "hashes": hashes,
        },
    }
    return summary


def write_quan_lane_summary(
    summary: Mapping[str, Any], *, artifact_root: str | Path
) -> Path:
    """Validate with the shared contract and write the canonical location."""

    from .comparison import validate_lane_baseline_summary, write_lane_baseline_summary

    payload = dict(summary)
    validation = validate_lane_baseline_summary(payload)
    if isinstance(validation, Mapping):
        payload = dict(validation)
    model = str(payload.get("model", {}).get("name", "")).lower()
    run_id = str(payload.get("run", {}).get("run_id", ""))
    if not model or not run_id:
        raise ValueError("summary must contain model.name and run.run_id")
    output = quan_summary_path(artifact_root, model, run_id)
    return write_lane_baseline_summary(payload, output)


__all__ = [
    "QuanNotebookRoots",
    "normalize_quan_lane_run",
    "quan_summary_path",
    "resolve_quan_notebook_roots",
    "write_quan_lane_summary",
]
