"""Normalized lane-baseline summaries and analysis-only comparison helpers."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


LANE_BASELINE_SUMMARY_SCHEMA = "lane-baseline-summary-v1"
LANE_BASELINE_STATUSES = frozenset({"complete", "incomplete"})
CULANE_SCENARIOS = (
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
REQUIRED_SECTIONS = (
    "identity",
    "model",
    "run",
    "checkpoint",
    "dataset",
    "evaluator",
    "runtime",
    "provenance",
)
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_REQUIRED_GPU = "NVIDIA GeForce RTX 5060 Ti"


class LaneBaselineSummaryError(ValueError):
    """Raised when a lane baseline summary violates the shared contract."""


def _fail(path: str, message: str) -> None:
    raise LaneBaselineSummaryError(f"{path}: {message}")


def _mapping(parent: Mapping[str, Any], key: str, path: str) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        _fail(path, "must be an object")
    return value


def _required(parent: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in parent:
        _fail(path, "is required")
    return parent[key]


def _nonempty_string(parent: Mapping[str, Any], key: str, path: str) -> str:
    value = _required(parent, key, path)
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a non-empty string")
    return value


def _boolean(parent: Mapping[str, Any], key: str, path: str) -> bool:
    value = _required(parent, key, path)
    if not isinstance(value, bool):
        _fail(path, "must be a boolean")
    return value


def _exact_integer(parent: Mapping[str, Any], key: str, expected: int, path: str) -> int:
    value = _required(parent, key, path)
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        _fail(path, f"must equal {expected}")
    return value


def _nonnegative_integer(value: Any, path: str, *, nullable: bool = False) -> int | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _fail(path, "must be a non-negative integer")
    return value


def _finite_number(value: Any, path: str, *, nullable: bool = False, positive: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(path, "must be a finite number")
    numeric = float(value)
    if positive and numeric <= 0:
        _fail(path, "must be greater than zero")
    return numeric


def _unit_metric(value: Any, path: str, *, nullable: bool = False) -> float | None:
    numeric = _finite_number(value, path, nullable=nullable)
    if numeric is not None and not 0.0 <= numeric <= 1.0:
        _fail(path, "must be between 0 and 1")
    return numeric


def _sha256(parent: Mapping[str, Any], key: str, path: str) -> str:
    value = _nonempty_string(parent, key, path)
    if not _SHA256.fullmatch(value):
        _fail(path, "must be a 64-character hexadecimal SHA-256")
    return value


def _validate_metric_block(metrics: Mapping[str, Any], path: str, *, crossroad: bool = False) -> None:
    for name in ("precision", "recall", "f1"):
        value = _required(metrics, name, f"{path}.{name}")
        _unit_metric(value, f"{path}.{name}", nullable=crossroad)
    for name in ("true_positives", "false_positives", "false_negatives"):
        value = _required(metrics, name, f"{path}.{name}")
        _nonnegative_integer(value, f"{path}.{name}", nullable=crossroad and name != "false_positives")


def _validate_complete_primary(summary: Mapping[str, Any]) -> None:
    model = _mapping(summary, "model", "model")
    for name in ("name", "architecture", "repository", "revision"):
        _nonempty_string(model, name, f"model.{name}")

    run = _mapping(summary, "run", "run")
    _nonempty_string(run, "run_id", "run.run_id")
    _nonnegative_integer(_required(run, "seed", "run.seed"), "run.seed")
    _nonempty_string(run, "started_at", "run.started_at")
    _nonempty_string(run, "completed_at", "run.completed_at")

    checkpoint = _mapping(summary, "checkpoint", "checkpoint")
    if _boolean(checkpoint, "frozen", "checkpoint.frozen") is not True:
        _fail("checkpoint.frozen", "must be true for a complete primary result")
    if _nonempty_string(checkpoint, "selection_split", "checkpoint.selection_split") != "validation":
        _fail("checkpoint.selection_split", "must equal 'validation'")
    if _boolean(checkpoint, "test_used_for_selection", "checkpoint.test_used_for_selection") is not False:
        _fail("checkpoint.test_used_for_selection", "must be false")
    _nonempty_string(checkpoint, "path", "checkpoint.path")
    _sha256(checkpoint, "sha256", "checkpoint.sha256")

    dataset = _mapping(summary, "dataset", "dataset")
    _nonempty_string(dataset, "name", "dataset.name")
    if _nonempty_string(dataset, "split", "dataset.split") != "test":
        _fail("dataset.split", "must equal 'test'")
    _exact_integer(dataset, "expected_samples", 34_680, "dataset.expected_samples")
    _exact_integer(dataset, "evaluated_samples", 34_680, "dataset.evaluated_samples")
    _sha256(dataset, "split_manifest_sha256", "dataset.split_manifest_sha256")

    evaluator = _mapping(summary, "evaluator", "evaluator")
    _nonempty_string(evaluator, "name", "evaluator.name")
    if _boolean(evaluator, "official", "evaluator.official") is not True:
        _fail("evaluator.official", "must be true")
    _nonempty_string(evaluator, "revision", "evaluator.revision")
    _sha256(evaluator, "raw_output_sha256", "evaluator.raw_output_sha256")
    _validate_metric_block(_mapping(evaluator, "overall", "evaluator.overall"), "evaluator.overall")
    scenarios = _mapping(evaluator, "scenarios", "evaluator.scenarios")
    for name in CULANE_SCENARIOS:
        _validate_metric_block(
            _mapping(scenarios, name, f"evaluator.scenarios.{name}"),
            f"evaluator.scenarios.{name}",
            crossroad=name == "crossroad",
        )

    runtime = _mapping(summary, "runtime", "runtime")
    _exact_integer(runtime, "batch_size", 1, "runtime.batch_size")
    _exact_integer(runtime, "warmup_iterations", 20, "runtime.warmup_iterations")
    _exact_integer(runtime, "benchmark_iterations", 200, "runtime.benchmark_iterations")
    if _boolean(runtime, "disk_io_included", "runtime.disk_io_included") is not False:
        _fail("runtime.disk_io_included", "must be false")
    if _boolean(runtime, "isolated_process", "runtime.isolated_process") is not True:
        _fail("runtime.isolated_process", "must be true")
    if _nonempty_string(runtime, "gpu", "runtime.gpu") != _REQUIRED_GPU:
        _fail("runtime.gpu", f"must equal '{_REQUIRED_GPU}'")
    latency = _mapping(runtime, "total_latency_ms", "runtime.total_latency_ms")
    _finite_number(_required(latency, "p50", "runtime.total_latency_ms.p50"), "runtime.total_latency_ms.p50", positive=True)
    _finite_number(_required(latency, "p95", "runtime.total_latency_ms.p95"), "runtime.total_latency_ms.p95", positive=True)

    provenance = _mapping(summary, "provenance", "provenance")
    _nonempty_string(provenance, "created_at", "provenance.created_at")
    _nonempty_string(provenance, "code_revision", "provenance.code_revision")
    command = _required(provenance, "command", "provenance.command")
    if not isinstance(command, list) or not command or not all(isinstance(part, str) and part for part in command):
        _fail("provenance.command", "must be a non-empty list of strings")
    artifacts = _required(provenance, "source_artifacts", "provenance.source_artifacts")
    if not isinstance(artifacts, list) or not artifacts or not all(isinstance(path, str) and path for path in artifacts):
        _fail("provenance.source_artifacts", "must be a non-empty list of paths")
    hashes = _mapping(provenance, "hashes", "provenance.hashes")
    if not hashes:
        _fail("provenance.hashes", "must contain at least one artifact hash")
    for name, digest in hashes.items():
        if not isinstance(name, str) or not name:
            _fail("provenance.hashes", "keys must be non-empty artifact paths")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            _fail(f"provenance.hashes.{name}", "must be a 64-character hexadecimal SHA-256")


def validate_lane_baseline_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a detached normalized lane-baseline summary."""

    if not isinstance(summary, Mapping):
        _fail("summary", "must be an object")
    if summary.get("schema") != LANE_BASELINE_SUMMARY_SCHEMA:
        _fail("schema", f"must equal '{LANE_BASELINE_SUMMARY_SCHEMA}'")
    status = summary.get("status")
    if status not in LANE_BASELINE_STATUSES:
        _fail("status", "must be 'complete' or 'incomplete'")
    for section in REQUIRED_SECTIONS:
        _mapping(summary, section, section)

    identity = _mapping(summary, "identity", "identity")
    _nonempty_string(identity, "baseline_id", "identity.baseline_id")
    _nonempty_string(identity, "display_name", "identity.display_name")
    primary = _boolean(identity, "primary", "identity.primary")
    if status == "complete" and primary:
        _validate_complete_primary(summary)
    return deepcopy(dict(summary))


def load_lane_baseline_summary(path: str | Path) -> dict[str, Any]:
    """Load a JSON summary and validate it against the shared contract."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LaneBaselineSummaryError(f"{source}: cannot load lane baseline summary: {exc}") from exc
    return validate_lane_baseline_summary(payload)


def write_lane_baseline_summary(summary: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and deterministically write one summary as UTF-8 JSON."""

    payload = validate_lane_baseline_summary(summary)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def derive_comparison_metrics(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Derive comparable accuracy, robustness, and total-latency metrics."""

    payload = validate_lane_baseline_summary(summary)
    evaluator = payload["evaluator"]
    runtime = payload["runtime"]
    overall = evaluator.get("overall") if isinstance(evaluator.get("overall"), Mapping) else {}
    scenarios = evaluator.get("scenarios") if isinstance(evaluator.get("scenarios"), Mapping) else {}
    usable: list[tuple[str, float]] = []
    for name, metrics in scenarios.items():
        if str(name).lower() == "crossroad" or not isinstance(metrics, Mapping):
            continue
        value = metrics.get("f1")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            usable.append((str(name), float(value)))
    worst = min(usable, key=lambda item: (item[1], item[0])) if usable else (None, None)
    best_value = max((value for _, value in usable), default=None)
    latency = runtime.get("total_latency_ms") if isinstance(runtime.get("total_latency_ms"), Mapping) else {}
    return {
        "overall_f1": overall.get("f1"),
        "scenario_macro_f1": sum(value for _, value in usable) / len(usable) if usable else None,
        "worst_scenario": worst[0],
        "worst_scenario_f1": worst[1],
        "robustness_gap": None if best_value is None or worst[1] is None else best_value - worst[1],
        "total_p95_latency_ms": latency.get("p95"),
    }


def pareto_front(summaries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return complete primary summaries that are not F1/latency dominated."""

    candidates: list[tuple[dict[str, Any], float, float]] = []
    for summary in summaries:
        payload = validate_lane_baseline_summary(summary)
        if payload["status"] != "complete" or payload["identity"]["primary"] is not True:
            continue
        derived = derive_comparison_metrics(payload)
        f1 = _finite_number(derived["overall_f1"], "evaluator.overall.f1")
        latency = _finite_number(derived["total_p95_latency_ms"], "runtime.total_latency_ms.p95", positive=True)
        candidates.append((payload, f1, latency))

    frontier: list[tuple[dict[str, Any], float, float]] = []
    for candidate, f1, latency in candidates:
        dominated = any(
            (other_f1 >= f1 and other_latency <= latency)
            and (other_f1 > f1 or other_latency < latency)
            for other, other_f1, other_latency in candidates
            if other is not candidate
        )
        if not dominated:
            frontier.append((candidate, f1, latency))
    frontier.sort(key=lambda item: (item[2], -item[1], item[0]["identity"]["baseline_id"]))
    return [payload for payload, _, _ in frontier]


__all__ = [
    "CULANE_SCENARIOS",
    "LANE_BASELINE_STATUSES",
    "LANE_BASELINE_SUMMARY_SCHEMA",
    "LaneBaselineSummaryError",
    "derive_comparison_metrics",
    "load_lane_baseline_summary",
    "pareto_front",
    "validate_lane_baseline_summary",
    "write_lane_baseline_summary",
]
