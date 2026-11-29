import json
from pathlib import Path

import pytest

from adas_baselines.lane.comparison import (
    LaneBaselineSummaryError,
    derive_comparison_metrics,
    load_lane_baseline_summary,
    pareto_front,
    validate_lane_baseline_summary,
    write_lane_baseline_summary,
)


SHA256_A = "a" * 64
SHA256_B = "b" * 64
SCENARIOS = ("normal", "crowd", "highlight", "shadow", "no_line", "arrow", "curve", "crossroad", "night")


def complete_summary(
    *,
    model_id: str = "clrnet-r18",
    primary: bool = True,
    overall_f1: float = 0.81,
    latency_ms: float = 12.0,
) -> dict[str, object]:
    scenarios = {
        name: {
            "precision": None if name == "crossroad" else 0.8,
            "recall": None if name == "crossroad" else 0.75,
            "f1": None if name == "crossroad" else 0.77,
            "true_positives": None if name == "crossroad" else 100,
            "false_positives": 17 if name == "crossroad" else 10,
            "false_negatives": None if name == "crossroad" else 12,
        }
        for name in SCENARIOS
    }
    scenarios["normal"]["f1"] = 0.9
    scenarios["night"]["f1"] = 0.5
    return {
        "schema": "lane-baseline-summary-v1",
        "status": "complete",
        "identity": {
            "baseline_id": model_id,
            "primary": primary,
            "display_name": model_id,
        },
        "model": {
            "name": model_id,
            "architecture": "lane detector",
            "repository": "https://example.invalid/official.git",
            "revision": "0123456789abcdef",
        },
        "run": {
            "run_id": f"{model_id}-seed17",
            "seed": 17,
            "started_at": "2026-09-20T00:00:00Z",
            "completed_at": "2026-09-20T01:00:00Z",
        },
        "checkpoint": {
            "path": "checkpoints/final.pth",
            "sha256": SHA256_A,
            "frozen": True,
            "selection_split": "validation",
            "test_used_for_selection": False,
        },
        "dataset": {
            "name": "CULane",
            "split": "test",
            "expected_samples": 34_680,
            "evaluated_samples": 34_680,
            "split_manifest_sha256": SHA256_B,
        },
        "evaluator": {
            "name": "official CULane evaluator",
            "official": True,
            "revision": "official-v1",
            "raw_output_sha256": SHA256_A,
            "overall": {
                "precision": 0.82,
                "recall": 0.80,
                "f1": overall_f1,
                "true_positives": 1_000,
                "false_positives": 200,
                "false_negatives": 250,
            },
            "scenarios": scenarios,
        },
        "runtime": {
            "batch_size": 1,
            "warmup_iterations": 20,
            "benchmark_iterations": 200,
            "disk_io_included": False,
            "isolated_process": True,
            "gpu": "NVIDIA GeForce RTX 5060 Ti",
            "total_latency_ms": {"p50": latency_ms - 2, "p95": latency_ms},
        },
        "provenance": {
            "created_at": "2026-09-20T01:01:00Z",
            "code_revision": "fedcba9876543210",
            "command": ["python", "evaluate.py", "--split", "test"],
            "source_artifacts": ["official_evaluation/results.txt", "runtime.json"],
            "hashes": {"runtime.json": SHA256_B},
        },
    }


def test_complete_primary_summary_accepts_null_crossroad_f1_and_preserves_fp() -> None:
    normalized = validate_lane_baseline_summary(complete_summary())

    assert normalized["schema"] == "lane-baseline-summary-v1"
    assert normalized["evaluator"]["scenarios"]["crossroad"]["f1"] is None
    assert normalized["evaluator"]["scenarios"]["crossroad"]["false_positives"] == 17


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("checkpoint", "frozen"), False),
        (("checkpoint", "selection_split"), "test"),
        (("checkpoint", "test_used_for_selection"), True),
        (("checkpoint", "sha256"), "not-a-hash"),
        (("dataset", "expected_samples"), 34_679),
        (("dataset", "evaluated_samples"), 34_679),
        (("evaluator", "overall", "f1"), 1.01),
        (("runtime", "batch_size"), 2),
        (("runtime", "warmup_iterations"), 19),
        (("runtime", "benchmark_iterations"), 199),
        (("runtime", "disk_io_included"), True),
        (("runtime", "isolated_process"), False),
        (("runtime", "gpu"), "NVIDIA GeForce RTX 4060 Laptop GPU"),
        (("provenance", "hashes"), {}),
    ],
)
def test_complete_primary_summary_rejects_invalid_evidence(path: tuple[str, ...], value: object) -> None:
    summary = complete_summary()
    target = summary
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value

    with pytest.raises(LaneBaselineSummaryError, match="\\.".join(path)):
        validate_lane_baseline_summary(summary)


def test_validation_error_identifies_missing_path() -> None:
    summary = complete_summary()
    del summary["runtime"]["total_latency_ms"]["p95"]

    with pytest.raises(LaneBaselineSummaryError, match=r"runtime\.total_latency_ms\.p95"):
        validate_lane_baseline_summary(summary)


@pytest.mark.parametrize(
    "path",
    [
        ("identity", "display_name"),
        ("model", "name"),
        ("model", "architecture"),
        ("model", "repository"),
        ("model", "revision"),
        ("run", "run_id"),
        ("run", "seed"),
        ("run", "started_at"),
        ("run", "completed_at"),
    ],
)
def test_complete_primary_summary_requires_identity_model_and_run_fields(path: tuple[str, ...]) -> None:
    summary = complete_summary()
    target = summary
    for part in path[:-1]:
        target = target[part]
    del target[path[-1]]

    with pytest.raises(LaneBaselineSummaryError, match="\\.".join(path)):
        validate_lane_baseline_summary(summary)


def test_incomplete_summary_keeps_contract_fields_without_claiming_complete_evidence() -> None:
    summary = {name: {} for name in ("identity", "model", "run", "checkpoint", "dataset", "evaluator", "runtime", "provenance")}
    summary.update({"schema": "lane-baseline-summary-v1", "status": "incomplete"})
    summary["identity"] = {"baseline_id": "lstr", "primary": True, "display_name": "LSTR"}

    assert validate_lane_baseline_summary(summary)["status"] == "incomplete"


def test_derived_scenario_metrics_exclude_crossroad_and_null_values() -> None:
    summary = complete_summary(primary=False)
    summary["evaluator"]["scenarios"]["curve"]["f1"] = None

    metrics = derive_comparison_metrics(summary)

    assert metrics["scenario_macro_f1"] == pytest.approx((0.9 + 5 * 0.77 + 0.5) / 7)
    assert metrics["worst_scenario"] == "night"
    assert metrics["worst_scenario_f1"] == pytest.approx(0.5)
    assert metrics["robustness_gap"] == pytest.approx(0.4)
    assert metrics["total_p95_latency_ms"] == pytest.approx(12.0)


def test_pareto_front_maximizes_f1_minimizes_latency_and_excludes_references() -> None:
    fast = complete_summary(model_id="fast", overall_f1=0.75, latency_ms=5.0)
    balanced = complete_summary(model_id="balanced", overall_f1=0.82, latency_ms=9.0)
    dominated = complete_summary(model_id="dominated", overall_f1=0.70, latency_ms=12.0)
    accurate = complete_summary(model_id="accurate", overall_f1=0.88, latency_ms=20.0)
    reference = complete_summary(model_id="paper-reference", primary=False, overall_f1=0.99, latency_ms=1.0)

    result = pareto_front([dominated, accurate, reference, fast, balanced])

    assert [row["identity"]["baseline_id"] for row in result] == ["fast", "balanced", "accurate"]


def test_write_and_load_summary_are_validated_and_deterministic(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "final_summary.json"

    write_lane_baseline_summary(complete_summary(), destination)
    first_bytes = destination.read_bytes()
    write_lane_baseline_summary(complete_summary(), destination)

    assert destination.read_bytes() == first_bytes
    assert first_bytes.endswith(b"\n")
    assert load_lane_baseline_summary(destination)["identity"]["baseline_id"] == "clrnet-r18"
    assert json.loads(first_bytes)["schema"] == "lane-baseline-summary-v1"
