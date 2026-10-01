from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "analyze_fly_looming_v3_failures.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("analyze_fly_looming_v3_failures", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(
    sequence_id: str,
    frame_index: int,
    *,
    score: float,
    confidence: float,
    warning: str = "safe",
    reason: str = "no_looming",
) -> dict[str, object]:
    return {
        "sequence_id": sequence_id,
        "frame_index": frame_index,
        "variant": "B2",
        "dangerous_event": True,
        "fused_warning": warning,
        "observation": {
            "looming_score": score,
            "confidence": confidence,
            "reason": reason,
        },
        "score_diagnostics": {
            "residual_expansion": score / 10.0,
            "directional_confidence": confidence,
            "population_support": confidence,
            "gf_accumulator": score,
        },
    }


def test_classifies_zero_low_confidence_late_and_passing_sequences() -> None:
    module = _load_module()
    sequences = {
        "zero": {"event_onset_frame": 4, "dangerous_event": True},
        "low": {"event_onset_frame": 4, "dangerous_event": True},
        "late": {"event_onset_frame": 4, "dangerous_event": True},
        "pass": {"event_onset_frame": 4, "dangerous_event": True},
    }
    rows = [
        *[_row("zero", index, score=0.0, confidence=0.0) for index in range(6)],
        *[_row("low", index, score=0.2, confidence=0.05) for index in range(6)],
        *[
            _row(
                "late",
                index,
                score=0.3,
                confidence=0.3,
                warning="rapid_approach" if index == 5 else "safe",
                reason="looming_persistent" if index == 5 else "collecting_evidence",
            )
            for index in range(6)
        ],
        *[
            _row(
                "pass",
                index,
                score=0.3,
                confidence=0.3,
                warning="rapid_approach" if index == 2 else "safe",
                reason="looming_persistent" if index == 2 else "collecting_evidence",
            )
            for index in range(6)
        ],
    ]

    report = module.build_failure_report(
        sequences,
        rows,
        score_threshold=0.08,
        confidence_threshold=0.15,
    )

    categories = {row["sequence_id"]: row["failure_category"] for row in report["sequences"]}
    assert categories == {
        "zero": "zero_signal",
        "low": "low_confidence",
        "late": "late_detection",
        "pass": "passed_dev_timing_gate",
    }
    assert report["category_counts"] == {
        "late_detection": 1,
        "low_confidence": 1,
        "passed_dev_timing_gate": 1,
        "zero_signal": 1,
    }


def test_writes_v2_lock_failure_report_and_markdown(tmp_path: Path) -> None:
    module = _load_module()
    run_dir = tmp_path / "v2-run"
    run_dir.mkdir()
    summary = {
        "schema": "fly_looming_final_summary",
        "protocol_version": "v2",
        "conclusion": "reject",
        "event_metrics": {"B2": {"event_recall": 0.25, "false_warning_events": 0}},
        "parameters": {
            "warning_score_threshold": 0.08,
            "minimum_confidence_threshold": 0.15,
        },
    }
    (run_dir / "final_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "data_manifest.json").write_text(
        json.dumps(
            {
                "manifest_sha256": "a" * 64,
                "sequences": [
                    {
                        "sequence_id": "missed",
                        "dangerous_event": True,
                        "event_onset_frame": 3,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(_row("missed", index, score=0.0, confidence=0.0)) for index in range(4))
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "v3-diagnostic"

    result = module.analyze_v2_run(run_dir, output_dir)

    assert result["status"] == "complete"
    assert (output_dir / "v2_negative_baseline_lock.json").is_file()
    assert (output_dir / "failure_diagnosis.json").is_file()
    assert (output_dir / "failure_diagnosis.md").is_file()
    lock = json.loads((output_dir / "v2_negative_baseline_lock.json").read_text(encoding="utf-8"))
    assert lock["conclusion"] == "reject"
    assert lock["source_hashes"]["final_summary_sha256"]
    diagnosis = json.loads((output_dir / "failure_diagnosis.json").read_text(encoding="utf-8"))
    assert diagnosis["category_counts"] == {"zero_signal": 1}
