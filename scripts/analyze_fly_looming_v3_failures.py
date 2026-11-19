"""Freeze the rejected V2 evidence and classify its Dev failure modes for V3."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result = float(value)
        if result == result and result not in {float("inf"), float("-inf")}:
            return result
    return None


def build_failure_report(
    sequences: Mapping[str, Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    score_threshold: float,
    confidence_threshold: float,
) -> dict[str, Any]:
    rows_by_sequence: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in predictions:
        if row.get("variant") == "B2":
            rows_by_sequence[str(row.get("sequence_id"))].append(row)

    sequence_reports: list[dict[str, Any]] = []
    for sequence_id, sequence in sorted(sequences.items()):
        if sequence.get("dangerous_event") is not True:
            continue
        rows = sorted(rows_by_sequence.get(sequence_id, ()), key=lambda row: int(row["frame_index"]))
        observations = [row.get("observation", {}) for row in rows]
        scores = [
            value
            for value in (_finite_float(obs.get("looming_score")) for obs in observations)
            if value is not None
        ]
        confidences = [
            value
            for value in (_finite_float(obs.get("confidence")) for obs in observations)
            if value is not None
        ]
        firing_frames = [
            int(row["frame_index"])
            for row in rows
            if row.get("fused_warning") in {"warning", "rapid_approach"}
        ]
        event_limit = sequence.get("event_onset_frame")
        if not isinstance(event_limit, int) or isinstance(event_limit, bool):
            event_limit = sequence.get("recession_onset_frame")
        if not isinstance(event_limit, int) or isinstance(event_limit, bool):
            event_limit = max((int(row["frame_index"]) for row in rows), default=-1)

        max_score = max(scores, default=0.0)
        max_confidence = max(confidences, default=0.0)
        first_fire = min(firing_frames) if firing_frames else None
        reasons = Counter(str(obs.get("reason", "missing")) for obs in observations)
        diagnostics = [row.get("score_diagnostics") for row in rows]
        abstentions = Counter(
            str(item.get("abstention_reason"))
            for item in diagnostics
            if isinstance(item, Mapping) and item.get("abstention_reason")
        )

        if first_fire is not None and first_fire <= event_limit - 1:
            category = "passed_dev_timing_gate"
        elif first_fire is not None:
            category = "late_detection"
        elif max_score <= 0.0:
            category = "zero_signal"
        elif max_confidence < confidence_threshold:
            category = "low_confidence"
        elif reasons.get("unknown_ego_motion", 0) or abstentions:
            category = "coverage_failure"
        else:
            category = "insufficient_persistence"

        sequence_reports.append(
            {
                "sequence_id": sequence_id,
                "failure_category": category,
                "event_limit_frame": event_limit,
                "first_cue_frame": first_fire,
                "warning_lead_frames": event_limit - first_fire if first_fire is not None else None,
                "max_score": max_score,
                "max_confidence": max_confidence,
                "score_threshold": score_threshold,
                "confidence_threshold": confidence_threshold,
                "reason_counts": dict(sorted(reasons.items())),
                "abstention_counts": dict(sorted(abstentions.items())),
            }
        )

    counts = Counter(row["failure_category"] for row in sequence_reports)
    return {
        "schema": "fly_looming_v3_failure_diagnosis",
        "schema_version": 1,
        "status": "complete",
        "sequence_count": len(sequence_reports),
        "category_counts": dict(sorted(counts.items())),
        "sequences": sequence_reports,
    }


def analyze_v2_run(run_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    output_dir = Path(output_dir).resolve()
    required = {
        "final_summary.json",
        "data_manifest.json",
        "predictions.jsonl",
    }
    missing = sorted(name for name in required if not (run_dir / name).is_file())
    if missing:
        raise FileNotFoundError(f"V2 evidence is incomplete: {', '.join(missing)}")

    summary = _read_json(run_dir / "final_summary.json")
    if summary.get("protocol_version") != "v2" or summary.get("conclusion") != "reject":
        raise ValueError("source run must be a rejected V2 result")
    manifest = _read_json(run_dir / "data_manifest.json")
    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sequence_map = {
        str(row["sequence_id"]): row
        for row in manifest.get("sequences", ())
        if isinstance(row, Mapping) and row.get("sequence_id")
    }
    parameters = summary.get("parameters", {})
    diagnosis = build_failure_report(
        sequence_map,
        predictions,
        score_threshold=float(parameters.get("warning_score_threshold", 0.0)),
        confidence_threshold=float(parameters.get("minimum_confidence_threshold", 0.0)),
    )
    diagnosis["source_run"] = str(run_dir)
    diagnosis["source_manifest_sha256"] = manifest.get("manifest_sha256")

    output_dir.mkdir(parents=True, exist_ok=False)
    lock = {
        "schema": "fly_looming_v2_negative_baseline_lock",
        "schema_version": 1,
        "status": "locked",
        "source_run": str(run_dir),
        "protocol_version": "v2",
        "conclusion": "reject",
        "event_metrics": summary.get("event_metrics"),
        "parameters": parameters,
        "source_hashes": {
            Path(name).stem + "_sha256": _sha256(run_dir / name)
            for name in sorted(required)
        },
    }
    _write_json(output_dir / "v2_negative_baseline_lock.json", lock)
    _write_json(output_dir / "failure_diagnosis.json", diagnosis)
    lines = [
        "# Fly-Looming V3 Failure Diagnosis",
        "",
        f"- Source V2 run: `{run_dir}`",
        f"- Dangerous sequences: `{diagnosis['sequence_count']}`",
        "- Validation consumed: `false`",
        "",
        "## Category Counts",
        "",
    ]
    lines.extend(
        f"- `{category}`: {count}"
        for category, count in diagnosis["category_counts"].items()
    )
    lines.extend(["", "## Per Sequence", ""])
    lines.extend(
        "- `{sequence_id}`: `{failure_category}`; max score `{max_score:.6f}`; "
        "max confidence `{max_confidence:.6f}`; first cue `{first_cue_frame}`; lead `{warning_lead_frames}`".format(
            **row
        )
        for row in diagnosis["sequences"]
    )
    (output_dir / "failure_diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return diagnosis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_v2_run(args.v2_run, args.output_dir)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
