"""Fail-closed causal availability audit for Town04 frozen RGB identity records.

Past identity is context, not a substitute for current painted boundaries. No
oracle pose, semantic, depth, or map enters this temporal audit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.validate_quan_carla_roadline_dynamic import sha


def causal_rows(rows: list[dict], *, max_age_ns: int = 200_000_000) -> list[dict]:
    if not isinstance(max_age_ns, int) or max_age_ns <= 0:
        raise ValueError("invalid memory age")
    output = []
    last_candidate = None
    previous_timestamp = None
    for expected_index, row in enumerate(rows):
        timestamp = row.get("timestamp_ns")
        if (row.get("frame_index") != expected_index or not isinstance(timestamp, int)
                or timestamp < 0 or (previous_timestamp is not None
                                       and timestamp <= previous_timestamp)):
            raise ValueError("frame index/timestamp must be monotonic")
        previous_timestamp = timestamp
        current = row.get("identity_status") == "CROSS_SIDE_PAIR_CANDIDATE"
        if bool(row.get("cross_side_candidate")) != current:
            raise ValueError("candidate/status mismatch")
        if current:
            status, age = "CURRENT_CROSS_SIDE_CANDIDATE", 0
            last_candidate = timestamp
        elif last_candidate is None:
            status, age = "NO_VALID_IDENTITY_HISTORY", None
        else:
            age = timestamp - last_candidate
            status = "MEMORY_ONLY_NO_CURRENT_PAIR" if age <= max_age_ns else "STALE_MEMORY"
        output.append({"sample_id": row["sample_id"],
                       "frame_index": expected_index, "timestamp_ns": timestamp,
                       "source_identity_status": row["identity_status"],
                       "causal_status": status, "last_candidate_age_ns": age,
                       "current_cross_side_candidate": current,
                       "signed_intrusion_m": None, "uncertainty_m": None,
                       "numeric_ready": False,
                       "reason_codes": (["IDENTITY_ONLY_NOT_PHYSICAL_GT"] if current else
                                        ["CURRENT_PAIR_MISSING", status])})
    return output


def audit(identity_summary_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use a new run_id")
    source = json.loads(identity_summary_path.read_text(encoding="utf-8"))
    if (source.get("schema") != "quan-rgb-identity-paint-audit-v1"
            or source.get("status") != "DEVELOPMENT_DIAGNOSTIC_ONLY"
            or source.get("physical_ground_truth") is not False
            or source.get("warning_enabled") is not False):
        raise RuntimeError("identity source scope mismatch")
    records_path = Path(source["records_path"])
    if sha(records_path) != source["records_sha256"]:
        raise RuntimeError("identity records hash mismatch")
    rows = [json.loads(line) for line in records_path.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != source["frame_count"]:
        raise RuntimeError("identity record coverage mismatch")
    causal = causal_rows(rows)
    output_dir.mkdir(parents=True)
    records = output_dir / "causal_records.jsonl"
    with records.open("x", encoding="utf-8") as stream:
        for row in causal:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    counts = Counter(row["causal_status"] for row in causal)
    summary = {
        "schema": "quan-rgb-causal-availability-audit-v1",
        "status": "DEVELOPMENT_NO_GO_FOR_NUMERIC_BRANCH",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_identity_summary_sha256": sha(identity_summary_path),
        "source_identity_records_sha256": sha(records_path),
        "script_sha256": sha(Path(__file__)),
        "frame_count": len(causal), "causal_status_counts": dict(counts),
        "current_cross_side_candidate_count": sum(row["current_cross_side_candidate"] for row in causal),
        "all_frame_current_pair_availability": sum(row["current_cross_side_candidate"] for row in causal) / len(causal) if causal else 0.0,
        "numeric_mae_m": None, "numeric_p95_m": None,
        "crossing_f1": None, "metric_gate_status": "NOT_EVALUATED_NO_INDEPENDENT_GT",
        "memory_policy": "past candidate never supplies current boundary or metric distance",
        "records_path": str(records), "records_sha256": sha(records),
        "physical_ground_truth": False, "warning_enabled": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.identity_summary, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "all_frame_current_pair_availability": result["all_frame_current_pair_availability"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
