"""Explain the frozen Town04 third-view label coverage without changing it."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnose(labels: dict, audit: dict) -> dict:
    rows = labels["rows"]
    audited = {row["sample_id"]: row for row in audit["rows"]}
    if len(audited) != len(rows) or set(audited) != {row["sample_id"] for row in rows}:
        raise ValueError("visual/oracle sample IDs differ")
    groups: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    reasons = Counter()
    wheel_reasons = defaultdict(Counter)
    for row in rows:
        oracle = audited[row["sample_id"]]
        if row["label"] != oracle["visual_label"]:
            raise ValueError(f"visual label mismatch: {row['sample_id']}")
        strata = {
            "route": row["route"], "side": row["side"],
            "maneuver": row["maneuver"],
            "target_color": row.get("visual_target_color") or "unknown",
            "oracle_state": ("unknown" if oracle.get("oracle") is None
                             else "crossed" if oracle["oracle"] else "not_crossed"),
        }
        for dimension, value in strata.items():
            groups[dimension][str(value)]["total"] += 1
            groups[dimension][str(value)][row["label"]] += 1
        if row["label"] == "unknown":
            reasons.update(row.get("reason_codes", []))
        for wheel in row["wheels"]:
            key = wheel["wheel"]
            wheel_reasons[key]["total"] += 1
            wheel_reasons[key][wheel["label"]] += 1
            if wheel["label"] == "unknown":
                wheel_reasons[key][wheel["reason"]] += 1
    return {
        "schema": "quan-wheel-label-gate-diagnostic-v1",
        "claim_scope": "Frozen Town04 labels; cause frequencies are observations, not validated fixes",
        "total": len(rows), "unknown": labels["counts"]["unknown"],
        "unknown_reason_occurrences": dict(reasons),
        "strata": {dimension: {value: dict(counts) for value, counts in values.items()}
                   for dimension, values in groups.items()},
        "wheel": {name: dict(counts) for name, counts in wheel_reasons.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if audit["visual_labels_sha256"] != sha256(args.labels):
        raise ValueError("audit does not match frozen labels hash")
    report = diagnose(labels, audit)
    report["sources"] = {"labels": str(args.labels), "labels_sha256": sha256(args.labels),
                         "audit": str(args.audit), "audit_sha256": sha256(args.audit)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
