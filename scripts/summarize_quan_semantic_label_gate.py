"""Machine-readable label gate; does not turn conditional F1 into release evidence."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(labels: dict, audit: dict) -> dict:
    rows = labels["rows"]
    by_id = {row["sample_id"]: row for row in audit["rows"]}
    if len(by_id) != len(rows) or set(by_id) != {row["sample_id"] for row in rows}:
        raise ValueError("label/oracle IDs differ")
    strata = defaultdict(lambda: defaultdict(Counter))
    reasons = Counter()
    positive_known = positive_total = 0
    for row in rows:
        truth = by_id[row["sample_id"]]
        if truth["visual_label"] != row["label"]:
            raise ValueError("audit label mismatch")
        if truth["oracle"] is True:
            positive_total += 1
            positive_known += row["label"] != "unknown"
        for key in ("route", "side", "maneuver"):
            strata[key][row[key]][row["label"]] += 1
        if row["label"] == "unknown":
            reasons.update(row["reason_codes"])
    coverage = (len(rows) - labels["counts"]["unknown"]) / len(rows)
    if sum(labels["counts"].values()) != len(rows):
        raise ValueError("label count mismatch")
    return {"schema": "quan-semantic-label-gate-v1", "status": "pass" if coverage >= 0.9 else "no_go",
            "claim_scope": "Town04 simulator-assisted auto labels; not human verified or predictor result",
            "coverage": coverage, "coverage_min": 0.9,
            "known": len(rows) - labels["counts"]["unknown"], "total": len(rows),
            "oracle_positive_known": positive_known, "oracle_positive_total": positive_total,
            "unknown_reasons": dict(reasons),
            "strata": {key: {name: dict(counts) for name, counts in group.items()}
                       for key, group in strata.items()},
            "conditional_oracle_f1_on_known_only": audit["overall"]["f1_on_known"],
            "conditional_f1_is_not_release_metric": True,
            "warnings_enabled": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if json.loads(args.audit.read_text(encoding="utf-8"))["visual_labels_sha256"] != sha256(args.labels):
        raise ValueError("oracle audit hash does not match labels")
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    report = summarize(labels, audit)
    report["sources"] = {"labels_sha256": sha256(args.labels), "audit_sha256": sha256(args.audit)}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "coverage": report["coverage"]}))


if __name__ == "__main__":
    main()
