"""Deterministic post-hoc R3 failure/control gallery from frozen holdout records.

Gallery is illustrative only; neither thresholds nor checkpoint may be tuned
against these holdout samples and then reported on the same split.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


SELECTION_SEED = "quan-r3-holdout-gallery-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_cases(rows: list[dict], thresholds: dict[str, float],
                 *, max_per_scenario_category: int = 4) -> list[dict]:
    if max_per_scenario_category < 1:
        raise ValueError("max_per_scenario_category must be positive")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        categories = []
        if row["ground_truth_signed_intrusion_m"] is None:
            categories.append("gt_invalid")
        if row["early_eval"]:
            for score_name in ("one_frame", "causal_trend"):
                score = row["early_scores"][score_name]
                active = score is not None and score >= thresholds[score_name]
                if score is None:
                    categories.append(score_name + "_no_score")
                if row["early_label"] and active:
                    categories.append(score_name + "_true_alert")
                elif row["early_label"] and not active:
                    categories.append(score_name + "_miss")
                elif not row["early_label"] and active:
                    categories.append(score_name + "_false_alert")
        for category in categories:
            groups[(row["scenario"], category)].append(row)
    selected = []
    for (scenario, category), items in sorted(groups.items()):
        ranked = sorted(items, key=lambda row: (
            hashlib.sha256(f"{SELECTION_SEED}:{category}:{row['sample_id']}".encode()).hexdigest(),
            row["sample_id"],
        ))
        for row in ranked[:max_per_scenario_category]:
            selected.append({"scenario": scenario, "category": category,
                             "sample_id": row["sample_id"], "side": row["side"],
                             "weather": row["weather"], "image_path": row["image_path"],
                             "image_sha256": row["image_sha256"],
                             "early_label": row["early_label"],
                             "early_scores": row["early_scores"],
                             "reason_codes": row["reason_codes"]})
    return selected


def build_gallery(summary_path: Path, records_path: Path, output_dir: Path,
                  *, max_per_scenario_category: int = 4) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema") != "quan-r3-unseen-map-early-warning-v1":
        raise RuntimeError("R3 summary schema mismatch")
    if sha(records_path) != summary["records_sha256"]:
        raise RuntimeError("R3 frozen records hash mismatch")
    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != summary["record_count"] or len({r["sample_id"] for r in rows}) != len(rows):
        raise RuntimeError("R3 record count/identity mismatch")
    cases = select_cases(rows, summary["thresholds_from_pilot_seed_201"],
                         max_per_scenario_category=max_per_scenario_category)
    for case in cases:
        if sha(Path(case["image_path"])) != case["image_sha256"]:
            raise RuntimeError(f"R3 selected image hash mismatch: {case['sample_id']}")
    output_dir.mkdir(parents=True, exist_ok=False)
    index = output_dir / "failure_gallery.json"
    index.write_text(json.dumps(cases, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = {"schema": "quan-r3-failure-gallery-v1", "status": "posthoc_illustration_only",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "r3_summary_path": str(summary_path), "r3_summary_sha256": sha(summary_path),
              "r3_records_sha256": sha(records_path),
              "selection": {"seed": SELECTION_SEED,
                            "max_per_scenario_category": max_per_scenario_category,
                            "rule": "sha256(seed:category:sample_id) ascending per scenario/category",
                            "controls_included": True},
              "case_count": len(cases), "failure_gallery_sha256": sha(index),
              "warning": "frozen holdout gallery; do not tune and re-score on same Town10HD split"}
    (output_dir / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-per-scenario-category", type=int, default=4)
    args = parser.parse_args()
    result = build_gallery(args.summary, args.records, args.output_dir,
                           max_per_scenario_category=args.max_per_scenario_category)
    print(json.dumps({"status": result["status"], "case_count": result["case_count"],
                      "output_dir": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
