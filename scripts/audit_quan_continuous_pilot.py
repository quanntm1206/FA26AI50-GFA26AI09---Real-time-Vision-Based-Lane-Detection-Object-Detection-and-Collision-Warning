"""Read-only R0 inventory of frozen CARLA lane pilot evidence.

This reports observable failure symptoms, not causal attribution or legal truth.
Output uses a new directory and never changes source predictions or metrics.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from scripts.evaluate_quan_continuous_pilot import validate_inference_binding


SELECTION_SEED = "quan-r0-audit-v1"
NUMERIC_METHODS = ("strict_observed", "quadratic_D1", "oracle_pose_memory")
SCORE_METHODS = ("one_frame", "causal_trend")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_records(path: Path, summary: dict) -> list[dict]:
    if _sha(path) != summary["records_sha256"]:
        raise RuntimeError("frozen records hash mismatch")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != summary["sample_count"]:
        raise RuntimeError("frozen record count mismatch")
    seen: set[str] = set()
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise RuntimeError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        if row["frame_index"] < 0 or row["timestamp_ns"] < 0:
            raise RuntimeError(f"invalid frame identity: {sample_id}")
        by_episode[row["episode_id"]].append(row)
    for episode_id, episode in by_episode.items():
        episode.sort(key=lambda r: r["frame_index"])
        if len({r["frame_index"] for r in episode}) != len(episode):
            raise RuntimeError(f"duplicate frame index: {episode_id}")
        if any(a["timestamp_ns"] >= b["timestamp_ns"] for a, b in zip(episode, episode[1:])):
            raise RuntimeError(f"non-monotonic timestamp: {episode_id}")
    if sum(r["ground_truth_signed_intrusion_m"] is None for r in rows) != summary["ground_truth_invalid_frames"]:
        raise RuntimeError("ground-truth invalid count mismatch")
    return rows


def _diagnostic_row(row: dict) -> dict:
    style = row["style_prediction"]
    mark = row["marking_metadata"]
    numeric = row["numeric"]
    early = row["early_scores"]
    selected = "SELECTED_BOUNDARY_UNAVAILABLE" not in row["reason_codes"]
    return {
        "sample_id": row["sample_id"], "episode_id": row["episode_id"],
        "frame_index": row["frame_index"], "timestamp_ns": row["timestamp_ns"],
        "scenario": row["scenario"], "side": row["side"],
        "maneuver": row["maneuver"], "seed": row["seed"],
        "image_path": row["image_path"], "image_sha256": row["image_sha256"],
        "gt_status": "invalid" if row["ground_truth_signed_intrusion_m"] is None else "valid",
        "boundary_selected": selected,
        "strict_observed_valid": numeric["strict_observed"] is not None,
        "quadratic_D1_valid": numeric["quadratic_D1"] is not None,
        "oracle_pose_memory_valid": numeric["oracle_pose_memory"] is not None,
        "one_frame_score_valid": early["one_frame"] is not None,
        "causal_trend_score_valid": early["causal_trend"] is not None,
        "metadata_style": mark["style"], "metadata_color": mark["color"],
        "metadata_multiplicity": mark["multiplicity"],
        "predicted_style": style["style"], "predicted_color": style["color"],
        "predicted_temporal_style": style["temporal_style"],
        "predicted_multiplicity": style["multiplicity"],
        "ego_relation": style["ego_relation"],
        "style_label_status": "simulator_proxy_only", "human_verified": False,
        "legal_decision": row["legal_decision"],
        "detector_cause": "not_determined",
        "reason_codes": json.dumps(row["reason_codes"] + style["reason_codes"], ensure_ascii=False),
    }


def audit_records(rows: list[dict], *, max_cases_per_stratum: int = 4) -> dict:
    if max_cases_per_stratum < 1:
        raise ValueError("max_cases_per_stratum must be positive")
    diagnostics = [_diagnostic_row(row) for row in rows]
    if len({r["sample_id"] for r in diagnostics}) != len(diagnostics):
        raise RuntimeError("duplicate sample_id")
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    cases: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in diagnostics:
        key = f"{row['scenario']}/{row['side']}"
        by_stratum[key].append(row)
        categories = []
        if row["gt_status"] == "invalid":
            categories.append("gt_invalid")
        if not row["boundary_selected"]:
            categories.append("selected_boundary_missing")
        if not row["oracle_pose_memory_valid"]:
            categories.append("numeric_unknown")
        if not row["one_frame_score_valid"]:
            categories.append("early_score_missing")
        if row["predicted_style"] == "unknown":
            categories.append("style_unknown")
        elif row["predicted_style"] != row["metadata_style"]:
            categories.append("style_metadata_disagree")
        if row["predicted_color"] not in ("unknown", row["metadata_color"]):
            categories.append("color_metadata_disagree")
        for category in categories:
            cases[(key, category)].append(row)

    def counts(items: list[dict]) -> dict:
        return {
            "frames": len(items),
            "gt_invalid": sum(r["gt_status"] == "invalid" for r in items),
            "boundary_selected": sum(r["boundary_selected"] for r in items),
            "numeric_valid": {name: sum(r["gt_status"] == "valid" and r[name + "_valid"] for r in items)
                              for name in NUMERIC_METHODS},
            "numeric_output_non_null_all_frames": {name: sum(r[name + "_valid"] for r in items)
                                                    for name in NUMERIC_METHODS},
            "early_score_valid": {name: sum(r[name + "_score_valid"] for r in items) for name in SCORE_METHODS},
            "style_predictions": dict(sorted(Counter(r["predicted_style"] for r in items).items())),
            "color_predictions": dict(sorted(Counter(r["predicted_color"] for r in items).items())),
            "style_metadata_agreement_proxy": sum(r["predicted_style"] == r["metadata_style"] for r in items),
            "color_metadata_agreement_proxy": sum(r["predicted_color"] == r["metadata_color"] for r in items),
            "human_verified": False,
            "legal_evaluated": sum(r["legal_decision"] != "not_evaluated" for r in items),
        }

    selected = []
    for (stratum, category), items in sorted(cases.items()):
        ranked = sorted(items, key=lambda r: (
            hashlib.sha256(f"{SELECTION_SEED}:{category}:{r['sample_id']}".encode()).hexdigest(), r["sample_id"]
        ))
        selected.extend({"stratum": stratum, "category": category, "sample_id": r["sample_id"],
                         "image_path": r["image_path"], "image_sha256": r["image_sha256"]}
                        for r in ranked[:max_cases_per_stratum])
    return {"summary": counts(diagnostics),
            "by_scenario_side": {key: counts(items) for key, items in sorted(by_stratum.items())},
            "rows": sorted(diagnostics, key=lambda r: r["sample_id"]),
            "case_index": selected,
            "selection": {"seed": SELECTION_SEED, "max_cases_per_stratum": max_cases_per_stratum,
                          "rule": "sha256(seed:category:sample_id) ascending per scenario/side/category"}}


def write_audit(summary_path: Path, records_path: Path, capture_root: Path, output_dir: Path,
                *, max_cases_per_stratum: int = 4) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = load_frozen_records(records_path, summary)
    capture = capture_root / "capture_report.json"
    inventory = capture_root / "route_inventory.json"
    inference = capture_root / "predictions/clrnet/inference_manifest.json"
    for path, key in ((capture, "capture_report_sha256"), (inventory, "route_inventory_sha256"),
                      (inference, "inference_manifest_sha256")):
        if _sha(path) != summary[key]:
            raise RuntimeError(f"frozen source hash mismatch: {path.name}")
    cap = json.loads(capture.read_text(encoding="utf-8"))
    predictions = sorted(p for p in inference.parent.glob("*.json") if p.name != inference.name)
    manifest = validate_inference_binding(capture_root, cap, predictions)
    if manifest["model_sha256"] != summary["frozen_model_sha256"]:
        raise RuntimeError("frozen model hash mismatch")
    if {p.stem for p in predictions} != {r["sample_id"] for r in rows}:
        raise RuntimeError("prediction/sample identity mismatch")
    result = audit_records(rows, max_cases_per_stratum=max_cases_per_stratum)
    for name in NUMERIC_METHODS:
        if result["summary"]["numeric_valid"][name] != summary["numeric"][name]["valid"]:
            raise RuntimeError(f"numeric scored count mismatch: {name}")
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "error_taxonomy.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    (output_dir / "case_index.json").write_text(json.dumps(result["case_index"], indent=2) + "\n", encoding="utf-8")
    report = {
        "schema": "quan-continuous-r0-audit-v1", "status": "diagnostic_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "frozen CARLA pilot observable symptoms, no causal/road/legal accuracy",
        "sources": {"summary_path": str(summary_path), "summary_sha256": _sha(summary_path),
                    "records_path": str(records_path), "records_sha256": _sha(records_path),
                    "capture_report_sha256": _sha(capture), "route_inventory_sha256": _sha(inventory),
                    "inference_manifest_sha256": _sha(inference),
                    "model_sha256": manifest["model_sha256"]},
        "counts": result["summary"], "by_scenario_side": result["by_scenario_side"],
        "case_selection": result["selection"], "case_count": len(result["case_index"]),
        "files": {"error_taxonomy.csv": _sha(output_dir / "error_taxonomy.csv"),
                  "case_index.json": _sha(output_dir / "case_index.json")},
        "limitations": ["No image bytes rehashed in R0; original evaluator validated them at freeze time",
                        "No overlay or human annotation yet; detector/association causes remain undetermined",
                        "Metadata comparison is simulator proxy only, confounded by route and side"],
    }
    (output_dir / "diagnostic_manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                           encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cases-per-stratum", type=int, default=4)
    args = parser.parse_args()
    report = write_audit(args.summary, args.records, args.capture_root, args.output_dir,
                         max_cases_per_stratum=args.max_cases_per_stratum)
    print(json.dumps({"status": report["status"], "counts": report["counts"],
                      "case_count": report["case_count"], "output_dir": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
