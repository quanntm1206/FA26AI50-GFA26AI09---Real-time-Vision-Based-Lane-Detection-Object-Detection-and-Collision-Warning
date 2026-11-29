"""Check CARLA protocol alignment and publish honest negative/positive evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _signed(row: dict[str, Any], field: str) -> float | None:
    value = row[field].get(row["side"] + "_clearance_m")
    return -value if value is not None else None


def paired_gap(oracle: dict[str, dict[str, Any]], predicted: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if set(oracle) != set(predicted):
        raise ValueError("oracle and predicted frame IDs differ")
    differences = []
    for sample_id in sorted(oracle):
        base, row = oracle[sample_id], predicted[sample_id]
        if base["image_sha256"] != row["image_sha256"]:
            raise ValueError(f"different source frame for {sample_id}")
        truth = _signed(base, "ground_truth")
        oracle_value = _signed(base, "estimate")
        predicted_value = _signed(row, "estimate")
        if None not in (truth, oracle_value, predicted_value):
            differences.append(abs(predicted_value - truth) - abs(oracle_value - truth))
    return {
        "paired_valid_samples": len(differences),
        "mean_extra_absolute_error_m": sum(differences) / len(differences) if differences else None,
        "claim_scope": "paired valid frames only; abstention reported separately",
    }


def acceptance(metrics: dict[str, Any]) -> dict[str, bool]:
    thresholds = {
        "intrusion_mae_m": ("max", 0.10),
        "intrusion_p95_abs_m": ("max", 0.20),
        "crossing_f1": ("min", 0.90),
        "correction_direction_accuracy": ("min", 0.95),
    }
    outcome = {}
    for key, (direction, limit) in thresholds.items():
        value = metrics.get(key)
        outcome[key] = value is not None and (value <= limit if direction == "max" else value >= limit)
    return outcome


def failure_type(row: dict[str, Any]) -> list[str]:
    truth = _signed(row, "ground_truth")
    predicted = _signed(row, "estimate")
    tags = []
    if predicted is None:
        tags.append("abstention")
        if not row["left_ground_points_m"] or not row["right_ground_points_m"]:
            tags.append("missing_boundary")
    elif truth is not None:
        if abs(predicted - truth) >= 0.20:
            tags.append("large_metric_error")
        if predicted >= 0.05 and truth < 0.05:
            tags.append("false_crossing")
        if predicted < 0.05 and truth >= 0.05:
            tags.append("missed_crossing")
        if row["estimate"].get("time_to_lane_crossing_s") is not None and row["ground_truth"].get("time_to_lane_crossing_s") is not None:
            if abs(row["estimate"]["time_to_lane_crossing_s"] - row["ground_truth"]["time_to_lane_crossing_s"]) > 1:
                tags.append("large_tlc_error")
    if "curve" in row["scenario"]:
        tags.append("curve_context")
    if "slope" in row["scenario"]:
        tags.append("slope_context")
    return tags


def finalize(run_root: Path) -> dict[str, Any]:
    manifest_path = run_root / "manifest.json"
    manifest = load(manifest_path)
    scenario = load(run_root / "manifests/scenarios.json")
    expected = scenario["sample_count_expected"]
    if sha256(run_root / "manifests/scenarios.json") != manifest["scenario_manifest_sha256"]:
        raise RuntimeError("frozen scenario hash mismatch")
    capture = load(run_root / "ground_truth/capture_summary.json")
    if capture["observed"] != expected or not capture["synchronous_mode"] or capture["fixed_delta_seconds"] != manifest["fixed_delta_seconds"]:
        raise RuntimeError("CARLA capture protocol/coverage failed")
    modes = {}
    metrics_by_mode = {}
    for mode in ("oracle", "clrnet", "laneatt"):
        files = sorted((run_root / "predictions" / mode).glob("*.json"))
        if len(files) != expected:
            raise RuntimeError(f"{mode} prediction coverage {len(files)}/{expected}")
        rows = {row["sample_id"]: row for path in files if (row := load(path))}
        if len(rows) != expected:
            raise RuntimeError(f"{mode} duplicate/short sample IDs")
        modes[mode] = rows
        report = load(run_root / "metrics" / f"{mode}_coverage_v2.json")
        if report["sample_count"] != expected or report["scenario_manifest_sha256"] != manifest["scenario_manifest_sha256"]:
            raise RuntimeError(f"{mode} metric manifest mismatch")
        metrics_by_mode[mode] = report["metrics"]
    ids = set(modes["oracle"])
    for mode in ("clrnet", "laneatt"):
        if ids != set(modes[mode]):
            raise RuntimeError(f"{mode} frames differ from oracle")
    gaps = {model: paired_gap(modes["oracle"], modes[model]) for model in ("clrnet", "laneatt")}
    gates = {model: acceptance(metrics_by_mode[model]["overall"]) for model in ("clrnet", "laneatt")}
    gallery = []
    for model in ("clrnet", "laneatt"):
        tagged = defaultdict(list)
        for row in modes[model].values():
            truth = _signed(row, "ground_truth")
            predicted = _signed(row, "estimate")
            severity = abs(predicted - truth) if truth is not None and predicted is not None else -1.0
            for tag in failure_type(row):
                tagged[tag].append((severity, row["sample_id"], row))
        for tag, entries in sorted(tagged.items()):
            entries.sort(key=lambda item: (-item[0], item[1]))
            for _, sample_id, row in entries[:5]:
                image = run_root / "ground_truth/images" / f"{sample_id}.png"
                gallery.append({"model": model, "tag": tag, "sample_id": sample_id,
                                "scenario": row["scenario"], "side": row["side"],
                                "image_path": str(image), "image_sha256": row["image_sha256"],
                                "prediction_path": str(run_root / "predictions" / model / f"{sample_id}.json"),
                                "claim_scope": "posthoc observed symptom; root cause not established"})
    save_new(run_root / "failures/gallery_index.json", {"schema": "carla-lane-failure-gallery-v1", "rows": gallery})
    result = {
        "schema": "lane-carla-metric-summary-v1", "status": "quantitative_complete_negative_result" if not all(all(g.values()) for g in gates.values()) else "quantitative_complete_targets_pass",
        "evidence_domain": "carla", "claim_scope": "simulator_metric_lane_position_only",
        "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path),
        "scenario_manifest_sha256": manifest["scenario_manifest_sha256"],
        "sample_count_per_mode": expected, "scenarios": [route["scenario"] for route in scenario["routes"]],
        "offsets_cm": scenario["offsets_cm"], "sides": scenario["sides"],
        "episodes_per_scenario_offset_side": scenario["episodes_per_scenario_offset_side"],
        "metrics": metrics_by_mode, "oracle_predicted_paired_gap": gaps,
        "acceptance": gates, "failure_gallery_count": len(gallery),
        "raw_record_root": str(run_root / "ground_truth/records"),
        "raw_image_root": str(run_root / "ground_truth/images"),
        "warning_policy": "numeric lane warning remains OFF; A73 physical calibration missing",
        "limitations": ["CARLA simulator domain, not real-world centimet accuracy",
                        "oracle uses in-front OpenDRIVE points even outside rendered image",
                        "three-frame spatially controlled episodes; no long-horizon temporal or IMU ablation",
                        "conditional MAE excludes unknown frames; crossing F1 counts abstained true crossings as FN"],
    }
    save_new(run_root / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    summary = finalize(args.run_root)
    print(json.dumps({"status": summary["status"], "samples": summary["sample_count_per_mode"],
                      "gaps": summary["oracle_predicted_paired_gap"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
