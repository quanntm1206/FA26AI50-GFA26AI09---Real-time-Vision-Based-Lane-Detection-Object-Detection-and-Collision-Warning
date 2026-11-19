#!/usr/bin/env python3
"""Audit association, projected-bbox, and oracle validity for Fly-Looming V11."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adas_baselines.depth.ttc import DistanceObservation, estimate_ttc  # noqa: E402


def bbox_is_clipped(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
    *,
    tolerance_px: float,
) -> bool:
    if len(bbox) != 4 or image_width <= 0 or image_height <= 0:
        raise ValueError("bbox and image dimensions must be valid")
    tolerance = float(tolerance_px)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance_px must be finite and non-negative")
    left, top, right, bottom = (float(value) for value in bbox)
    return (
        left <= tolerance
        or top <= tolerance
        or right >= float(image_width) - tolerance
        or bottom >= float(image_height) - tolerance
    )


def association_chain_stats(
    rows: Sequence[Mapping[str, Any]], *, nominal_max_gap_seconds: float
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    duplicate_tokens = len(rows) - len({str(row["annotation_token"]) for row in rows})
    for row in rows:
        grouped[(str(row["scene_token"]), str(row["instance_token"]))].append(row)
    mismatch_count = 0
    long_gap_count = 0
    gaps: list[float] = []
    link_count = 0
    for track_rows in grouped.values():
        ordered = sorted(track_rows, key=lambda item: float(item["timestamp_seconds"]))
        for previous, current in zip(ordered, ordered[1:]):
            link_count += 1
            gap = float(current["timestamp_seconds"]) - float(previous["timestamp_seconds"])
            gaps.append(gap)
            if gap > float(nominal_max_gap_seconds):
                long_gap_count += 1
            if (
                str(previous.get("next_annotation_token") or "")
                != str(current["annotation_token"])
                or str(current.get("previous_annotation_token") or "")
                != str(previous["annotation_token"])
            ):
                mismatch_count += 1
    return {
        "row_count": len(rows),
        "track_count": len(grouped),
        "duplicate_annotation_count": duplicate_tokens,
        "link_count": link_count,
        "mismatch_count": mismatch_count,
        "mismatch_rate": mismatch_count / link_count if link_count else 0.0,
        "long_gap_count": long_gap_count,
        "long_gap_rate": long_gap_count / link_count if link_count else 0.0,
        "median_gap_seconds": statistics.median(gaps) if gaps else None,
        "p95_gap_seconds": _quantile(gaps, 0.95) if gaps else None,
        "maximum_gap_seconds": max(gaps) if gaps else None,
    }


def pearson_correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right):
        raise ValueError("correlation inputs must have identical lengths")
    if len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value * value for value in left_centered)
        * sum(value * value for value in right_centered)
    )
    if denominator <= 0.0:
        return None
    return sum(a * b for a, b in zip(left_centered, right_centered, strict=True)) / denominator


def run_audit(*, config_path: Path, run_id: str) -> Path:
    config = _read_json(config_path)
    if config.get("protocol_version") != "v11":
        raise ValueError("measurement-validity audit requires protocol_version v11")
    for key, value in config["sources"].items():
        if key.endswith("_sha256"):
            continue
        expected = config["sources"].get(f"{key}_sha256")
        if expected is not None:
            _verify_sha256(ROOT / value, expected)

    audit = _read_json(ROOT / config["sources"]["protocol_audit"])
    if audit.get("sealed_validation_consumed"):
        raise ValueError("sealed validation must remain unopened")
    dev_scenes = set(audit["research_dev_scene_tokens"])
    front_rows = [
        row
        for row in _read_jsonl(ROOT / config["sources"]["front_sample_data"])
        if row["scene_token"] in dev_scenes
    ]
    track_rows = [
        row
        for row in _read_jsonl(ROOT / config["sources"]["keyframe_tracks"])
        if row["scene_token"] in dev_scenes
    ]
    oracle_rows = [
        row
        for row in _read_jsonl(ROOT / config["sources"]["oracle_events"])
        if row["scene_token"] in dev_scenes
    ]
    predictions = {
        row["annotation_token"]: row
        for row in _read_jsonl(ROOT / config["sources"]["v8_predictions"])
        if row["scene_token"] in dev_scenes
    }
    dimensions = {
        row["token"]: (int(row["width"]), int(row["height"])) for row in front_rows
    }
    tracks_by_key: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in track_rows:
        tracks_by_key[(row["scene_token"], row["instance_token"])].append(row)
    index_by_annotation: dict[str, tuple[list[Mapping[str, Any]], int]] = {}
    for rows in tracks_by_key.values():
        rows.sort(key=lambda item: float(item["timestamp_seconds"]))
        for index, row in enumerate(rows):
            index_by_annotation[str(row["annotation_token"])] = (rows, index)

    protocol = config["audit_protocol"]
    association = association_chain_stats(
        track_rows,
        nominal_max_gap_seconds=float(protocol["nominal_max_gap_seconds"]),
    )
    measurements: list[dict[str, Any]] = []
    for event in oracle_rows:
        annotation = str(event["annotation_token"])
        feature = predictions.get(annotation)
        location = index_by_annotation.get(annotation)
        width_height = dimensions.get(str(event["sample_data_token"]))
        if location is None or width_height is None:
            continue
        track_history, index = location
        rate_raw = None if feature is None else feature.get("bbox_rate")
        rate = None if rate_raw is None else float(rate_raw)
        target_rate = 1.0 / float(event["oracle_ttc_seconds"])
        finite_rate = rate is not None and math.isfinite(rate)
        positive_rate = finite_rate and rate > 0.0
        clipped = bbox_is_clipped(
            event["bbox"],
            width_height[0],
            width_height[1],
            tolerance_px=float(protocol["image_edge_tolerance_px"]),
        )
        baseline_ttc = _causal_finite_difference_ttc(track_history, index, history_frames=5)
        previous_gap = (
            None
            if index == 0
            else float(event["timestamp_seconds"])
            - float(track_history[index - 1]["timestamp_seconds"])
        )
        measurements.append(
            {
                "annotation_token": annotation,
                "scene_token": event["scene_token"],
                "instance_token": event["instance_token"],
                "object_type": event["object_type"],
                "visibility_token": event["visibility_token"],
                "num_lidar_pts": int(event["num_lidar_pts"]),
                "num_radar_pts": int(event["num_radar_pts"]),
                "bbox_height_px": float(event["bbox_height_px"]),
                "lateral_distance_m": float(event["lateral_distance_m"]),
                "clipped": clipped,
                "previous_gap_seconds": previous_gap,
                "bbox_rate": rate,
                "target_inverse_ttc_rate": target_rate,
                "positive_rate": positive_rate,
                "absolute_rate_error": abs(rate - target_rate) if finite_rate else None,
                "rate_ratio": rate / target_rate if finite_rate else None,
                "oracle_ttc_seconds": float(event["oracle_ttc_seconds"]),
                "causal_finite_difference_ttc_seconds": baseline_ttc,
                "baseline_absolute_error_seconds": (
                    None
                    if baseline_ttc is None
                    else abs(baseline_ttc - float(event["oracle_ttc_seconds"]))
                ),
            }
        )

    finite = [row for row in measurements if row["bbox_rate"] is not None]
    clipped_finite = [row for row in finite if row["clipped"]]
    unclipped_finite = [row for row in finite if not row["clipped"]]
    sign_failures = [row for row in measurements if not row["positive_rate"]]
    clipped_sign_failures = [row for row in sign_failures if row["clipped"]]
    clipped_error = _mean_field(clipped_finite, "absolute_rate_error")
    unclipped_error = _mean_field(unclipped_finite, "absolute_rate_error")
    clipped_error_increase = (
        None
        if clipped_error is None or unclipped_error is None or unclipped_error <= 0.0
        else clipped_error / unclipped_error - 1.0
    )
    clipped_failure_share = (
        len(clipped_sign_failures) / len(sign_failures) if sign_failures else 0.0
    )
    baseline_errors = [
        float(row["baseline_absolute_error_seconds"])
        for row in measurements
        if row["baseline_absolute_error_seconds"] is not None
    ]
    baseline_mae = statistics.fmean(baseline_errors) if baseline_errors else None
    correlation = pearson_correlation(
        [float(row["bbox_rate"]) for row in finite],
        [float(row["target_inverse_ttc_rate"]) for row in finite],
    )
    bootstrap = _cluster_bootstrap_clipping(
        measurements,
        repetitions=int(protocol["bootstrap_repetitions"]),
        seed=int(protocol["bootstrap_seed"]),
    )
    strata = {
        "clipping": _stratify(measurements, lambda row: "clipped" if row["clipped"] else "unclipped"),
        "visibility_token": _stratify(measurements, lambda row: str(row["visibility_token"])),
        "lidar_points": _stratify(
            measurements,
            lambda row: "0" if row["num_lidar_pts"] == 0 else "1-4" if row["num_lidar_pts"] < 5 else "5+",
        ),
        "bbox_height": _stratify(
            measurements,
            lambda row: "25-49" if row["bbox_height_px"] < 50 else "50-99" if row["bbox_height_px"] < 100 else "100+",
        ),
        "object_type": _stratify(measurements, lambda row: str(row["object_type"])),
    }
    gate = {
        "minimum_events": len(measurements) >= int(protocol["minimum_events"]),
        "minimum_scenes": len({row["scene_token"] for row in measurements})
        >= int(protocol["minimum_scenes"]),
        "association_healthy": association["mismatch_rate"]
        <= float(protocol["association_mismatch_rate_max"]),
        "timebase_healthy": association["p95_gap_seconds"] is not None
        and float(association["p95_gap_seconds"])
        <= float(protocol["nominal_max_gap_seconds"]),
        "oracle_control_healthy": baseline_mae is not None
        and baseline_mae <= float(protocol["oracle_baseline_mae_seconds_max"]),
        "clipped_error_increase": clipped_error_increase is not None
        and clipped_error_increase
        >= float(protocol["clipped_error_relative_increase_min"]),
        "clipped_sign_failure_share": clipped_failure_share
        >= float(protocol["clipped_sign_failure_share_min"]),
    }
    gate["hypothesis_supported"] = all(gate.values())
    conclusion = "clipping_supported" if gate["hypothesis_supported"] else "clipping_rejected"
    output = ROOT / config["artifact_root"] / run_id
    output.mkdir(parents=True, exist_ok=False)
    data_manifest = {
        "split": "research_dev",
        "scene_tokens": sorted(dev_scenes),
        "scene_count": len(dev_scenes),
        "track_row_count": len(track_rows),
        "oracle_event_count": len(oracle_rows),
        "measurement_count": len(measurements),
        "sealed_validation_consumed": False,
        "source_hashes": {
            key: value for key, value in config["sources"].items() if key.endswith("_sha256")
        },
    }
    metrics = {
        "association": association,
        "bbox_measurement": {
            "event_count": len(measurements),
            "finite_rate_count": len(finite),
            "positive_rate_count": sum(bool(row["positive_rate"]) for row in measurements),
            "positive_rate_coverage": sum(bool(row["positive_rate"]) for row in measurements)
            / len(measurements),
            "clipped_event_count": sum(bool(row["clipped"]) for row in measurements),
            "clipped_event_fraction": sum(bool(row["clipped"]) for row in measurements)
            / len(measurements),
            "clipped_mean_absolute_rate_error": clipped_error,
            "unclipped_mean_absolute_rate_error": unclipped_error,
            "clipped_error_relative_increase": clipped_error_increase,
            "clipped_sign_failure_share": clipped_failure_share,
            "pearson_rate_vs_inverse_ttc": correlation,
            "median_rate_ratio": statistics.median(
                float(row["rate_ratio"]) for row in finite
            )
            if finite
            else None,
        },
        "oracle_control": {
            "finite_baseline_count": len(baseline_errors),
            "finite_baseline_coverage": len(baseline_errors) / len(measurements),
            "finite_difference_mae_seconds": baseline_mae,
        },
        "bootstrap": bootstrap,
        "strata": strata,
        "gate": gate,
    }
    summary = {
        "schema": "fly_looming_measurement_validity_summary",
        "schema_version": 1,
        "status": "complete",
        "protocol_version": "v11",
        "split": "research_dev",
        "run_id": run_id,
        "revision": _git_revision(),
        "conclusion": conclusion,
        "hypothesis": config["hypothesis"],
        "gate": gate,
        "key_metrics": metrics,
        "sealed_validation_consumed": False,
        "source_hashes": {
            "config_sha256": _sha256(config_path),
            "evaluator_sha256": _sha256(Path(__file__)),
            "data_manifest_sha256": _hash_json(data_manifest),
        },
    }
    _write_json(output / "config.json", config)
    _write_json(output / "hypothesis.json", config["hypothesis"])
    _write_json(output / "data_manifest.json", data_manifest)
    _write_jsonl(output / "measurements.jsonl", measurements)
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "final_summary.json", summary)
    return output


def _causal_finite_difference_ttc(
    track_rows: Sequence[Mapping[str, Any]], index: int, *, history_frames: int
) -> float | None:
    history = track_rows[max(0, index - history_frames + 1) : index + 1]
    if len(history) < 2:
        return None
    base_time = float(history[0]["timestamp_seconds"])
    observations = tuple(
        DistanceObservation(
            timestamp_seconds=float(row["timestamp_seconds"]) - base_time,
            distance_m=float(row["longitudinal_distance_m"]),
        )
        for row in history
    )
    return estimate_ttc(observations, method="finite_difference").ttc_seconds


def _stratify(
    rows: Sequence[Mapping[str, Any]], key_function: Any
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(key_function(row))].append(row)
    result: dict[str, dict[str, Any]] = {}
    for key, group in sorted(groups.items()):
        finite = [row for row in group if row["absolute_rate_error"] is not None]
        result[key] = {
            "count": len(group),
            "positive_rate_coverage": sum(bool(row["positive_rate"]) for row in group)
            / len(group),
            "mean_absolute_rate_error": _mean_field(finite, "absolute_rate_error"),
            "baseline_mae_seconds": _mean_field(group, "baseline_absolute_error_seconds"),
        }
    return result


def _cluster_bootstrap_clipping(
    rows: Sequence[Mapping[str, Any]], *, repetitions: int, seed: int
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["scene_token"])].append(row)
    scenes = sorted(grouped)
    randomizer = random.Random(seed)
    samples: list[float] = []
    for _ in range(repetitions):
        resampled = [row for _scene in scenes for row in grouped[randomizer.choice(scenes)]]
        clipped = [row for row in resampled if row["clipped"] and row["absolute_rate_error"] is not None]
        unclipped = [row for row in resampled if not row["clipped"] and row["absolute_rate_error"] is not None]
        clipped_mean = _mean_field(clipped, "absolute_rate_error")
        unclipped_mean = _mean_field(unclipped, "absolute_rate_error")
        if clipped_mean is not None and unclipped_mean is not None and unclipped_mean > 0.0:
            samples.append(clipped_mean / unclipped_mean - 1.0)
    return {
        "unit": "scene",
        "repetitions_requested": repetitions,
        "repetitions_finite": len(samples),
        "clipped_error_increase_ci95": (
            [_quantile(samples, 0.025), _quantile(samples, 0.975)] if samples else None
        ),
        "seed": seed,
    }


def _mean_field(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return statistics.fmean(values) if values else None


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires values")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), sort_keys=True) + "\n")


def _verify_sha256(path: Path, expected: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _hash_json(value: Any) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/depth/fly_looming_v11.yaml")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    output = run_audit(config_path=args.config, run_id=args.run_id)
    summary = _read_json(output / "final_summary.json")
    print(json.dumps({"run": output.as_posix(), "conclusion": summary["conclusion"], "gate": summary["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
