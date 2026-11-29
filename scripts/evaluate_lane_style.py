"""Evaluate deterministic H0 lane style on human-approved validation labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from adas_baselines.lane.legal import (
    BoundaryGroup,
    LaneMarking,
    classify_lane_warning,
    derive_legal_decision,
)
from adas_baselines.lane.legal_style import STYLE_LABELS, TemporalStyleAggregator, classify_lane_style


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path} line {line_number} must contain an object")
        rows.append(value)
    return rows


def _safe_image_path(root: Path, relative_path: Any) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("approved row is missing image_path")
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"image_path escapes data root: {relative_path}") from error
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _classification_metrics(samples: Sequence[Mapping[str, Any]], prediction_field: str) -> dict[str, Any]:
    support = Counter(str(sample["ground_truth"]) for sample in samples if sample.get("ground_truth") in STYLE_LABELS)
    per_class: dict[str, dict[str, float | int]] = {}
    for label in STYLE_LABELS:
        true_positive = sum(sample.get("ground_truth") == label and sample.get(prediction_field) == label for sample in samples)
        false_positive = sum(sample.get("ground_truth") != label and sample.get(prediction_field) == label for sample in samples)
        false_negative = sum(sample.get("ground_truth") == label and sample.get(prediction_field) != label for sample in samples)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support[label],
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    macro_precision = sum(float(per_class[label]["precision"]) for label in STYLE_LABELS) / len(STYLE_LABELS)
    macro_recall = sum(float(per_class[label]["recall"]) for label in STYLE_LABELS) / len(STYLE_LABELS)
    macro_f1 = sum(float(per_class[label]["f1"]) for label in STYLE_LABELS) / len(STYLE_LABELS)
    return {
        "support": {label: support[label] for label in STYLE_LABELS},
        "per_class": per_class,
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(
            sum(sample.get("ground_truth") == sample.get(prediction_field) for sample in samples) / len(samples), 6
        ) if samples else 0.0,
        "unknown_coverage": round(
            sum(sample.get(prediction_field) == "unknown" for sample in samples) / len(samples), 6
        ) if samples else 0.0,
    }


def _reliability(
    samples: Sequence[Mapping[str, Any]],
    prediction_field: str,
    bins: int,
    *,
    confidence_field: str,
) -> tuple[list[dict[str, Any]], float]:
    if bins < 1:
        raise ValueError("reliability_bins must be positive")
    bucketed: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for sample in samples:
        confidence = _finite_number(sample.get(confidence_field, sample.get("confidence")))
        if confidence is None or not 0 <= confidence <= 1:
            raise ValueError("prediction confidence must be finite and within [0, 1]")
        index = min(bins - 1, int(confidence * bins))
        bucketed[index].append((confidence, sample.get("ground_truth") == sample.get(prediction_field)))
    rows: list[dict[str, Any]] = []
    ece = 0.0
    for index, values in enumerate(bucketed):
        lower, upper = index / bins, (index + 1) / bins
        if values:
            mean_confidence = sum(value[0] for value in values) / len(values)
            accuracy = sum(value[1] for value in values) / len(values)
            ece += len(values) / max(1, len(samples)) * abs(accuracy - mean_confidence)
        else:
            mean_confidence = accuracy = None
        rows.append(
            {
                "lower": round(lower, 6),
                "upper": round(upper, 6),
                "count": len(values),
                "mean_confidence": round(mean_confidence, 6) if mean_confidence is not None else None,
                "accuracy": round(accuracy, 6) if accuracy is not None else None,
            }
        )
    return rows, round(ece, 6)


def _temporal_metrics(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    temporal = [sample for sample in samples if sample.get("temporal_prediction") in (*STYLE_LABELS, "unknown")]
    if not temporal:
        return {"status": "not_available", "reason": "no explicit sequence timestamps and lane identities"}
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in temporal:
        grouped[str(sample.get("sequence_id", "unknown"))].append(sample)
    toggles = 0
    duration = 0.0
    for values in grouped.values():
        ordered = sorted(values, key=lambda item: float(item.get("timestamp_s", 0.0)))
        known = [item for item in ordered if item.get("temporal_prediction") in STYLE_LABELS]
        toggles += sum(
            left.get("temporal_prediction") != right.get("temporal_prediction")
            for left, right in zip(known, known[1:])
        )
        if len(ordered) >= 2:
            duration += max(0.0, float(ordered[-1].get("timestamp_s", 0.0)) - float(ordered[0].get("timestamp_s", 0.0)))
    stable_times = [
        float(value)
        for sample in temporal
        if (value := _finite_number(sample.get("time_to_stable_s"))) is not None
    ]
    return {
        "status": "available",
        "sequences": len(grouped),
        "toggles": toggles,
        "observed_duration_s": round(duration, 6),
        "toggle_rate_per_minute": round(toggles / duration * 60.0, 6) if duration > 0 else None,
        "mean_time_to_stable_s": round(sum(stable_times) / len(stable_times), 6) if stable_times else None,
        "time_to_stable_observations": len(stable_times),
    }


def _warning_metrics(samples: Sequence[Mapping[str, Any]], predicted_warning_field: str) -> dict[str, Any]:
    values = [
        sample
        for sample in samples
        if isinstance(sample.get("ground_truth_warning"), str)
        and isinstance(sample.get(predicted_warning_field), str)
    ]
    if not values:
        return {"status": "not_available", "reason": "no signed intrusion evidence"}
    negatives = [sample for sample in values if sample["ground_truth_warning"] == "none"]
    false_warnings = sum(
        sample["ground_truth_warning"] == "none" and sample[predicted_warning_field] not in {"none", "unknown"}
        for sample in values
    )
    return {
        "status": "available",
        "evaluated": len(values),
        "negative_opportunities": len(negatives),
        "false_warnings": false_warnings,
        "false_warning_rate": round(false_warnings / len(negatives), 6) if negatives else None,
        "false_warning_fraction": round(false_warnings / len(values), 6),
    }


def summarize_style_predictions(
    samples: Sequence[Mapping[str, Any]],
    *,
    prediction_field: str,
    reliability_bins: int = 10,
) -> dict[str, Any]:
    """Summarize classification, abstention, calibration, stability, and warning risk."""

    filtered = [sample for sample in samples if sample.get("ground_truth") in STYLE_LABELS]
    metrics = _classification_metrics(filtered, prediction_field)
    accepted = [sample for sample in filtered if sample.get(prediction_field) in STYLE_LABELS]
    confidence_field = "temporal_confidence" if prediction_field == "temporal_prediction" else "confidence"
    reliability, ece = _reliability(
        accepted,
        prediction_field,
        reliability_bins,
        confidence_field=confidence_field,
    )
    metrics["reliability_bins"] = reliability
    metrics["ece"] = ece
    metrics["reliability_evaluated"] = len(accepted)
    metrics["reliability_scope"] = "accepted_non_unknown"
    metrics["temporal"] = _temporal_metrics(filtered)
    warning_field = "temporal_predicted_warning" if prediction_field == "temporal_prediction" else "predicted_warning"
    if warning_field == "temporal_predicted_warning" and not any(warning_field in sample for sample in filtered):
        warning_field = "predicted_warning"
    metrics["legal_warning"] = _warning_metrics(filtered, warning_field)
    return metrics


def _warning_pair(
    row: Mapping[str, Any],
    marking_data: Mapping[str, Any],
    predicted_style: str,
) -> tuple[str | None, str | None]:
    intrusion_by_group = row.get("signed_intrusion_m_by_group")
    group_id = marking_data.get("boundary_group_id")
    if not isinstance(intrusion_by_group, Mapping) or group_id not in intrusion_by_group:
        return None, None
    intrusion = _finite_number(intrusion_by_group[group_id])
    if intrusion is None:
        return None, None
    groups = row.get("boundary_groups")
    if not isinstance(groups, list):
        return None, None
    group_data = next((item for item in groups if isinstance(item, Mapping) and item.get("boundary_group_id") == group_id), None)
    if group_data is None:
        return None, None
    if group_data.get("ego_side_marking_id") != marking_data.get("marking_id"):
        return None, None
    width, height = row.get("width"), row.get("height")
    if not isinstance(width, int) or not isinstance(height, int):
        return None, None
    actual = LaneMarking.from_dict(marking_data, image_size=(width, height))
    predicted_dict = dict(marking_data)
    predicted_dict["style"] = predicted_style
    predicted = LaneMarking.from_dict(predicted_dict, image_size=(width, height))
    group = BoundaryGroup.from_dict(group_data)
    actual_decision = derive_legal_decision(str(row.get("image_id")), group, {actual.marking_id: actual})
    predicted_decision = derive_legal_decision(str(row.get("image_id")), group, {predicted.marking_id: predicted})
    return (
        classify_lane_warning(actual_decision, signed_intrusion_m=intrusion),
        classify_lane_warning(predicted_decision, signed_intrusion_m=intrusion),
    )


def evaluate_lane_style(
    manifest_path: str | Path,
    *,
    data_root: str | Path,
    output_dir: str | Path,
    split: str = "val",
    reliability_bins: int = 10,
    temporal_window_seconds: float = 1.0,
) -> dict[str, Any]:
    """Evaluate H0/H0-T without reading the sealed test split."""

    if split == "test":
        raise ValueError("sealed test split cannot be opened by validation evaluation")
    if split != "val":
        raise ValueError("lane style selection is restricted to the val split")
    manifest = Path(manifest_path)
    root = Path(data_root)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(manifest)
    selected = [row for row in rows if row.get("split") == split and row.get("annotation_status") == "approved"]
    raw_samples: list[dict[str, Any]] = []
    prediction_objects: list[Any] = []
    sample_contexts: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    temporal_inputs: list[tuple[float, str, int]] = []

    for row in selected:
        image = _read_image(_safe_image_path(root, row.get("image_path")))
        image_id = row.get("image_id")
        markings = row.get("markings")
        if not isinstance(image_id, str) or not isinstance(markings, list):
            raise ValueError("approved row is missing image_id or markings")
        timestamp = _finite_number(row.get("timestamp_s"))
        sequence_id = row.get("sequence_id")
        track_ids = row.get("lane_track_ids")
        for marking in markings:
            if not isinstance(marking, Mapping) or marking.get("review_status") != "approved":
                continue
            ground_truth = marking.get("style")
            if ground_truth not in STYLE_LABELS:
                continue
            points = marking.get("polyline_px")
            if not isinstance(points, list):
                raise ValueError(f"{image_id} contains an approved marking without polyline_px")
            prediction = classify_lane_style(image, points)
            ground_warning, predicted_warning = _warning_pair(row, marking, prediction.style)
            sample: dict[str, Any] = {
                "image_id": image_id,
                "marking_id": marking.get("marking_id"),
                "ground_truth": ground_truth,
                "frame_prediction": prediction.style,
                "confidence": prediction.confidence,
                "color_prediction": prediction.color,
                "color_confidence": prediction.color_confidence,
                "abstention_reason": prediction.abstention_reason,
                "features": prediction.features.to_dict(),
                "ground_truth_warning": ground_warning,
                "predicted_warning": predicted_warning,
            }
            raw_samples.append(sample)
            prediction_objects.append(prediction)
            sample_contexts.append((row, marking))
            if timestamp is not None and isinstance(sequence_id, str) and sequence_id.strip() and isinstance(track_ids, Mapping):
                track_id = track_ids.get(marking.get("marking_id"))
                if isinstance(track_id, str) and track_id.strip():
                    sample["sequence_id"] = f"{sequence_id}:{track_id}"
                    sample["timestamp_s"] = timestamp
                    temporal_inputs.append((timestamp, f"{sequence_id}:{track_id}", len(raw_samples) - 1))

    if temporal_inputs:
        aggregator = TemporalStyleAggregator(window_seconds=temporal_window_seconds)
        for _, track_id, sample_index in sorted(temporal_inputs):
            sample = raw_samples[sample_index]
            prediction = prediction_objects[sample_index]
            temporal = aggregator.update(track_id, prediction, timestamp_s=float(sample["timestamp_s"]))
            sample["temporal_prediction"] = temporal.style
            sample["temporal_confidence"] = temporal.confidence
            sample["time_to_stable_s"] = temporal.time_to_stable_s
            sample["temporal_switched"] = temporal.switched
            row, marking = sample_contexts[sample_index]
            _, temporal_warning = _warning_pair(row, marking, temporal.style)
            sample["temporal_predicted_warning"] = temporal_warning

    predictions_path = destination / "predictions.jsonl"
    predictions_path.write_text(
        "".join(json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n" for sample in raw_samples),
        encoding="utf-8",
    )
    report: dict[str, Any] = {
        "schema_version": "lane-style-evaluation-v1",
        "method": "H0 deterministic photometric/run-length/periodicity features",
        "config": {
            "reliability_bins": reliability_bins,
            "temporal_window_seconds": temporal_window_seconds,
            "test_split_access": "disabled",
        },
        "split": split,
        "evaluated_markings": len(raw_samples),
        "data_provenance": {
            "manifest": str(manifest.resolve()),
            "manifest_sha256": _sha256(manifest),
            "data_root": str(root.resolve()),
        },
        "artifacts": {"predictions": str(predictions_path.resolve())},
    }
    if not raw_samples:
        report.update({"status": "incomplete", "blockers": ["no human-approved val markings"]})
    else:
        report["status"] = "complete"
        report["frame_h0"] = summarize_style_predictions(
            raw_samples, prediction_field="frame_prediction", reliability_bins=reliability_bins
        )
        temporal_samples = [sample for sample in raw_samples if "temporal_prediction" in sample]
        report["temporal_h0_t"] = (
            summarize_style_predictions(
                temporal_samples, prediction_field="temporal_prediction", reliability_bins=reliability_bins
            )
            if temporal_samples
            else {"status": "not_available", "reason": "manifest lacks explicit sequence_id, timestamp_s, and lane_track_ids"}
        )
    report_path = destination / "evaluation_report.json"
    report["artifacts"]["report"] = str(report_path.resolve())
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--reliability-bins", type=int, default=10)
    parser.add_argument("--temporal-window-seconds", type=float, default=1.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = evaluate_lane_style(
        args.manifest,
        data_root=args.data_root,
        output_dir=args.output_dir,
        split=args.split,
        reliability_bins=args.reliability_bins,
        temporal_window_seconds=args.temporal_window_seconds,
    )
    print(json.dumps({key: report[key] for key in ("status", "split", "evaluated_markings")}, indent=2))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
