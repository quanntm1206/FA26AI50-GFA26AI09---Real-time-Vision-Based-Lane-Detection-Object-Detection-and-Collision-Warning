"""Conservatively audit lane geometry before it enters a training-eligible release."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class AuditThresholds:
    min_vertical_span_ratio: float = 0.18
    min_bottom_reach_ratio: float = 0.90
    max_curve_residual_p90_ratio: float = 0.008
    max_edge_median_px: float = 5.0
    max_edge_p90_px: float = 20.0
    min_color_support_ratio: float = 0.35
    min_lane_separation_ratio: float = 0.025
    min_public_model_support: int = 2


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain JSON objects")
    return rows


def _index(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {row.get("image_id"): row for row in rows}
    if None in result or len(result) != len(rows):
        raise ValueError("manifest contains a missing or duplicate image_id")
    return result  # type: ignore[return-value]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_image(path: Path) -> np.ndarray:
    payload = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def _write_image(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix or ".jpg"
    ok, payload = cv2.imencode(suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError(f"cannot encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.tofile(path)


def _sample_polyline(points: np.ndarray) -> np.ndarray:
    samples = []
    for start, end in zip(points[:-1], points[1:]):
        count = max(2, int(np.linalg.norm(end - start) / 2.0))
        samples.append(np.linspace(start, end, count, endpoint=False))
    return np.concatenate(samples) if samples else points


def _x_at_y(points: np.ndarray, y: float) -> float:
    order = np.argsort(points[:, 1])
    ordered = points[order]
    unique_y, indices = np.unique(ordered[:, 1], return_index=True)
    return float(np.interp(y, unique_y, ordered[indices, 0]))


def _lanes_cross(first: np.ndarray, second: np.ndarray) -> bool:
    start = max(float(first[:, 1].min()), float(second[:, 1].min()))
    end = min(float(first[:, 1].max()), float(second[:, 1].max()))
    if end <= start:
        return False
    delta = np.asarray([_x_at_y(first, y) - _x_at_y(second, y) for y in np.linspace(start, end, 24)])
    nonzero = delta[np.abs(delta) > 1e-6]
    return len(nonzero) >= 2 and bool(np.any(nonzero > 0) and np.any(nonzero < 0))


def _minimum_lane_separation(first: np.ndarray, second: np.ndarray, width: int) -> float:
    start = max(float(first[:, 1].min()), float(second[:, 1].min()))
    end = min(float(first[:, 1].max()), float(second[:, 1].max()))
    if end <= start:
        return math.inf
    separation = [abs(_x_at_y(first, y) - _x_at_y(second, y)) / width for y in np.linspace(start, end, 24)]
    return float(np.quantile(separation, 0.25))


def _photometric_maps(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    if np.any(edges):
        edge_distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    else:
        edge_distance = np.full(gray.shape, float(max(gray.shape)), dtype=np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 70) & (hsv[:, :, 2] > 145)
    yellow = (
        (hsv[:, :, 0] >= 12)
        & (hsv[:, :, 0] <= 42)
        & (hsv[:, :, 1] > 55)
        & (hsv[:, :, 2] > 90)
    )
    color_support = cv2.dilate((white | yellow).astype(np.uint8), np.ones((9, 9), np.uint8))
    return edge_distance, color_support


def _lane_metrics(
    image: np.ndarray,
    points: np.ndarray,
    edge_distance: np.ndarray,
    color_support: np.ndarray,
) -> dict[str, float]:
    height, width = image.shape[:2]
    samples = _sample_polyline(points)
    xs = np.clip(np.rint(samples[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(samples[:, 1]).astype(int), 0, height - 1)
    distances = edge_distance[ys, xs]
    degree = min(2, len(points) - 1)
    coefficients = np.polyfit(points[:, 1] / height, points[:, 0] / width, degree)
    fitted = np.polyval(coefficients, points[:, 1] / height)
    residuals = np.abs(fitted - points[:, 0] / width)
    return {
        "vertical_span_ratio": round(float(np.ptp(points[:, 1]) / height), 6),
        "bottom_reach_ratio": round(float(points[:, 1].max() / height), 6),
        "curve_residual_p90_ratio": round(float(np.quantile(residuals, 0.9)), 6),
        "edge_median_px": round(float(np.median(distances)), 6),
        "edge_p90_px": round(float(np.quantile(distances, 0.9)), 6),
        "color_support_ratio": round(float(color_support[ys, xs].mean()), 6),
    }


def evaluate_frame(image: np.ndarray, row: Mapping[str, Any], thresholds: AuditThresholds) -> dict[str, Any]:
    height, width = image.shape[:2]
    if (width, height) != (int(row["width"]), int(row["height"])):
        raise ValueError(f"image dimensions differ from manifest for {row.get('image_id')}")
    edge_distance, color_support = _photometric_maps(image)
    lane_audits = []
    severe_flags: list[str] = []
    warnings: list[str] = []
    points_by_lane: list[np.ndarray] = []
    clusters = row.get("machine_annotation", {}).get("clusters", [])
    promoted = bool(row.get("machine_annotation", {}).get("promotion_policy"))

    for index, marking in enumerate(row.get("markings", [])):
        points = np.asarray(marking.get("polyline_px", []), dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            severe_flags.append("invalid_geometry")
            lane_audits.append({"marking_id": marking.get("marking_id"), "flags": ["invalid_geometry"]})
            continue
        points_by_lane.append(points)
        metrics = _lane_metrics(image, points, edge_distance, color_support)
        flags = []
        if metrics["vertical_span_ratio"] < thresholds.min_vertical_span_ratio:
            flags.append("short_vertical_span")
        if metrics["bottom_reach_ratio"] < thresholds.min_bottom_reach_ratio:
            flags.append("bottom_not_reached")
        if metrics["curve_residual_p90_ratio"] > thresholds.max_curve_residual_p90_ratio:
            flags.append("oscillatory_geometry")
        # A physical lane stripe must be both geometrically edge-aligned and visibly white/yellow.
        # Requiring both prevents curbs, grass borders, and vehicle silhouettes from passing as markings.
        photometric_ok = (
            metrics["edge_median_px"] <= thresholds.max_edge_median_px
            and metrics["edge_p90_px"] <= thresholds.max_edge_p90_px
            and metrics["color_support_ratio"] >= thresholds.min_color_support_ratio
        )
        if not photometric_ok:
            flags.append("weak_photometric_support")
        if promoted:
            cluster = clusters[index] if index < len(clusters) else {}
            if int(cluster.get("support", 0)) < thresholds.min_public_model_support:
                flags.append("weak_model_consensus")
        if metrics["edge_p90_px"] > thresholds.max_edge_p90_px * 0.65:
            warnings.append("marginal_edge_support")
        if metrics["color_support_ratio"] < thresholds.min_color_support_ratio:
            warnings.append("low_lane_color_support")
        severe_flags.extend(flags)
        lane_audits.append({"marking_id": marking.get("marking_id"), "metrics": metrics, "flags": flags})

    if not points_by_lane:
        severe_flags.append("no_lane_geometry")
    for first_index, first in enumerate(points_by_lane):
        for second in points_by_lane[first_index + 1 :]:
            if _lanes_cross(first, second):
                severe_flags.append("lane_crossing")
            elif _minimum_lane_separation(first, second, width) < thresholds.min_lane_separation_ratio:
                severe_flags.append("near_duplicate_lanes")

    severe_flags = sorted(set(severe_flags))
    warnings = sorted(set(warnings))
    return {
        "image_id": row.get("image_id"),
        "verdict": "reject" if severe_flags else "accept",
        "risk_score": len(severe_flags) * 10 + len(warnings),
        "severe_flags": severe_flags,
        "warnings": warnings,
        "lane_audits": lane_audits,
    }


def _has_human_verified_true(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            (key == "human_verified" and item is True) or _has_human_verified_true(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_has_human_verified_true(item) for item in value)
    return False


def _agent_decisions(path: Path | None) -> tuple[set[str], set[str]]:
    if path is None:
        return set(), set()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("human_verified") is True:
        raise ValueError("agent decisions cannot claim human_verified=true")
    accepted, rejected = data.get("accept", []), data.get("reject", [])
    if not isinstance(accepted, list) or any(not isinstance(value, str) for value in accepted):
        raise ValueError("agent decisions 'accept' must be a string list")
    if not isinstance(rejected, list) or any(not isinstance(value, str) for value in rejected):
        raise ValueError("agent decisions 'reject' must be a string list")
    accepted_set, rejected_set = set(accepted), set(rejected)
    if accepted_set & rejected_set:
        raise ValueError("agent decisions cannot both accept and reject an image")
    return accepted_set, rejected_set


def _audit_metadata(audit: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "policy": "independent-photometric-geometry-audit-v1",
        "verdict": audit["verdict"],
        "risk_score": audit["risk_score"],
        "severe_flags": audit["severe_flags"],
        "warnings": audit["warnings"],
        "human_verified": False,
    }
    if audit.get("agent_visual_verdict") in {"accept", "reject"}:
        result["agent_visual_verdict"] = audit["agent_visual_verdict"]
    return result


def _render_review_pages(
    records: Sequence[tuple[dict[str, Any], dict[str, Any], np.ndarray]], output_dir: Path
) -> list[str]:
    if not records:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    card_width, card_height = 320, 190
    columns, rows_per_page = 5, 4
    per_page = columns * rows_per_page
    pages = []
    ordered = sorted(records, key=lambda item: (-int(item[1]["risk_score"]), str(item[0]["image_id"])))
    for page_index in range(0, len(ordered), per_page):
        canvas = np.full((rows_per_page * card_height, columns * card_width, 3), 245, dtype=np.uint8)
        for slot, (row, audit, image) in enumerate(ordered[page_index : page_index + per_page]):
            overlay = image.copy()
            color = (0, 190, 0) if audit["verdict"] == "accept" else (0, 0, 255)
            for marking in row.get("markings", []):
                points = np.asarray(marking.get("polyline_px", []), dtype=np.int32)
                if points.ndim == 2 and len(points) >= 2:
                    cv2.polylines(overlay, [points.reshape(-1, 1, 2)], False, color, 4, cv2.LINE_AA)
            overlay = cv2.resize(overlay, (card_width, card_height - 34), interpolation=cv2.INTER_AREA)
            x = (slot % columns) * card_width
            y = (slot // columns) * card_height
            canvas[y + 34 : y + card_height, x : x + card_width] = overlay
            title = f"{row['image_id']} | {audit['verdict']} | risk={audit['risk_score']}"
            flags = ",".join(audit["severe_flags"][:2]) or ",".join(audit["warnings"][:2]) or "clean"
            cv2.putText(canvas, title[:50], (x + 4, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(canvas, flags[:55], (x + 4, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
        page = output_dir / f"review-page-{page_index // per_page + 1:03d}.jpg"
        _write_image(page, canvas)
        pages.append(str(page.resolve()))
    return pages


def audit_public_ensemble(
    source_manifest_path: str | Path,
    candidate_manifest_path: str | Path,
    *,
    data_root: str | Path,
    output_path: str | Path,
    training_output_path: str | Path,
    audit_path: str | Path,
    review_queue_path: str | Path,
    report_path: str | Path,
    gallery_dir: str | Path | None = None,
    manual_decisions_path: str | Path | None = None,
    thresholds: AuditThresholds | None = None,
) -> dict[str, Any]:
    source_file, candidate_file = Path(source_manifest_path), Path(candidate_manifest_path)
    output_file, training_file = Path(output_path), Path(training_output_path)
    audit_file, queue_file, report_file = Path(audit_path), Path(review_queue_path), Path(report_path)
    root = Path(data_root)
    limits = thresholds or AuditThresholds()
    source_rows = _read_jsonl(source_file)
    candidate_rows = _read_jsonl(candidate_file)
    source_by_id, candidate_by_id = _index(source_rows), _index(candidate_rows)
    if set(source_by_id) != set(candidate_by_id):
        raise ValueError("source and candidate manifests must contain identical image IDs")
    visual_accept, visual_reject = _agent_decisions(Path(manual_decisions_path) if manual_decisions_path else None)
    if not (visual_accept | visual_reject) <= set(candidate_by_id):
        raise ValueError("agent decisions contain image IDs outside the manifest")

    output_rows: list[dict[str, Any]] = []
    safe_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    gallery_records: list[tuple[dict[str, Any], dict[str, Any], np.ndarray]] = []
    counters: Counter[str] = Counter()
    before_tiers: Counter[str] = Counter()
    after_tiers: Counter[str] = Counter()

    for source in source_rows:
        image_id = source["image_id"]
        candidate = candidate_by_id[image_id]
        split = candidate.get("proposed_split") or candidate.get("split")
        old_tier = source.get("machine_annotation", {}).get("quality_tier")
        candidate_tier = candidate.get("machine_annotation", {}).get("quality_tier")
        before_tiers[str(candidate_tier)] += 1
        if split == "test":
            output_rows.append(source)
            after_tiers[str(old_tier)] += 1
            counters["sealed_test"] += 1
            continue
        if candidate_tier not in {"high", "medium"}:
            output_rows.append(candidate)
            after_tiers[str(candidate_tier)] += 1
            counters["not_training_eligible"] += 1
            continue

        image = _load_image(root / str(candidate["image_path"]))
        audit = evaluate_frame(image, candidate, limits)
        if image_id in visual_accept and audit["verdict"] != "accept":
            raise ValueError(f"agent visual acceptance cannot override automated rejection: {image_id}")
        if image_id in visual_accept:
            audit = {**audit, "agent_visual_verdict": "accept"}
            counters["agent_visual_accepts"] += 1
        if image_id in visual_reject:
            audit = {
                **audit,
                "verdict": "reject",
                "risk_score": int(audit["risk_score"]) + 100,
                "severe_flags": sorted(set(audit["severe_flags"]) | {"agent_visual_rejection"}),
                "agent_visual_verdict": "reject",
            }
            counters["manual_rejections"] += 1
            counters["agent_visual_rejections"] += 1
        promoted = bool(candidate.get("machine_annotation", {}).get("promotion_policy"))
        if audit["verdict"] == "accept":
            selected = copy.deepcopy(candidate)
            selected["machine_annotation"]["annotation_accuracy_audit"] = _audit_metadata(audit)
            counters["accepted_promotions" if promoted else "accepted_existing"] += 1
            safe_rows.append(selected)
        elif promoted:
            selected = source
            counters["reverted_promotions"] += 1
        else:
            selected = copy.deepcopy(source)
            selected["machine_annotation"]["quality_tier"] = "low"
            selected["machine_annotation"]["training_eligible"] = False
            selected["machine_annotation"]["annotation_accuracy_audit"] = _audit_metadata(audit)
            counters["downgraded_existing"] += 1
        output_rows.append(selected)
        after_tiers[str(selected.get("machine_annotation", {}).get("quality_tier"))] += 1
        audit_rows.append({**audit, "split": split, "promoted": promoted, "candidate_tier": candidate_tier})
        gallery_records.append((candidate, audit, image))

    human_verified_true = sum(_has_human_verified_true(row) for row in output_rows)
    if human_verified_true:
        raise ValueError("output contains fabricated human_verified=true fields")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    training_file.parent.mkdir(parents=True, exist_ok=True)
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    queue_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    training_file.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in safe_rows),
        encoding="utf-8",
    )
    audit_file.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in audit_rows),
        encoding="utf-8",
    )
    with queue_file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image_id", "verdict", "risk_score", "promoted", "candidate_tier", "severe_flags", "warnings"],
        )
        writer.writeheader()
        for row in sorted(audit_rows, key=lambda value: (-int(value["risk_score"]), str(value["image_id"]))):
            writer.writerow(
                {
                    "image_id": row["image_id"],
                    "verdict": row["verdict"],
                    "risk_score": row["risk_score"],
                    "promoted": row["promoted"],
                    "candidate_tier": row["candidate_tier"],
                    "severe_flags": ";".join(row["severe_flags"]),
                    "warnings": ";".join(row["warnings"]),
                }
            )
    pages = _render_review_pages(gallery_records, Path(gallery_dir)) if gallery_dir else []
    result = {
        "status": "PASS",
        "release_class": "machine-reviewed/provisional",
        "accuracy_claim": "No ground-truth accuracy claim; conservative automated audit plus explicit agent visual rejections.",
        "human_verified": False,
        "human_verified_true": human_verified_true,
        "source_manifest": str(source_file.resolve()),
        "source_manifest_sha256": _sha256(source_file),
        "candidate_manifest": str(candidate_file.resolve()),
        "candidate_manifest_sha256": _sha256(candidate_file),
        "output": str(output_file.resolve()),
        "output_sha256": _sha256(output_file),
        "training_output": str(training_file.resolve()),
        "training_output_sha256": _sha256(training_file),
        "audit": str(audit_file.resolve()),
        "audit_sha256": _sha256(audit_file),
        "review_queue": str(queue_file.resolve()),
        "rows": len(output_rows),
        "training_rows": len(safe_rows),
        "evaluated_rows": len(audit_rows),
        "quality_tiers_before": dict(sorted(before_tiers.items())),
        "quality_tiers_after": dict(sorted(after_tiers.items())),
        "sealed_test_rows_changed": 0,
        "thresholds": asdict(limits),
        "gallery_pages": pages,
        "accepted_promotions": counters["accepted_promotions"],
        "reverted_promotions": counters["reverted_promotions"],
        "accepted_existing": counters["accepted_existing"],
        "downgraded_existing": counters["downgraded_existing"],
        "manual_rejections": counters["manual_rejections"],
        "agent_visual_accepts": counters["agent_visual_accepts"],
        "agent_visual_rejections": counters["agent_visual_rejections"],
        **dict(sorted(counters.items())),
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--review-queue", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gallery-dir", type=Path)
    parser.add_argument("--manual-decisions", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = audit_public_ensemble(
        args.source_manifest,
        args.candidate_manifest,
        data_root=args.data_root,
        output_path=args.output,
        training_output_path=args.training_output,
        audit_path=args.audit,
        review_queue_path=args.review_queue,
        report_path=args.report,
        gallery_dir=args.gallery_dir,
        manual_decisions_path=args.manual_decisions,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
