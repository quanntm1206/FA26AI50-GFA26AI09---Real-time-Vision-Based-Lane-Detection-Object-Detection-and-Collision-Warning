"""Fuse public lane-model predictions without classical or human-review fallbacks."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from adas_baselines.lane.legal import BoundaryGroup, LaneLegalFrame, LaneMarking


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain JSON objects")
    return rows


def _index(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or not image_id or image_id in result:
            raise ValueError(f"{path} contains a missing or duplicate image_id")
        result[image_id] = row
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resample(points: Sequence[Sequence[float]], count: int = 32) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("lane points must be a finite Nx2 array")
    distances = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    if cumulative[-1] <= 0:
        raise ValueError("lane points must span a non-zero distance")
    targets = np.linspace(0.0, cumulative[-1], count)
    return np.column_stack(
        (np.interp(targets, cumulative, values[:, 0]), np.interp(targets, cumulative, values[:, 1]))
    )


def _distance(first: Mapping[str, Any], second: Mapping[str, Any], *, width: int, height: int) -> float:
    left, right = _resample(first["points_px"]), _resample(second["points_px"])
    forward = np.linalg.norm(left - right, axis=1).mean()
    reverse = np.linalg.norm(left - right[::-1], axis=1).mean()
    return float(min(forward, reverse) / math.hypot(width, height))


def _valid_lane(lane: Mapping[str, Any], *, width: int, height: int) -> bool:
    try:
        points = np.asarray(lane["points_px"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return False
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        return False
    if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height):
        return False
    return float(np.ptp(points[:, 1])) >= height * 0.15


def cluster_lane_predictions(
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    width: int,
    height: int,
    threshold: float = 0.08,
) -> list[dict[str, Any]]:
    candidates = sorted(
        (
            (model_id, dict(lane))
            for model_id, lanes in predictions.items()
            for lane in lanes
            if _valid_lane(lane, width=width, height=height)
        ),
        key=lambda value: float(value[1].get("confidence", 0.0)),
        reverse=True,
    )
    clusters: list[dict[str, Any]] = []
    for model_id, lane in candidates:
        compatible = []
        for cluster_index, cluster in enumerate(clusters):
            if model_id in cluster["members"]:
                continue
            distance = min(
                _distance(lane, member, width=width, height=height)
                for member in cluster["members"].values()
            )
            if distance <= threshold:
                compatible.append((distance, cluster_index))
        if compatible:
            _, cluster_index = min(compatible)
            clusters[cluster_index]["members"][model_id] = lane
        else:
            clusters.append({"members": {model_id: lane}})
    result = []
    for cluster in clusters:
        members = cluster["members"]
        chosen_model, chosen_lane = max(
            members.items(), key=lambda value: float(value[1].get("confidence", 0.0))
        )
        result.append(
            {
                "lane": chosen_lane,
                "support": len(members),
                "models": sorted(members),
                "representative_model": chosen_model,
                "confidence": round(
                    float(np.mean([float(lane.get("confidence", 0.0)) for lane in members.values()])), 6
                ),
            }
        )
    return sorted(result, key=lambda value: (value["support"], value["confidence"]), reverse=True)


def _x_at_y(lane: Mapping[str, Any], y: float) -> float:
    points = np.asarray(lane["points_px"], dtype=np.float64)
    order = np.argsort(points[:, 1])
    points = points[order]
    unique_y, indices = np.unique(points[:, 1], return_index=True)
    return float(np.interp(y, unique_y, points[indices, 0]))


def _lanes_cross(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    first_points = np.asarray(first["points_px"], dtype=np.float64)
    second_points = np.asarray(second["points_px"], dtype=np.float64)
    start = max(float(first_points[:, 1].min()), float(second_points[:, 1].min()))
    end = min(float(first_points[:, 1].max()), float(second_points[:, 1].max()))
    if end <= start:
        return False
    differences = np.array([_x_at_y(first, y) - _x_at_y(second, y) for y in np.linspace(start, end, 16)])
    nonzero = differences[np.abs(differences) > 1e-6]
    return len(nonzero) >= 2 and bool(np.any(nonzero > 0) and np.any(nonzero < 0))


def reject_crossing_clusters(
    clusters: Sequence[Mapping[str, Any]], *, width: int, height: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    ordered = sorted(
        (dict(cluster) for cluster in clusters),
        key=lambda value: (int(value["support"]), float(value["confidence"])),
        reverse=True,
    )
    for cluster in ordered:
        if cluster["support"] < 2:
            rejected.append({**cluster, "rejection_reason": "single_model_only"})
        elif not _valid_lane(cluster["lane"], width=width, height=height):
            rejected.append({**cluster, "rejection_reason": "invalid_geometry"})
        elif any(_lanes_cross(cluster["lane"], existing["lane"]) for existing in accepted):
            rejected.append({**cluster, "rejection_reason": "lane_crossing"})
        else:
            accepted.append(cluster)
    return accepted, rejected


def _model_provenance(indexed_predictions: Sequence[dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    models = []
    for values in indexed_predictions:
        model = next(iter(values.values())).get("model")
        if not isinstance(model, dict) or not isinstance(model.get("model_id"), str):
            raise ValueError("predictions are missing model provenance")
        models.append(model)
    model_ids = [model["model_id"] for model in models]
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("prediction files must use distinct model IDs")
    return models


def fuse_public_ensemble(
    manifest_path: str | Path,
    prediction_paths: Sequence[str | Path],
    *,
    output_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    manifest_file = Path(manifest_path)
    output_file, report_file = Path(output_path), Path(report_path)
    manifest = _read_jsonl(manifest_file)
    if any(row.get("proposed_split") == "test" or row.get("split") == "test" for row in manifest):
        raise ValueError("sealed test images are not allowed in the public-model pilot")
    indexed = [_index(Path(path)) for path in prediction_paths]
    if not indexed:
        raise ValueError("at least one prediction file is required")
    manifest_ids = {row["image_id"] for row in manifest}
    if any(set(values) != manifest_ids for values in indexed):
        raise ValueError("prediction image IDs must exactly match the selected manifest")
    models = _model_provenance(indexed)
    quality_counts: Counter[str] = Counter()
    rejection_counts: Counter[str] = Counter()
    output_rows = []
    adjudication = []
    consensus_frames = 0
    for row in manifest:
        image_id = row["image_id"]
        width, height = int(row["width"]), int(row["height"])
        by_model = {
            model["model_id"]: values[image_id].get("lanes", [])
            for model, values in zip(models, indexed, strict=True)
        }
        clusters = cluster_lane_predictions(by_model, width=width, height=height)
        accepted, rejected = reject_crossing_clusters(clusters, width=width, height=height)
        for value in rejected:
            rejection_counts[value["rejection_reason"]] += 1
        if accepted:
            consensus_frames += 1
            quality_tier = "high" if min(cluster["support"] for cluster in accepted) >= 3 else "medium"
        elif clusters:
            quality_tier = "low"
        else:
            quality_tier = "unresolved"
        quality_counts[quality_tier] += 1
        accepted = sorted(
            accepted,
            key=lambda cluster: max(cluster["lane"]["points_px"], key=lambda point: point[1])[0],
        )
        bottom_x = [max(cluster["lane"]["points_px"], key=lambda point: point[1])[0] for cluster in accepted]
        left = [index for index, value in enumerate(bottom_x) if value < width / 2]
        right = [index for index, value in enumerate(bottom_x) if value >= width / 2]
        ego_left = max(left, key=lambda index: bottom_x[index]) if left else None
        ego_right = min(right, key=lambda index: bottom_x[index]) if right else None
        markings = []
        groups = []
        cluster_metadata = []
        for index, cluster in enumerate(accepted, start=1):
            lane_index = index - 1
            marking_id, group_id = f"public-lane-{index:02d}", f"public-group-{index:02d}"
            relation = "left_boundary" if lane_index == ego_left else "right_boundary" if lane_index == ego_right else "other"
            points = tuple((float(x), float(y)) for x, y in cluster["lane"]["points_px"])
            markings.append(
                LaneMarking(
                    marking_id=marking_id,
                    boundary_group_id=group_id,
                    polyline_px=points,
                    color="unknown",
                    style="unknown",
                    occluded=False,
                    truncated=any(y <= height * 0.5 for _, y in points),
                    review_status="pending",
                    image_size=(width, height),
                )
            )
            groups.append(
                BoundaryGroup(
                    boundary_group_id=group_id,
                    marking_ids=(marking_id,),
                    multiplicity="single",
                    ego_relation=relation,
                    ego_side_marking_id=marking_id if relation != "other" else None,
                    direction_role="unknown",
                )
            )
            cluster_metadata.append(
                {
                    "support": cluster["support"],
                    "models": cluster["models"],
                    "representative_model": cluster["representative_model"],
                    "confidence": cluster["confidence"],
                }
            )
        frame = LaneLegalFrame(image_id, width, height, tuple(markings), tuple(groups))
        contributing_ids = sorted({model_id for cluster in accepted for model_id in cluster["models"]})
        model_by_id = {model["model_id"]: model for model in models}
        machine_annotation = {
            "human_verified": False,
            "models": models,
            "clusters": cluster_metadata,
            "geometry_sources": ["public_model_consensus"] * len(markings),
            "legal_semantics_policy": "unknown-until-human-review",
            "quality_tier": quality_tier,
            "training_eligible": quality_tier in {"high", "medium"},
        }
        if len(contributing_ids) >= 2:
            machine_annotation["primary_model"] = model_by_id[contributing_ids[0]]
            machine_annotation["review_model"] = model_by_id[contributing_ids[1]]
        output_rows.append(
            {
                **row,
                "annotation_status": "machine_provisional",
                "markings": [value.to_dict() for value in frame.markings],
                "boundary_groups": [value.to_dict() for value in frame.boundary_groups],
                "machine_annotation": machine_annotation,
            }
        )
        adjudication.append(
            {
                "image_id": image_id,
                "clusters": [
                    {
                        "support": value["support"],
                        "models": value["models"],
                        "confidence": value["confidence"],
                        "rejection_reason": value["rejection_reason"],
                    }
                    for value in rejected
                ],
            }
        )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    result = {
        "status": "PASS",
        "release_class": "machine-reviewed/provisional",
        "human_verified": False,
        "manifest": str(manifest_file.resolve()),
        "images": len(output_rows),
        "models": models,
        "quality_tiers": dict(sorted(quality_counts.items())),
        "frames_with_two_model_consensus": consensus_frames,
        "two_model_consensus_ratio": consensus_frames / len(output_rows),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "adjudication": adjudication,
        "output": str(output_file.resolve()),
        "output_sha256": _sha256(output_file),
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = fuse_public_ensemble(
        args.manifest, args.prediction, output_path=args.output, report_path=args.report
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
