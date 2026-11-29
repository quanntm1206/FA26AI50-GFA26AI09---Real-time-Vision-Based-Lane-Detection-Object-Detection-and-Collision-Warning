"""Build a sealed-test-safe, reproducible Lane Legal human pilot manifest."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_hash(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path} line {line_number} must contain an object")
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or not image_id:
            raise ValueError(f"{path} line {line_number} is missing image_id")
        if image_id in seen:
            raise ValueError(f"{path} contains duplicate image_id: {image_id}")
        seen.add(image_id)
        rows.append(row)
    return rows


def _split(row: dict[str, Any]) -> str:
    value = row.get("split", row.get("proposed_split"))
    if value not in {"train", "val", "test"}:
        raise ValueError(f"{row.get('image_id')} has unsupported split: {value!r}")
    return value


def _scene(row: dict[str, Any]) -> str:
    value = row.get("scene_cluster")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{row.get('image_id')} is missing scene_cluster")
    return value


def _quality(row: dict[str, Any]) -> str:
    machine = row.get("machine_annotation")
    if isinstance(machine, dict) and isinstance(machine.get("quality_tier"), str):
        return machine["quality_tier"]
    return "unknown"


def _style_hints(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted({str(item.get("style", "unknown")) for item in row.get("markings", [])})) or ("unknown",)


def _color_hints(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted({str(item.get("color", "unknown")) for item in row.get("markings", [])})) or ("unknown",)


def _stratum(row: dict[str, Any]) -> tuple[Any, ...]:
    markings = row.get("markings", [])
    lane_count = len(markings)
    lane_count_band = "none" if lane_count == 0 else "one" if lane_count == 1 else "multiple"
    truncation = "truncated" if any(item.get("truncated") is True for item in markings) else "not_truncated"
    return (_quality(row), _style_hints(row), _color_hints(row), lane_count_band, truncation)


def _validate_scene_separation(rows: Iterable[dict[str, Any]]) -> None:
    scene_splits: dict[str, set[str]] = defaultdict(set)
    sha_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split = _split(row)
        scene_splits[_scene(row)].add(split)
        image_sha = row.get("image_sha256")
        if isinstance(image_sha, str) and image_sha:
            sha_splits[image_sha].add(split)
    scene_conflicts = {scene: sorted(splits) for scene, splits in scene_splits.items() if len(splits) > 1}
    if scene_conflicts:
        first = next(iter(sorted(scene_conflicts.items())))
        raise ValueError(f"scene_cluster crosses protected splits: {first[0]} -> {first[1]}")
    sha_conflicts = {sha: sorted(splits) for sha, splits in sha_splits.items() if len(splits) > 1}
    if sha_conflicts:
        first = next(iter(sorted(sha_conflicts.items())))
        raise ValueError(f"image hash crosses protected splits: {first[0]} -> {first[1]}")


def _verify_images(rows: Iterable[dict[str, Any]], data_root: Path) -> None:
    root = data_root.resolve()
    for row in rows:
        relative = row.get("image_path")
        expected = row.get("image_sha256")
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"{row.get('image_id')} is missing image_path")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"{row.get('image_id')} is missing a valid image_sha256")
        source = (root / relative).resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"image_path escapes data root: {relative}") from exc
        if not source.is_file():
            raise FileNotFoundError(source)
        actual = _sha256(source)
        if actual != expected:
            raise ValueError(f"image_sha256 mismatch for {row.get('image_id')}: expected {expected}, got {actual}")


def _select_split(
    rows: list[dict[str, Any]],
    *,
    target: int,
    max_per_scene: int,
    seed: int,
    quality_minimums: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], deque[dict[str, Any]]] = {}
    for key, items in _group_by_stratum(rows).items():
        buckets[key] = deque(sorted(items, key=lambda row: _stable_hash(row["image_id"], seed)))
    bucket_order = sorted(buckets, key=lambda key: _stable_hash(repr(key), seed))
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_hashes: set[str] = set()
    scene_counts: Counter[str] = Counter()

    for quality, minimum in sorted((quality_minimums or {}).items()):
        if minimum < 0:
            raise ValueError(f"quality minimum {quality} must be non-negative")
        candidates = sorted(
            (row for row in rows if _quality(row) == quality),
            key=lambda row: _stable_hash(row["image_id"], seed),
        )
        added = 0
        for row in candidates:
            if row["image_sha256"] in selected_hashes or scene_counts[_scene(row)] >= max_per_scene:
                continue
            selected.append(row)
            selected_ids.add(row["image_id"])
            selected_hashes.add(row["image_sha256"])
            scene_counts[_scene(row)] += 1
            added += 1
            if added >= minimum:
                break
        if added != minimum:
            raise ValueError(
                f"quality minimum {quality}={minimum} is not achievable with unique frames and scene limits; "
                f"selected {added}"
            )

    made_progress = True
    while len(selected) < target and made_progress:
        made_progress = False
        for key in bucket_order:
            queue = buckets[key]
            while queue:
                row = queue.popleft()
                if row["image_id"] in selected_ids or row["image_sha256"] in selected_hashes:
                    continue
                if scene_counts[_scene(row)] >= max_per_scene:
                    continue
                selected.append(row)
                selected_ids.add(row["image_id"])
                selected_hashes.add(row["image_sha256"])
                scene_counts[_scene(row)] += 1
                made_progress = True
                break
            if len(selected) >= target:
                break

    if len(selected) < target:
        fallback = sorted(rows, key=lambda row: _stable_hash(row["image_id"], seed))
        for row in fallback:
            if row["image_id"] in selected_ids or row["image_sha256"] in selected_hashes:
                continue
            if scene_counts[_scene(row)] >= max_per_scene:
                continue
            selected.append(row)
            selected_ids.add(row["image_id"])
            selected_hashes.add(row["image_sha256"])
            scene_counts[_scene(row)] += 1
            if len(selected) >= target:
                break
    if len(selected) != target:
        raise ValueError(
            f"cannot select {target} unique frames with max_frames_per_scene={max_per_scene}; selected {len(selected)}"
        )
    return sorted(selected, key=lambda row: row["image_id"])


def _group_by_stratum(rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_stratum(row)].append(row)
    return grouped


def _sanitize_for_human(row: dict[str, Any], condition_fields: Iterable[str]) -> dict[str, Any]:
    output = deepcopy(row)
    output["split"] = _split(row)
    output["annotation_status"] = "pending_human_annotation"
    machine = row.get("machine_annotation") if isinstance(row.get("machine_annotation"), dict) else {}
    output["machine_selection_context"] = {
        "quality_tier": _quality(row),
        "training_eligible": bool(machine.get("training_eligible", False)),
        "lane_count": len(row.get("markings", [])),
        "lane_visibility_score": row.get("selection", {}).get("lane_visibility_score"),
    }
    output.pop("machine_annotation", None)
    output["pilot_review"] = {field: "unknown" for field in sorted(condition_fields)}
    for marking in output.get("markings", []):
        marking["color"] = "unknown"
        marking["style"] = "unknown"
        marking["review_status"] = "pending"
    for group in output.get("boundary_groups", []):
        group["multiplicity"] = "unknown"
        group["ego_relation"] = "other"
        group["direction_role"] = "unknown"
    return output


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )


def build_lane_legal_pilot(
    candidate_manifest: Path,
    strict_audit_manifest: Path,
    data_root: Path,
    protocol_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Build the L0 pilot and a truthful provisional L1 status receipt."""
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    pilot = protocol.get("pilot", {})
    split_targets = pilot.get("split_targets")
    if not isinstance(split_targets, dict) or set(split_targets) - {"train", "val"}:
        raise ValueError("pilot.split_targets may contain only train and val")
    total = pilot.get("total_frames")
    if total != sum(split_targets.values()):
        raise ValueError("pilot.total_frames must equal the sum of split_targets")
    if set(pilot.get("excluded_splits", [])) != {"test"}:
        raise ValueError("sealed test must be the excluded split")
    max_per_scene = int(pilot.get("max_frames_per_scene", 0))
    if max_per_scene < 1:
        raise ValueError("pilot.max_frames_per_scene must be positive")
    seed = int(protocol["seed"])
    quality_minimums_by_split = pilot.get("quality_minimums_by_split", {})
    if not isinstance(quality_minimums_by_split, dict):
        raise ValueError("pilot.quality_minimums_by_split must be an object")
    condition_review = protocol.get("condition_review")
    if not isinstance(condition_review, dict) or not condition_review:
        raise ValueError("condition_review ontology is required")

    candidate_rows = _read_jsonl(candidate_manifest)
    strict_rows = _read_jsonl(strict_audit_manifest)
    _validate_scene_separation(candidate_rows)
    eligible_rows = [row for row in candidate_rows if _split(row) in split_targets]
    _verify_images(eligible_rows, data_root)

    selected_raw: list[dict[str, Any]] = []
    for split, target in split_targets.items():
        split_rows = [row for row in eligible_rows if _split(row) == split]
        selected_raw.extend(
            _select_split(
                split_rows,
                target=int(target),
                max_per_scene=max_per_scene,
                seed=seed,
                quality_minimums=quality_minimums_by_split.get(split, {}),
            )
        )
    selected_raw.sort(key=lambda row: (_split(row), row["image_id"]))
    selected = [_sanitize_for_human(row, condition_review) for row in selected_raw]

    output_root.mkdir(parents=True, exist_ok=False)
    manifest_path = output_root / "pilot_manifest.jsonl"
    _write_jsonl(manifest_path, selected)
    selected_manifest_sha = _sha256(manifest_path)
    selected_ids = [row["image_id"] for row in selected]
    selected_scenes_by_split = {
        split: sorted({_scene(row) for row in selected if _split(row) == split}) for split in split_targets
    }
    inventory = {
        "candidate_manifest": {
            "path": str(candidate_manifest.resolve()),
            "sha256": _sha256(candidate_manifest),
            "rows": len(candidate_rows),
            "counts_by_split": dict(sorted(Counter(_split(row) for row in candidate_rows).items())),
        },
        "strict_audited_rows": {
            "path": str(strict_audit_manifest.resolve()),
            "sha256": _sha256(strict_audit_manifest),
            "count": len(strict_rows),
            "rows": [
                {"image_id": row["image_id"], "image_sha256": row.get("image_sha256"), "split": _split(row)}
                for row in sorted(strict_rows, key=lambda item: item["image_id"])
            ],
        },
        "data_root": str(data_root.resolve()),
        "protocol": {"path": str(protocol_path.resolve()), "sha256": _sha256(protocol_path)},
    }
    _write_json(output_root / "resource_inventory.json", inventory)

    report = {
        "protocol_id": protocol["protocol_id"],
        "status": "READY_FOR_HUMAN_ANNOTATION",
        "selection": {
            "counts_by_split": dict(sorted(Counter(_split(row) for row in selected).items())),
            "quality_tiers": dict(sorted(Counter(_quality(row) for row in selected_raw).items())),
            "machine_style_hints": dict(
                sorted(Counter(style for row in selected_raw for style in _style_hints(row)).items())
            ),
            "machine_color_hints": dict(
                sorted(Counter(color for row in selected_raw for color in _color_hints(row)).items())
            ),
            "unique_frames": len({row["image_sha256"] for row in selected}),
            "unique_scene_clusters": len({_scene(row) for row in selected}),
            "scene_cross_split_conflicts": [],
            "sealed_test_selected": sum(_split(row) == "test" for row in selected),
            "selected_manifest_sha256": selected_manifest_sha,
            "selected_ids_sha256": hashlib.sha256("\n".join(selected_ids).encode()).hexdigest(),
            "scene_group_hashes": {
                split: hashlib.sha256("\n".join(scenes).encode()).hexdigest()
                for split, scenes in selected_scenes_by_split.items()
            },
        },
        "selection_limits": {
            "human_conditions_pending": sorted(condition_review),
            "note": "Weather, lighting, road geometry, occlusion and paint quality require human review; no machine claim is made.",
        },
        "inventory": inventory,
    }
    _write_json(output_root / "selection_report.json", report)
    l1_status = {
        "phase": "L1",
        "status": "provisional",
        "tooling_ready": True,
        "expected_files": ["annotator_a.jsonl", "annotator_b.jsonl"],
        "blockers": ["missing_independent_human_annotations"],
        "agreement_gate": {
            "semantic_kappa_min": 0.8,
            "mean_normalized_polyline_disagreement_max": 0.01,
        },
        "accuracy_claim_allowed": False,
    }
    _write_json(output_root / "l1_status.json", l1_status)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--strict-audit-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    report = build_lane_legal_pilot(
        args.candidate_manifest,
        args.strict_audit_manifest,
        args.data_root,
        args.protocol,
        args.output_root,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
