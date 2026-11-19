import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from scripts.build_lane_legal_pilot import build_lane_legal_pilot


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _protocol(
    path: Path,
    *,
    train: int = 4,
    val: int = 2,
    quality_minimums_by_split: dict[str, dict[str, int]] | None = None,
) -> None:
    path.write_text(
        json.dumps(
            {
                "protocol_id": "test-pilot-v1",
                "seed": 17,
                "pilot": {
                    "total_frames": train + val,
                    "split_targets": {"train": train, "val": val},
                    "excluded_splits": ["test"],
                    "max_frames_per_scene": 2,
                    "quality_minimums_by_split": quality_minimums_by_split or {},
                },
                "ontology": {
                    "style": ["solid", "dashed", "unknown"],
                    "color": ["white", "yellow", "other", "unknown"],
                    "multiplicity": ["single", "double", "unknown"],
                    "ego_relation": ["left_boundary", "right_boundary", "other"],
                    "direction_role": [
                        "same_direction_separator",
                        "opposite_direction_divider",
                        "road_edge",
                        "unknown",
                    ],
                    "review_status": ["pending", "approved", "rejected"],
                },
                "condition_review": {
                    "weather": ["clear", "rain", "fog", "unknown"],
                    "lighting": ["day", "night", "tunnel", "unknown"],
                    "road_geometry": ["straight", "curve", "intersection", "unknown"],
                    "occlusion": ["none", "partial", "heavy", "unknown"],
                    "paint_quality": ["good", "worn", "ambiguous", "unknown"],
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _row(data_root: Path, image_id: str, split: str, scene: str, quality: str, color: str, style: str) -> dict:
    relative = Path("images") / split / f"{image_id}.jpg"
    target = data_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    unique_channel = sum(image_id.encode("utf-8")) % 255
    Image.new("RGB", (32, 18), (unique_channel, 80, 120)).save(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return {
        "image_id": image_id,
        "image_path": relative.as_posix(),
        "image_sha256": digest,
        "split": split,
        "proposed_split": split,
        "scene_cluster": scene,
        "width": 32,
        "height": 18,
        "annotation_status": "machine_provisional",
        "selection": {
            "lane_visibility_score": float(len(image_id)),
            "coverage_estimate": {"white_ratio": 0.1, "yellow_ratio": 0.02},
        },
        "machine_annotation": {"quality_tier": quality, "training_eligible": quality == "high"},
        "markings": [
            {
                "marking_id": f"{image_id}-m1",
                "boundary_group_id": f"{image_id}-g1",
                "polyline_px": [[3, 17], [12, 4]],
                "color": color,
                "style": style,
                "review_status": "pending",
                "truncated": quality == "low",
            }
        ],
        "boundary_groups": [
            {
                "boundary_group_id": f"{image_id}-g1",
                "marking_ids": [f"{image_id}-m1"],
                "multiplicity": "single",
                "ego_relation": "left_boundary",
                "direction_role": "same_direction_separator",
            }
        ],
    }


def test_build_pilot_is_deterministic_sealed_and_sanitizes_legal_hints(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    rows = []
    for split, count in (("train", 8), ("val", 4), ("test", 3)):
        for index in range(count):
            rows.append(
                _row(
                    data_root,
                    f"{split}-{index}",
                    split,
                    f"{split}-scene-{index // 2}",
                    ("high", "medium", "low", "unresolved")[index % 4],
                    ("white", "yellow")[index % 2],
                    ("solid", "dashed")[index % 2],
                )
            )
    candidate = tmp_path / "candidate.jsonl"
    strict = tmp_path / "strict.jsonl"
    protocol = tmp_path / "protocol.json"
    _write_jsonl(candidate, rows)
    _write_jsonl(strict, [row for row in rows if row["split"] == "train"][:2])
    _protocol(protocol)

    first = build_lane_legal_pilot(candidate, strict, data_root, protocol, tmp_path / "first")
    second = build_lane_legal_pilot(candidate, strict, data_root, protocol, tmp_path / "second")

    assert first["status"] == "READY_FOR_HUMAN_ANNOTATION"
    assert first["selection"]["counts_by_split"] == {"train": 4, "val": 2}
    assert first["selection"]["sealed_test_selected"] == 0
    assert first["selection"]["selected_manifest_sha256"] == second["selection"]["selected_manifest_sha256"]
    assert first["selection"]["unique_frames"] == 6
    assert first["selection"]["scene_cross_split_conflicts"] == []
    assert len(first["inventory"]["strict_audited_rows"]["rows"]) == 2

    selected = [
        json.loads(line)
        for line in (tmp_path / "first" / "pilot_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {row["split"] for row in selected} == {"train", "val"}
    assert {row["machine_selection_context"]["quality_tier"] for row in selected} != {"high"}
    for row in selected:
        assert row["pilot_review"] == {
            "lighting": "unknown",
            "occlusion": "unknown",
            "paint_quality": "unknown",
            "road_geometry": "unknown",
            "weather": "unknown",
        }
        assert row["markings"][0]["color"] == "unknown"
        assert row["markings"][0]["style"] == "unknown"
        assert row["boundary_groups"][0]["multiplicity"] == "unknown"
        assert row["boundary_groups"][0]["direction_role"] == "unknown"
        assert row["annotation_status"] == "pending_human_annotation"

    status = json.loads((tmp_path / "first" / "l1_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "provisional"
    assert status["blockers"] == ["missing_independent_human_annotations"]
    assert status["expected_files"] == ["annotator_a.jsonl", "annotator_b.jsonl"]


def test_build_pilot_rejects_cross_split_scene_leakage(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    rows = [
        _row(data_root, "train-1", "train", "shared-scene", "low", "white", "solid"),
        _row(data_root, "val-1", "val", "shared-scene", "low", "white", "solid"),
    ]
    candidate = tmp_path / "candidate.jsonl"
    strict = tmp_path / "strict.jsonl"
    protocol = tmp_path / "protocol.json"
    _write_jsonl(candidate, rows)
    _write_jsonl(strict, [])
    _protocol(protocol, train=1, val=1)

    with pytest.raises(ValueError, match="scene_cluster crosses protected splits"):
        build_lane_legal_pilot(candidate, strict, data_root, protocol, tmp_path / "output")


def test_build_pilot_rejects_image_hash_mismatch(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    row = _row(data_root, "train-1", "train", "scene-1", "low", "white", "solid")
    row["image_sha256"] = "0" * 64
    candidate = tmp_path / "candidate.jsonl"
    strict = tmp_path / "strict.jsonl"
    protocol = tmp_path / "protocol.json"
    _write_jsonl(candidate, [row])
    _write_jsonl(strict, [])
    _protocol(protocol, train=1, val=0)

    with pytest.raises(ValueError, match="image_sha256 mismatch"):
        build_lane_legal_pilot(candidate, strict, data_root, protocol, tmp_path / "output")


def test_build_pilot_rejects_unachievable_quality_minimum(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    rows = [
        _row(data_root, "train-low", "train", "scene-low", "low", "white", "solid"),
        _row(data_root, "train-unresolved", "train", "scene-unresolved", "unresolved", "white", "solid"),
    ]
    candidate = tmp_path / "candidate.jsonl"
    strict = tmp_path / "strict.jsonl"
    protocol = tmp_path / "protocol.json"
    _write_jsonl(candidate, rows)
    _write_jsonl(strict, [])
    _protocol(
        protocol,
        train=2,
        val=0,
        quality_minimums_by_split={"train": {"unresolved": 2}},
    )

    with pytest.raises(ValueError, match="quality minimum unresolved=2"):
        build_lane_legal_pilot(candidate, strict, data_root, protocol, tmp_path / "output")
