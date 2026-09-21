import json
from pathlib import Path

from scripts.ensemble_lane_public_predictions import (
    cluster_lane_predictions,
    fuse_public_ensemble,
    reject_crossing_clusters,
)


def _lane(x_bottom: float, x_top: float, confidence: float = 0.9) -> dict:
    return {
        "points_px": [[x_bottom, 99.0], [x_top, 40.0]],
        "confidence": confidence,
    }


def test_clustering_counts_unique_models_not_duplicate_lanes() -> None:
    predictions = {
        "model-a": [_lane(30, 45), _lane(31, 46, 0.8)],
        "model-b": [_lane(32, 47)],
        "model-c": [_lane(80, 60)],
    }

    clusters = cluster_lane_predictions(predictions, width=100, height=100, threshold=0.08)

    matched = max(clusters, key=lambda cluster: cluster["support"])
    assert matched["support"] == 2
    assert matched["models"] == ["model-a", "model-b"]


def test_crossing_clusters_reject_lower_supported_geometry() -> None:
    clusters = [
        {"lane": _lane(25, 70), "support": 3, "models": ["a", "b", "c"], "confidence": 0.9},
        {"lane": _lane(75, 30), "support": 2, "models": ["a", "b"], "confidence": 0.8},
    ]

    accepted, rejected = reject_crossing_clusters(clusters, width=100, height=100)

    assert len(accepted) == 1
    assert accepted[0]["support"] == 3
    assert rejected[0]["rejection_reason"] == "lane_crossing"


def test_end_to_end_ensemble_is_machine_only_and_has_no_classical_fallback(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "image_id": "frame-1",
                "image_path": "images/frame-1.jpg",
                "width": 100,
                "height": 100,
                "screening_status": "machine_approved",
                "proposed_split": "train",
                "annotation_status": "machine_provisional",
                "markings": [],
                "boundary_groups": [],
                "machine_annotation": {"quality_tier": "unresolved", "human_verified": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    prediction_paths = []
    for model_id, lane in (("model-a", _lane(30, 45)), ("model-b", _lane(31, 46)), ("model-c", None)):
        path = tmp_path / f"{model_id}.jsonl"
        path.write_text(
            json.dumps(
                {
                    "image_id": "frame-1",
                    "width": 100,
                    "height": 100,
                    "lanes": [] if lane is None else [lane],
                    "model": {"model_id": model_id, "repository_revision": model_id, "checkpoint_sha256": "a" * 64},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        prediction_paths.append(path)
    output, report = tmp_path / "output.jsonl", tmp_path / "report.json"

    result = fuse_public_ensemble(manifest, prediction_paths, output_path=output, report_path=report)

    row = json.loads(output.read_text(encoding="utf-8"))
    assert result["frames_with_two_model_consensus"] == 1
    assert row["machine_annotation"]["quality_tier"] == "medium"
    assert row["machine_annotation"]["human_verified"] is False
    assert row["machine_annotation"]["primary_model"]["model_id"] == "model-a"
    assert row["machine_annotation"]["review_model"]["model_id"] == "model-b"
    assert row["machine_annotation"]["legal_semantics_policy"] == "unknown-until-human-review"
    assert row["markings"][0]["color"] == "unknown"
    assert row["markings"][0]["style"] == "unknown"
    assert "classical_fallback" not in json.dumps(row)


def test_single_model_geometry_is_report_only(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "image_id": "frame-1",
                "image_path": "images/frame-1.jpg",
                "width": 100,
                "height": 100,
                "screening_status": "machine_approved",
                "proposed_split": "val",
                "markings": [],
                "boundary_groups": [],
                "machine_annotation": {"quality_tier": "low", "human_verified": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    prediction = tmp_path / "model-a.jsonl"
    prediction.write_text(
        json.dumps(
            {
                "image_id": "frame-1",
                "width": 100,
                "height": 100,
                "lanes": [_lane(30, 45)],
                "model": {"model_id": "model-a", "repository_revision": "a", "checkpoint_sha256": "b" * 64},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    fuse_public_ensemble(
        manifest,
        [prediction],
        output_path=tmp_path / "output.jsonl",
        report_path=tmp_path / "report.json",
    )

    row = json.loads((tmp_path / "output.jsonl").read_text(encoding="utf-8"))
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert row["markings"] == []
    assert row["machine_annotation"]["quality_tier"] == "low"
    assert report["adjudication"][0]["clusters"][0]["rejection_reason"] == "single_model_only"
