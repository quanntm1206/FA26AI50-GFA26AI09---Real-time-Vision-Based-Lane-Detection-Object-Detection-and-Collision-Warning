#!/usr/bin/env python3
"""Build a leakage-safe nuScenes TTC evidence manifest without model inference."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import ijson


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adas_baselines.depth.nuscenes_ttc_public import (  # noqa: E402
    centered_ttc_events,
    global_to_ego,
    project_box_to_image,
    split_scene_tokens,
)


ACCEPTED_CATEGORY_PREFIXES = (
    "vehicle.car",
    "vehicle.truck",
    "vehicle.bus",
    "vehicle.trailer",
    "vehicle.construction",
    "vehicle.motorcycle",
    "vehicle.bicycle",
    "human.pedestrian",
)


def audit_dataset(
    *,
    dataset_root: Path,
    output_root: Path,
    dev_fraction: float,
    split_seed: int,
) -> dict[str, Any]:
    metadata_root = dataset_root / "v1.0-trainval"
    output_root.mkdir(parents=True, exist_ok=True)
    required_metadata = (
        "scene.json",
        "sample.json",
        "sample_data.json",
        "sample_annotation.json",
        "ego_pose.json",
        "calibrated_sensor.json",
        "sensor.json",
        "instance.json",
        "category.json",
    )
    for name in required_metadata:
        path = metadata_root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing nuScenes metadata: {path}")

    started = time.time()
    scenes = _load_records(metadata_root / "scene.json")
    samples = _load_records(metadata_root / "sample.json")
    calibrated_sensors = _load_records(metadata_root / "calibrated_sensor.json")
    instances = _load_records(metadata_root / "instance.json")
    categories = _load_records(metadata_root / "category.json")
    scene_by_token = {row["token"]: row for row in scenes}
    sample_by_token = {row["token"]: row for row in samples}
    calibration_by_token = {row["token"]: row for row in calibrated_sensors}
    category_by_token = {row["token"]: row["name"] for row in categories}
    category_by_instance = {
        row["token"]: category_by_token[row["category_token"]] for row in instances
    }

    available_filenames = _available_front_camera_filenames(dataset_root)
    front_data = []
    with (metadata_root / "sample_data.json").open("rb") as handle:
        for row in ijson.items(handle, "item"):
            filename = str(row.get("filename", "")).replace("\\", "/")
            if filename not in available_filenames:
                continue
            sample = sample_by_token.get(row["sample_token"])
            if sample is None:
                continue
            scene_token = sample["scene_token"]
            scene = scene_by_token[scene_token]
            front_data.append(
                {
                    "token": row["token"],
                    "sample_token": row["sample_token"],
                    "scene_token": scene_token,
                    "scene_name": scene["name"],
                    "timestamp_microseconds": int(row["timestamp"]),
                    "timestamp_seconds": int(row["timestamp"]) / 1_000_000.0,
                    "is_key_frame": bool(row["is_key_frame"]),
                    "filename": filename,
                    "ego_pose_token": row["ego_pose_token"],
                    "calibrated_sensor_token": row["calibrated_sensor_token"],
                    "previous_token": row["prev"],
                    "next_token": row["next"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
            )
    front_data.sort(
        key=lambda row: (row["scene_token"], row["timestamp_microseconds"])
    )
    if not front_data:
        raise ValueError("no extracted CAM_FRONT sample_data records were found")

    keyframes = {row["sample_token"]: row for row in front_data if row["is_key_frame"]}
    selected_scene_tokens = {row["scene_token"] for row in front_data}
    required_pose_tokens = {row["ego_pose_token"] for row in keyframes.values()}
    ego_pose_by_token: dict[str, dict[str, Any]] = {}
    with (metadata_root / "ego_pose.json").open("rb") as handle:
        for row in ijson.items(handle, "item"):
            if row["token"] in required_pose_tokens:
                ego_pose_by_token[row["token"]] = row
    if set(ego_pose_by_token) != required_pose_tokens:
        missing = required_pose_tokens - set(ego_pose_by_token)
        raise ValueError(f"missing {len(missing)} required ego poses")

    selected_sample_tokens = set(keyframes)
    track_rows: list[dict[str, Any]] = []
    with (metadata_root / "sample_annotation.json").open("rb") as handle:
        for annotation in ijson.items(handle, "item"):
            if annotation["sample_token"] not in selected_sample_tokens:
                continue
            category = category_by_instance.get(annotation["instance_token"], "")
            if not category.startswith(ACCEPTED_CATEGORY_PREFIXES):
                continue
            sample_token = annotation["sample_token"]
            sample_data = keyframes.get(sample_token)
            if sample_data is None:
                continue
            ego_pose = ego_pose_by_token[sample_data["ego_pose_token"]]
            calibration = calibration_by_token[sample_data["calibrated_sensor_token"]]
            longitudinal, lateral, vertical = global_to_ego(
                annotation["translation"],
                ego_translation=ego_pose["translation"],
                ego_rotation_wxyz=ego_pose["rotation"],
            )
            if longitudinal <= 0.0:
                continue
            bbox = project_box_to_image(
                translation_global=annotation["translation"],
                size_wlh=annotation["size"],
                rotation_global_wxyz=annotation["rotation"],
                ego_translation=ego_pose["translation"],
                ego_rotation_wxyz=ego_pose["rotation"],
                sensor_translation=calibration["translation"],
                sensor_rotation_wxyz=calibration["rotation"],
                camera_intrinsic=calibration["camera_intrinsic"],
                image_width=sample_data["width"],
                image_height=sample_data["height"],
            )
            if bbox is None:
                continue
            left, top, right, bottom = bbox
            track_rows.append(
                {
                    "annotation_token": annotation["token"],
                    "instance_token": annotation["instance_token"],
                    "sample_token": sample_token,
                    "sample_data_token": sample_data["token"],
                    "scene_token": sample_data["scene_token"],
                    "scene_name": sample_data["scene_name"],
                    "timestamp_seconds": sample_data["timestamp_seconds"],
                    "filename": sample_data["filename"],
                    "object_type": category,
                    "translation_global": [
                        float(value) for value in annotation["translation"]
                    ],
                    "size_wlh": [float(value) for value in annotation["size"]],
                    "rotation_global_wxyz": [
                        float(value) for value in annotation["rotation"]
                    ],
                    "longitudinal_distance_m": longitudinal,
                    "lateral_distance_m": lateral,
                    "vertical_distance_m": vertical,
                    "bbox": [left, top, right, bottom],
                    "bbox_width_px": right - left,
                    "bbox_height_px": bottom - top,
                    "visibility_token": annotation["visibility_token"],
                    "num_lidar_pts": int(annotation["num_lidar_pts"]),
                    "num_radar_pts": int(annotation["num_radar_pts"]),
                    "previous_annotation_token": annotation["prev"],
                    "next_annotation_token": annotation["next"],
                }
            )

    events = centered_ttc_events(
        track_rows,
        maximum_ttc_seconds=20.0,
        closing_epsilon_mps=0.05,
        ego_path_half_width_m=2.5,
        minimum_bbox_height_px=25.0,
    )
    event_counts = Counter(str(row["scene_token"]) for row in events)
    splits = split_scene_tokens(
        event_counts,
        dev_fraction=dev_fraction,
        seed=split_seed,
        minimum_scenes_per_split=10,
    )
    dev_scenes = set(splits["research_dev"])
    validation_scenes = set(splits["sealed_validation"])

    front_data_path = output_root / "nuscenes_front_sample_data.jsonl"
    tracks_path = output_root / "nuscenes_keyframe_tracks.jsonl"
    events_path = output_root / "nuscenes_oracle_ttc_events.jsonl"
    _write_jsonl(front_data_path, front_data)
    _write_jsonl(tracks_path, track_rows)
    _write_jsonl(events_path, events)
    manifest = {
        "schema": "fly_looming_nuscenes_protocol_audit",
        "schema_version": 1,
        "status": "ready",
        "dataset_root": str(dataset_root),
        "metadata_version": "v1.0-trainval",
        "camera_channel": "CAM_FRONT",
        "available_camera_parts": [2, 3],
        "front_frame_count": len(front_data),
        "front_keyframe_count": len(keyframes),
        "selected_scene_count": len(selected_scene_tokens),
        "track_row_count": len(track_rows),
        "finite_oracle_event_count": len(events),
        "positive_event_scene_count": len(event_counts),
        "event_count_by_scene": dict(sorted(event_counts.items())),
        "split_seed": split_seed,
        "research_dev_scene_tokens": list(splits["research_dev"]),
        "sealed_validation_scene_tokens": list(splits["sealed_validation"]),
        "research_dev_event_count": sum(event_counts[token] for token in dev_scenes),
        "sealed_validation_event_count": sum(
            event_counts[token] for token in validation_scenes
        ),
        "no_scene_leakage": dev_scenes.isdisjoint(validation_scenes),
        "sealed_validation_consumed": False,
        "filters": {
            "maximum_ttc_seconds": 20.0,
            "closing_epsilon_mps": 0.05,
            "ego_path_half_width_m": 2.5,
            "minimum_bbox_height_px": 25.0,
            "accepted_category_prefixes": list(ACCEPTED_CATEGORY_PREFIXES),
        },
        "artifacts": {
            str(front_data_path): _sha256(front_data_path),
            str(tracks_path): _sha256(tracks_path),
            str(events_path): _sha256(events_path),
        },
        "elapsed_seconds": time.time() - started,
    }
    manifest_path = output_root / "nuscenes_protocol_audit.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _available_front_camera_filenames(dataset_root: Path) -> set[str]:
    result: set[str] = set()
    for relative_root in (Path("samples/CAM_FRONT"), Path("sweeps/CAM_FRONT")):
        directory = dataset_root / relative_root
        if not directory.is_dir():
            continue
        result.update(
            (relative_root / path.name).as_posix()
            for path in directory.glob("*.jpg")
        )
    return result


def _load_records(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"expected a JSON list: {path}")
    return value


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dev-fraction", type=float, default=0.6)
    parser.add_argument("--split-seed", type=int, default=17)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest = audit_dataset(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        dev_fraction=args.dev_fraction,
        split_seed=args.split_seed,
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "scenes": manifest["positive_event_scene_count"],
                "events": manifest["finite_oracle_event_count"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
