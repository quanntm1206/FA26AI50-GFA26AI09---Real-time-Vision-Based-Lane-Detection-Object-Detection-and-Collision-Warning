"""R3 evaluator-only CARLA scene-class audit of frozen RGB proposals.

The second rendering is registered by exact RoadLine-mask SHA-256 per frame.
Different RGB hashes are disclosed; scene tags are not independent road truth.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.validate_quan_carla_roadline_dynamic import sha


TAG_NAMES = {1: "Roads", 9: "Vegetation", 10: "Terrain",
             24: "RoadLine", 28: "GuardRail"}
TAG_SOURCE = "https://carla.readthedocs.io/en/0.9.16/ref_sensors/"


def vote_tags(tags: np.ndarray, points: list, *, radius: int = 4) -> dict:
    if tags.ndim != 2 or tags.dtype != np.uint8 or radius < 0:
        raise ValueError("invalid semantic tag image/radius")
    counts: Counter[int] = Counter()
    height, width = tags.shape
    for point in points:
        if (not isinstance(point, (list, tuple)) or len(point) != 2
                or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                       or not math.isfinite(v) for v in point)
                or not 0 <= point[0] < width or not 0 <= point[1] < height):
            raise ValueError("invalid candidate point")
        x, y = (round(v) for v in point)
        patch = tags[max(0, y-radius):min(height, y+radius+1),
                     max(0, x-radius):min(width, x+radius+1)]
        values, frequencies = np.unique(patch, return_counts=True)
        counts.update({int(value): int(count) for value, count
                       in zip(values, frequencies)})
    dominant = (sorted(counts, key=lambda tag: (-counts[tag], tag))[0]
                if counts else None)
    return {"counts": {str(tag): counts[tag] for tag in sorted(counts)},
            "dominant_tag": dominant,
            "dominant_name": TAG_NAMES.get(dominant, "Other") if dominant is not None
                             else "unknown"}


def audit(old_capture_path: Path, semantic_capture_path: Path,
          classical_manifest_path: Path, causal_manifest_path: Path,
          output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    old = json.loads(old_capture_path.read_text(encoding="utf-8"))
    new = json.loads(semantic_capture_path.read_text(encoding="utf-8"))
    classical = json.loads(classical_manifest_path.read_text(encoding="utf-8"))
    causal = json.loads(causal_manifest_path.read_text(encoding="utf-8"))
    if (old.get("schema") != "quan-carla-roadline-depth-dynamic-v1"
            or new.get("schema") != "quan-carla-roadline-depth-dynamic-v2"
            or new.get("full_semantic_tags_evaluator_only") is not True
            or classical.get("status") != "PREDICTION_COMPLETE"
            or causal.get("status") != "PREDICTION_COMPLETE"
            or old.get("frame_count") != 30 or new.get("frame_count") != 30):
        raise RuntimeError("capture/prediction scope mismatch")
    if (classical.get("capture_report_sha256") != sha(old_capture_path)
            or causal.get("capture_report_sha256") != sha(old_capture_path)
            or causal.get("source_classical_manifest_sha256") != sha(classical_manifest_path)):
        raise RuntimeError("source hash binding mismatch")
    original_dir = classical_manifest_path.parent / "predictions"
    causal_dir = causal_manifest_path.parent / "predictions"
    if (len(list(original_dir.glob("*.json"))) != 30
            or len(list(causal_dir.glob("*.json"))) != 30):
        raise RuntimeError("prediction coverage mismatch")
    rows = []
    tag_totals = {"selected": Counter(), "rejected": Counter()}
    mask_matches = 0
    rgb_matches = 0
    for old_frame, new_frame in zip(old["rows"], new["rows"]):
        if (old_frame["sample_id"] != new_frame["sample_id"]
                or old_frame["frame_index"] != new_frame["frame_index"]):
            raise RuntimeError("capture frame alignment mismatch")
        sample = old_frame["sample_id"]
        rgb_name = sample + "_rgb.png"
        mask_name = sample + "_roadline_mask.png"
        tags_name = sample + "_semantic_tags.png"
        old_mask = old_capture_path.parent / mask_name
        new_mask = semantic_capture_path.parent / mask_name
        tags_path = semantic_capture_path.parent / tags_name
        if (sha(old_mask) != old_frame["files"][mask_name]
                or sha(new_mask) != new_frame["files"][mask_name]
                or sha(tags_path) != new_frame["files"][tags_name]):
            raise RuntimeError("capture file hash mismatch")
        if sha(old_mask) != sha(new_mask):
            raise RuntimeError(f"RoadLine-mask registration mismatch: {sample}")
        mask_matches += 1
        rgb_matches += old_frame["files"][rgb_name] == new_frame["files"][rgb_name]
        original_path = original_dir / (sample + ".json")
        causal_path = causal_dir / (sample + ".json")
        original = json.loads(original_path.read_text(encoding="utf-8"))
        causal_record = json.loads(causal_path.read_text(encoding="utf-8"))
        if (original["image_sha256"] != old_frame["files"][rgb_name]
                or causal_record["source_prediction_sha256"] != sha(original_path)
                or causal_record["image_sha256"] != original["image_sha256"]):
            raise RuntimeError("prediction/image binding mismatch")
        selected = set(causal_record["selected_original_indices"])
        if (len(selected) != len(causal_record["selected_original_indices"])
                or any(index < 0 or index >= len(original["candidates"])
                       for index in selected)):
            raise RuntimeError("invalid causal selection")
        tags = np.array(Image.open(tags_path), dtype=np.uint8)
        if tags.shape != (new["camera"]["height"], new["camera"]["width"]):
            raise RuntimeError("semantic image shape mismatch")
        candidate_rows = []
        for index, candidate in enumerate(original["candidates"]):
            vote = vote_tags(tags, candidate["pixel_points"])
            group = "selected" if index in selected else "rejected"
            tag_totals[group][vote["dominant_name"]] += 1
            candidate_rows.append({"original_index": index, "group": group,
                                   "anchor_x_px": candidate["anchor_x_px"],
                                   "pixel_point_count": len(candidate["pixel_points"]),
                                   **vote})
        rows.append({"sample_id": sample, "frame_index": old_frame["frame_index"],
                     "old_rgb_sha256": old_frame["files"][rgb_name],
                     "new_rgb_sha256": new_frame["files"][rgb_name],
                     "roadline_mask_sha256": sha(old_mask),
                     "semantic_tags_sha256": sha(tags_path),
                     "candidate_votes": candidate_rows})
    output_dir.mkdir(parents=True)
    records = output_dir / "candidate_semantic_votes.jsonl"
    with records.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {"schema": "quan-r3-semantic-proposal-diagnostic-v1",
               "status": "SIMULATOR_SCENE_CLASS_DIAGNOSTIC_ONLY",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "frame_count": len(rows), "roadline_mask_exact_matches": mask_matches,
               "rgb_image_exact_matches": rgb_matches,
               "registration_note": "30 exact RoadLine masks; RGB render hashes differ; no pixel-perfect RGB identity claim",
               "dominant_tag_counts": {key: dict(value) for key, value in tag_totals.items()},
               "vote_rule": "9x9 neighborhood around each frozen RGB candidate pixel point; dominant CARLA semantic class, no tuned threshold",
               "tag_source": TAG_SOURCE,
               "claim_scope": "same CARLA renderer scene-class diagnostic, not independent real-road GT or false-positive rate",
               "records_path": str(records), "records_sha256": sha(records),
               "old_capture_sha256": sha(old_capture_path),
               "semantic_capture_sha256": sha(semantic_capture_path),
               "classical_manifest_sha256": sha(classical_manifest_path),
               "causal_manifest_sha256": sha(causal_manifest_path),
               "script_sha256": sha(Path(__file__)),
               "predictor_used_semantic_tags": False, "warning_enabled": False}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old-capture", "semantic-capture", "classical-manifest",
                 "causal-manifest", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.old_capture, args.semantic_capture, args.classical_manifest,
                   args.causal_manifest, args.output_dir)
    print(json.dumps({"status": result["status"],
                      "dominant_tag_counts": result["dominant_tag_counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
