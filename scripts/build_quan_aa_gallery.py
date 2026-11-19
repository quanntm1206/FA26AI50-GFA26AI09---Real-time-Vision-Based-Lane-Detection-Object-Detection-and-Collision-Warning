"""Deterministic AA failure gallery from frozen validation predictions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.validate_quan_carla_roadline_dynamic import sha


def build(score_path: Path, reference_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("AA gallery output exists")
    score = json.loads(score_path.read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if (score.get("record_count") != 60
            or score.get("reference_manifest_sha256") != sha(reference_path)
            or reference.get("record_count") != 60):
        raise RuntimeError("AA gallery source mismatch")
    raw_path = Path(score["raw_records_path"])
    if sha(raw_path) != score["raw_records_sha256"]:
        raise RuntimeError("AA raw prediction score drift")
    records = [json.loads(line) for line in raw_path.read_text(
        encoding="utf-8").splitlines()]
    refs = {(row["route"], row["sample_id"]): row for row in reference["records"]}
    selected = []
    for route in sorted({row["route"] for row in records}):
        group = sorted((row for row in records if row["route"] == route),
                       key=lambda row: row["frame_index"])
        fail = [row for row in group if len(row["matched_sides"]) < 2]
        passed = [row for row in group if len(row["matched_sides"]) == 2]
        selected.extend(fail[:2] + passed[:1])
    output_dir.mkdir(parents=True)
    index = []
    for row in selected:
        ref = refs[(row["route"], row["sample_id"])]
        rgb_path = Path(ref["rgb_path"])
        if sha(rgb_path) != ref["rgb_sha256"]:
            raise RuntimeError("AA gallery RGB drift")
        image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        for side, color in (("left", np.array([255, 0, 0])),
                            ("right", np.array([0, 255, 0]))):
            mask_item = ref["side_masks"][side]
            mask_path = Path(mask_item["path"])
            if sha(mask_path) != mask_item["sha256"]:
                raise RuntimeError("AA gallery reference drift")
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
            image[mask] = (0.55*image[mask] + 0.45*color).astype(np.uint8)
        for candidate in row["candidates"]:
            points = np.asarray(candidate["pixel_points"], dtype=np.int32)
            cv2.polylines(image, [points], False, (0, 0, 255), 3)
        out = output_dir / f"{row['route']}__{row['frame_index']:03d}.png"
        if not cv2.imwrite(str(out), image):
            raise RuntimeError("AA gallery image write failed")
        index.append({"route": row["route"], "sample_id": row["sample_id"],
                      "frame_index": row["frame_index"],
                      "selection_rule": "first two fail and first pass per route; frame order",
                      "matched_sides": row["matched_sides"],
                      "unknown_candidate_count": row["unknown_candidate_count"],
                      "rgb_path": str(rgb_path), "rgb_sha256": ref["rgb_sha256"],
                      "image_path": str(out), "image_sha256": sha(out),
                      "caption": "Blue/green evaluator visible paint; red RGB-only prediction. CARLA diagnostic."})
    result = {"schema": "quan-aa4-gallery-v1", "status": "READY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "score_sha256": sha(score_path), "reference_sha256": sha(reference_path),
              "script_sha256": sha(Path(__file__)), "sample_count": len(index),
              "selection_rule": "first two fail and first pass per route; no manual cherry-pick",
              "rows": index, "warning_enabled": False}
    (output_dir / "index.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.score, args.reference, args.output_dir)
    print(json.dumps({"status": report["status"], "sample_count": report["sample_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
