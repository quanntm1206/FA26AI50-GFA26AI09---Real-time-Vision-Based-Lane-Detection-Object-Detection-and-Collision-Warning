"""Deterministic selected-AC development gallery; no inference or reselection."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


def build(selection_path: Path, reference_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("AC gallery exists")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    refs = json.loads(reference_path.read_text(encoding="utf-8"))
    if (selection.get("status") != "NO_GO_DEVELOPMENT"
            or selection.get("record_count") != 1440
            or refs.get("record_count") != 60):
        raise RuntimeError("AC gallery source mismatch")
    raw_path = local_path(selection["raw_records_path"])
    if sha(raw_path) != selection["raw_records_sha256"]:
        raise RuntimeError("AC raw score drift")
    chosen = selection["selection"]
    epoch = chosen[0]["epoch"]
    threshold = chosen[0]["threshold"]
    if any(r["epoch"] != epoch or r["threshold"] != threshold for r in chosen):
        raise RuntimeError("AC selected config mismatch")
    records = [json.loads(line) for line in raw_path.read_text(
        encoding="utf-8").splitlines()]
    records = [r for r in records if r["epoch"] == epoch
               and r["threshold"] == threshold]
    if len(records) != 60:
        raise RuntimeError("AC selected raw coverage mismatch")
    references = {(r["route"], r["sample_id"]): r for r in refs["records"]}
    output_dir.mkdir(parents=True)
    index = []
    for route in sorted({r["route"] for r in records}):
        group = sorted((r for r in records if r["route"] == route),
                       key=lambda r: r["frame_index"])
        selected = ([r for r in group if len(r["matched_sides"]) < 2][:2]
                    + [r for r in group if len(r["matched_sides"]) == 2][:1])
        for row in selected:
            ref = references[(route, row["sample_id"])]
            rgb_path = local_path(ref["rgb_path"])
            if sha(rgb_path) != ref["rgb_sha256"]:
                raise RuntimeError("AC RGB hash drift")
            image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            for side, color in (("left", np.array([255, 0, 0])),
                                ("right", np.array([0, 255, 0]))):
                source = ref["side_masks"][side]
                mask_path = local_path(source["path"])
                if sha(mask_path) != source["sha256"]:
                    raise RuntimeError("AC reference hash drift")
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
                image[mask] = (0.55*image[mask] + 0.45*color).astype(np.uint8)
            for candidate in row["candidates"]:
                points = np.asarray(candidate["pixel_points"], dtype=np.int32)
                cv2.polylines(image, [points], False, (0, 0, 255), 3)
            out = output_dir / f"{route}__{row['frame_index']:03d}.png"
            if not cv2.imwrite(str(out), image):
                raise RuntimeError("AC gallery write failed")
            index.append({"route": route, "sample_id": row["sample_id"],
                          "frame_index": row["frame_index"],
                          "epoch": epoch, "threshold": threshold,
                          "matched_sides": row["matched_sides"],
                          "rgb_path": str(rgb_path), "rgb_sha256": ref["rgb_sha256"],
                          "image_path": str(out), "image_sha256": sha(out),
                          "caption": "Blue/green evaluator-only visible paint; red RGB model trace. CARLA development."})
    result = {"schema": "quan-ac3-development-gallery-v1",
              "status": "READY", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "selection_sha256": sha(selection_path),
              "reference_sha256": sha(reference_path),
              "script_sha256": sha(Path(__file__)),
              "selection_rule": "first two fail and first pass by frame index per route",
              "sample_count": len(index), "rows": index,
              "warning_enabled": False}
    (output_dir / "index.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.selection, args.reference, args.output_dir)
    print(json.dumps({"status": result["status"], "sample_count": result["sample_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
