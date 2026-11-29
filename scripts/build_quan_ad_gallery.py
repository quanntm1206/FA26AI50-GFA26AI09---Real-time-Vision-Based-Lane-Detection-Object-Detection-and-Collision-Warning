"""Deterministic paired AD gallery from frozen probability score records."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


def build(decision_path: Path, reference_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("AD gallery exists")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    references = json.loads(reference_path.read_text(encoding="utf-8"))
    if (decision.get("status") != "NO_GO_TOPOLOGY_DECODER"
            or decision.get("confirmation_allowed") is not False
            or references.get("record_count") != 60):
        raise RuntimeError("AD gallery source mismatch")
    raw_path = local_path(decision["score"]["raw_records_path"])
    if sha(raw_path) != decision["score"]["raw_records_sha256"]:
        raise RuntimeError("AD raw score drift")
    records = [json.loads(line) for line in raw_path.read_text(
        encoding="utf-8").splitlines()]
    method = decision["best_method"]
    records = [row for row in records if row["method"] == method]
    if len(records) != 60:
        raise RuntimeError("AD selected method frame coverage mismatch")
    ref_map = {(r["route"], r["sample_id"]): r for r in references["records"]}
    output_dir.mkdir(parents=True)
    index = []
    for route in sorted({row["route"] for row in records}):
        group = sorted((row for row in records if row["route"] == route),
                       key=lambda row: row["frame_index"])
        def category(row: dict) -> str:
            before = len(row["baseline_matched_sides"]) == 2
            after = len(row["matched_sides"]) == 2
            return ("improved" if after and not before else
                    "regressed" if before and not after else
                    "stable_pass" if before and after else "stable_fail")
        selected = []
        for kind, limit in (("improved", 2), ("regressed", 2),
                            ("stable_fail", 1), ("stable_pass", 1)):
            selected += [(kind, row) for row in group if category(row) == kind][:limit]
        for kind, row in selected:
            ref = ref_map[(route, row["sample_id"])]
            rgb_path = local_path(ref["rgb_path"])
            if sha(rgb_path) != ref["rgb_sha256"]:
                raise RuntimeError("AD gallery RGB drift")
            image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (590, 1640):
                raise RuntimeError("AD gallery image decode mismatch")
            for side, color in (("left", np.array([255, 0, 0])),
                                ("right", np.array([0, 255, 0]))):
                source = ref["side_masks"][side]
                mask_path = local_path(source["path"])
                if sha(mask_path) != source["sha256"]:
                    raise RuntimeError("AD gallery reference drift")
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
                image[mask] = (0.55*image[mask] + 0.45*color).astype(np.uint8)
            for candidate in row["candidates"]:
                color = ((0, 0, 255) if candidate["source_side"] == "left"
                         else (0, 165, 255))
                points = np.asarray(candidate["pixel_points"], dtype=np.int32)
                for x, y in points[::max(1, len(points)//80)]:
                    cv2.circle(image, (int(x), int(y)), 2, color, -1)
            path = output_dir / f"{route}__{kind}__{row['frame_index']:03d}.png"
            if not cv2.imwrite(str(path), image):
                raise RuntimeError("AD gallery write failed")
            index.append({"route": route, "sample_id": row["sample_id"],
                          "frame_index": row["frame_index"], "category": kind,
                          "baseline_matched_sides": row["baseline_matched_sides"],
                          "new_matched_sides": row["matched_sides"],
                          "max_unsupported_gap_rows": max(
                              (c["max_unsupported_gap_rows"] for c in row["candidates"]),
                              default=0),
                          "rgb_path": str(rgb_path), "rgb_sha256": ref["rgb_sha256"],
                          "image_path": str(path), "image_sha256": sha(path),
                          "caption": "Blue/green evaluator-only paint; red/orange frozen RGB side-logit component samples. CARLA development."})
    result = {"schema": "quan-ad3-paired-failure-gallery-v1",
              "status": "READY", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "decision_sha256": sha(decision_path),
              "reference_sha256": sha(reference_path),
              "script_sha256": sha(Path(__file__)),
              "selection_rule": "first 2 improved, first 2 regressed, first stable fail/pass per route; frame order",
              "sample_count": len(index), "rows": index,
              "warning_enabled": False}
    (output_dir / "index.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.decision, args.reference, args.output_dir)
    print(json.dumps({"status": result["status"], "sample_count": result["sample_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
