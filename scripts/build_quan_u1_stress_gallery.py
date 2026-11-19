"""Index every U1 S0b failure and render fixed, preselected RGB stress controls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.run_quan_rgb_stress import apply_transform
from scripts.validate_quan_carla_roadline_dynamic import sha


CONTROLS = (0, 15, 29)


def choose_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Render controls, but index *all* failures without post-hoc sampling."""
    failures = [row for row in rows if len(row["methods"]["s0b"]["matched_sides"]) < 2]
    controls = [row for row in rows if row["frame_index"] in CONTROLS]
    return failures, controls


def build(protocol_path: Path, summary_path: Path, inference_path: Path,
          output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use a new run_id")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    inference = json.loads(inference_path.read_text(encoding="utf-8-sig"))
    records_path = Path(summary["records_path"])
    if (summary.get("schema") != "quan-u1-synthetic-stress-eval-v1"
            or summary.get("status") != "SYNTHETIC_DIAGNOSTIC_GATE_FAIL"
            or summary["records_sha256"] != sha(records_path)
            or summary["inference_sha256"] != sha(inference_path)
            or inference["protocol_sha256"] != sha(protocol_path)
            or summary["record_total"] != 180
            or inference["prediction_record_total"] != 180):
        raise RuntimeError("U1 source binding mismatch")
    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["condition"]), []).append(row)
    expected = {(source, condition["id"])
                for source in protocol["source_conditions"]
                for condition in protocol["synthetic_stress"]["conditions"]}
    if len(rows) != 180 or set(groups) != expected or any(
            sorted(row["frame_index"] for row in group) != list(range(30))
            for group in groups.values()):
        raise RuntimeError("U1 coverage mismatch")
    failures, controls = choose_rows(rows)
    render_keys = {(row["source"], row["condition"], row["frame_index"])
                   for row in controls}
    output_dir.mkdir(parents=True)
    entries = []
    for row in rows:
        source, condition, sample = row["source"], row["condition"], row["sample_id"]
        capture_report = Path(protocol["source_conditions"][source]["path"])
        if sha(capture_report) != protocol["source_conditions"][source]["sha256"]:
            raise RuntimeError(f"capture report hash mismatch: {source}")
        rgb_path = capture_report.parent / f"{sample}_rgb.png"
        prediction_path = inference_path.parent / source / condition / f"{sample}.json"
        if sha(rgb_path) != row["source_rgb_sha256"] or sha(prediction_path) != row["prediction_sha256"]:
            raise RuntimeError(f"RGB/prediction hash mismatch: {source}/{condition}/{sample}")
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        if (prediction["sample_id"] != sample or prediction["condition"] != condition
                or prediction["frame_index"] != row["frame_index"]):
            raise RuntimeError("prediction identity mismatch")
        failed = len(row["methods"]["s0b"]["matched_sides"]) < 2
        render = (source, condition, row["frame_index"]) in render_keys
        entry = {"source": source, "condition": condition, "sample_id": sample,
                 "frame_index": row["frame_index"], "s0b_two_side_match": not failed,
                 "failure_reason": "S0B_MISSING_TWO_SIDE" if failed else None,
                 "rendered_fixed_control": render, "source_rgb": str(rgb_path),
                 "source_rgb_sha256": row["source_rgb_sha256"],
                 "transformed_rgb_raw_sha256": row["transformed_rgb_raw_sha256"],
                 "prediction_path": str(prediction_path),
                 "prediction_sha256": row["prediction_sha256"],
                 "candidate_count": prediction["candidate_count"],
                 "s0b_selected_indices": prediction["context_selected_indices"],
                 "s0b_matched_sides": row["methods"]["s0b"]["matched_sides"]}
        if render:
            transformed = apply_transform(np.asarray(Image.open(rgb_path).convert("RGB")), condition)
            if hashlib.sha256(transformed.tobytes()).hexdigest() != row["transformed_rgb_raw_sha256"]:
                raise RuntimeError("transformed RGB hash mismatch")
            canvas = Image.fromarray(transformed)
            draw = ImageDraw.Draw(canvas)
            for index, candidate in enumerate(prediction["candidates"]):
                points = [tuple(point) for point in candidate["pixel_points"]]
                if len(points) > 1:
                    draw.line(points, fill=(44, 230, 75) if index in prediction["context_selected_indices"]
                              else (235, 65, 54), width=5)
            caption = f"{source} | {condition} | frame {row['frame_index']} | S0b sides: {','.join(entry['s0b_matched_sides']) or 'none'}"
            draw.rectangle((0, 0, canvas.width, 40), fill=(15, 20, 30))
            draw.text((12, 12), caption, fill="white")
            image_path = output_dir / f"{source}__{condition}__{sample}.png"
            canvas.save(image_path)
            entry["gallery_image"] = str(image_path)
            entry["gallery_image_sha256"] = sha(image_path)
            entry["caption"] = caption + " | green=selected, red=rejected"
        entries.append(entry)
    index = {"schema": "quan-u1-stress-gallery-v1", "status": "DIAGNOSTIC_ONLY",
             "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "selection_rule": "index every S0b missing-two-side frame; render fixed frames 0,15,29 for every source-condition, including successes",
             "claim_scope": "synthetic photometric stress, not simulator weather or road accuracy",
             "source_hashes": {"protocol": sha(protocol_path), "summary": sha(summary_path),
                               "inference": sha(inference_path), "records": sha(records_path)},
             "failure_count": len(failures), "rendered_count": len(controls),
             "entry_count": len(entries), "entries": entries, "warning_enabled": False}
    (output_dir / "gallery_index.json").write_text(
        json.dumps(index, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "summary", "inference", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.protocol, args.summary, args.inference, args.output_dir)
    print(json.dumps({k: result[k] for k in ("status", "failure_count", "rendered_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
