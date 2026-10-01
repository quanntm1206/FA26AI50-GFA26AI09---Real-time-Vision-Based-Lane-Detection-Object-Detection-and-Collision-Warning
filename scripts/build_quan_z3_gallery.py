"""Deterministic Z3 failure gallery from frozen RGB predictions and evaluator rows."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.lock_quan_z2_validation import local_path
from scripts.validate_quan_carla_roadline_dynamic import sha


CONTROLS = (0, 15, 29)


def build(score_path: Path, inference_path: Path, refs_path: Path,
          output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("Z3 gallery output exists")
    score = json.loads(score_path.read_text(encoding="utf-8"))
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    raw_path = Path(score["records_path"])
    if (score.get("schema") != "quan-z3-development-gate-v1"
            or score.get("records_sha256") != sha(raw_path)
            or score.get("record_count") != 60
            or inference.get("record_count") != 60
            or refs.get("record_count") != 60):
        raise RuntimeError("Z3 gallery source mismatch")
    rows = [json.loads(line) for line in raw_path.read_text(
        encoding="utf-8").splitlines() if line]
    pred_map = {(r["source"], r["sample_id"]): r for r in inference["rows"]}
    ref_map = {(r["source"], r["sample_id"]): r for r in refs["records"]}
    if len(rows) != 60 or len(pred_map) != 60 or len(ref_map) != 60:
        raise RuntimeError("Z3 gallery raw coverage mismatch")
    output_dir.mkdir(parents=True)
    entries = []
    for row in rows:
        key = (row["source"], row["sample_id"])
        pred_item, ref = pred_map[key], ref_map[key]
        pred_path = local_path(pred_item["prediction_path"])
        rgb_path = Path(ref["rgb_path"])
        if (sha(pred_path) != pred_item["prediction_sha256"]
                or sha(rgb_path) != ref["rgb_sha256"]
                or sha(pred_path) != row["prediction_sha256"]):
            raise RuntimeError("Z3 gallery model/RGB hash mismatch")
        failure = len(row["matched_sides"]) < 2
        entry = {"source": row["source"], "sample_id": row["sample_id"],
                 "frame_index": row["frame_index"],
                 "two_side_failure": failure,
                 "matched_sides": row["matched_sides"],
                 "candidate_count": row["candidate_count"],
                 "rgb_path": str(rgb_path), "rgb_sha256": sha(rgb_path),
                 "prediction_path": str(pred_path), "prediction_sha256": sha(pred_path)}
        if failure or row["frame_index"] in CONTROLS:
            prediction = json.loads(pred_path.read_text(encoding="utf-8"))
            image = Image.open(rgb_path).convert("RGB")
            draw = ImageDraw.Draw(image)
            for candidate in prediction["candidates"]:
                points = [(float(x), float(y)) for x, y in candidate["pixel_points"]]
                if len(points) > 1:
                    draw.line(points, fill=(45, 240, 80), width=4)
            label = (f"{row['source']} f{row['frame_index']} "
                     f"{','.join(row['matched_sides']) or 'none'}")
            draw.rectangle((0, 0, min(image.width, 800), 40), fill=(12, 22, 33))
            draw.text((10, 12), label, fill="white")
            render = output_dir / f"{row['source']}_{row['frame_index']:02d}.png"
            image.save(render)
            entry["render_path"] = str(render)
            entry["render_sha256"] = sha(render)
            entry["caption"] = (
                "Frozen RGB-only proposals in green; side match from evaluator-only CARLA paint")
        entries.append(entry)
    report = {"schema": "quan-z3-failure-gallery-v1",
              "status": "SIMULATOR_DIAGNOSTIC_ONLY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "selection_rule": "index all 60; render every missing-two-side frame plus fixed controls 0,15,29 per source",
              "score_sha256": sha(score_path),
              "inference_sha256": sha(inference_path),
              "references_sha256": sha(refs_path),
              "record_count": len(entries),
              "failure_count": sum(item["two_side_failure"] for item in entries),
              "render_count": sum("render_path" in item for item in entries),
              "entries": entries, "warning_enabled": False}
    with (output_dir / "gallery_index.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "inference", "refs", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.score, args.inference, args.refs, args.output_dir)
    print(json.dumps({k: result[k] for k in (
        "status", "record_count", "failure_count", "render_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
