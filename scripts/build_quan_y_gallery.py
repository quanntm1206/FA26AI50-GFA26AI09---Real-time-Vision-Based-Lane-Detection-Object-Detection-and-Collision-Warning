"""Deterministic qualitative gallery for Y2 frozen-model proposal diagnostics."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.validate_quan_carla_roadline_dynamic import sha


CONTROLS = (0, 15, 29)
MODELS = ("clrnet", "ufld", "laneatt")


def build(summary_path: Path, lock_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("gallery output already exists")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    records_path = Path(summary["records_path"])
    if (summary.get("schema") != "quan-y2-frozen-proposal-recall-v1"
            or summary.get("records_sha256") != sha(records_path)
            or summary.get("source_lock_sha256") != sha(lock_path)
            or summary.get("frame_count") != 60):
        raise RuntimeError("Y gallery source mismatch")
    rows = [json.loads(line) for line in records_path.read_text(
        encoding="utf-8").splitlines() if line]
    if len(rows) != 60:
        raise RuntimeError("Y gallery raw coverage mismatch")
    output_dir.mkdir(parents=True)
    entries = []
    for row in rows:
        capture = Path(lock["development"][row["source"]]["capture"]["path"])
        rgb = capture.parent / (row["sample_id"] + "_rgb.png")
        if sha(rgb) != row["rgb_sha256"]:
            raise RuntimeError("Y gallery RGB hash mismatch")
        entry = {"source": row["source"], "sample_id": row["sample_id"],
                 "frame_index": row["frame_index"], "rgb_path": str(rgb),
                 "rgb_sha256": sha(rgb), "models": {}}
        for model in MODELS:
            manifest = Path(lock["development"][row["source"]]["models"][model]
                            ["manifest"]["path"])
            pred_path = manifest.parent / (row["sample_id"] + ".json")
            if sha(pred_path) != row["models"][model]["prediction_sha256"]:
                raise RuntimeError("Y gallery prediction hash mismatch")
            method = row["models"][model]["method"]
            matched = method["matched_sides"]
            status = "both" if len(matched) == 2 else (
                "empty" if row["models"][model]["candidate_count"] == 0
                else "one_or_zero_side")
            info = {"status": status, "matched_sides": matched,
                    "candidate_count": row["models"][model]["candidate_count"],
                    "prediction_path": str(pred_path), "prediction_sha256": sha(pred_path)}
            if row["frame_index"] in CONTROLS:
                pred = json.loads(pred_path.read_text(encoding="utf-8"))
                image = Image.open(rgb).convert("RGB")
                draw = ImageDraw.Draw(image)
                for candidate in pred["candidates"]:
                    points = [(float(x), float(y)) for x, y in candidate["pixel_points"]]
                    if len(points) > 1:
                        draw.line(points, fill=(50, 240, 70), width=4)
                draw.rectangle((0, 0, min(image.width, 750), 38), fill=(10, 20, 30))
                draw.text((10, 10), f"{row['source']} {model} frame {row['frame_index']} | {status}",
                          fill="white")
                rendered = output_dir / f"{row['source']}_{model}_{row['frame_index']:02d}.png"
                image.save(rendered)
                info["render_path"] = str(rendered)
                info["render_sha256"] = sha(rendered)
                info["caption"] = ("RGB-only frozen proposals in green; "
                                   "matched-side result comes from evaluator-only CARLA paint")
            entry["models"][model] = info
        entries.append(entry)
    report = {"schema": "quan-y3-qualitative-gallery-v1",
              "status": "DIAGNOSTIC_ONLY",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "selection_rule": "index all 60 frames; render fixed controls 0, 15, 29 for each source/model; no tuning",
              "source_summary_sha256": sha(summary_path),
              "source_lock_sha256": sha(lock_path),
              "entry_count": len(entries), "rendered_count": len(CONTROLS) * 2 * len(MODELS),
              "entries": entries, "warning_enabled": False}
    with (output_dir / "gallery_index.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.summary, args.lock, args.output_dir)
    print(json.dumps({key: result[key] for key in ("status", "entry_count", "rendered_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
