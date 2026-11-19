"""Deterministic W3 failure gallery: every contrast16 miss plus fixed controls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.validate_quan_carla_roadline_dynamic import sha


CONTROLS = (0, 15, 29)


def choose_frames(rows: list[dict]) -> list[int]:
    return sorted(set(CONTROLS) | {
        row["frame_index"] for row in rows
        if len(row["predictions"]["contrast16"]["assessment"]["matched_sides"]) < 2
    })


def build(eval_path: Path, inference_path: Path, capture_path: Path,
          output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    summary = json.loads(eval_path.read_text(encoding="utf-8-sig"))
    inference = json.loads(inference_path.read_text(encoding="utf-8-sig"))
    capture = json.loads(capture_path.read_text(encoding="utf-8-sig"))
    records_path = Path(summary["records_path"])
    if (summary.get("schema") != "quan-w3-visible-paint-confirmation-v1"
            or summary["records_sha256"] != sha(records_path)
            or inference["prediction_record_total"] != 60
            or capture["frame_count"] != 30):
        raise RuntimeError("W3 gallery source mismatch")
    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 30 or [r["frame_index"] for r in rows] != list(range(30)):
        raise RuntimeError("W3 gallery record coverage mismatch")
    frames = set(choose_frames(rows))
    output_dir.mkdir(parents=True)
    entries = []
    for row in rows:
        sample = row["sample_id"]
        rgb_path = capture_path.parent / (sample + "_rgb.png")
        if sha(rgb_path) != row["source_rgb_sha256"]:
            raise RuntimeError("W3 RGB hash mismatch")
        entry = {"sample_id": sample, "frame_index": row["frame_index"],
                 "source_rgb": str(rgb_path), "source_rgb_sha256": sha(rgb_path),
                 "contrast16_failure": len(row["predictions"]["contrast16"]["assessment"]["matched_sides"]) < 2,
                 "methods": {}}
        predictions = {}
        for method in ("frozen_hsv", "contrast16"):
            path = inference_path.parent / method / (sample + ".json")
            if sha(path) != row["predictions"][method]["prediction_sha256"]:
                raise RuntimeError("W3 prediction hash mismatch")
            predictions[method] = json.loads(path.read_text(encoding="utf-8"))
            entry["methods"][method] = {
                "prediction_path": str(path), "prediction_sha256": sha(path),
                "candidate_count": predictions[method]["candidate_count"],
                "matched_sides": row["predictions"][method]["assessment"]["matched_sides"]}
        if row["frame_index"] in frames:
            source = Image.open(rgb_path).convert("RGB")
            canvas = Image.new("RGB", (source.width * 2, source.height), "black")
            draw = ImageDraw.Draw(canvas)
            for panel, method in enumerate(("frozen_hsv", "contrast16")):
                canvas.paste(source, (panel * source.width, 0))
                pred = predictions[method]
                for index, candidate in enumerate(pred["candidates"]):
                    points = [(float(x) + panel * source.width, float(y))
                              for x, y in candidate["pixel_points"]]
                    if len(points) > 1:
                        draw.line(points, fill=(45, 245, 65) if index in
                                  pred["context_selected_indices"] else (245, 55, 55), width=4)
                sides = ",".join(entry["methods"][method]["matched_sides"]) or "none"
                draw.rectangle((panel * source.width, 0,
                                (panel + 1) * source.width, 40), fill=(15, 20, 30))
                draw.text((panel * source.width + 12, 12),
                          f"{sample} | {method} | matched: {sides}", fill="white")
            rendered = output_dir / (sample + "_gallery.png")
            canvas.save(rendered)
            entry["image_path"] = str(rendered)
            entry["image_sha256"] = sha(rendered)
            entry["caption"] = "left=frozen HSV, right=contrast16; green=retained, red=rejected"
        entries.append(entry)
    index = {"schema": "quan-w3-failure-gallery-v1", "status": "DIAGNOSTIC_ONLY",
             "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "selection_rule": "render every contrast16 <2-side frame plus fixed frames 0,15,29; index all 30",
             "claim_scope": "one CARLA Town05 road37 episode; not road/physical/legal evidence",
             "eval_sha256": sha(eval_path), "inference_sha256": sha(inference_path),
             "capture_sha256": sha(capture_path), "record_count": len(entries),
             "failure_count": sum(e["contrast16_failure"] for e in entries),
             "rendered_count": len(frames), "entries": entries,
             "warning_enabled": False}
    (output_dir / "gallery_index.json").write_text(json.dumps(
        index, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eval", "inference", "capture", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.eval, args.inference, args.capture, args.output_dir)
    print(json.dumps({k: result[k] for k in ("record_count", "failure_count", "rendered_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
