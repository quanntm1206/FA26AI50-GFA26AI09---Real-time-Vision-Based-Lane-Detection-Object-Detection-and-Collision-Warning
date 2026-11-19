"""X4 deterministic selector failure gallery; evaluator used only for indexing."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.validate_quan_carla_roadline_dynamic import sha


CONTROLS = (0, 15, 29)


def choose_frames(rows: list[dict]) -> list[int]:
    return sorted(set(CONTROLS) | {row["frame_index"] for row in rows
                                   if len(row["methods"]["nearest_center"]["matched_sides"]) < 2})


def build(eval_path: Path, model_path: Path, selector_path: Path,
          capture_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    summary = json.loads(eval_path.read_text(encoding="utf-8-sig"))
    model = json.loads(model_path.read_text(encoding="utf-8-sig"))
    selection = json.loads(selector_path.read_text(encoding="utf-8-sig"))
    capture = json.loads(capture_path.read_text(encoding="utf-8-sig"))
    records_path = Path(summary["records_path"])
    if (summary.get("schema") != "quan-x-ego-selector-evaluation-v1"
            or summary.get("status") != "CONFIRMATION_DIAGNOSTIC_ONLY"
            or summary.get("frame_count") != 30
            or summary.get("records_sha256") != sha(records_path)
            or model.get("record_total") != 30
            or selection.get("record_total") != 30
            or capture.get("frame_count") != 30):
        raise RuntimeError("X gallery source binding mismatch")
    rows = [json.loads(x) for x in records_path.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    if len(rows) != 30 or [r["frame_index"] for r in rows] != list(range(30)):
        raise RuntimeError("X gallery raw coverage mismatch")
    render_frames = set(choose_frames(rows))
    output_dir.mkdir(parents=True)
    entries = []
    for row in rows:
        sample = row["sample_id"]
        rgb_path = capture_path.parent / (sample + "_rgb.png")
        pred_path = model_path.parent / (sample + ".json")
        selector_record_path = selector_path.parent / "nearest_center" / (sample + ".json")
        if (sha(rgb_path) != row["source_rgb_sha256"]
                or sha(pred_path) != row["model_prediction_sha256"]):
            raise RuntimeError("X gallery RGB/model hash mismatch")
        prediction = json.loads(pred_path.read_text(encoding="utf-8"))
        choice = json.loads(selector_record_path.read_text(encoding="utf-8"))
        if (choice["model_prediction_sha256"] != sha(pred_path)
                or choice["sample_id"] != sample):
            raise RuntimeError("X gallery selector hash/identity mismatch")
        entry = {"sample_id": sample, "frame_index": row["frame_index"],
                 "selector_failure": len(row["methods"]["nearest_center"]["matched_sides"]) < 2,
                 "selector_reason_codes": choice["reason_codes"],
                 "matched_sides": row["methods"]["nearest_center"]["matched_sides"],
                 "source_rgb": str(rgb_path), "source_rgb_sha256": sha(rgb_path),
                 "model_prediction": str(pred_path), "model_prediction_sha256": sha(pred_path),
                 "selector_record": str(selector_record_path),
                 "selector_record_sha256": sha(selector_record_path)}
        if row["frame_index"] in render_frames:
            image = Image.open(rgb_path).convert("RGB")
            canvas = Image.new("RGB", (image.width * 2, image.height), "black")
            canvas.paste(image, (0, 0))
            canvas.paste(image, (image.width, 0))
            draw = ImageDraw.Draw(canvas)
            for panel in (0, 1):
                for index, candidate in enumerate(prediction["candidates"]):
                    points = [(float(x) + panel * image.width, float(y))
                              for x, y in candidate["pixel_points"]]
                    if len(points) > 1:
                        selected = panel == 0 or index in choice["selected_indices"]
                        draw.line(points, fill=(45, 240, 70) if selected else (245, 60, 55), width=4)
                label = "all decoded" if panel == 0 else "nearest-center selected"
                draw.rectangle((panel * image.width, 0, (panel + 1) * image.width, 40),
                               fill=(15, 20, 30))
                draw.text((panel * image.width + 12, 12),
                          f"{sample} | {label} | {','.join(entry['matched_sides']) or 'none'}",
                          fill="white")
            rendered = output_dir / (sample + "_gallery.png")
            canvas.save(rendered)
            entry["image_path"] = str(rendered)
            entry["image_sha256"] = sha(rendered)
            entry["caption"] = "left=all decoded; right=selected green/rejected red; CARLA diagnostic only"
        entries.append(entry)
    index = {"schema": "quan-x4-selector-gallery-v1", "status": "DIAGNOSTIC_ONLY",
             "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "selection_rule": "index all 30 frames; render every nearest-center missing-two-side frame plus fixed controls 0,15,29",
             "claim_scope": "one CARLA route9 episode; not real-road or legal evidence",
             "source_hashes": {"evaluation": sha(eval_path), "model": sha(model_path),
                               "selector": sha(selector_path), "capture": sha(capture_path)},
             "record_count": len(entries),
             "failure_count": sum(e["selector_failure"] for e in entries),
             "rendered_count": len(render_frames), "entries": entries,
             "warning_enabled": False}
    (output_dir / "gallery_index.json").write_text(json.dumps(
        index, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eval", "model", "selector", "capture", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.eval, args.model, args.selector, args.capture, args.output_dir)
    print(json.dumps({k: result[k] for k in ("record_count", "failure_count", "rendered_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
