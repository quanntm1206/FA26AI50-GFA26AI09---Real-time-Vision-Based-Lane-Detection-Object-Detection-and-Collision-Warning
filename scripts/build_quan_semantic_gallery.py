"""Deterministic R3 gallery: all scene-class disagreements plus fixed controls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.validate_quan_carla_roadline_dynamic import sha


def choose_frames(rows: list[dict], *, controls: tuple[int, ...] = (0, 16)) -> list[int]:
    chosen = set(controls)
    for row in rows:
        if any((vote["group"] == "selected" and vote["dominant_name"] != "RoadLine")
               or (vote["group"] == "rejected" and vote["dominant_name"] == "RoadLine")
               for vote in row["candidate_votes"]):
            chosen.add(row["frame_index"])
    return sorted(chosen)


def build(audit_path: Path, capture_path: Path, classical_path: Path,
          output_dir: Path) -> dict:
    if output_dir.exists():
        raise RuntimeError("output dir exists; use new run_id")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if (audit.get("status") != "SIMULATOR_SCENE_CLASS_DIAGNOSTIC_ONLY"
            or audit.get("old_capture_sha256") != sha(capture_path)
            or audit.get("classical_manifest_sha256") != sha(classical_path)
            or sha(Path(audit["records_path"])) != audit["records_sha256"]):
        raise RuntimeError("gallery source binding mismatch")
    rows = [json.loads(line) for line in Path(audit["records_path"]).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 30 or [row["frame_index"] for row in rows] != list(range(30)):
        raise RuntimeError("gallery raw coverage mismatch")
    by_frame = {row["frame_index"]: row for row in rows}
    frame_ids = choose_frames(rows)
    output_dir.mkdir(parents=True)
    entries = []
    for frame in frame_ids:
        row = by_frame[frame]
        sample = row["sample_id"]
        image_path = capture_path.parent / (sample + "_rgb.png")
        prediction_path = classical_path.parent / "predictions" / (sample + ".json")
        if sha(image_path) != row["old_rgb_sha256"]:
            raise RuntimeError(f"gallery RGB hash mismatch: {sample}")
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        canvas = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        captions = []
        for vote in row["candidate_votes"]:
            index = vote["original_index"]
            candidate = prediction["candidates"][index]
            color = "#00ff88" if vote["group"] == "selected" else "#ff6677"
            for x, y in candidate["pixel_points"]:
                draw.ellipse((x-5, y-5, x+5, y+5), outline=color, width=3)
            anchor = round(candidate["anchor_x_px"])
            captions.append(f"{index}:{vote['group']}:{vote['dominant_name']}@{anchor}")
        draw.rectangle((0, 0, canvas.width, 42), fill="#111820")
        draw.text((12, 12), f"{sample} | " + " | ".join(captions), fill="white")
        rendered = output_dir / (sample + "_gallery.png")
        canvas.save(rendered)
        entries.append({"sample_id": sample, "frame_index": frame,
                        "selection_rule": "all disagreements plus fixed controls 0 and 16",
                        "source_image": str(image_path), "source_image_sha256": sha(image_path),
                        "source_prediction": str(prediction_path),
                        "source_prediction_sha256": sha(prediction_path),
                        "gallery_image": str(rendered), "gallery_image_sha256": sha(rendered),
                        "caption": "; ".join(captions)})
    index = {"schema": "quan-r3-semantic-gallery-v1", "status": "COMPLETE",
             "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "claim_scope": "CARLA scene-class diagnostic only; green=retained, red=rejected",
             "selection_rule": "all selected non-RoadLine or rejected RoadLine; controls frame 0 and 16",
             "audit_sha256": sha(audit_path), "entry_count": len(entries), "entries": entries,
             "warning_enabled": False}
    (output_dir / "gallery_index.json").write_text(
        json.dumps(index, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "capture", "classical", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.audit, args.capture, args.classical, args.output_dir)
    print(json.dumps({"status": result["status"], "entry_count": result["entry_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
