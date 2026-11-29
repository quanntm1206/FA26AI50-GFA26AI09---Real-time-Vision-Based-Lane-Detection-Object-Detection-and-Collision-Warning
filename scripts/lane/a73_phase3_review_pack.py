"""Build the read-only A73 eval review packet and continuous TTC context clips."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from a73_eval import read_csv, read_jsonl
from a73_phase3_cvat_import import compare_xml
from a73_phase3_review_preflight import sha256


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _segments(xml: Path, count: int) -> list[dict]:
    root = ET.parse(xml).getroot()
    segments = [{"job_id": int(item.findtext("id")), "start": int(item.findtext("start")),
                 "stop": int(item.findtext("stop"))}
                for item in root.findall("./meta/task/segments/segment")]
    if sorted(index for part in segments for index in range(part["start"], part["stop"] + 1)) != list(range(count)):
        raise ValueError("CVAT jobs do not partition all eval image IDs exactly once")
    return segments


def _job(image_id: int, segments: list[dict]) -> int:
    return next(part["job_id"] for part in segments if part["start"] <= image_id <= part["stop"])


def review_template(task_id: int, frames: int) -> dict:
    return {"schema": "a73-human-review-v1", "task_id": task_id, "status": "draft",
            "reviewed_by": "", "reviewed_frames": 0, "annotation_sha256": "",
            "expected_frames": frames,
            "note": "Only reviewer may set human_reviewed after checking all images and shapes."}


def verify_frozen(artifacts: Path) -> dict:
    """Check split, source images, ZIP, and the existing CVAT round-trip without login."""
    split = artifacts / "eval_split.csv"
    manifest = json.loads((artifacts / "eval_manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in read_csv(split) if row["split"] == "eval"]
    if manifest["schema"] != "a73-eval-split-v1" or manifest["roles"]["eval"] != 597 or len(rows) != 597:
        raise ValueError("Expected frozen v1 split with 597 eval images")
    if sha256(split) != manifest["eval_split_sha256"]:
        raise ValueError("Frozen split SHA-256 mismatch")
    if len({row["frame_file"] for row in rows}) != 597:
        raise ValueError("Duplicate eval frame_file")

    folder = artifacts / "cvat_v1"
    mapping = {row["frame_file"]: row["cvat_name"] for row in read_csv(folder / "cvat_frame_map.csv")}
    if any(row["frame_file"] not in mapping for row in rows) or len({mapping[row["frame_file"]] for row in rows}) != 597:
        raise ValueError("CVAT mapping incomplete or duplicate")
    zip_path = folder / "cvat_eval_images.zip"
    hash_lines = []
    with zipfile.ZipFile(zip_path) as archive:
        if set(archive.namelist()) != {mapping[row["frame_file"]] for row in rows}:
            raise ValueError("CVAT image ZIP does not match eval mapping")
        for row in sorted(rows, key=lambda item: item["frame_file"]):
            relative = Path(row["frame_file"])
            source = (artifacts / relative).resolve()
            if not source.is_relative_to(artifacts.resolve()) or not source.is_file():
                raise ValueError(f"Missing or unsafe source frame: {relative}")
            raw = source.read_bytes()
            source_hash = hashlib.sha256(raw).hexdigest()
            if hashlib.sha256(archive.read(mapping[row["frame_file"]])).hexdigest() != source_hash:
                raise ValueError(f"CVAT ZIP image differs from source: {relative}")
            hash_lines.append(f"{row['frame_file']} {source_hash}\n")
    images_hash = hashlib.sha256("".join(hash_lines).encode()).hexdigest()
    if images_hash != manifest["eval_images_sha256"]:
        raise ValueError("Frozen eval images SHA-256 mismatch")

    imported = json.loads((folder / "import_report.json").read_text(encoding="utf-8"))
    if imported.get("project_id") != 1 or imported.get("pilot", {}).get("task_id") != 1 or imported.get("eval", {}).get("task_id") != 2:
        raise ValueError("CVAT project/task IDs differ from approved baseline")
    checks = {}
    for stage, expected in (("pilot", 30), ("eval", 597)):
        state = imported[stage]
        export = folder / f"{stage}_roundtrip.xml"
        original = folder / ("pilot_30_annotations.xml" if stage == "pilot" else "cvat_eval_annotations.xml")
        check = compare_xml(original, export)
        if not state.get("roundtrip_pass") or not check["pass"] or check["images"] != expected:
            raise ValueError(f"CVAT {stage} round-trip mismatch: {check['errors'][:3]}")
        if sha256(export) != state["export_xml_sha256"]:
            raise ValueError(f"CVAT {stage} round-trip export SHA-256 mismatch")
        checks[stage] = check
    return {"status": "verified_pseudo_not_ground_truth", "eval_frames": 597,
            "eval_split_sha256": manifest["eval_split_sha256"],
            "eval_images_sha256": images_hash, "project_id": 1,
            "pilot_task_id": 1, "eval_task_id": 2, "roundtrip": checks}


def _sheet(archive: zipfile.ZipFile, names: list[str], captions: dict[str, str], output: Path) -> None:
    cols, tile_w, tile_h, thumb_h = 10, 240, 160, 135
    rows = (len(names) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "#202328")
    draw = ImageDraw.Draw(sheet)
    for index, name in enumerate(names):
        image = Image.open(io.BytesIO(archive.read(name))).convert("RGB")
        image.thumbnail((tile_w, thumb_h))
        x, y = index % cols * tile_w, index // cols * tile_h
        sheet.paste(image, (x + (tile_w - image.width) // 2, y))
        draw.text((x + 4, y + thumb_h + 3), captions.get(name, name)[:38], fill="white")
    sheet.save(output, "JPEG", quality=85)


def _context_window(event: dict, duration_s: float, width_s: float = 10.0) -> tuple[float, float]:
    times = [float(item["t_ms"]) / 1000 for item in event["observations"]]
    center = (min(times) + max(times)) / 2
    start = max(0.0, min(center - width_s / 2, duration_s - width_s))
    return round(start, 3), round(min(width_s, duration_s - start), 3)


def render_context(artifacts: Path, output: Path) -> list[dict]:
    events = json.loads((artifacts / "consistency_v1/summary.json").read_text(encoding="utf-8"))["ttc_events"]
    output.mkdir(parents=True, exist_ok=True)
    clips = []
    for index, event in enumerate(events, 1):
        session = event["session"]
        source_manifest = json.loads((artifacts / session / "manifest.json").read_text(encoding="utf-8"))
        video = next(item for item in source_manifest["raw_files"] if item["path"].lower().endswith(".mp4"))
        path = Path(video["path"])
        if not path.is_file() or path.stat().st_size != video["bytes"]:
            raise ValueError(f"Source video missing/size changed: {path}")
        start, duration = _context_window(event, float(source_manifest["video"]["duration_s"]))
        target = output / f"event_{index:02d}_context.mp4"
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start),
                   "-i", str(path), "-t", str(duration), "-map", "0:v:0", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "24", "-movflags", "+faststart", str(target)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                "-show_entries", "stream=nb_read_frames,duration", "-of", "json", str(target)],
                               check=True, capture_output=True, text=True)
        stream = json.loads(probe.stdout)["streams"][0]
        frames = int(stream["nb_read_frames"])
        if frames < 100 or float(stream["duration"]) < min(duration - 1, 8):
            raise ValueError(f"Continuous context clip too short: {target}")
        clips.append({"event": index, "session": session, "context_clip": str(target),
                      "context_sha256": sha256(target), "start_s": start, "duration_s": float(stream["duration"]),
                      "decoded_frames": frames, "sampled_observations": len(event["observations"]),
                      "source_video": str(path), "source_sha256_from_ingest_manifest": video["sha256"],
                      "warning": "Visual context only; TTC is unverified and unsafe for alert decisions"})
    return clips


def build_review_pack(artifacts: Path, output: Path) -> dict:
    baseline = verify_frozen(artifacts)
    output.mkdir(parents=True, exist_ok=True)
    folder = artifacts / "cvat_v1"
    split = {row["frame_file"]: row for row in read_csv(artifacts / "eval_split.csv") if row["split"] == "eval"}
    frame_map = {row["cvat_name"]: row["frame_file"] for row in read_csv(folder / "cvat_frame_map.csv")
                 if row["frame_file"] in split}
    root = ET.parse(folder / "eval_roundtrip.xml").getroot()
    images = sorted(root.findall("image"), key=lambda item: int(item.attrib["id"]))
    if (len(images) != 597 or [int(image.attrib["id"]) for image in images] != list(range(597))
            or {image.get("name") for image in images} != set(frame_map)):
        raise ValueError("CVAT export image IDs/names do not match eval mapping")
    segments = _segments(folder / "eval_roundtrip.xml", 597)
    pseudo = read_jsonl(artifacts / "pseudo_v1/pseudo_frames.jsonl")
    objects = read_jsonl(artifacts / "objects_v1/object_frames.jsonl")
    osm = {row["frame_file"]: row for row in read_csv(artifacts / "osm_v1/eval_osm_road.csv")}
    fields = ["cvat_id", "job_id", "cvat_name", "frame_file", "source", "lighting", "session",
              "video_ms", "road_speed_proxy", "osm_highway_tag", "pseudo_lanes", "pseudo_boxes", "mean_luma",
              "laplacian_variance", "qc_flags", "human_review_status", "review_notes"]
    rows, captions = [], {}
    with zipfile.ZipFile(folder / "cvat_eval_images.zip") as archive:
        for image in images:
            name, number = image.attrib["name"], int(image.attrib["id"])
            frame = frame_map[name]
            source = split[frame]
            pixels = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            if pixels is None or pixels.shape != (int(image.attrib["height"]), int(image.attrib["width"])):
                raise ValueError(f"Image cannot decode or has wrong dimensions: {name}")
            small = cv2.resize(pixels, (480, 270), interpolation=cv2.INTER_AREA)
            mean_luma = float(np.mean(small))
            sharpness = float(cv2.Laplacian(small, cv2.CV_64F).var())
            lanes = len(pseudo[frame]["clrnet"])
            boxes = len(objects[frame]["boxes"])
            flags = []
            if source["lighting"] in ("night", "dusk"):
                flags.append(source["lighting"])
            if lanes == 0:
                flags.append("no_pseudo_lane")
            if boxes == 0:
                flags.append("no_pseudo_box")
            road_tag = osm.get(frame, {}).get("highway_tag", "")
            if source["source"] == "A73" and not road_tag:
                flags.append("osm_unknown")
            if mean_luma < 35:
                flags.append("low_luma_proxy")
            if sharpness < 20:
                flags.append("low_detail_proxy")
            row = {"cvat_id": number, "job_id": _job(number, segments), "cvat_name": name,
                   "frame_file": frame, "source": source["source"], "lighting": source["lighting"],
                   "session": source["session"], "video_ms": source["video_ms"],
                   "road_speed_proxy": source["road_speed_proxy"], "osm_highway_tag": road_tag,
                   "pseudo_lanes": lanes,
                   "pseudo_boxes": boxes, "mean_luma": round(mean_luma, 2),
                   "laplacian_variance": round(sharpness, 2), "qc_flags": ";".join(flags),
                   "human_review_status": "", "review_notes": ""}
            rows.append(row)
            captions[name] = f"#{number:03d} J{row['job_id']} {source['lighting']}"
        with (output / "review_queue.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        for part in segments:
            names = [images[index].attrib["name"] for index in range(part["start"], part["stop"] + 1)]
            _sheet(archive, names, captions, output / f"job_{part['job_id']}_contact.jpg")
        with zipfile.ZipFile(folder / "pilot_30_images.zip") as pilot:
            pilot_names = pilot.namelist()
            if len(pilot_names) != 30 or any(name not in captions for name in pilot_names):
                raise ValueError("Pilot 30 images do not match eval task")
            _sheet(pilot, pilot_names, captions, output / "pilot_30_contact.jpg")
    _write_json(output / "review_manifest.template.json", review_template(2, 597))
    clips = render_context(artifacts, output / "ttc_context")
    flag_counts = Counter(flag for row in rows for flag in row["qc_flags"].split(";") if flag)
    report = {"schema": "a73-phase3-review-pack-v1", "baseline": baseline,
              "review_queue": str(output / "review_queue.csv"), "job_segments": segments,
              "contact_sheets": [str(output / f"job_{part['job_id']}_contact.jpg") for part in segments],
              "pilot_contact": str(output / "pilot_30_contact.jpg"),
              "review_manifest_template": str(output / "review_manifest.template.json"),
              "beep_manifest": str(artifacts / "beep_review_v1/review_manifest.json"),
              "ttc_context": clips, "qc_flag_counts": dict(flag_counts),
              "caution": "QC flags are triage proxies; pseudo labels and TTC are not ground truth"}
    _write_json(output / "review_pack_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = build_review_pack(args.artifacts, args.out)
    print(json.dumps({"status": result["baseline"]["status"], "frames": 597,
                      "jobs": len(result["job_segments"]), "ttc_context": len(result["ttc_context"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
