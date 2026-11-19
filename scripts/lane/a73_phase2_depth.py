"""Resumable, unvalidated metric-depth suggestions from local DA-V2-Small VKITTI weights.

Saved 16-bit PNG pixels are centimetres, downsampled to 384x216. They are
predictions, not calibrated distance ground truth or TTC measurements.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_objects(path: Path | None) -> dict[str, list[dict]]:
    if path is None:
        return {}
    output = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["status"] == "pseudo":
                output[row["frame_file"]] = row["boxes"]
    return output


def boxes_with_depth(boxes: list[dict], depth: np.ndarray) -> list[dict]:
    h, w = depth.shape
    enriched = []
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        x1, x2 = max(0, min(w, round(x1))), max(0, min(w, round(x2)))
        y1, y2 = max(0, min(h, round(y1))), max(0, min(h, round(y2)))
        # Interior bottom-middle of object; avoids background around box edges.
        ax, bx = x1 + (x2 - x1) // 5, x2 - (x2 - x1) // 5
        ay, by = y1 + (y2 - y1) // 2, y2 - (y2 - y1) // 10
        patch = depth[ay:by, ax:bx]
        estimate = round(float(np.median(patch)), 2) if patch.size else None
        enriched.append({"label": box["label"], "xyxy": box["xyxy"],
                         "depth_median_m": estimate})
    return enriched


def run(args: argparse.Namespace) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    with args.queue.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    objects = load_objects(args.objects)
    sys.path.insert(0, str(args.source))
    from depth_anything_v2.dpt import DepthAnythingV2  # verified local metric_depth source

    model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=80)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_cuda and device != "cuda":
        raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    model = model.to(device).eval()
    metadata = {"schema": "a73-unreviewed-depth-pseudo-v1", "queue_sha256": sha256(args.queue),
                "weights": str(args.weights), "weights_sha256": sha256(args.weights),
                "model": "Depth-Anything-V2 metric VKITTI vits", "max_depth_m": 80,
                "saved_depth_unit": "centimetres uint16", "saved_size": [384, 216],
                "input_size": args.input_size, "source": str(args.source),
                "objects_sha256": sha256(args.objects) if args.objects else None,
                "ground_truth": False, "accuracy": None, "ttc": None,
                "note": "Synthetic-trained depth. No camera-specific calibration or measured distance validation."}
    manifest = args.out / "depth_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != metadata:
        raise ValueError("Existing depth manifest differs; use a new output directory")
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    output = args.out / "depth_frames.jsonl"
    done = set()
    if output.exists():
        with output.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["status"] == "pseudo":
                    done.add(item["frame_file"])
    counts = Counter()
    with output.open("a", encoding="utf-8") as stream:
        for row in rows:
            relative = Path(row["frame_file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe frame path: {relative}")
            if row["frame_file"] in done:
                continue
            if args.limit and sum(counts.values()) >= args.limit:
                break
            try:
                image = cv2.imdecode(np.fromfile(str(args.images_root / relative), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Unreadable source image")
                with torch.inference_mode():
                    depth = model.infer_image(image, input_size=args.input_size)
                small = cv2.resize(depth, (384, 216), interpolation=cv2.INTER_AREA)
                depth_cm = np.clip(np.rint(small * 100), 0, 8000).astype(np.uint16)
                png = relative.with_suffix(".png")
                jpeg = relative.with_suffix(".jpg")
                for folder in (args.out / "depth_cm" / png.parent, args.out / "overlays" / jpeg.parent):
                    folder.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode(".png", depth_cm)
                if not ok:
                    raise RuntimeError("Could not encode depth PNG")
                (args.out / "depth_cm" / png).write_bytes(encoded.tobytes())
                color = cv2.applyColorMap(cv2.convertScaleAbs(depth_cm, alpha=255 / 8000), cv2.COLORMAP_TURBO)
                ok, encoded = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if not ok:
                    raise RuntimeError("Could not encode depth overlay")
                (args.out / "overlays" / jpeg).write_bytes(encoded.tobytes())
                item = {"frame_file": row["frame_file"], "status": "pseudo",
                        "depth_cm_png": str(png).replace("\\", "/"),
                        "depth_median_m": round(float(np.median(depth)), 2),
                        "object_depth": boxes_with_depth(objects.get(row["frame_file"], []), depth)}
                counts["pseudo"] += 1
            except Exception as exc:
                item = {"frame_file": row["frame_file"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                counts["error"] += 1
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            if sum(counts.values()) % 100 == 0:
                print(json.dumps({"processed_this_run": sum(counts.values()), "errors": counts["error"]}), flush=True)
    return {"queue_rows": len(rows), "already_done": len(done), "processed_this_run": dict(counts), "output": str(output)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queue", "images-root", "weights", "source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--objects", type=Path)
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true")
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
