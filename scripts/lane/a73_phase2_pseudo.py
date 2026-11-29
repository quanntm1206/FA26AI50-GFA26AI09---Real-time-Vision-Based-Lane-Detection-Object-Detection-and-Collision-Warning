"""Run *unreviewed* CLRNet/UFLD/C16 pseudo labels on the A73 drive queue.

This intentionally has no ground-truth or accuracy code. Output is resumable
JSONL plus small visual-review overlays; inference never modifies source JPEGs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from adas_baselines.lane.rv2 import bdd_marking as B
from adas_baselines.lane.rv2 import marking_cnn_v5 as C
from adas_baselines.lane.rv3 import fast_marking as F
from phone_pipeline_pc import C4, clrnet_lanes, ufld_lanes


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def lanes_json(lanes: list[dict]) -> list[dict]:
    return [{"points": np.rint(lane["pts"]).astype(int).tolist()} for lane in lanes]


def marking_for_side(geo: dict | None, side: str, gray: np.ndarray, hsv: np.ndarray,
                     session: ort.InferenceSession, width: int) -> dict:
    if geo is None:
        return {"type": None, "reason": "NO_EGO_GEOMETRY"}
    g, yl, xo, *_ = B.strip(gray, hsv, geo[side]["pts"], geo["y_vp"], geo["h"], 800.0 * width / 1280.0)
    if not np.isfinite(xo[1]):
        return {"type": None, "reason": "NO_STRIP"}
    p = np.asarray(session.run(None, {"strips": C.normalise(g, float(xo[1]))[None]})[0][0], dtype=float)
    c4, _ = F.decide_and_paint(g, yl, "ok", float(xo[1]), C4)
    if c4.get("multiplicity"):
        keep = np.array([item[1] == c4["multiplicity"] for item in C.CLASSES])
        p = np.where(keep, p, 0.0)
        p /= max(p.sum(), 1e-9)
    index = int(np.argmax(p))
    typ, multiplicity = C.CLASSES[index]
    return {"type": typ if p[index] >= 0.5 else None,
            "multiplicity": multiplicity if p[index] >= 0.5 else None,
            "color": c4.get("color") if p[index] >= 0.5 else None,
            "confidence": round(float(p[index]), 5),
            "reason": None if p[index] >= 0.5 else "LOW_CONFIDENCE"}


def make_overlay(image: np.ndarray, clr: list[dict], ufld: list[dict], marks: dict,
                 output: Path) -> None:
    h, w = image.shape[:2]
    scale = min(960 / w, 540 / h)
    canvas = cv2.resize(image, (round(w * scale), round(h * scale)))
    for lanes, color in ((ufld, (255, 180, 0)), (clr, (0, 255, 0))):
        for lane in lanes:
            points = np.rint(lane["pts"] * scale).astype(np.int32)
            if len(points) >= 2:
                cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)
    legend = "CLR green / UFLD blue; C16 L:{} R:{}".format(
        marks["left"].get("type") or "?", marks["right"].get("type") or "?")
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 880), 28), (0, 0, 0), -1)
    cv2.putText(canvas, legend, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError(f"Could not encode overlay for {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded.tobytes())


def process(row: dict[str, str], root: Path, overlay_root: Path, sc, su, sm) -> dict:
    relative = Path(row["frame_file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe frame path: {relative}")
    source = root / relative
    image = B.imread(source)
    if image is None:
        raise ValueError(f"Unreadable image: {source}")
    h, w = image.shape[:2]
    crop_height = min(h, int(w / (1640.0 / 590.0)))
    crop_top = min(max(int(0.17 * h), 0), h - crop_height)
    clr = clrnet_lanes(sc, image, crop_top, crop_height)
    ufld = ufld_lanes(su, image, crop_top, crop_height)
    geometry = B.ego_geometry(clr, w, h)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    marks = {side: marking_for_side(geometry, side, gray, hsv, sm, w) for side in ("left", "right")}
    overlay = relative.with_suffix(".jpg")
    make_overlay(image, clr, ufld, marks, overlay_root / overlay)
    return {"frame_file": row["frame_file"], "source": row["source"], "session": row["session"],
            "video_ms": row["video_ms"], "lighting": row.get("lighting", ""),
            "status": "pseudo", "image_width": w, "image_height": h,
            "clrnet": lanes_json(clr), "ufld": lanes_json(ufld), "marking": marks,
            "ego_geometry": ({"y_vp_px": round(geometry["y_vp"], 2),
                              "h_m_at_assumed_lane_width_3p6m": round(geometry["h"], 4)} if geometry else None),
            "overlay_file": str(overlay).replace("\\", "/")}


def run(args: argparse.Namespace) -> dict:
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    queue = read_rows(args.queue)
    roles = {r["frame_file"]: r["split"] for r in read_rows(args.split)} if args.split else {}
    if args.require_cuda and "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDAExecutionProvider is unavailable; no silent CPU fallback")
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if args.require_cuda else ["CPUExecutionProvider"])
    sessions = [ort.InferenceSession(str(p), providers=providers) for p in (args.clrnet, args.ufld, args.marking)]
    if args.require_cuda and any(s.get_providers()[0] != "CUDAExecutionProvider" for s in sessions):
        raise RuntimeError("One or more ONNX models silently fell back to CPU")
    metadata = {"schema": "a73-unreviewed-pseudo-v1", "queue_sha256": sha256(args.queue),
                "models": {name: {"file": str(p), "sha256": sha256(p)} for name, p in
                           (("clrnet", args.clrnet), ("ufld", args.ufld), ("marking_c16", args.marking))},
                "providers": [s.get_providers() for s in sessions], "crop_top_fraction": 0.17,
                "marking_threshold": 0.5, "ground_truth": False, "accuracy": None,
                "notes": "Lane decoder omits per-lane scores; C16 confidence is an uncalibrated pseudo score."}
    meta_path = output / "pseudo_manifest.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError("Existing output metadata differs; use a new output directory")
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    results = output / "pseudo_frames.jsonl"
    done = set()
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            done.add(json.loads(line)["frame_file"])
    counts = Counter()
    with results.open("a", encoding="utf-8") as stream:
        for row in queue:
            if row["frame_file"] in done:
                continue
            if args.limit and sum(counts.values()) >= args.limit:
                break
            try:
                result = process(row, args.images_root, output / "overlays", *sessions)
                result["split"] = roles.get(row["frame_file"], "")
                counts["pseudo"] += 1
            except Exception as exc:
                result = {"frame_file": row["frame_file"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                counts["error"] += 1
            stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            if sum(counts.values()) % 100 == 0:
                print(json.dumps({"processed_this_run": sum(counts.values()), "errors": counts["error"]}), flush=True)
    return {"queue_rows": len(queue), "already_done": len(done), "processed_this_run": dict(counts),
            "output": str(results)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queue", "images-root", "out", "clrnet", "ufld", "marking"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
