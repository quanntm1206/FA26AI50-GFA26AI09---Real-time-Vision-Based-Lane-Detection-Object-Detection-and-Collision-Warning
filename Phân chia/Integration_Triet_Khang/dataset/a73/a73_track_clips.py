"""Select stratified A73 eval tracking clips, extract frames, BoT-SORT prelabel, CVAT video XML."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
VRU_LABELS = {"motorcycle", "rider", "pedestrian"}
LIGHTINGS = ("day", "night", "dusk")
DASHCAM_LIGHTINGS = ("night", "dusk", "day")  # night/dusk first
DASHCAM_AVI_DURATION_MS = 60_000.0
SEED = 17
MIN_GAP_MS = 30_000


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def load_queue(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_objects(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["frame_file"]] = rec
    return out


def vru_count(rec: dict | None) -> int:
    if not rec:
        return 0
    return sum(1 for b in rec.get("boxes", []) if b.get("label") in VRU_LABELS)


def dashcam_avi_from_frame(frame_file: str) -> tuple[str, float]:
    """Map dashcam_frames/VID_017_0005.jpg -> (VID_017.AVI, 5.0 seconds)."""
    stem = Path(frame_file).stem
    if "_" not in stem:
        raise SystemExit(f"cannot parse dashcam frame name: {frame_file}")
    vid, sec_s = stem.rsplit("_", 1)
    try:
        sec = float(int(sec_s))
    except ValueError as e:
        raise SystemExit(f"cannot parse dashcam seconds from {frame_file}") from e
    return f"{vid}.AVI", sec


def dashcam_video_path(raw_root: Path, frame_file: str) -> Path:
    avi, _sec = dashcam_avi_from_frame(frame_file)
    return Path(raw_root) / "dashcam_F" / "1" / avi  # RAW root = E:/A73_raw/drive_20261004 (dashcam_F sits next to raw/)


def crop_dashcam_frame(frame):
    """1920x1088 dashcam frames: drop bottom 8 padding rows -> 1920x1080."""
    h, w = frame.shape[:2]
    if h == 1088 and w == 1920:
        return frame[:1080, :, :]
    return frame


def select_track_clips(
    queue_rows: list[dict],
    objects: dict[str, dict],
    n: int = 18,
    min_gap_ms: int = MIN_GAP_MS,
    seed: int = SEED,
) -> list[dict]:
    """Pick eval/A73 windows stratified by lighting, ranked by VRU count, spaced >=30s."""
    rng = random.Random(seed)  # reserved for deterministic tie-breaks if needed
    _ = rng
    by_light: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for row in queue_rows:
        if row.get("split") != "eval" or row.get("source") != "A73":
            continue
        lighting = row.get("lighting") or ""
        if lighting not in LIGHTINGS:
            continue
        score = vru_count(objects.get(row["frame_file"]))
        by_light[lighting].append((score, row))
    for lighting in by_light:
        by_light[lighting].sort(
            key=lambda t: (-t[0], t[1].get("session", ""), float(t[1].get("video_ms") or 0), t[1]["frame_file"])
        )
    picked: list[dict] = []
    idxs = {L: 0 for L in LIGHTINGS}

    def ok_spacing(cand: dict) -> bool:
        cms = float(cand["video_ms"])
        sess = cand["session"]
        for p in picked:
            if p["session"] != sess:
                continue
            if abs(float(p["video_ms"]) - cms) < min_gap_ms:
                return False
        return True

    while len(picked) < n:
        progress = False
        for L in LIGHTINGS:
            if len(picked) >= n:
                break
            cands = by_light.get(L, [])
            while idxs[L] < len(cands):
                score, row = cands[idxs[L]]
                idxs[L] += 1
                if ok_spacing(row):
                    picked.append(dict(row, vru_score=score, lighting=L))
                    progress = True
                    break
        if not progress:
            break
    return picked



def select_dashcam_clips(
    queue_rows: list[dict],
    objects: dict[str, dict],
    n: int = 18,
    min_gap_ms: int = MIN_GAP_MS,
    seed: int = SEED,
) -> list[dict]:
    """Pick eval/dashcam windows; lighting night/dusk first, ranked by VRU, spaced >=30s."""
    rng = random.Random(seed)
    _ = rng
    by_light: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for row in queue_rows:
        if row.get("split") != "eval" or row.get("source") != "dashcam":
            continue
        lighting = row.get("lighting") or ""
        if lighting not in DASHCAM_LIGHTINGS:
            continue
        score = vru_count(objects.get(row["frame_file"]))
        # derive video_ms from frame name when missing
        row = dict(row)
        if row.get("video_ms") in (None, ""):
            _avi, sec = dashcam_avi_from_frame(row["frame_file"])
            row["video_ms"] = str(sec * 1000.0)
        by_light[lighting].append((score, row))
    for lighting in by_light:
        by_light[lighting].sort(
            key=lambda t: (-t[0], t[1].get("session", ""), float(t[1].get("video_ms") or 0), t[1]["frame_file"])
        )
    picked: list[dict] = []
    idxs = {L: 0 for L in DASHCAM_LIGHTINGS}

    def ok_spacing(cand: dict) -> bool:
        cms = float(cand["video_ms"])
        sess = cand.get("session") or Path(cand["frame_file"]).stem.rsplit("_", 1)[0]
        for p in picked:
            ps = p.get("session") or Path(p["frame_file"]).stem.rsplit("_", 1)[0]
            if ps != sess:
                continue
            if abs(float(p["video_ms"]) - cms) < min_gap_ms:
                return False
        return True

    while len(picked) < n:
        progress = False
        for L in DASHCAM_LIGHTINGS:
            if len(picked) >= n:
                break
            cands = by_light.get(L, [])
            while idxs[L] < len(cands):
                score, row = cands[idxs[L]]
                idxs[L] += 1
                if ok_spacing(row):
                    picked.append(dict(row, vru_score=score, lighting=L, source="dashcam"))
                    progress = True
                    break
        if not progress:
            break
    return picked


def video_duration_ms(mp4: Path) -> float | None:
    import cv2  # noqa: E402
    cap = cv2.VideoCapture(str(mp4))
    try:
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        return float(n) / float(fps) * 1000.0 if n > 0 and fps > 0 else None
    finally:
        cap.release()


def clip_time_window(video_ms: float, seconds: float) -> tuple[float, float]:
    half = float(seconds) * 1000.0 / 2.0
    return float(video_ms) - half, float(video_ms) + half


def extract_clip_frames(
    mp4: Path,
    t_start_ms: float,
    seconds: float,
    fps: float,
    out_dir: Path,
    crop_fn=None,
) -> list[Path]:
    import cv2  # noqa: E402
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {mp4}")
    n_frames = int(round(seconds * fps))
    period_ms = 1000.0 / float(fps)
    paths: list[Path] = []
    try:
        # Seek once, then decode sequentially and keep the first frame at/after each target time (per-frame seeking on
        # H.264 snaps to keyframes and can duplicate/skip frames, which breaks tracking ground truth).
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_start_ms - 2000.0))
        targets = [t_start_ms + i * period_ms for i in range(n_frames)]
        i = 0
        while i < n_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise SystemExit(f"decode failed at {targets[i]} ms in {mp4}")
            pos = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if pos + 1e-6 < targets[i]:
                continue
            dest = out_dir / f"{i:06d}.jpg"
            if crop_fn is not None:
                frame = crop_fn(frame)
            # write via imencode to avoid Unicode path issues on Windows
            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                raise SystemExit(f"jpeg encode failed for {dest}")
            dest.write_bytes(buf.tobytes())
            paths.append(dest)
            i += 1
    finally:
        cap.release()
    return paths


def tracks_from_jsonl(jsonl: Path) -> dict[str, list[tuple[int, dict]]]:
    """track_id -> list of (frame_index, det)"""
    tracks: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    with Path(jsonl).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fi = int(row["source"]["frame_index"])
            for det in row.get("detections", []):
                tid = det.get("track_id")
                if tid is None:
                    continue
                tracks[str(tid)].append((fi, det))
    for tid in tracks:
        tracks[tid].sort(key=lambda t: t[0])
    return tracks


def write_cvat_video_xml(tracks: dict[str, list[tuple[int, dict]]], out_xml: Path, n_frames: int) -> None:
    refuse_overwrite(out_xml)
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "size").text = str(n_frames)
    ordered = sorted(tracks.items(), key=lambda kv: (kv[1][0][0], kv[0]))
    for new_id, (_tid, frames) in enumerate(ordered):
        label = frames[0][1]["label"]
        tr = ET.SubElement(root, "track", {"id": str(new_id), "label": label, "source": "auto"})

        def add_box(fi: int, det: dict, outside: str) -> None:
            x1, y1, x2, y2 = (round(float(v), 2) for v in det["bbox_xyxy_px"])
            box = ET.SubElement(
                tr, "box",
                {"frame": str(fi), "keyframe": "1", "outside": outside, "occluded": "0",
                 "xtl": f"{x1:.2f}", "ytl": f"{y1:.2f}", "xbr": f"{x2:.2f}", "ybr": f"{y2:.2f}",
                 "z_order": "0"},
            )
            attr = ET.SubElement(box, "attribute", {"name": "reviewed"})
            attr.text = "false"

        # CVAT video semantics: a visible keyframe per detected frame; an `outside="1"` keyframe right AFTER the last
        # visible frame of each run (track end, or a gap) so CVAT neither hides the last real box nor interpolates
        # across frames where the tracker had no detection.
        for k, (fi, det) in enumerate(frames):
            add_box(fi, det, "0")
            nxt = frames[k + 1][0] if k + 1 < len(frames) else None
            if (nxt is None or nxt > fi + 1) and fi + 1 < n_frames:
                add_box(fi + 1, det, "1")
    partial = out_xml.with_name(out_xml.name + ".partial")
    ET.ElementTree(root).write(str(partial), encoding="utf-8", xml_declaration=True)
    raw = partial.read_bytes().replace(bytes([13, 10]), bytes([10]))
    if not raw.endswith(bytes([10])):
        raw += bytes([10])
    partial.write_bytes(raw)
    partial.replace(out_xml)


def run_export_on_frames(det_result: Path, frames_dir: Path, sequence_id: str, fps: float, out_jsonl: Path, device: str) -> dict:
    sys.path[:0] = [str(PKG / "machine")]
    import track_tools as T  # noqa: E402
    return T.export(det_result, frames_dir, sequence_id, fps, out_jsonl, device=device)


def run_track_clips(
    *,
    a_root: Path,
    raw_root: Path,
    queue_path: Path,
    objects_path: Path,
    out_dir: Path,
    n: int = 18,
    seconds: float = 10.0,
    fps: float = 10.0,
    det_result: Path | None = None,
    device: str = "0",
    export_fn=None,
    extract_fn=None,
    source: str = "A73",
) -> dict:
    a_root, raw_root, out_dir = Path(a_root), Path(raw_root), Path(out_dir)
    if source not in ("A73", "dashcam"):
        raise SystemExit(f"--source must be A73|dashcam, got {source!r}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    queue_rows = load_queue(queue_path)
    objects = load_objects(objects_path)
    if source == "dashcam":
        selected = select_dashcam_clips(queue_rows, objects, n=n)
    else:
        selected = select_track_clips(queue_rows, objects, n=n)
    clips_csv = out_dir / "clips.csv"
    readme = out_dir / "README.md"
    refuse_overwrite(clips_csv)
    refuse_overwrite(readme)
    rows_out = []
    for i, row in enumerate(selected):
        sess = row.get("session") or Path(row["frame_file"]).stem.rsplit("_", 1)[0]
        video_ms = float(row["video_ms"])
        clip_id = f"clip_{i:02d}_{sess}_{int(video_ms)}"
        t0, t1 = clip_time_window(video_ms, seconds)
        if source == "dashcam":
            mp4 = dashcam_video_path(raw_root, row["frame_file"])
            dur_ms = DASHCAM_AVI_DURATION_MS if extract_fn is None else None
            if extract_fn is None:
                probed = video_duration_ms(mp4)
                if probed is not None:
                    dur_ms = probed
            crop_fn = crop_dashcam_frame
        else:
            mp4 = raw_root / "raw" / "Movies" / "LaneTeach" / f"LaneTeach_{row['session']}.mp4"
            dur_ms = video_duration_ms(mp4) if extract_fn is None else None
            crop_fn = None
        if dur_ms is not None:  # keep the whole window inside the video (shift, do not drop)
            t0 = min(max(0.0, t0), dur_ms - seconds * 1000.0 - 500.0)
            t1 = t0 + seconds * 1000.0
        clip_dir = out_dir / clip_id
        frames_dir = clip_dir / "frames"
        if extract_fn is not None:
            extract_fn(mp4, t0, seconds, fps, frames_dir)
        else:
            extract_clip_frames(mp4, t0, seconds, fps, frames_dir, crop_fn=crop_fn)
        n_frames = len(sorted(frames_dir.glob("*.jpg")))
        xml_path = clip_dir / f"{clip_id}.xml"
        if det_result is not None:
            jsonl = clip_dir / "tracks.jsonl"
            fn = export_fn or run_export_on_frames
            fn(Path(det_result), frames_dir, clip_id, float(fps), jsonl, device)
            tracks = tracks_from_jsonl(jsonl)
            write_cvat_video_xml(tracks, xml_path, n_frames)
        counts = {"vru": int(row.get("vru_score", vru_count(objects.get(row["frame_file"]))))}
        rows_out.append({
            "clip_id": clip_id, "session": sess, "t_start_ms": t0,
            "lighting": row["lighting"], "counts_vru": counts["vru"],
            "source": source,
        })
    partial_csv = clips_csv.with_name(clips_csv.name + ".partial")
    with partial_csv.open("w", encoding="utf-8", newline=chr(10)) as fh:
        w = csv.DictWriter(fh, fieldnames=["clip_id", "session", "t_start_ms", "lighting", "counts", "source"])
        w.writeheader()
        for r in rows_out:
            w.writerow({
                "clip_id": r["clip_id"],
                "session": r["session"],
                "t_start_ms": r["t_start_ms"],
                "lighting": r["lighting"],
                "counts": r["counts_vru"],
                "source": r["source"],
            })
    partial_csv.replace(clips_csv)
    readme_lines = [
        "# Dashcam track clips v1" if source == "dashcam" else "# A73 track clips v1",
        "",
        "For each clip folder:",
        "1. Create a CVAT task from the `frames/` directory (image sequence).",
        "2. Upload the clip XML (CVAT for video 1.1).",
        "No API tokens are used by this tool.",
        "",
    ]
    readme.write_text(chr(10).join(readme_lines), encoding="utf-8", newline=chr(10))
    return {"out": str(out_dir), "n_clips": len(rows_out), "clips_csv": str(clips_csv), "source": source}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a-root", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--n", type=int, default=18)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--det-result", type=Path, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--source", choices=("A73", "dashcam"), default="A73")
    a = ap.parse_args(argv)
    summary = run_track_clips(
        a_root=a.a_root, raw_root=a.raw, queue_path=a.queue, objects_path=a.objects,
        out_dir=a.out, n=a.n, seconds=a.seconds, fps=a.fps, det_result=a.det_result,
        device=a.device, source=a.source,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

