"""Silver v3 labels from teacher boxes, with the fixed VN rules and per-class thresholds.

Usage:
  python a73_silver_v3.py --a-root A --objects objects_v2/object_frames.jsonl
      --teacher teacher.jsonl --guard-seconds 60
      --folds human_pack_v1/folds.json --human-frames human_pack_v1/frames.json
      --out S3 [--bicycle-policy remap|ignore]

``--folds`` and ``--human-frames`` supply the fold of every eval group and frame.
Without them, cross-session eval neighbours cannot be tied to a fold. Embargo
neighbours are still dropped from the objects file alone.

Does not modify a73_silver_pack.py. Does not open images. Refuses to overwrite ``--out``.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from a73_human_pack import dashcam_group_ids, is_dashcam_frame, video_number
from a73_silver_pack import BDD_10, guard_excluded_frame_files, refuse_overwrite, xyxy_to_yolo_line

# Thresholds match silver v2. Rules run before these cuts.
CLASS_MIN_CONF = {
    "pedestrian": 0.3,
    "rider": 0.3,
    "motorcycle": 0.3,
    "car": 0.4,
    "truck": 0.4,
    "bus": 0.4,
}
OTHER_MIN_CONF = 0.5
IGNORE_MIN_CONF = 0.10
RIDER_INSIDE = 0.5
BICYCLE_MIN_HEIGHT = 40.0
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Human-pack joins dashcam videos whose numbers differ by at most this gap.
DASH_VID_NEAR = 5
_SESSION_NAME = re.compile(r"^\d{8}_\d{6}$")
_OTHER_FOLD = {"A": "B", "B": "A"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_stem(frame_file: str) -> str:
    """``/`` becomes ``__`` and a trailing image extension is removed.

    Human-pack label files keep the image extension in the filename
    (``a/b.jpg`` -> ``labels/a__b.jpg.txt``). This stem is the image-less form
    used by silver v3 and the D4 pack (``a__b``).
    """
    flat = frame_file.replace("\\", "/").replace("/", "__")
    suffix = Path(flat).suffix.lower()
    if suffix in _IMAGE_EXT:
        return flat[: -len(suffix)]
    return flat


def class_threshold(label: str) -> float:
    return float(CLASS_MIN_CONF.get(label, OTHER_MIN_CONF))


def box_fate(confidence: float, label: str) -> str:
    """``label`` when conf >= the class threshold, ``ignore`` on [0.10, threshold), else ``drop``."""
    if float(confidence) >= class_threshold(label):
        return "label"
    if float(confidence) >= IGNORE_MIN_CONF:
        return "ignore"
    return "drop"


def contained_fraction(inner: list[float], outer: list[float]) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    ax1, ay1, ax2, ay2 = (float(v) for v in inner)
    bx1, by1, bx2, by2 = (float(v) for v in outer)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    if area <= 0.0:
        return 0.0
    return (iw * ih) / area


def box_height(xyxy: list[float]) -> float:
    return float(xyxy[3]) - float(xyxy[1])


def apply_vn_rules(boxes: list[dict], *, bicycle_policy: str = "remap") -> tuple[list[dict], dict[str, int]]:
    """Copy ``boxes`` and apply the pool-review rules before any confidence cut.

    A pedestrian whose area is >= 50% inside some motorcycle or bicycle box of the
    same frame becomes ``rider``. Host boxes are matched on the original labels.
    ``bicycle_policy=remap`` (default) turns a bicycle of height >= 40 px into
    ``motorcycle``. ``ignore`` turns every original bicycle into an ignore box
    after the rider step, at any confidence, and does not remap it to motorcycle.
    """
    if bicycle_policy not in ("remap", "ignore"):
        raise ValueError("bicycle_policy must be remap or ignore")
    copied = []
    for box in boxes:
        xyxy = [float(v) for v in box["xyxy"][:4]]
        copied.append({
            "label": str(box.get("label", "")),
            "confidence": float(box.get("confidence", 0.0)),
            "xyxy": xyxy,
            "original_label": str(box.get("label", "")),
        })
    hosts = [box["xyxy"] for box in copied if box["original_label"] in ("motorcycle", "bicycle")]
    hits = {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}
    for box in copied:
        if box["original_label"] != "pedestrian":
            continue
        if any(contained_fraction(box["xyxy"], host) >= RIDER_INSIDE for host in hosts):
            box["label"] = "rider"
            hits["pedestrian_to_rider"] += 1
    if bicycle_policy == "ignore":
        for box in copied:
            if box["original_label"] == "bicycle":
                box["bicycle_ignore"] = True
    else:
        for box in copied:
            if box["original_label"] == "bicycle" and box_height(box["xyxy"]) >= BICYCLE_MIN_HEIGHT:
                box["label"] = "motorcycle"
                hits["bicycle_to_motorcycle"] += 1
    return copied, hits


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _image_wh(row: dict, frame_file: str) -> list[int]:
    wh = row.get("image_wh")
    if not wh or len(wh) < 2:
        raise SystemExit("missing image_wh for %s" % frame_file)
    width, height = int(wh[0]), int(wh[1])
    if width <= 0 or height <= 0:
        raise SystemExit("bad image_wh for %s" % frame_file)
    return [width, height]


def _source(row: dict, frame_file: str) -> str:
    source = str(row.get("source") or "")
    if source:
        return source
    if frame_file.startswith("dashcam_frames/"):
        return "dashcam"
    return "A73"


def start_of_session_from_name(session: str) -> int:
    """UTC milliseconds for an A73 session name ``YYYYMMDD_HHMMSS``.

    The name is the local wall-clock start of that chunk. Parsing every name
    in the same zone keeps ``abs_ms`` differences equal to the real gap.
    """
    if not _SESSION_NAME.fullmatch(session):
        raise ValueError("session name is not YYYYMMDD_HHMMSS: %s" % session)
    started = datetime.strptime(session, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
    return int(started.timestamp() * 1000)


def _clock(row: dict) -> tuple[str, float | None]:
    """``("dash", vid)`` or ``("a73", abs_ms)``. ``abs_ms`` is None when the session name is not a timestamp."""
    frame_file = str(row["frame_file"])
    if is_dashcam_frame(frame_file, _source(row, frame_file)):
        return "dash", float(video_number(frame_file))
    session = str(row.get("session") or frame_file.split("/")[0])
    video_ms = row.get("video_ms")
    if video_ms is None or not _SESSION_NAME.fullmatch(session):
        return "a73", None
    return "a73", float(start_of_session_from_name(session) + float(video_ms))


def _json_ms(value: float) -> int | float:
    rounded = round(value)
    if abs(value - rounded) < 1e-6:
        return int(rounded)
    return value


def _read_json(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise SystemExit("%s must be a JSON object" % path)
    return doc


def _group_folds(path: Path | None) -> dict[str, set[str]]:
    """Map a human-pack group id to the folds that list it."""
    if path is None:
        return {}
    doc = _read_json(path)
    folds: dict[str, set[str]] = {}
    for fold in ("A", "B"):
        for group_id in doc.get(fold) or []:
            folds.setdefault(str(group_id), set()).add(fold)
    return folds


def _frame_folds(path: Path | None) -> dict[str, str]:
    """Map ``frame_file`` to its eval fold. ``frames.json`` is the human-pack object."""
    if path is None:
        return {}
    doc = _read_json(path)
    frames = doc.get("frames")
    if not isinstance(frames, dict):
        raise SystemExit("human frames.json must contain a frames object: %s" % path)
    out: dict[str, str] = {}
    for frame_file, info in frames.items():
        if isinstance(info, dict) and info.get("fold") in ("A", "B"):
            out[str(frame_file)] = str(info["fold"])
    return out


def _neighbour_index(rows: list[dict], frame_folds: dict[str, str]) -> dict:
    """Embargo clocks and eval (clock, fold) pairs taken from every split."""
    embargo_ms: list[float] = []
    embargo_vids: list[int] = []
    eval_ms: list[tuple[float, str]] = []
    eval_vids: list[tuple[int, str]] = []
    for row in rows:
        split = row.get("split")
        if split not in ("eval", "embargo"):
            continue
        kind, clock = _clock(row)
        if clock is None:
            continue
        if split == "embargo":
            if kind == "dash":
                embargo_vids.append(int(clock))
            else:
                embargo_ms.append(float(clock))
            continue
        fold = frame_folds.get(str(row["frame_file"]))
        if fold not in ("A", "B"):
            continue
        if kind == "dash":
            eval_vids.append((int(clock), fold))
        else:
            eval_ms.append((float(clock), fold))
    embargo_ms.sort()
    eval_ms.sort()
    return {
        "embargo_ms": embargo_ms,
        "embargo_vids": embargo_vids,
        "eval_ms": eval_ms,
        "eval_vids": eval_vids,
    }


def _within_ms(times: list[float], moment: float, guard_ms: float) -> bool:
    if not times:
        return False
    index = bisect.bisect_left(times, moment - guard_ms)
    return index < len(times) and times[index] <= moment + guard_ms


def _folds_within_ms(events: list[tuple[float, str]], moment: float, guard_ms: float) -> set[str]:
    if not events:
        return set()
    start = bisect.bisect_left(events, (moment - guard_ms, ""))
    stop = bisect.bisect_right(events, (moment + guard_ms, "\uffff"))
    return {fold for _, fold in events[start:stop]}


def embargo_near(row: dict, index: dict, guard_ms: float) -> bool:
    """True when a sealed embargo frame is within 60 s (A73) or 5 videos (dashcam)."""
    kind, clock = _clock(row)
    if clock is None:
        return False
    if kind == "dash":
        vid = int(clock)
        return any(abs(vid - other) <= DASH_VID_NEAR for other in index["embargo_vids"])
    return _within_ms(index["embargo_ms"], float(clock), guard_ms)


def eval_near_folds(row: dict, index: dict, guard_ms: float) -> set[str]:
    """Folds U that have an eval frame within 60 s (A73) or 5 videos (dashcam)."""
    kind, clock = _clock(row)
    if clock is None:
        return set()
    if kind == "dash":
        vid = int(clock)
        return {fold for other, fold in index["eval_vids"] if abs(vid - other) <= DASH_VID_NEAR}
    return _folds_within_ms(index["eval_ms"], float(clock), guard_ms)


def excluded_train_folds(eval_near: set[str]) -> list[str]:
    """Train folds T whose test fold U is in ``eval_near`` (T is the other fold)."""
    return sorted(_OTHER_FOLD[fold] for fold in eval_near if fold in _OTHER_FOLD)


def session_groups(rows: list[dict]) -> dict[str, str]:
    """Same group key as a73_human_pack for these frames.

    A73 frames use the first path component (``2026xxxx_xxxxxx``). Dashcam frames
    use ``dashcam_group_ids`` on the video numbers in ``rows``. A video number that
    does not join a run (gap > 5, including a video absent from the human set)
    gets its own ``dash:<n>-<n>`` key.
    """
    numbers = []
    for row in rows:
        frame_file = str(row["frame_file"])
        if is_dashcam_frame(frame_file, _source(row, frame_file)):
            numbers.append(video_number(frame_file))
    by_number = dashcam_group_ids(numbers)
    groups: dict[str, str] = {}
    for row in rows:
        frame_file = str(row["frame_file"])
        if is_dashcam_frame(frame_file, _source(row, frame_file)):
            groups[frame_file] = by_number[video_number(frame_file)]
        else:
            groups[frame_file] = frame_file.split("/")[0]
    return groups


def _dump(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def build_silver_v3(
    a_root: Path,
    objects_path: Path,
    teacher_path: Path,
    out: Path,
    guard_seconds: float = 60.0,
    folds_path: Path | None = None,
    human_frames_path: Path | None = None,
    bicycle_policy: str = "remap",
) -> dict:
    if bicycle_policy not in ("remap", "ignore"):
        raise ValueError("bicycle_policy must be remap or ignore")
    out = Path(out)
    refuse_overwrite(out)
    rows = _load_jsonl(objects_path)
    teacher_by: dict[str, dict] = {}
    for row in _load_jsonl(teacher_path):
        teacher_by.setdefault(str(row["frame_file"]), row)
    guard_ms = float(guard_seconds) * 1000.0
    excluded = guard_excluded_frame_files(rows, guard_seconds)
    neighbours = _neighbour_index(rows, _frame_folds(human_frames_path))
    group_folds = _group_folds(folds_path)
    included: list[dict] = []
    seen: set[str] = set()
    n_excluded = 0
    n_embargo = 0
    n_skipped = 0
    for row in rows:
        if row.get("split") != "pool":
            n_skipped += 1
            continue
        frame_file = str(row["frame_file"])
        guard_hit = frame_file in excluded
        embargo_hit = embargo_near(row, neighbours, guard_ms)
        if guard_hit:
            n_excluded += 1
        if embargo_hit:
            n_embargo += 1
        if guard_hit or embargo_hit:
            continue
        if frame_file in seen:
            continue
        seen.add(frame_file)
        included.append(row)
    groups = session_groups(included)
    out.mkdir(parents=True)
    label_dir = out / "labels"
    ignore_dir = out / "ignore"
    label_dir.mkdir()
    ignore_dir.mkdir()
    frames_out: list[dict] = []
    histogram: Counter[str] = Counter()
    rule_hits = {"pedestrian_to_rider": 0, "bicycle_to_motorcycle": 0}
    n_label = 0
    n_ignore = 0
    n_drop = 0
    n_eval_near = 0
    frame_files: list[str] = []
    for row in included:
        frame_file = str(row["frame_file"])
        teacher = teacher_by.get(frame_file) or {}
        wh = _image_wh(row if row.get("image_wh") else teacher, frame_file)
        raw_boxes = list(((teacher.get("models") or {}).get("teacher")) or [])
        ruled, hits = apply_vn_rules(raw_boxes, bicycle_policy=bicycle_policy)
        rule_hits["pedestrian_to_rider"] += hits["pedestrian_to_rider"]
        rule_hits["bicycle_to_motorcycle"] += hits["bicycle_to_motorcycle"]
        label_lines: list[str] = []
        ignore: list[list[float]] = []
        for box in ruled:
            label = box["label"]
            if box.get("bicycle_ignore"):
                ignore.append([float(v) for v in box["xyxy"]])
                n_ignore += 1
                continue
            fate = box_fate(box["confidence"], label)
            if fate == "drop" or label not in BDD_10:
                n_drop += 1
                continue
            if fate == "ignore":
                ignore.append([float(v) for v in box["xyxy"]])
                n_ignore += 1
                continue
            cls_id = BDD_10.index(label)
            x1, y1, x2, y2 = box["xyxy"]
            label_lines.append(xyxy_to_yolo_line(cls_id, x1, y1, x2, y2, wh[0], wh[1]))
            histogram[label] += 1
            n_label += 1
        stem = frame_stem(frame_file)
        text = "" if not label_lines else "\n".join(label_lines) + "\n"
        (label_dir / (stem + ".txt")).write_text(text, encoding="utf-8", newline="\n")
        _dump(ignore_dir / (stem + ".json"), ignore)
        near = eval_near_folds(row, neighbours, guard_ms)
        for fold in group_folds.get(groups[frame_file], ()):
            near.add(fold)
        if near:
            n_eval_near += 1
        kind, clock = _clock(row)
        record = {
            "stem": stem,
            "frame_file": frame_file,
            "session_group": groups[frame_file],
            "image_wh": wh,
            "n_labels": len(label_lines),
            "n_ignore": len(ignore),
            "embargo_near": False,
            "eval_near": sorted(near),
            "excluded_from_folds": excluded_train_folds(near),
        }
        if kind == "dash":
            record["vid"] = int(clock) if clock is not None else None
        else:
            record["abs_ms"] = None if clock is None else _json_ms(float(clock))
        frames_out.append(record)
        frame_files.append(frame_file)
    frames_txt = "\n".join(frame_files) + ("\n" if frame_files else "")
    (out / "frames.txt").write_text(frames_txt, encoding="utf-8", newline="\n")
    _dump(out / "frames.json", frames_out)
    summary = {
        "counts": {
            "included": len(included),
            "excluded_by_guard": n_excluded,
            "excluded_by_embargo_near": n_embargo,
            "eval_near": n_eval_near,
            "skipped_not_pool": n_skipped,
            "label_boxes": n_label,
            "ignore_boxes": n_ignore,
            "dropped_boxes": n_drop,
        },
        "rule_hits": rule_hits,
        "class_histogram": {name: histogram[name] for name in BDD_10 if histogram[name]},
        "ignore_count": n_ignore,
        "args": {
            "a_root": str(a_root),
            "objects": str(objects_path),
            "teacher": str(teacher_path),
            "guard_seconds": float(guard_seconds),
            "folds": None if folds_path is None else str(folds_path),
            "human_frames": None if human_frames_path is None else str(human_frames_path),
            "out": str(out),
            "bicycle_policy": bicycle_policy,
        },
        "inputs_sha256": {
            "objects": file_sha256(objects_path),
            "teacher": file_sha256(teacher_path),
        },
    }
    if folds_path is not None:
        summary["inputs_sha256"]["folds"] = file_sha256(folds_path)
    if human_frames_path is not None:
        summary["inputs_sha256"]["human_frames"] = file_sha256(human_frames_path)
    _dump(out / "summary.json", summary)
    print(json.dumps({"wrote": str(out), "included": len(included), "rule_hits": rule_hits}))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build silver v3 YOLO labels from a teacher jsonl")
    parser.add_argument("--a-root", type=Path, required=True)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--guard-seconds", type=float, default=60.0)
    parser.add_argument("--folds", type=Path, required=True, help="human_pack folds.json (leakage exclusion; required)")
    parser.add_argument("--human-frames", type=Path, required=True, help="human_pack frames.json (required)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bicycle-policy", choices=("remap", "ignore"), default="remap")
    args = parser.parse_args(argv)
    build_silver_v3(
        args.a_root,
        args.objects,
        args.teacher,
        args.out,
        args.guard_seconds,
        args.folds,
        args.human_frames,
        args.bicycle_policy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
