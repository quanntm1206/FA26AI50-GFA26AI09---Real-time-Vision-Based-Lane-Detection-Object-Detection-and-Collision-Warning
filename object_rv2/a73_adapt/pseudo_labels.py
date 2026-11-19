"""D1 pseudo-labels on A73 session videos for the a73_adapt experiment X2 (protocol docs/reports/object/a73_adapt_v1.json).

Frames: 1 Hz from the A73 session videos (E:/A73_raw/drive_20261004/raw/Movies/LaneTeach/LaneTeach_<session>.mp4), only from sessions
that are NOT fold B (D-d/overlap_check.json sessions_heldout) and not at the time stamp of a frame of the d4 packs; at most 3000
frames, picked at evenly spaced positions of the 1 Hz timeline of all allowed sessions (so every session contributes in proportion
to its length). JPEG quality 90. Labels: D1 (imgsz 960, conf >= 0.5, boxes < 8 px high in the 1920x1080 frame dropped), written as
YOLO txt with BDD_10 class ids (pedestrian 0, rider 1, car 2, truck 3, bus 4, motorcycle 6, bicycle 7). Frames with no box keep an
empty label file. Frames are NOT blurred: they stay on this PC (AGENTS.md), never upload them.

Safety: free disk on D: must stay >= 2 GB after writing; an overlap_check.json (file name, sha256, session against fold B) must be
empty or the script stops without writing pseudo_list.txt / pseudo.done. Skip-if-done (pseudo.done), resumable (existing jpg/txt kept).

  ~/adas_object_work/.venv/bin/python pseudo_labels.py [--out /mnt/d/FA26AI71_d4/out/a73_adapt/pseudo] [--plan-only]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

POSIX = os.name == "posix"
D_ROOT = Path("/mnt/d/FA26AI71_d4" if POSIX else "D:/FA26AI71_d4")
E_ROOT = Path("/mnt/e" if POSIX else "E:/")
VIDEO_DIR = E_ROOT / "A73_raw/drive_20261004/raw/Movies/LaneTeach"
E5_ROOT = D_ROOT / "out/E5_m1quan-5060ti_20261101"
PACK = D_ROOT / "d4_pack_v1"
D1 = D_ROOT / "d1_rfs_best.pt"
D1_SHA256 = "f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89"
FRAMES_TEST_B = D_ROOT / "eval_taskC/frames_test_B.txt"
ANON_RAW = D_ROOT / "anon_h/images"
OUT = D_ROOT / "out/a73_adapt/pseudo"

BDD_10 = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
SEVEN_NAMES = ("pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle")
CLASS_ID = {n: BDD_10.index(n) for n in SEVEN_NAMES}
MAX_FRAMES = 3000
HZ = 1.0
MIN_CONF = 0.5
MIN_HEIGHT_PX = 8.0
JPEG_QUALITY = 90
MIN_FREE_AFTER = 2 * 10 ** 9
EST_JPEG_BYTES = 700_000            # 1920x1080 at quality 90, rounded up
STEM_RE = re.compile(r"(\d{8}_\d{6})(?:__|/)frames(?:__|/)(\d+)_")


# ---------------------------------------------------------------- pure helpers
def parse_stem(text: str) -> tuple[str, int] | None:
    """('20261004_082052', 12000) from '20261004_082052__frames__00012000_grid' or '20261004_082052/frames/00012000_grid.jpg'."""
    m = STEM_RE.search(text)
    return (m.group(1), int(m.group(2))) if m else None


def frame_name(session: str, ms: int) -> str:
    return "%s__frames__%08d_ps" % (session, ms)


def sample_times_ms(duration_s: float, hz: float = HZ) -> list[int]:
    """1 Hz time stamps in ms, starting one period after the start and ending one period before the end of the video."""
    step = 1000.0 / hz
    out, k = [], 1
    while k * step <= duration_s * 1000.0 - step:
        out.append(int(round(k * step)))
        k += 1
    return out


def candidate_frames(durations: dict[str, float], allowed: list[str], excluded_ms: dict[str, set[int]], hz: float = HZ,
                     min_gap_ms: int = 1000) -> list[tuple[str, int]]:
    """(session, ms) of every 1 Hz sample of the allowed sessions, minus samples closer than min_gap_ms (strictly) to a pack frame."""
    out = []
    for s in sorted(allowed):
        ex = sorted(excluded_ms.get(s, ()))
        for ms in sample_times_ms(durations[s], hz):
            if any(abs(ms - e) < min_gap_ms for e in ex):
                continue
            out.append((s, ms))
    return out


def spread_evenly(items: list, cap: int) -> list:
    """All items when len <= cap, else exactly cap items at evenly spaced positions (first and last included)."""
    if cap <= 0:
        return []
    if len(items) <= cap:
        return list(items)
    idx = np.linspace(0, len(items) - 1, cap).round().astype(int)
    return [items[i] for i in idx]


def filter_dets(dets: list[tuple], min_conf: float = MIN_CONF, min_height: float = MIN_HEIGHT_PX) -> tuple[list[tuple], dict]:
    """dets = (class name, conf, x1, y1, x2, y2) in image pixels. Keep the 7 classes, conf >= min_conf, height >= min_height.
    Returns ((bdd10 class id, x1, y1, x2, y2), ...) and counts of what was dropped."""
    kept, drop = [], {"other_class": 0, "low_conf": 0, "too_small": 0}
    for name, conf, x1, y1, x2, y2 in dets:
        if name not in CLASS_ID:
            drop["other_class"] += 1
        elif conf < min_conf:
            drop["low_conf"] += 1
        elif (y2 - y1) < min_height:
            drop["too_small"] += 1
        else:
            kept.append((CLASS_ID[name], float(x1), float(y1), float(x2), float(y2)))
    return kept, drop


def yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str:
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    return "%d %.6f %.6f %.6f %.6f" % (cls_id, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def disk_ok(free: int, planned_bytes: int, min_after: int = MIN_FREE_AFTER) -> bool:
    return free - planned_bytes >= min_after


def collect_stem_pairs(obj) -> dict[str, set[int]]:
    """Every (session, ms) found in any string of a nested json value (structure-agnostic read of pack_index.json)."""
    out: dict[str, set[int]] = {}
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
        elif isinstance(x, str):
            p = parse_stem(x)
            if p:
                out.setdefault(p[0], set()).add(p[1])
    return out


def compute_overlap(ours: list[tuple[str, int]], our_sha: dict[str, str], fold_b_pairs: set[tuple[str, int]],
                    fold_b_sha: set[str], heldout_sessions: set[str]) -> dict:
    """File name (session + ms), sha256 and session overlap of the pseudo-label frames against fold B. All lists must be empty.
    our_sha maps sha256 -> frame id."""
    names = sorted("%s/%d" % p for p in set(ours) & fold_b_pairs)
    sha = sorted(set(our_sha) & fold_b_sha)
    sess = sorted({s for s, _ in ours} & heldout_sessions)
    return {"filename_overlap": names, "sha256_overlap": sha, "session_overlap": sess,
            "verdict": "no_overlap" if not names and not sha and not sess else "overlap"}


# ---------------------------------------------------------------- io
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def jdump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def heldout_sessions() -> set[str]:
    """A73 sessions of fold B: overlap_check.json of D-d, plus the sessions named in frames_test_B.txt."""
    ov = json.loads((E5_ROOT / "D-d/overlap_check.json").read_text(encoding="utf-8"))
    s = {x for x in ov["sessions_heldout"] if re.fullmatch(r"\d{8}_\d{6}", x)}
    for line in FRAMES_TEST_B.read_text(encoding="utf-8").split():
        p = parse_stem(line)
        if p:
            s.add(p[0])
    return s


def fold_b_pairs_and_sha() -> tuple[set[tuple[str, int]], set[str], dict]:
    lines = FRAMES_TEST_B.read_text(encoding="utf-8").split()
    pairs = {p for p in map(parse_stem, lines) if p}
    idx = json.loads((PACK / "pack_index.json").read_text(encoding="utf-8"))
    stems = [h["stem"] for h in idx["human"] if h["fold"] == "B"]
    pairs |= {p for p in map(parse_stem, stems) if p}
    sha = set()
    for st in stems:
        q = PACK / "images/h" / ("%s.jpg" % st)
        if q.exists():
            sha.add(sha256_file(q))
    n_raw = 0
    for line in lines:
        q = ANON_RAW / line
        if q.exists():
            sha.add(sha256_file(q))
            n_raw += 1
    return pairs, sha, {"fold_b_frames": len(lines), "pack_images_hashed": len(stems), "anon_raw_hashed": n_raw}


def video_durations(sessions: list[str]) -> dict[str, float]:
    import cv2
    out = {}
    for s in sessions:
        cap = cv2.VideoCapture(str(VIDEO_DIR / ("LaneTeach_%s.mp4" % s)))
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if not fps or not n:
            raise SystemExit("cannot read fps / frame count of session %s" % s)
        out[s] = float(n / fps)
    return out


def make_plan(out: Path, max_frames: int) -> dict:
    p = out / "plan.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    sessions = []
    for f in sorted(VIDEO_DIR.glob("LaneTeach_*.mp4")):
        m = re.fullmatch(r"LaneTeach_(\d{8}_\d{6})\.mp4", f.name)
        if m:
            sessions.append(m.group(1))
    if not sessions:
        raise SystemExit("no session videos in %s" % VIDEO_DIR)
    held = heldout_sessions()
    allowed = [s for s in sessions if s not in held]
    if not allowed:
        raise SystemExit("no allowed session left")
    excluded = collect_stem_pairs(json.loads((PACK / "pack_index.json").read_text(encoding="utf-8")))
    dur = video_durations(allowed)
    cands = candidate_frames(dur, allowed, excluded)
    chosen = spread_evenly(cands, max_frames)
    plan = {"utc": datetime.now(timezone.utc).isoformat(), "videos": str(VIDEO_DIR), "sessions_found": sessions,
            "sessions_heldout_fold_B": sorted(held & set(sessions)), "sessions_allowed": allowed,
            "duration_s": dur, "hz": HZ, "max_frames": max_frames, "n_candidates": len(cands),
            "n_pack_times_excluded": sum(len(v) for k, v in excluded.items() if k in allowed),
            "n_selected": len(chosen), "selected": [[s, ms] for s, ms in chosen],
            "selection_rule": "evenly spaced positions over the concatenated 1 Hz timeline of the allowed sessions"}
    jdump(p, plan)
    return plan


def extract_frames(plan: dict, img_dir: Path) -> list[tuple[str, int]]:
    import cv2
    img_dir.mkdir(parents=True, exist_ok=True)
    planned = [(s, ms) for s, ms in plan["selected"]]
    todo = [(s, ms) for s, ms in planned if not (img_dir / (frame_name(s, ms) + ".jpg")).exists()]
    if not disk_ok(free_bytes(img_dir), len(todo) * EST_JPEG_BYTES):
        raise SystemExit("STOP: D: free %.1f GB, writing %d frames (~%.1f GB) would leave < 2 GB" % (
            free_bytes(img_dir) / 1e9, len(todo), len(todo) * EST_JPEG_BYTES / 1e9))
    ok, missing, done = [], [], 0
    for s in sorted({s for s, _ in planned}):
        cap = None
        for ss, ms in planned:
            if ss != s:
                continue
            dst = img_dir / (frame_name(s, ms) + ".jpg")
            if not dst.exists():
                if cap is None:
                    cap = cv2.VideoCapture(str(VIDEO_DIR / ("LaneTeach_%s.mp4" % s)))
                cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
                good, frame = cap.read()
                if not good:
                    missing.append((s, ms))
                    continue
                cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                done += 1
                if done % 100 == 0 and free_bytes(img_dir) < MIN_FREE_AFTER:
                    raise SystemExit("STOP: D: free space fell below 2 GB after %d frames" % done)
            ok.append((s, ms))
        if cap is not None:
            cap.release()
    if missing:
        print("WARNING: %d frames could not be decoded: %s" % (len(missing), missing[:5]), file=sys.stderr)
    if free_bytes(img_dir) < MIN_FREE_AFTER:
        raise SystemExit("STOP: D: free space is below 2 GB after writing the frames")
    return ok


def label_frames(frames: list[tuple[str, int]], img_dir: Path, lab_dir: Path) -> dict:
    from ultralytics import YOLO
    if sha256_file(D1) != D1_SHA256:
        raise SystemExit("D1 weights sha256 differs from the registered %s" % D1_SHA256)
    lab_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(D1))
    per_class = {n: 0 for n in SEVEN_NAMES}
    drops = {"other_class": 0, "low_conf": 0, "too_small": 0}
    n_boxes = n_empty = n_new = 0
    todo = [(s, ms) for s, ms in frames if not (lab_dir / (frame_name(s, ms) + ".txt")).exists()]
    for i in range(0, len(todo), 16):
        batch = todo[i:i + 16]
        res = model.predict([str(img_dir / (frame_name(s, ms) + ".jpg")) for s, ms in batch], imgsz=960, conf=MIN_CONF, half=True,
                            verbose=False)
        for (s, ms), r in zip(batch, res):
            h, w = r.orig_shape
            dets = [(r.names[int(c)], float(cf), *map(float, xy)) for xy, cf, c in
                    zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
            kept, d = filter_dets(dets)
            for k in drops:
                drops[k] += d[k]
            (lab_dir / (frame_name(s, ms) + ".txt")).write_text("".join(yolo_line(c, *b, w, h) + "\n" for c, *b in kept), encoding="utf-8")
            n_new += 1
    for s, ms in frames:            # counts over all label files (new and from an earlier, interrupted run)
        rows = [ln.split()[0] for ln in (lab_dir / (frame_name(s, ms) + ".txt")).read_text().splitlines() if ln.strip()]
        n_boxes += len(rows)
        n_empty += not rows
        for c in rows:
            per_class[BDD_10[int(c)]] += 1
    return {"labelled_this_run": n_new, "boxes": n_boxes, "empty_frames": n_empty, "boxes_per_class": per_class,
            "dropped_this_run": drops, "d1_sha256": D1_SHA256, "imgsz": 960, "min_conf": MIN_CONF, "min_height_px": MIN_HEIGHT_PX}


def run(out: Path, max_frames: int, plan_only: bool) -> dict:
    out = Path(out)
    if (out / "pseudo.done").exists():
        print("pseudo labels done already:", out, file=sys.stderr)
        return json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    plan = make_plan(out, max_frames)
    print("plan: %d sessions allowed, %d candidates, %d selected" % (
        len(plan["sessions_allowed"]), plan["n_candidates"], plan["n_selected"]), file=sys.stderr)
    if plan_only:
        return plan
    img_dir, lab_dir = out / "images", out / "labels"
    frames = extract_frames(plan, img_dir)
    our_sha = {sha256_file(img_dir / (frame_name(s, ms) + ".jpg")): "%s/%d" % (s, ms) for s, ms in frames}
    b_pairs, b_sha, counts = fold_b_pairs_and_sha()
    ov = compute_overlap(frames, our_sha, b_pairs, b_sha, heldout_sessions())
    ov.update({"heldout_list": str(FRAMES_TEST_B), "checked": {"pseudo_frames": len(frames), "sha256_pseudo": len(our_sha), **counts},
               "utc": datetime.now(timezone.utc).isoformat()})
    jdump(out / "overlap_check.json", ov)
    if ov["verdict"] != "no_overlap":
        raise SystemExit("STOP: pseudo-label frames overlap fold B (see %s); nothing else written" % (out / "overlap_check.json"))
    stats = label_frames(frames, img_dir, lab_dir)
    (out / "pseudo_list.txt").write_text("".join((img_dir / (frame_name(s, ms) + ".jpg")).as_posix() + "\n" for s, ms in frames),
                                         encoding="utf-8", newline="\n")
    (out / "README.txt").write_text("A73 frames are not blurred. They stay on this PC; do not upload or share them.\n", encoding="utf-8")
    manifest = {"schema": "a73_adapt_pseudo_v1", "n_frames": len(frames), "n_selected": plan["n_selected"],
                "sessions": sorted({s for s, _ in frames}), "overlap_verdict": ov["verdict"], **stats,
                "free_gb_after": round(free_bytes(out) / 1e9, 1), "list": str(out / "pseudo_list.txt")}
    jdump(out / "manifest.json", manifest)
    (out / "pseudo.done").write_text("ok")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    ap.add_argument("--plan-only", action="store_true", help="write plan.json and stop (no frames, no GPU)")
    args = ap.parse_args(argv)
    doc = run(args.out, args.max_frames, args.plan_only)
    keys = ("n_selected", "n_frames", "boxes", "empty_frames", "overlap_verdict")
    print(json.dumps({k: doc[k] for k in keys if k in doc}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
