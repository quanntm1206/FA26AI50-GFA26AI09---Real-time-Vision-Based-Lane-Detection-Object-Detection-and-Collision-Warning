"""Owner ego-lane labels -> a73_pseudo_labels.py v2 labels.jsonl (app_fps_protocol_v1 amendment_56a).

Input: <label-dir>/labels_lane.csv (frame_id, status, edited, ego_left_1920, ego_right_1920; lines = JSON lists of [x, y] in full-frame
px, "" = no painted line) + <label-dir>/frames.csv (frame_id, segment, video_ms, split, kind, ...); only status == ok rows are used.
Each frame is read from <video-root>/LaneTeach_<segment>.mp4 at video_ms and cut to the app lane input exactly as a73_pseudo_labels.py
(app_crop(w, h, 0.17), rows [input_rows(top, ch), top + ch), cv2 INTER_LINEAR to 800x320, BGR, JPEG 95).

Slots (CULane 1640x590 crop coordinates, x_c = x * 1640 / w, y_c = (y - top) * 590 / ch, the inverse of lane_mirror.map_to_bitmap;
points above the model's first row (y_c < 270) and below the crop are cut by linear interpolation at the boundary):
  slot 1 = owner ego-left, slot 2 = owner ego-right; an empty owner line = slot absent (exist 0, not ignored).
  slots 0 / 3 = the CLRNet pseudo-label of the frame: the row of --pseudo (a73 pseudo v2 labels.jsonl) with the same (session, video_ms),
  else CLRNet-R18 run on the saved input with the a73_pseudo_labels.py functions (decode, uncertain_lanes, ignore_rules = amendment_13 R1-R3);
  a slot that holds no lane there is ignored (loc code -2), as the slots its rules ignore.
Row: {"img", "session", "video_ms", "val": split == "val", "owner": true, "speed_mps", "slots", "ignore", "ignore_below_y", "frame_id"}.

  python scripts/lane/owner_lane_labels.py --out E:/week_runs/a56/owner_labels --pseudo D:/FA26AI71_lane_student/a73_pseudo_v2   (PYTHONPATH=src)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phone"))
from a73_pseudo_labels import (CUT, IN_H, IN_W, ORI_H, ORI_W, ignore_rules, input_rows, load_speeds, speed_at,  # noqa: E402
                               uncertain_lanes)
from score_g3_frame import app_crop  # noqa: E402

CROP_TOP_FRAC = 0.17
LABEL_DIR = Path("E:/week_runs/label_lane")
VIDEO_ROOT = Path("E:/A73_raw/drive_20261004/raw/Movies/LaneTeach")
GPS_ROOT = Path("E:/A73_raw/drive_20261004/raw/Documents/LaneTeach")
CLRNET = Path("E:/adastest_data/models/models/clrnet-r18.onnx")


def full_to_crop(pts, w: int, h: int, top_frac: float = CROP_TOP_FRAC) -> np.ndarray:
    """Full-frame px (N, 2) -> CULane 1640x590 crop coordinates of the app lane crop."""
    top, ch = app_crop(w, h, top_frac)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.c_[p[:, 0] * ORI_W / w, (p[:, 1] - top) * ORI_H / ch]


def crop_to_full(pts, w: int, h: int, top_frac: float = CROP_TOP_FRAC) -> np.ndarray:
    """CULane crop coordinates -> full-frame px, as lane_mirror.map_to_bitmap (left 0, top, width w, height ch)."""
    top, ch = app_crop(w, h, top_frac)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.c_[p[:, 0] * w / ORI_W, top + p[:, 1] * ch / ORI_H]


def clip_rows(lane: np.ndarray, y_min: float = CUT, y_max: float = ORI_H) -> np.ndarray | None:
    """Cut a polyline (crop coordinates) to the rows [y_min, y_max] by linear interpolation at the boundary; None when < 2 points remain."""
    lane = np.asarray(lane, dtype=np.float64).reshape(-1, 2)
    out: list[list[float]] = []
    for i in range(len(lane) - 1):
        (x0, y0), (x1, y1) = lane[i], lane[i + 1]
        lo, hi = max(min(y0, y1), y_min), min(max(y0, y1), y_max)
        if lo > hi or y0 == y1 and not (y_min <= y0 <= y_max):
            continue
        ts = [0.0, 1.0] if y0 == y1 else sorted(((lo - y0) / (y1 - y0), (hi - y0) / (y1 - y0)))
        for t in ts:
            q = [x0 + t * (x1 - x0), y0 + t * (y1 - y0)]
            if not out or abs(out[-1][0] - q[0]) > 1e-9 or abs(out[-1][1] - q[1]) > 1e-9:
                out.append(q)
    return np.asarray(out) if len(out) >= 2 else None


def owner_slot(line_json: str, w: int, h: int) -> np.ndarray | None:
    """One owner cell (JSON list of [x, y] full-frame px, '' = no line) -> crop-coordinate lane (rows 270..590) or None."""
    s = (line_json or "").strip()
    if not s:
        return None
    pts = json.loads(s)
    if len(pts) < 2:
        return None
    return clip_rows(full_to_crop(pts, w, h))


def pseudo_index(pseudo_dir: Path | None) -> dict:
    """(session, video_ms) -> pseudo v2 row."""
    if pseudo_dir is None or not (pseudo_dir / "labels.jsonl").exists():
        return {}
    rows = [json.loads(l) for l in (pseudo_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {(r["session"], int(r["video_ms"])): r for r in rows}


def read_owner(label_dir: Path) -> list[dict]:
    """status == ok rows joined with frames.csv: dicts frame_id, session, segment, video_ms, split, kind, edited, left, right."""
    fr = {r["frame_id"]: r for r in csv.DictReader(open(label_dir / "frames.csv", newline="", encoding="utf-8-sig"))}
    out = []
    for r in csv.DictReader(open(label_dir / "labels_lane.csv", newline="", encoding="utf-8-sig")):
        if r["status"] != "ok":
            continue
        f = fr[r["frame_id"]]
        out.append({"frame_id": r["frame_id"], "segment": f["segment"], "session": f["segment"], "video_ms": int(f["video_ms"]),
                    "split": f["split"], "kind": f["kind"], "edited": r["edited"] not in ("", "0", "0.0"),
                    "left": r["ego_left_1920"], "right": r["ego_right_1920"]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label-dir", type=Path, default=LABEL_DIR)
    ap.add_argument("--video-root", type=Path, default=VIDEO_ROOT)
    ap.add_argument("--gps-root", type=Path, default=GPS_ROOT)
    ap.add_argument("--pseudo", type=Path, default=Path("D:/FA26AI71_lane_student/a73_pseudo_v2"))
    ap.add_argument("--clrnet", type=Path, default=CLRNET)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uncertain-low", type=float, default=0.15)
    ap.add_argument("--slow-mps", type=float, default=10.0)
    ap.add_argument("--near-y", type=float, default=560.0)
    a = ap.parse_args(argv)
    import cv2
    import onnxruntime as ort
    from adas_baselines.lane.rv3 import clrnet_decode as CD

    items = read_owner(a.label_dir)
    pseudo = pseudo_index(a.pseudo)
    sess = ort.InferenceSession(str(a.clrnet), providers=["CPUExecutionProvider"])
    speeds: dict = {}
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {"frames": len(items), "outer_from_pseudo_v2": 0, "outer_from_clrnet_run": 0, "owner_empty_left": 0, "owner_empty_right": 0,
             "outer_ignored": [0, 0], "owner_lane_none_after_clip": 0}
    rows = []
    caps: dict = {}
    for it in sorted(items, key=lambda d: (d["segment"], d["video_ms"])):
        cap = caps.get(it["segment"]) or caps.setdefault(it["segment"], cv2.VideoCapture(str(a.video_root / f"LaneTeach_{it['segment']}.mp4")))
        cap.set(cv2.CAP_PROP_POS_MSEC, float(it["video_ms"]))
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"cannot read {it['frame_id']}")
        h, w = img.shape[:2]
        top, ch = app_crop(w, h, CROP_TOP_FRAC)
        x = cv2.resize(img[input_rows(top, ch):top + ch], (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        rel = Path("img") / it["session"] / f"{it['video_ms']:08d}.jpg"
        (a.out / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.out / rel), x, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if it["session"] not in speeds:
            speeds[it["session"]] = load_speeds(a.gps_root, it["session"])
        spd = speed_at(speeds[it["session"]], it["video_ms"])
        key = (it["session"], it["video_ms"])
        if key in pseudo:
            p = pseudo[key]
            outer = {s: (None if p["slots"][s] is None else np.asarray(p["slots"][s])) for s in (0, 3)}
            ign = list(p.get("ignore") or [False] * 4)
            below = list(p.get("ignore_below_y") or [None] * 4)
            stats["outer_from_pseudo_v2"] += 1
        else:
            pred = sess.run(None, {"images": (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]})[0][0]
            hi = CD.decode(pred)
            slots, ign, below, _ = ignore_rules(hi, uncertain_lanes(pred, hi, a.uncertain_low, CD), spd, a.slow_mps, a.near_y)
            outer = {s: slots[s] for s in (0, 3)}
            stats["outer_from_clrnet_run"] += 1
        left, right = owner_slot(it["left"], w, h), owner_slot(it["right"], w, h)
        stats["owner_empty_left"] += not it["left"].strip()
        stats["owner_empty_right"] += not it["right"].strip()
        stats["owner_lane_none_after_clip"] += (left is None and bool(it["left"].strip())) + (right is None and bool(it["right"].strip()))
        slot_lanes = [outer[0], left, right, outer[3]]
        ignore = [bool(ign[0]), False, False, bool(ign[3])]
        below_y = [below[0], None, None, below[3]]
        for s in (0, 3):
            if slot_lanes[s] is None:
                ignore[s] = True
                below_y[s] = None
                stats["outer_ignored"][s // 3] += 1
        rows.append({"img": rel.as_posix(), "session": it["session"], "video_ms": it["video_ms"], "val": it["split"] == "val",
                     "owner": True, "frame_id": it["frame_id"], "speed_mps": spd,
                     "ignore": ignore, "ignore_below_y": below_y,
                     "slots": [None if s is None else np.round(s, 2).tolist() for s in slot_lanes]})
    for c in caps.values():
        c.release()
    (a.out / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    stats.update({"train": sum(not r["val"] for r in rows), "val": sum(r["val"] for r in rows), "crop_top_frac": CROP_TOP_FRAC,
                  "pseudo": str(a.pseudo), "clrnet": str(a.clrnet), "frame_size": [w, h]})
    (a.out / "meta.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
