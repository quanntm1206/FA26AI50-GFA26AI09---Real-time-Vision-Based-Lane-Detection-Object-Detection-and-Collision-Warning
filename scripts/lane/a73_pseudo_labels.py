"""A73 in-domain pseudo-labels for the lane student (app_fps_protocol_v1 amendment_12 D1).

For every A73 frame of eval_split.csv with split == pool, a session that is not excluded (default: 20261004_130656, the clip of every
phone run) and a session name that starts with "2026" (VID_* rows are other cameras): the app lane input (crop rows
[top + round(270 * ch / 590), top + ch) of the full-width frame, cv2 INTER_LINEAR to 800x320, BGR) is saved as a JPEG, CLRNet-R18 runs on
the same input and its lanes (CULane 1640x590 coordinates of the crop) are mapped to the student's 4 slots:
ego-left = the nearest lane whose x at the bottom row (y 590, linear fit of the 6 lowest points) is < 820, ego-right = the nearest >= 820,
outer-left / outer-right next. Output: <out>/img/<session>/<video_ms>.jpg + <out>/labels.jsonl rows
{"img", "session", "video_ms", "val", "slots": [[[x, y], ...] | null] * 4}. "val" = session == --val-session (held out, reported only).

v2 (amendment_13 D2, --uncertain-low > 0 and --gps-root): every row also gets "speed_mps", "ignore": [bool] * 4 and
"ignore_below_y": [float | null] * 4 (the training loss skips those cells): R1 a slot whose lane in the assignment of the >= 0.4 lanes +
the uncertain lanes (decode at --uncertain-low, bottom x farther than 30 px from every >= 0.4 lane) is uncertain and that holds no
>= 0.4 lane -> ignored; R2 an empty ego slot (1, 2) at GPS speed < --slow-mps -> ignored; R3 an ego lane whose max y < --near-y ->
rows below its max y ignored. --img-dir reuses the JPEG inputs of the v1 run (same frames, same crop).

  python scripts/lane/a73_pseudo_labels.py --split-csv <eval_split.csv> --frames-root <a73_drive_20261004> --clrnet clrnet-r18.onnx --out D:/...
"""
from __future__ import annotations

import argparse
import os
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
from score_g3_frame import app_crop  # noqa: E402

ORI_W, ORI_H, CUT = 1640, 590, 270
IN_W, IN_H = 800, 320
N_SLOTS = 4
UNC_DX = 30.0   # px at y 590: an uncertain lane this close to a >= 0.4 lane is the same lane


def input_rows(top: int, ch: int) -> int:
    """First image row of the lane model input, as QnnLaneRuntime / lane_replay.lane_input_rows."""
    return top + int(np.floor(CUT * ch / ORI_H + 0.5))


def bottom_x(lane: np.ndarray) -> float:
    """x at y = 590 (CULane bottom) from a linear fit x(y) of the 6 lowest points (2 points: the line through them)."""
    p = lane[np.argsort(-lane[:, 1])][:6]
    if len(p) < 2 or np.ptp(p[:, 1]) < 1e-6:
        return float(p[0, 0])
    k, b = np.polyfit(p[:, 1], p[:, 0], 1)
    return float(k * ORI_H + b)


def assign_slots(lanes: list[np.ndarray]) -> list[np.ndarray | None]:
    """[outer-left, ego-left, ego-right, outer-right] by the bottom x vs the image centre (820); extra lanes are dropped."""
    xs = [(bottom_x(l), l) for l in lanes if len(l) >= 2]
    left = sorted([t for t in xs if t[0] < ORI_W / 2], key=lambda t: -t[0])   # nearest first
    right = sorted([t for t in xs if t[0] >= ORI_W / 2], key=lambda t: t[0])
    slots: list[np.ndarray | None] = [None] * N_SLOTS
    if left:
        slots[1] = left[0][1]
    if len(left) > 1:
        slots[0] = left[1][1]
    if right:
        slots[2] = right[0][1]
    if len(right) > 1:
        slots[3] = right[1][1]
    return slots


def uncertain_lanes(pred, hi: list, low: float, decode_mod) -> list:
    """Lanes kept by the decoder at threshold `low` that are not one of the >= 0.4 lanes (bottom-x distance > UNC_DX)."""
    old = decode_mod.CONF_THRESHOLD
    decode_mod.CONF_THRESHOLD = low
    try:
        lo = decode_mod.decode(pred)
    finally:
        decode_mod.CONF_THRESHOLD = old
    hx = [bottom_x(l) for l in hi if len(l) >= 2]
    return [l for l in lo if len(l) >= 2 and all(abs(bottom_x(l) - x) > UNC_DX for x in hx)]


def ignore_rules(hi: list, unc: list, speed_mps: float | None, slow_mps: float, near_y: float):
    """(slots, ignore[4], ignore_below_y[4], rule counts) of the amendment_13 R1-R3 rules."""
    slots = assign_slots(hi)
    ign = [False] * N_SLOTS
    below: list[float | None] = [None] * N_SLOTS
    n = {"R1": 0, "R2": 0, "R3": 0}
    if unc:
        ids = {id(l) for l in unc}
        mixed = assign_slots(list(hi) + list(unc))
        for s in range(N_SLOTS):
            if mixed[s] is not None and id(mixed[s]) in ids and slots[s] is None:
                ign[s] = True
                n["R1"] += 1
    for s in (1, 2):
        if slots[s] is None and not ign[s] and speed_mps is not None and speed_mps < slow_mps:
            ign[s] = True
            n["R2"] += 1
        if slots[s] is not None:
            ymax = float(np.max(slots[s][:, 1]))
            if ymax < near_y:
                below[s] = ymax
                n["R3"] += 1
    return slots, ign, below, n


def load_speeds(gps_root: Path, session: str):
    p = gps_root / session / "gps.csv"
    if not p.exists():
        return None
    ms, v = [], []
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("video_ms") and r.get("speed_mps") not in (None, ""):
                ms.append(int(r["video_ms"]))
                v.append(float(r["speed_mps"]))
    if len(ms) < 2:
        return None
    o = np.argsort(ms)
    return np.asarray(ms)[o], np.asarray(v)[o]


def speed_at(sp, t_ms: int) -> float | None:
    if sp is None:
        return None
    ms, v = sp
    i = int(np.clip(np.searchsorted(ms, t_ms), 1, len(ms) - 1))
    return float(v[i - 1] if abs(ms[i - 1] - t_ms) <= abs(ms[i] - t_ms) else v[i])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split-csv", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--clrnet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude-session", action="append", default=None)
    ap.add_argument("--val-session", default="20261004_132657")
    ap.add_argument("--crop-top-frac", type=float, default=0.17)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--uncertain-low", type=float, default=0.0, help="v2: decode threshold of the uncertain lanes (0 = v1 labels)")
    ap.add_argument("--gps-root", type=Path, default=None, help="v2: <root>/<session>/gps.csv (LaneTeach raw)")
    ap.add_argument("--slow-mps", type=float, default=10.0)
    ap.add_argument("--near-y", type=float, default=560.0)
    ap.add_argument("--img-dir", type=Path, default=None, help="reuse the JPEG inputs of a v1 run (<img-dir>/<session>/<ms>.jpg)")
    a = ap.parse_args(argv)
    import cv2
    import onnxruntime as ort
    from adas_baselines.lane.rv3 import clrnet_decode as CD

    excl = set(a.exclude_session or ["20261004_130656"])
    rows = [r for r in csv.DictReader(open(a.split_csv, newline="", encoding="utf-8-sig"))
            if r["split"] == "pool" and r["session"].startswith("2026") and r["session"] not in excl]
    if a.limit:
        rows = rows[: a.limit]
    sess = ort.InferenceSession(str(a.clrnet), providers=["CPUExecutionProvider"])
    a.out.mkdir(parents=True, exist_ok=True)
    n_ok = n_missing = 0
    lane_counts = [0] * N_SLOTS
    v2 = a.uncertain_low > 0
    if v2 and a.gps_root is None:
        ap.error("--uncertain-low needs --gps-root")
    rule_counts = {"R1": 0, "R2": 0, "R3": 0}
    speeds: dict = {}
    done: set[str] = set()
    lp = a.out / "labels.jsonl"
    if lp.exists():   # resume: keep the rows already written (an interrupted run), recount them
        for line in lp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                done.add((Path("img") / o["session"] / f"{int(o['video_ms']):08d}.jpg").as_posix())
                n_ok += 1
                for i, s in enumerate(o["slots"]):
                    lane_counts[i] += s is not None
    with open(lp, "a", encoding="utf-8") as fo:
        for k, r in enumerate(rows):
            if (Path("img") / r["session"] / f"{int(r['video_ms']):08d}.jpg").as_posix() in done:
                continue
            img = cv2.imread(str(a.frames_root / r["frame_file"]))
            if img is None:
                n_missing += 1
                continue
            h, w = img.shape[:2]
            top, ch = app_crop(w, h, a.crop_top_frac)
            x = cv2.resize(img[input_rows(top, ch):top + ch], (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
            pred = sess.run(None, {"images": (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]})[0][0]
            hi = CD.decode(pred)
            rel = Path("img") / r["session"] / f"{int(r['video_ms']):08d}.jpg"
            row = {"session": r["session"], "video_ms": int(r["video_ms"]), "val": r["session"] == a.val_session}
            if v2:
                if r["session"] not in speeds:
                    speeds[r["session"]] = load_speeds(a.gps_root, r["session"])
                spd = speed_at(speeds[r["session"]], int(r["video_ms"]))
                slots, ign, below, n = ignore_rules(hi, uncertain_lanes(pred, hi, a.uncertain_low, CD), spd, a.slow_mps, a.near_y)
                for kk in n:
                    rule_counts[kk] += n[kk]
                row.update({"speed_mps": spd, "ignore": ign, "ignore_below_y": below})
            else:
                slots = assign_slots(hi)
            if a.img_dir is not None:
                src = a.img_dir / r["session"] / f"{int(r['video_ms']):08d}.jpg"
                if not src.exists():
                    n_missing += 1
                    continue
                img_ref = Path(os.path.relpath(src, a.out)).as_posix()
            else:
                (a.out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(a.out / rel), x, [cv2.IMWRITE_JPEG_QUALITY, 95])
                img_ref = rel.as_posix()
            for i, s in enumerate(slots):
                lane_counts[i] += s is not None
            row["slots"] = [None if s is None else np.round(s, 2).tolist() for s in slots]
            fo.write(json.dumps({"img": img_ref, **row}) + "\n")
            n_ok += 1
            if k % 500 == 0:
                print(f"{k}/{len(rows)}", flush=True)
    meta = {"frames": n_ok, "missing": n_missing, "lanes_per_slot": lane_counts, "excluded_sessions": sorted(excl),
            "val_session": a.val_session, "crop_top_frac": a.crop_top_frac, "clrnet": str(a.clrnet)}
    if v2:
        meta.update({"version": 2, "uncertain_low": a.uncertain_low, "slow_mps": a.slow_mps, "near_y": a.near_y,
                     "ignore_rule_counts_new_rows": rule_counts, "img_dir": None if a.img_dir is None else str(a.img_dir)})
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
