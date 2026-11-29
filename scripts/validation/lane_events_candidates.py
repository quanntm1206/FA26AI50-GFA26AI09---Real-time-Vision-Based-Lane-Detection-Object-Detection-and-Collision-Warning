#!/usr/bin/env python3
"""Candidate windows + review contact sheets for the silver lane-change labels (lane_events_protocol_v1).

Sources per split (protocol silver_ground_truth.candidates):
  (a) detector events of the run (events.json of lane_events_a73.py run),
  (b) IMU/GPS: yaw rate from the gyro axis that best matches the GPS bearing (axis + sign chosen per session by
      correlation, documented in the output), bias = rolling 60 s median; heading theta = integral of yaw;
      for windows of 3-8 s (step 0.5 s start, 1 s length): lateral displacement = integral v * sin(theta - theta_start);
      keep |disp| >= 2.5 m and |theta_end - theta_start| <= 3 deg; non-max suppression 4 s,
  (c) 40 random 6-s windows per split (seed 17), uniform over (session, time) excluding the first/last 10 s.
Windows closer than 3 s (same session) are merged; sources are kept.
Each window gets a review sheet: top row = 5 raw frames t-2..t+2 s, bottom row = the same frames with the detector
lanes / ego markings / state of the nearest processed frame. Offline research; not a safety system.

  python scripts/validation/lane_events_candidates.py --run <run dir> --split test --drive-root <raw> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import cv2
import numpy as np

PROTOCOL = Path(__file__).resolve().parents[2] / "configs" / "validation" / "lane_events_protocol_v1.json"
NOTE = "offline research analysis; not a real-vehicle safety system"
TILE_W, TILE_H = 480, 270


def read_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def video_time_map(frames_csv: Path):
    """elapsed_ns -> video seconds (least-squares line on rows that carry video_ms)."""
    e, v = [], []
    with open(frames_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("video_ms") not in (None, "") and r.get("elapsed_ns"):
                e.append(float(r["elapsed_ns"]))
                v.append(float(r["video_ms"]) / 1000.0)
    a, b = np.polyfit(np.asarray(e), np.asarray(v), 1)
    return lambda en: a * np.asarray(en, dtype=np.float64) + b


def load_imu_gps(sdir: Path):
    to_v = video_time_map(sdir / "frames.csv")
    gt, gx = [], []
    with open(sdir / "imu.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["sensor"] == "gyro":
                gt.append(float(r["elapsed_ns"]))
                gx.append((float(r["x"]), float(r["y"]), float(r["z"])))
    st, sp, br = [], [], []
    with open(sdir / "gps.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("speed_mps") not in (None, ""):
                st.append(float(r["elapsed_ns"]))
                sp.append(float(r["speed_mps"]))
                br.append(float(r["bearing_deg"]) if r.get("bearing_deg") not in (None, "") else np.nan)
    return to_v(gt), np.asarray(gx), to_v(st), np.asarray(sp), np.asarray(br)


def choose_yaw(t_g, g, t_s, sp, br):
    """Gyro axis + sign whose 1-s integral best matches -d(bearing) (bearing clockwise -> left-positive yaw)."""
    ok = np.isfinite(br) & (sp > 5.0)
    tb, b = t_s[ok], np.unwrap(np.radians(br[ok]))
    if len(tb) < 30:
        return 0, 1.0, float("nan")
    db = -np.diff(b)  # left-positive heading change per GPS step
    best = (0, 1.0, 0.0)
    for ax in range(3):
        cum = np.concatenate([[0.0], np.cumsum(g[1:, ax] * np.diff(t_g))])
        integ = np.interp(tb, t_g, cum)
        dg = np.diff(integ)
        m = np.isfinite(db) & (np.abs(db) < 0.5)
        if m.sum() < 30:
            continue
        c = float(np.corrcoef(dg[m], db[m])[0, 1])
        if abs(c) > abs(best[2]):
            best = (ax, 1.0 if c > 0 else -1.0, c)
    return best


def imu_candidates(sid: str, sdir: Path, t_end: float) -> tuple[list[dict], dict]:
    t_g, g, t_s, sp, br = load_imu_gps(sdir)
    ax, sign, corr = choose_yaw(t_g, g, t_s, sp, br)
    t = np.arange(0.0, t_end, 0.1)
    yaw = np.interp(t, t_g, sign * g[:, ax])
    # bias: rolling 60 s median (600 samples)
    k = 600
    pad = np.pad(yaw, (k // 2, k // 2), mode="edge")
    bias = np.array([np.median(pad[i:i + k]) for i in range(0, len(yaw))])
    yaw = yaw - bias
    v = np.interp(t, t_s, sp)
    theta = np.concatenate([[0.0], np.cumsum(yaw[1:] * 0.1)])
    out = []
    for i0 in range(0, len(t), 5):
        for L in (30, 40, 50, 60, 70, 80):
            i1 = i0 + L
            if i1 >= len(t):
                break
            th = theta[i0:i1 + 1] - theta[i0]
            if abs(th[-1]) > math.radians(3.0):
                continue
            disp = float(np.sum(v[i0:i1 + 1] * np.sin(th)) * 0.1)
            # amendment_1: mean GPS speed >= 8 m/s
            if abs(disp) >= 2.5 and float(np.mean(v[i0:i1 + 1])) >= 8.0:
                out.append({"t_center_s": float(t[(i0 + i1) // 2]), "disp_m": disp})
    out.sort(key=lambda c: -abs(c["disp_m"]))
    kept: list[dict] = []
    for c in out:
        if all(abs(c["t_center_s"] - k_["t_center_s"]) > 4.0 for k_ in kept):
            kept.append(c)
    kept = kept[:10]  # amendment_1: top-10 |disp| per session after NMS
    for c in kept:
        c.update(session_id=sid, source="imu", imu_direction="left" if c["disp_m"] > 0 else "right")
    return kept, {"axis": "xyz"[ax], "sign": sign, "corr_vs_gps_bearing": corr}


def merge(cands: list[dict], gap: float = 3.0) -> list[dict]:
    cands = sorted(cands, key=lambda c: (c["session_id"], c["t_center_s"]))
    out: list[dict] = []
    for c in cands:
        if out and out[-1]["session_id"] == c["session_id"] and c["t_center_s"] - out[-1]["t_center_s"] <= gap:
            o = out[-1]
            o["sources"] = sorted(set(o["sources"]) | {c["source"]})
            o.setdefault("members", []).append(c)
            if c["source"] == "detector":  # centre on the detector time when present
                o["t_center_s"] = c["t_center_s"]
        else:
            out.append({"session_id": c["session_id"], "t_center_s": c["t_center_s"], "sources": [c["source"]], "members": [c]})
    for i, o in enumerate(out):
        o["window_id"] = f"{o['session_id']}_{int(round(o['t_center_s'] * 1000)):07d}"
    return out


def draw_det(img, row, scale):
    if row is None:
        return img
    li, ri = row.get("ego_idx", [-1, -1])
    for k, ln in enumerate(row.get("lanes", [])):
        pts = (np.asarray(ln) * scale).astype(np.int32)
        col = (0, 255, 255) if k in (li, ri) else (255, 200, 0)
        cv2.polylines(img, [pts], False, col, 2)
    mk = row.get("mark") or {}
    txt = f"L:{(mk.get('left') or {}).get('type')} R:{(mk.get('right') or {}).get('type')} {row.get('position_state')}"
    cv2.putText(img, txt, (8, TILE_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return img


def make_sheet(video: Path, t_c: float, rows: list[dict], row_t: np.ndarray, out: Path, title: str) -> None:
    cap = cv2.VideoCapture(str(video))
    top, bot = [], []
    for dt in (-2, -1, 0, 1, 2):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, (t_c + dt) * 1000.0))
        ok, f = cap.read()
        if not ok:
            f = np.zeros((720, 1280, 3), np.uint8)
        f = cv2.resize(f, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        lab = f"{t_c + dt:+.1f}s" if dt else f"t={t_c:.1f}s"
        a = f.copy()
        cv2.putText(a, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        top.append(a)
        r = None
        if len(row_t):
            j = int(np.argmin(np.abs(row_t - (t_c + dt))))
            if abs(row_t[j] - (t_c + dt)) < 0.3:
                r = rows[j]
        bot.append(draw_det(f.copy(), r, TILE_W / 1280.0))
    cap.release()
    sheet = np.vstack([np.hstack(top), np.hstack(bot)])
    cv2.putText(sheet, title, (8, TILE_H * 2 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run dir with <split>/<session>/ frames.jsonl.gz + events.json")
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args(argv)
    proto = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    sessions = proto["data"][f"{a.split}_sessions"]
    drive = Path(a.drive_root)
    out = Path(a.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    raw: list[dict] = []
    yaw_info, durations, rows_by, t_by = {}, {}, {}, {}
    for sid in sessions:
        sd = Path(a.run) / a.split / sid
        rows = read_rows(sd / "frames.jsonl.gz")
        rows_by[sid] = rows
        t_by[sid] = np.asarray([r["t_s"] for r in rows])
        durations[sid] = float(t_by[sid][-1]) if len(rows) else 0.0
        for ev in json.loads((sd / "events.json").read_text(encoding="utf-8")):
            raw.append({"session_id": sid, "t_center_s": ev["timestamp_ns"] / 1e9, "source": "detector",
                        "event_type": ev.get("type"), "severity": ev.get("severity"), "side": ev.get("side")})
        ic, info = imu_candidates(sid, drive / "Documents" / "LaneTeach" / sid, durations[sid])
        raw.extend(ic)
        yaw_info[sid] = info | {"n_imu_candidates": len(ic)}
    rng = np.random.default_rng(a.seed)
    total = sum(max(0.0, d - 20.0) for d in durations.values())
    for _ in range(a.n_random):
        u = rng.uniform(0, total)
        for sid in sessions:
            span = max(0.0, durations[sid] - 20.0)
            if u <= span:
                raw.append({"session_id": sid, "t_center_s": 10.0 + u + 3.0, "source": "random"})
                break
            u -= span
    wins = merge(raw)
    for w in wins:
        vid = drive / "Movies" / "LaneTeach" / f"LaneTeach_{w['session_id']}.mp4"
        make_sheet(vid, w["t_center_s"], rows_by[w["session_id"]], t_by[w["session_id"]],
                   out / "sheets" / f"{w['window_id']}.jpg", f"{w['window_id']} sources={','.join(w['sources'])}")
    doc = {"schema": "lane-events-candidates-v1", "split": a.split, "sessions": sessions, "n_windows": len(wins),
           "n_by_source": {s: sum(1 for r in raw if r["source"] == s) for s in ("detector", "imu", "random")},
           "yaw_axis_choice": yaw_info, "windows": wins, "note": NOTE}
    (out / "candidates.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({k: doc[k] for k in ("split", "n_windows", "n_by_source")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
