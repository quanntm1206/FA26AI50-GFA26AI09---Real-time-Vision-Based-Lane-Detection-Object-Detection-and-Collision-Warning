"""Offline replay of the cut-in warning (app_fps_protocol_v1 amendment 5, item CI) on a phone run: how many cut-in events per 10 min the app
would raise, and, with labelled crossings, the recall and the false events.

CutInDetectorMirror is the Python mirror of CutInDetector.kt (same rules, same constants):
  per track that is not the lead, with the ego lane at the y of the box bottom (the ego pair of lanes.csv chosen like the app,
  LeadSelector.egoLaneFromUfld: lanes at 0.9 * img_h, left = nearest x <= w/2, right = nearest x >= w/2; the lane result nearest in time
  to the frame): lateral gap d = px distance of the box bottom-centre to the nearer ego boundary, > 0 outside the lane, scaled by the lane
  width at that y = 3.5 m; lateral speed v = least-squares slope of d over the last 0.6 s (>= 3 samples, detector frames = tracks.csv rows
  with predicted == 0); TLC = d / -v when v < 0. Candidate: 0 < d <= 1.75 m, TLC <= 1.0 s and (range <= 30 m or track ttc <= 3 s). Warning
  after 3 consecutive candidate frames, kept until d <= 0 for 1 s or the track is gone (not in the frame); one event per track per crossing.
  No ego lane -> no cut-in.
The tracks of tracks.csv are filtered to the lead-selection classes (car, truck, bus, motorcycle, bicycle, rider, pedestrian). The app also
skips decorative tracks; tracks.csv has no such flag, but a decorative track has no range_m, so it can only warn through a track ttc.
range_m / ttc_s are the tracks.csv columns (the app TTC is only written for the lead, so a non-lead track has a ttc only with a depth-stage ttc).

Time: tracks.csv video_ms / 1000 (the clip time, the same basis as lanes.csv video_ms); the minutes --from-min .. --to-min (default 5 .. 15,
the VN window) are scored, the detector runs over the whole run so its state is warm at the window start.

Labels (--labels, json {"events":[{"t_s":..,"track":..}]}, t_s = the time the vehicle centre crosses the ego line): a label is detected when
the app raised an event for the same track at or before t_s - 0.5 s (--min-lead-s); recall = detected / labels inside the window. An event
whose track has no label (any time) is a false cut-in event; false events are also given per 10 min.

  python scripts/phone/cutin_replay.py --run E:/adastest_data/runs/P/F15_r1 --out D:/FA26AI71_d4/out/lane_a4/cutin_f15_r1.json --from-min 5 --to-min 15
  python scripts/phone/cutin_replay.py --run E:/adastest_data/runs/P/F15_r1 --out D:/FA26AI71_d4/out/lane_a4/cutin_f15_r1.json --labels D:/FA26AI71_d4/out/lane_a4/cutin_labels.json

Output: JSON (indent 1) with a "params" block; stdout gets one JSON summary line. Pure python + the lane parser of score_g3_frame.py (numpy).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_g3_frame as g3  # noqa: E402  (parse_lanes: the lanes.csv lane encoding)

# CutInDetector.kt constants (amendment_5.items.CI)
TLC_MAX_S = 1.0
RANGE_MAX_M = 30.0
TTC_MAX_S = 3.0
CONFIRM_FRAMES = 3
HISTORY_S = 0.6
LANE_WIDTH_M = 3.5
ADJACENT_MAX_M = 1.75
MIN_SAMPLES = 3
RELEASE_HOLD_S = 1.0
MIN_LANE_WIDTH_PX = 1.0
EPS = 1e-9
CLASSES = frozenset({"car", "truck", "bus", "motorcycle", "bicycle", "rider", "pedestrian"})
EGO_Y_FRAC = 0.9                 # LeadSelector.egoLaneFromUfld: ego pair taken at 0.9 * frame height
FROM_MIN, TO_MIN = 5.0, 15.0
MIN_LEAD_S = 0.5                 # amendment_5.metrics.CI: warning >= 0.5 s before the labelled crossing


class CutInTrack(NamedTuple):
    id: int
    x: float                     # box bottom-centre x (px)
    y: float                     # box bottom y (px)
    range_m: float | None
    ttc_s: float | None
    sampled: bool = True         # False: predicted box / skipped detector frame (present, no sample)


# ---------------------------------------------------------------- mirror of LeadSelector.egoLaneFromUfld / CutInDetector.kt


def interp_x(pts, y: float):
    """LeadSelector.interpX: x at y on the polyline sorted by y; the end x outside the y range; None without points / inside a gap."""
    if not pts:
        return None
    s = sorted(pts, key=lambda p: p[1])
    if y <= s[0][1]:
        return s[0][0]
    if y >= s[-1][1]:
        return s[-1][0]
    for (x0, y0), (x1, y1) in zip(s, s[1:]):
        if y0 <= y <= y1 and y1 > y0:
            return x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    return None


def ego_lane_from_ufld(lanes, w: float, h: float):
    """LeadSelector.egoLaneFromUfld: (left_pts, right_pts) or None. lanes = [[(x, y), ...], ...] in image px."""
    if not lanes:
        return None
    bottom_y = h * EGO_Y_FRAC
    cands = []
    for ln in lanes:
        if len(ln) < 2:
            continue
        x = interp_x(ln, bottom_y)
        if x is None:
            x = max(ln, key=lambda p: p[1])[0]
        cands.append((x, ln))
    if len(cands) < 2:
        return None
    cx = w / 2.0
    left = [c for c in cands if c[0] <= cx]
    right = [c for c in cands if c[0] >= cx]
    if not left or not right:
        return None
    return max(left, key=lambda c: c[0])[1], min(right, key=lambda c: c[0])[1]


def lateral_gap_m(ego, x: float, y: float):
    """CutInDetector.lateralGapM: signed gap (m) of the box bottom-centre to the nearer ego boundary at y (> 0 outside, <= 0 inside);
    None without a lane x at y or with a lane narrower than 1 px."""
    xl, xr = interp_x(ego[0], y), interp_x(ego[1], y)
    if xl is None or xr is None:
        return None
    lo, hi = min(xl, xr), max(xl, xr)
    width = hi - lo
    if width < MIN_LANE_WIDTH_PX:
        return None
    if x < lo:
        px = lo - x
    elif x > hi:
        px = x - hi
    else:
        px = -min(x - lo, hi - x)
    return px * LANE_WIDTH_M / width


def slope(ts, ds):
    """CutInDetector.slope: least-squares slope of ds over ts; None with < 3 samples or no time spread."""
    n = len(ts)
    if n < MIN_SAMPLES or len(ds) != n:
        return None
    tm, dm = sum(ts) / n, sum(ds) / n
    num = sum((t - tm) * (d - dm) for t, d in zip(ts, ds))
    den = sum((t - tm) ** 2 for t in ts)
    return None if den <= 1e-12 else num / den


def time_to_line_crossing_s(ts, ds, d: float):
    """TLC = d / -v for v < 0 (closing), else None."""
    v = slope(ts, ds)
    return d / -v if v is not None and v < 0.0 else None


class _State:
    def __init__(self):
        self.ts: list[float] = []
        self.ds: list[float] = []
        self.confirm = 0
        self.active = False
        self.inside_since: float | None = None

    def clear_samples(self) -> None:
        self.ts.clear()
        self.ds.clear()
        self.confirm = 0
        self.inside_since = None


class CutInDetectorMirror:
    """CutInDetector.kt: update(t_s, ego, tracks, lead_id) -> (ids with an active warning, [events started on this frame])."""

    def __init__(self):
        self.states: dict[int, _State] = {}

    def reset(self) -> None:
        self.states.clear()

    def update(self, t_s: float, ego, tracks, lead_id):
        present = {tr.id for tr in tracks}
        for tid in [k for k in self.states if k not in present]:
            del self.states[tid]
        if ego is None:                                       # no ego lane -> no cut-in
            for s in self.states.values():
                s.clear_samples()
            return [], []
        ids, started = [], []
        for tr in tracks:
            known = self.states.get(tr.id)
            if not tr.sampled:
                if known is not None and known.active:
                    ids.append(tr.id)
                continue
            d = lateral_gap_m(ego, tr.x, tr.y)
            if d is None:
                if known is not None:
                    known.clear_samples()
                    if known.active:
                        ids.append(tr.id)
                continue
            if known is None and tr.id == lead_id:
                continue
            s = known if known is not None else self.states.setdefault(tr.id, _State())
            if s.ts and t_s <= s.ts[-1]:
                s.clear_samples()
            s.ts.append(t_s)
            s.ds.append(d)
            while len(s.ts) > 1 and s.ts[0] < t_s - HISTORY_S - EPS:
                s.ts.pop(0)
                s.ds.pop(0)
            if s.active:
                if d <= 0.0:
                    if s.inside_since is None:
                        s.inside_since = t_s
                    if t_s - s.inside_since >= RELEASE_HOLD_S - EPS:
                        s.active = False
                        s.confirm = 0
                        s.inside_since = None
                        continue
                else:
                    s.inside_since = None
                ids.append(tr.id)
                continue
            if tr.id == lead_id:
                s.confirm = 0
                continue
            tlc = time_to_line_crossing_s(s.ts, s.ds, d)
            range_ok = tr.range_m is not None and tr.range_m <= RANGE_MAX_M
            ttc_ok = tr.ttc_s is not None and tr.ttc_s <= TTC_MAX_S
            candidate = 0.0 < d <= ADJACENT_MAX_M and tlc is not None and tlc <= TLC_MAX_S and (range_ok or ttc_ok)
            s.confirm = s.confirm + 1 if candidate else 0
            if s.confirm >= CONFIRM_FRAMES and tlc is not None:
                s.active = True
                s.inside_since = None
                ids.append(tr.id)
                started.append({"t_s": t_s, "track": tr.id, "tlc": tlc, "range": tr.range_m})
        return ids, started


# ---------------------------------------------------------------- run files


def _num(v):
    v = (v or "").strip()
    return float(v) if v else None


def read_lane_results(lanes_csv: Path) -> list[dict]:
    """lanes.csv -> [{"video_ms", "ego"}] sorted by video_ms; ego = (left, right) of ego_lane_from_ufld (None = no ego pair).
    Rows without video_ms are skipped (the run has no clip time)."""
    out = []
    with open(lanes_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = {"video_ms", "img_w", "img_h", "lanes"} - set(rd.fieldnames or [])
        if missing:
            raise SystemExit(f"{lanes_csv} has no column {sorted(missing)}: {rd.fieldnames}")
        for r in rd:
            if (r["video_ms"] or "").strip() == "":
                continue
            lanes = [[(float(x), float(y)) for x, y in ln.tolist()] for ln in g3.parse_lanes(r["lanes"])]
            out.append({"video_ms": int(float(r["video_ms"])),
                        "ego": ego_lane_from_ufld(lanes, float(r["img_w"]), float(r["img_h"]))})
    out.sort(key=lambda r: r["video_ms"])
    return out


def nearest_lane_result(results: list[dict], video_ms: float):
    """The lane result nearest in time to video_ms (the earlier one on a tie); None without results."""
    if not results:
        return None
    keys = [r["video_ms"] for r in results]
    i = bisect.bisect_left(keys, video_ms)
    if i == 0:
        return results[0]
    if i == len(results):
        return results[-1]
    return results[i - 1] if video_ms - keys[i - 1] <= keys[i] - video_ms else results[i]


def read_track_frames(tracks_csv: Path) -> list[dict]:
    """tracks.csv -> [{"frame_id", "video_ms", "lead", "tracks": [CutInTrack]}] in frame order; rows of other classes are dropped,
    sampled = predicted == 0."""
    frames: dict[int, dict] = {}
    with open(tracks_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        need = {"frame_id", "video_ms", "track_id", "cls", "x1", "y1", "x2", "y2", "range_m", "ttc_s", "is_lead", "predicted"}
        missing = need - set(rd.fieldnames or [])
        if missing:
            raise SystemExit(f"{tracks_csv} has no column {sorted(missing)}: {rd.fieldnames}")
        for r in rd:
            fr = frames.setdefault(int(float(r["frame_id"])), {"frame_id": int(float(r["frame_id"])), "video_ms": _num(r["video_ms"]),
                                                               "lead": None, "tracks": []})
            tid = int(float(r["track_id"]))
            if int(float(r["is_lead"] or 0)) == 1 and fr["lead"] is None:
                fr["lead"] = tid
            if r["cls"] not in CLASSES:
                continue
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            fr["tracks"].append(CutInTrack(tid, (x1 + x2) * 0.5, y2, _num(r["range_m"]), _num(r["ttc_s"]),
                                           int(float(r["predicted"] or 0)) == 0))
    return [frames[k] for k in sorted(frames)]


def replay(frames: list[dict], lane_results: list[dict], from_min: float = FROM_MIN, to_min: float = TO_MIN) -> dict:
    """Run the mirror over every frame (state warm before the window); events and frame times inside from_min <= minute <= to_min are scored."""
    det = CutInDetectorMirror()
    events, win_t, active_frames = [], [], 0
    for fr in frames:
        if fr["video_ms"] is None:
            raise SystemExit(f"tracks.csv frame {fr['frame_id']} has no video_ms: the replay aligns lanes.csv by clip time")
        t_s = fr["video_ms"] / 1000.0
        lr = nearest_lane_result(lane_results, fr["video_ms"])
        ids, started = det.update(t_s, lr["ego"] if lr else None, fr["tracks"], fr["lead"])
        inside = from_min * 60.0 <= t_s <= to_min * 60.0
        if inside:
            win_t.append(t_s)
            active_frames += 1 if ids else 0
        for ev in started:
            if inside:
                events.append({"frame_id": fr["frame_id"], **ev})
    minutes = (win_t[-1] - win_t[0]) / 60.0 if len(win_t) >= 2 else 0.0
    return {"events": events, "frames_in_window": len(win_t), "window_minutes": minutes,
            "frames_with_warning": active_frames,
            "events_per_10min": len(events) * 10.0 / minutes if minutes > 0 else None}


def score_labels(events: list[dict], labels: list[dict], from_min: float, to_min: float, min_lead_s: float = MIN_LEAD_S) -> dict:
    """Recall and false events against labelled crossings. A label inside the window is detected when an unused event of the same track has
    t_s <= label t_s - min_lead_s (the latest such event is taken). An event whose track has no label (any time) is false."""
    lo, hi = from_min * 60.0, to_min * 60.0
    in_win = [lb for lb in labels if lo <= float(lb["t_s"]) <= hi]
    used: set[int] = set()
    rows = []
    for lb in in_win:
        cand = [i for i, e in enumerate(events) if e["track"] == int(lb["track"]) and i not in used]
        early = [i for i in cand if events[i]["t_s"] <= float(lb["t_s"]) - min_lead_s]
        pick = max(early, key=lambda i: events[i]["t_s"]) if early else None
        if pick is not None:
            used.add(pick)
        rows.append({"t_s": float(lb["t_s"]), "track": int(lb["track"]), "detected": pick is not None,
                     "event_t_s": events[pick]["t_s"] if pick is not None else None,
                     "lead_s": float(lb["t_s"]) - events[pick]["t_s"] if pick is not None else None,
                     "late": pick is None and bool(cand)})
    label_tracks = {int(lb["track"]) for lb in labels}
    false_events = [e for e in events if e["track"] not in label_tracks]
    det = sum(1 for r in rows if r["detected"])
    return {"labels_in_window": len(rows), "detected": det, "recall": det / len(rows) if rows else None,
            "late_or_missed_with_event": sum(1 for r in rows if r["late"]), "false_events": len(false_events),
            "false_event_list": false_events, "labels": rows}


# ---------------------------------------------------------------- cli


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="phone run dir (tracks.csv, lanes.csv)")
    ap.add_argument("--out", required=True, help="output json")
    ap.add_argument("--from-min", type=float, default=FROM_MIN)
    ap.add_argument("--to-min", type=float, default=TO_MIN)
    ap.add_argument("--labels", default="", help='json {"events":[{"t_s":..,"track":..}]}: labelled crossings (recall, false events)')
    ap.add_argument("--min-lead-s", type=float, default=MIN_LEAD_S, help="a labelled crossing counts as warned when the event is this early")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    run = Path(a.run)
    for name in ("tracks.csv", "lanes.csv"):
        if not (run / name).exists():
            raise SystemExit(f"missing {run / name}")
    frames = read_track_frames(run / "tracks.csv")
    lane_results = read_lane_results(run / "lanes.csv")
    res = replay(frames, lane_results, a.from_min, a.to_min)
    out = {"events": res["events"], "frames_in_window": res["frames_in_window"], "window_minutes": res["window_minutes"],
           "frames_with_warning": res["frames_with_warning"], "events_per_10min": res["events_per_10min"],
           "n_events": len(res["events"])}
    if a.labels:
        labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))["events"]
        sc = score_labels(res["events"], labels, a.from_min, a.to_min, a.min_lead_s)
        m = res["window_minutes"]
        sc["false_events_per_10min"] = sc["false_events"] * 10.0 / m if m > 0 else None
        out["labels"] = sc
    params = {"run": a.run, "window_min": [a.from_min, a.to_min], "labels": a.labels or None, "min_lead_s": a.min_lead_s,
              "cutin": {"tlc_max_s": TLC_MAX_S, "range_max_m": RANGE_MAX_M, "ttc_max_s": TTC_MAX_S, "confirm_frames": CONFIRM_FRAMES,
                        "history_s": HISTORY_S, "lane_width_m": LANE_WIDTH_M, "adjacent_max_m": ADJACENT_MAX_M,
                        "release_hold_s": RELEASE_HOLD_S, "min_samples": MIN_SAMPLES, "classes": sorted(CLASSES)},
              "lane_results": len(lane_results), "frames": len(frames),
              "protocol": "docs/reports/app/app_fps_protocol_v1.json amendment_5 item CI"}
    _write_json(Path(a.out), {"params": params, **out})
    summary = {"cmd": "cutin_replay", "n_events": out["n_events"], "events_per_10min": out["events_per_10min"],
               "window_minutes": out["window_minutes"], "out": str(a.out)}
    if a.labels:
        sc = out["labels"]
        summary.update({"recall": sc["recall"], "labels": sc["labels_in_window"], "false_events": sc["false_events"],
                        "false_events_per_10min": sc["false_events_per_10min"]})
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
