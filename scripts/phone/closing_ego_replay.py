"""Offline replay of ttc_gate=on40e (app_fps_protocol_v1 amendment_12 C1) on an on40 phone run.

Per frame (metrics.csv order) the lead row of tracks.csv (is_lead == 1) gives level, ttc_s (the gated lead TTC) and range_m; metrics.csv
gives the fused ego speed speed_mps. Base replay: onsets = rising edges of lead level >= 1 (video_ms). C1: a frame's level is 0 when its
ttc_s implies range / ttc > v + margin with v >= min_ego (TtcGate.closingAboveEgo). Validity: the base replay onsets of [lo, hi) must equal
the events.csv warning onsets (pc_match_score.phone_onsets) one to one within +-0.5 s (same count). Labels (labels_a11.json): each onset is
real / false / doubtful / unlabelled.

  python scripts/phone/closing_ego_replay.py --run <run dir> --labels labels_a11.json --out c1.json [--lo-s 316 --hi-s 898]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_match_score import match_onsets, phone_onsets  # noqa: E402

EGO_MARGIN_MPS = 3.0   # TtcGate.EGO_MARGIN_MPS
EGO_MIN_MPS = 3.0      # TtcGate.EGO_MIN_MPS
VALID_TOL_S = 0.5


def _f(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def closing_above_ego(range_m, ttc_s, ego, margin=EGO_MARGIN_MPS, min_ego=EGO_MIN_MPS) -> bool:
    if range_m is None or ttc_s is None or ego is None or ego < min_ego or ttc_s <= 0:
        return False
    return range_m / ttc_s > ego + margin


def gps_speed_fn(path: Path):
    """GpsCsvSpeed.at: nearest sample within 1500 ms (video_ms, speed_mps); None outside."""
    import bisect
    rows = sorted((float(r["video_ms"]), float(r["speed_mps"])) for r in csv.DictReader(open(path, newline="")))
    xs = [r[0] for r in rows]

    def at(ms: float):
        i = bisect.bisect_left(xs, ms)
        best = min((j for j in (i - 1, i) if 0 <= j < len(xs)), key=lambda j: abs(xs[j] - ms), default=None)
        return None if best is None or abs(xs[best] - ms) > 1500 else rows[best][1]
    return at


def load(run: Path, gps=None):
    frames = []  # (frame_id, video_ms, speed)
    with open(run / "metrics.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            ms = float(r["video_ms"])
            frames.append((int(r["frame_id"]), ms, gps(ms) if gps else _f(r["speed_mps"])))
    lead = {}
    with open(run / "tracks.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("is_lead") == "1":
                lead[int(r["frame_id"])] = (int(float(r["level"] or 0)), _f(r["ttc_s"]), _f(r["range_m"]), int(r["track_id"]))
    return frames, lead


def replay(frames, lead, lo_ms, hi_ms, c1: bool, margin=EGO_MARGIN_MPS, min_ego=EGO_MIN_MPS):
    out, prev, dropped = [], 0, 0
    for fid, ms, v in frames:
        lv, ttc, rng, tid = lead.get(fid, (0, None, None, -1))
        if c1 and lv >= 1 and closing_above_ego(rng, ttc, v, margin, min_ego):
            lv = 0
            dropped += 1
        if lv >= 1 and prev == 0 and lo_ms <= ms < hi_ms:
            out.append({"t_s": ms / 1000.0, "track": tid, "range_m": rng, "ttc_s": ttc, "ego_mps": v,
                        "closing_mps": None if not ttc or not rng else rng / ttc})
        prev = 1 if lv >= 1 else 0
    return out, dropped


def label(t: float, labels: dict) -> str:
    for k in ("real", "false", "doubtful"):
        for t0, t1 in labels.get(k, []):
            if t0 <= t <= t1:
                return k
    return "unlabelled"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lo-s", type=float, default=316.0)
    ap.add_argument("--hi-s", type=float, default=898.0)
    ap.add_argument("--gps-csv", type=Path, help="ego speed from this GPS CSV (video_ms, speed_mps) instead of metrics.csv speed_mps")
    a = ap.parse_args(argv)
    labels = json.loads(a.labels.read_text(encoding="utf-8"))
    frames, lead = load(a.run, gps_speed_fn(a.gps_csv) if a.gps_csv else None)
    lo, hi = a.lo_s * 1000, a.hi_s * 1000
    base, _ = replay(frames, lead, lo, hi, False)
    c1, dropped = replay(frames, lead, lo, hi, True)
    ev = phone_onsets(a.run, lo, hi)
    bt = [o["t_s"] for o in base]
    valid = len(ev) == len(bt) and match_onsets(bt, ev, VALID_TOL_S) == len(ev)
    res = {"run": str(a.run), "gps_csv": str(a.gps_csv) if a.gps_csv else None, "window_s": [a.lo_s, a.hi_s], "events_onsets": ev, "valid": valid, "frames_dropped_c1": dropped}
    for name, ons in (("base", base), ("c1", c1)):
        for o in ons:
            o["label"] = label(o["t_s"], labels)
        res[name] = {"onsets": ons, "false": sum(o["label"] == "false" for o in ons), "real": sum(o["label"] == "real" for o in ons),
                     "unlabelled": sum(o["label"] == "unlabelled" for o in ons), "doubtful": sum(o["label"] == "doubtful" for o in ons)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"valid": valid, "events": len(ev), "base": {k: res["base"][k] for k in ("false", "real", "unlabelled")},
                      "c1": {k: res["c1"][k] for k in ("false", "real", "unlabelled")}, "dropped_frames": dropped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
