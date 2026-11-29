"""Box flicker of a phone run (app_fps_protocol_v1 amendment 4, B1 / B2): how often tracks break, how far boxes jump from frame to frame,
and how often the lead switches, from the run's tracks.csv and the frame list of metrics.csv. With --smooth the same numbers are computed
for the boxes the HUD would draw with box_smooth=on (a Python mirror of BoxSmoother.kt, below), so a candidate is scored offline before a
phone run. Only the HUD boxes change: tracks.csv rows, warnings, TTC and the lead are the run's own, so B2 is the same for both.

Metrics (frames inside minutes --from-min .. --to-min of the run, default 5 .. 20; time = metrics.csv video_ms, else t_ns from the first frame):
  B1 track breaks per minute  = (gaps + short tracks) / minutes. A gap = a track_id absent on >= 1 frame and then back; a short track =
      a track_id whose first to last frame is < 1 s (a track that is cut by the window edge is not counted as short).
  B1 jitter  p90 of the frame-to-frame box-centre jump (px) of a track present on two consecutive frames, both rows real (predicted = 0;
      with --smooth: drawn from a detector row, not a held box); jump_p90_px_all_rows also counts predicted / held rows.
  B2 lead switches per minute = changes of the is_lead track_id between consecutive frames that have a lead (frames without a lead skipped).
  --smooth adds "smooth" (same metrics on the smoothed boxes, a track missing for <= 3 frames stays drawn from its last smoothed box)
  and "b1_gate": breaks and lead switches per minute not worse than raw, jitter improved by >= 30 % (the registered B1 offline gate).

  python scripts/phone/box_flicker.py --run E:/adastest_data/runs/P/F15_r1 --out D:/FA26AI71_d4/out/lane_a4/box_flicker_f15_r1.json
  python scripts/phone/box_flicker.py --run E:/adastest_data/runs/P/F15_r1 --smooth --out D:/FA26AI71_d4/out/lane_a4/box_flicker_f15_r1_smooth.json

Output: JSON (indent 1) with a "params" block; stdout gets one JSON summary line. numpy + the standard library only.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# BoxSmoother.kt constants (Casiez et al., CHI 2012, doi:10.1145/2207676.2208639; Bewley et al., ICIP 2016, doi:10.1109/ICIP.2016.7533003)
MIN_CUTOFF_HZ = 1.0
BETA = 0.007
D_CUTOFF_HZ = 1.0
MAX_MISSED_FRAMES = 3
MISSED_ALPHA = 0.5

FROM_MIN, TO_MIN = 5.0, 20.0
SHORT_TRACK_S = 1.0
JITTER_GAIN_MIN = 0.30        # registered B1 offline gate: jitter improves by >= 30 % relative


# ---------------------------------------------------------------- mirror of BoxSmoother.kt


class OneEuroFilterMirror:
    """OneEuroFilter in BoxSmoother.kt: low-pass with cutoff = min_cutoff + beta x |low-passed speed|; a call whose time is not after the
    previous accepted one returns the previous output unchanged."""

    def __init__(self, min_cutoff: float = MIN_CUTOFF_HZ, beta: float = BETA, d_cutoff: float = D_CUTOFF_HZ):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.started = False
        self.prev_raw = self.prev_t = self.x_hat = self.dx_hat = 0.0
        self.last_cutoff = min_cutoff

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, t_s: float) -> float:
        if not self.started:
            self.started = True
            self.prev_raw, self.prev_t, self.x_hat, self.dx_hat = x, t_s, x, 0.0
            self.last_cutoff = self.min_cutoff
            return self.x_hat
        dt = t_s - self.prev_t
        if dt <= 0.0:
            return self.x_hat
        dx = (x - self.prev_raw) / dt
        self.dx_hat += self._alpha(self.d_cutoff, dt) * (dx - self.dx_hat)
        cutoff = self.min_cutoff + self.beta * abs(self.dx_hat)
        self.x_hat += self._alpha(cutoff, dt) * (x - self.x_hat)
        self.last_cutoff = cutoff
        self.prev_raw, self.prev_t = x, t_s
        return self.x_hat


@dataclass
class Shown:
    """A box BoxSmootherMirror.update returns: centre / size, alpha 1 (tracker box) or MISSED_ALPHA (kept), frames missed so far."""
    tid: int
    cx: float
    cy: float
    w: float
    h: float
    alpha: float = 1.0
    missed: int = 0


class _State:
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float):
        self.f = [OneEuroFilterMirror(min_cutoff, beta, d_cutoff) for _ in range(4)]    # cx, cy, w, h
        self.last = (0.0, 0.0, 0.0, 0.0)
        self.missed = 0


class BoxSmootherMirror:
    """BoxSmoother.kt: per track_id a 1 Euro filter on the box centre x, y, width and height (time = frame timestamps, seconds); a track
    missing from a frame is drawn from its last smoothed box for up to MAX_MISSED_FRAMES frames (alpha MISSED_ALPHA), then dropped.
    update(boxes, t_s): boxes = [(track_id, cx, cy, w, h)]; returns the boxes of this frame in input order, then the kept ones."""

    def __init__(self, min_cutoff: float = MIN_CUTOFF_HZ, beta: float = BETA, d_cutoff: float = D_CUTOFF_HZ):
        self.params = (min_cutoff, beta, d_cutoff)
        self.states: dict[int, _State] = {}

    def reset(self) -> None:
        self.states = {}

    def update(self, boxes, t_s: float) -> list[Shown]:
        out: list[Shown] = []
        seen = set()
        for tid, cx, cy, w, h in boxes:
            seen.add(tid)
            st = self.states.get(tid)
            if st is None:
                st = self.states[tid] = _State(*self.params)
            vals = tuple(f.filter(v, t_s) for f, v in zip(st.f, (cx, cy, w, h)))
            st.last = vals
            st.missed = 0
            out.append(Shown(tid, *vals))
        for tid in list(self.states):
            if tid in seen:
                continue
            st = self.states[tid]
            st.missed += 1
            if st.missed > MAX_MISSED_FRAMES:
                del self.states[tid]
            else:
                out.append(Shown(tid, *st.last, alpha=MISSED_ALPHA, missed=st.missed))
        return out


# ---------------------------------------------------------------- run files


def read_frames(metrics_csv: Path) -> tuple[list[dict], str]:
    """Frames of metrics.csv (one row per processed frame) as [{"frame_id", "t_s"}] in time order, and the time basis: "video_ms" when
    every row has one (absolute clip time), else "t_ns" (seconds from the first frame)."""
    rows = []
    with open(metrics_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = {"t_ns", "frame_id"} - set(rd.fieldnames or [])
        if missing:
            raise SystemExit(f"{metrics_csv} has no column {sorted(missing)}: {rd.fieldnames}")
        for r in rd:
            vm = (r.get("video_ms") or "").strip()
            rows.append((int(float(r["frame_id"])), int(float(r["t_ns"])), float(vm) if vm else None))
    basis = "video_ms" if rows and all(v is not None for _, _, v in rows) else "t_ns"
    t0 = min((t for _, t, _ in rows), default=0)
    frames = [{"frame_id": fid, "t_s": (v / 1000.0 if basis == "video_ms" else (tn - t0) / 1e9)} for fid, tn, v in rows]
    frames.sort(key=lambda d: (d["t_s"], d["frame_id"]))
    return frames, basis


def read_tracks(tracks_csv: Path) -> dict[int, list[dict]]:
    """tracks.csv rows by frame_id: {"tid", "cx", "cy", "w", "h", "predicted", "lead"}."""
    by_frame: dict[int, list[dict]] = {}
    with open(tracks_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = {"frame_id", "track_id", "x1", "y1", "x2", "y2", "is_lead"} - set(rd.fieldnames or [])
        if missing:
            raise SystemExit(f"{tracks_csv} has no column {sorted(missing)}: {rd.fieldnames}")
        for r in rd:
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            by_frame.setdefault(int(float(r["frame_id"])), []).append({
                "tid": int(float(r["track_id"])), "cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0, "w": x2 - x1, "h": y2 - y1,
                "predicted": int(float(r.get("predicted") or 0)), "lead": int(float(r["is_lead"] or 0)),
            })
    return by_frame


# ---------------------------------------------------------------- scoring


def drawn_raw(frames, tracks) -> list[dict]:
    """Per frame {track_id: (cx, cy, real)}: the tracker boxes as logged; real = not a predicted box."""
    return [{r["tid"]: (r["cx"], r["cy"], r["predicted"] == 0) for r in tracks.get(f["frame_id"], [])} for f in frames]


def drawn_smoothed(frames, tracks, smoother: BoxSmootherMirror | None = None) -> list[dict]:
    """Per frame {track_id: (cx, cy, real)} of the HUD boxes with box_smooth=on: every frame goes through the smoother (also frames
    without tracks, so misses are counted); real = smoothed from a detector row (not predicted, not a kept box)."""
    sm = smoother or BoxSmootherMirror()
    out = []
    for f in frames:
        rows = tracks.get(f["frame_id"], [])
        pred = {r["tid"]: r["predicted"] for r in rows}
        shown = sm.update([(r["tid"], r["cx"], r["cy"], r["w"], r["h"]) for r in rows], f["t_s"])
        out.append({s.tid: (s.cx, s.cy, s.missed == 0 and pred.get(s.tid, 1) == 0) for s in shown})
    return out


def lead_per_frame(frames, tracks) -> list[int | None]:
    out = []
    for f in frames:
        out.append(next((r["tid"] for r in tracks.get(f["frame_id"], []) if r["lead"]), None))
    return out


def _p90(v) -> float | None:
    return float(np.percentile(v, 90)) if len(v) else None


def score_window(t_s, drawn, lead, short_s: float = SHORT_TRACK_S) -> dict:
    """B1 / B2 of the frames given (already cut to the window): t_s[i] = time of frame i, drawn[i] = {track_id: (cx, cy, real)},
    lead[i] = lead track_id or None."""
    n = len(t_s)
    span_s = float(t_s[-1] - t_s[0]) if n >= 2 else 0.0
    minutes = span_s / 60.0
    presence: dict[int, list[int]] = {}
    for i, d in enumerate(drawn):
        for tid in d:
            presence.setdefault(tid, []).append(i)
    gaps = short = 0
    for idx in presence.values():
        gaps += sum(1 for a, b in zip(idx, idx[1:]) if b - a > 1)
        # a track cut by the window edge has an unknown length: only tracks that start and end inside the window can be "short"
        if t_s[idx[-1]] - t_s[idx[0]] < short_s and idx[0] > 0 and idx[-1] < n - 1:
            short += 1
    real_j: list[float] = []
    all_j: list[float] = []
    for i in range(1, n):
        prev = drawn[i - 1]
        for tid, (cx, cy, real) in drawn[i].items():
            p = prev.get(tid)
            if p is None:
                continue
            j = math.hypot(cx - p[0], cy - p[1])
            all_j.append(j)
            if real and p[2]:
                real_j.append(j)
    switches = 0
    last = None
    for tid in lead:
        if tid is None:
            continue
        if last is not None and tid != last:
            switches += 1
        last = tid

    def per_min(v):
        return v / minutes if minutes > 0 else None

    return {"frames": n, "span_s": span_s, "minutes": minutes, "tracks": len(presence),
            "track_gaps": gaps, "track_short": short, "track_breaks": gaps + short, "breaks_per_min": per_min(gaps + short),
            "jump_p90_px": _p90(real_j), "jump_pairs": len(real_j), "jump_p90_px_all_rows": _p90(all_j), "jump_pairs_all_rows": len(all_j),
            "lead_switches": switches, "lead_switches_per_min": per_min(switches)}


def b1_gate(raw: dict, smooth: dict) -> dict:
    """Registered B1 offline gate: breaks per minute and lead switches per minute not worse, jitter (p90 jump) improved by >= 30 %."""
    def not_worse(k):
        a, b = smooth[k], raw[k]
        return None if a is None or b is None else bool(a <= b)

    gain = None
    if raw["jump_p90_px"] is not None and smooth["jump_p90_px"] is not None and raw["jump_p90_px"] > 0:
        gain = 1.0 - smooth["jump_p90_px"] / raw["jump_p90_px"]
    parts = {"breaks_not_worse": not_worse("breaks_per_min"), "lead_switches_not_worse": not_worse("lead_switches_per_min"),
             "jitter_gain": gain, "jitter_gain_ge_30pct": None if gain is None else bool(gain >= JITTER_GAIN_MIN)}
    checks = [parts["breaks_not_worse"], parts["lead_switches_not_worse"], parts["jitter_gain_ge_30pct"]]
    parts["pass"] = None if any(c is None for c in checks) else all(checks)
    return parts


def analyze(frames, tracks, from_min: float = FROM_MIN, to_min: float = TO_MIN, smooth: bool = False,
            short_s: float = SHORT_TRACK_S) -> dict:
    """{"raw": metrics} and, with smooth, {"smooth": metrics, "b1_gate": ...} for the frames with from_min <= minute <= to_min."""
    t = [f["t_s"] for f in frames]
    lo, hi = bisect.bisect_left(t, from_min * 60.0), bisect.bisect_right(t, to_min * 60.0)
    lead = lead_per_frame(frames, tracks)[lo:hi]
    res = {"raw": score_window(t[lo:hi], drawn_raw(frames, tracks)[lo:hi], lead, short_s)}
    if smooth:
        # the smoother sees every frame of the run (filters warm up before the window); only the window is scored
        res["smooth"] = score_window(t[lo:hi], drawn_smoothed(frames, tracks)[lo:hi], lead, short_s)
        res["b1_gate"] = b1_gate(res["raw"], res["smooth"])
    return res


# ---------------------------------------------------------------- cli


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=None, help="phone run dir (tracks.csv, metrics.csv)")
    ap.add_argument("--tracks", default=None, help="tracks.csv (default <run>/tracks.csv)")
    ap.add_argument("--metrics", default=None, help="metrics.csv with the frame list (default <run>/metrics.csv)")
    ap.add_argument("--smooth", action="store_true", help="also score the boxes of box_smooth=on (BoxSmoother mirror) and the B1 gate")
    ap.add_argument("--from-min", type=float, default=FROM_MIN)
    ap.add_argument("--to-min", type=float, default=TO_MIN)
    ap.add_argument("--short-track-s", type=float, default=SHORT_TRACK_S, help="a track shorter than this is a break (default 1 s)")
    ap.add_argument("--out", required=True, help="output json")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if not a.run and not (a.tracks and a.metrics):
        raise SystemExit("give --run, or both --tracks and --metrics")
    tracks_p = Path(a.tracks) if a.tracks else Path(a.run) / "tracks.csv"
    metrics_p = Path(a.metrics) if a.metrics else Path(a.run) / "metrics.csv"
    for p in (tracks_p, metrics_p):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    frames, basis = read_frames(metrics_p)
    tracks = read_tracks(tracks_p)
    ids = {f["frame_id"] for f in frames}
    res = analyze(frames, tracks, a.from_min, a.to_min, a.smooth, a.short_track_s)
    params = {"run": a.run, "tracks": str(tracks_p), "metrics": str(metrics_p), "window_min": [a.from_min, a.to_min],
              "smooth": bool(a.smooth), "time_basis": basis, "frames_total": len(frames),
              "track_rows": sum(len(v) for v in tracks.values()), "track_rows_without_frame": sum(len(v) for k, v in tracks.items() if k not in ids),
              "short_track_s": a.short_track_s,
              "box_smoother": {"min_cutoff_hz": MIN_CUTOFF_HZ, "beta": BETA, "d_cutoff_hz": D_CUTOFF_HZ,
                               "max_missed_frames": MAX_MISSED_FRAMES, "missed_alpha": MISSED_ALPHA},
              "jitter_gain_min": JITTER_GAIN_MIN}
    _write_json(Path(a.out), {"params": params, **res})
    keys = ("breaks_per_min", "jump_p90_px", "lead_switches_per_min")
    summary = {"cmd": "box_flicker", "raw": {k: res["raw"][k] for k in keys}, "out": str(a.out)}
    if a.smooth:
        summary["smooth"] = {k: res["smooth"][k] for k in keys}
        summary["b1_gate_pass"] = res["b1_gate"]["pass"]
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
