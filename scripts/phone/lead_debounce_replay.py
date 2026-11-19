"""Offline replay of the S1 lead debounce (app_fps_protocol_v1 amendment 4c) on a phone run: how much it lowers the lead switches per minute
(B2) and how late it makes the warnings.

Per frame of metrics.csv the selector's choice is the tracks.csv row with is_lead == 1 (its track_id and ttc_s); the present ids are the
track_ids of that frame's rows. A Python mirror of LeadDebounce.kt (LeadDebounceMirror) turns that sequence into the debounced lead. The
mirror runs over the whole run (its state warms up before the window); only frames inside minutes --from-min .. --to-min (default 5 .. 20)
are scored.

Rule (LeadDebounce.kt): a new lead replaces the current one when it was the selector's choice on >= 5 consecutive frames, or the current
lead track was absent for >= 3 frames, or the candidate's ttc_s < 2.0 s (immediate). With no current lead the candidate is taken at once;
a null candidate never replaces a present lead.

Metrics:
  B2 lead switches per minute, before (the selector's is_lead sequence) and after (the debounced lead): changes of the lead track_id
     between consecutive frames that have a lead (frames without a lead skipped); same definition as box_flicker.py, minutes = span of the
     scored frames.
  warn_delay for every warning event of events.csv inside the window: the time from the event to the first frame at which the debounced lead
     equals the selector's lead track of the event frame (0 = already). Warning events: the header of events.csv is t_ns,kind,detail; the
     warning level of a row is its "level" column when the file has one, else, for kind == "state" rows, the SafeGapRule state of detail
     (UNKNOWN / SAFE 0, UNCERTAIN 1 = MODERATE, TOO_CLOSE 2 = SEVERE); a warning is a row with level >= --min-level (default 1 = MODERATE).
     An event whose frame has no selector lead cannot be attributed (counted, not scored). An event whose lead the debounced lead does not
     reach within --horizon-s (default 2 s) is a lost event.
  gates.offline (amendment_4c.gates.offline): B2 reduced >= 50 % relative, no warning event lost, p95 warn_delay <= 200 ms.

  python scripts/phone/lead_debounce_replay.py --run E:/adastest_data/runs/P/F15_r1 --out D:/FA26AI71_d4/out/lane_a4/lead_debounce_f15_r1.json

Output: JSON (indent 1) with a "params" block; stdout gets one JSON summary line. numpy + the standard library only.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box_flicker as bf  # noqa: E402  (read_frames: the frame list and time basis of B2)

# LeadDebounce.kt constants (amendment_4c.candidate.S1)
CONFIRM_FRAMES = 5
LOST_FRAMES = 3
BYPASS_TTC_S = 2.0

FROM_MIN, TO_MIN = bf.FROM_MIN, bf.TO_MIN
HORIZON_S = 2.0               # a warning whose lead the debounced lead has not reached by then is lost
MIN_LEVEL = 1                 # MODERATE
# amendment_4c.gates.offline
B2_REDUCTION_MIN = 0.50
P95_DELAY_MAX_MS = 200.0
LEVEL_NAMES = {"UNKNOWN": 0, "NONE": 0, "SAFE": 0, "UNCERTAIN": 1, "MODERATE": 1, "TOO_CLOSE": 2, "SEVERE": 2, "CRITICAL": 3}


# ---------------------------------------------------------------- mirror of LeadDebounce.kt


class LeadDebounceMirror:
    """LeadDebounce.kt: update(candidate_track_id, candidate_ttc_s, present_track_ids) -> lead track id of this frame (or None)."""

    def __init__(self, confirm_frames: int = CONFIRM_FRAMES, lost_frames: int = LOST_FRAMES, bypass_ttc_s: float = BYPASS_TTC_S):
        if confirm_frames < 1 or lost_frames < 1:
            raise ValueError("confirm_frames and lost_frames must be >= 1")
        self.confirm_frames, self.lost_frames, self.bypass_ttc_s = confirm_frames, lost_frames, bypass_ttc_s
        self.reset()

    def reset(self) -> None:
        self.current = None
        self.pending_id = None
        self.pending_count = 0
        self.missing = 0

    def _clear_pending(self) -> None:
        self.pending_id = None
        self.pending_count = 0

    def _switch(self, tid):
        self.current = tid
        self.missing = 0
        self._clear_pending()
        return tid

    def update(self, cand, cand_ttc_s, present):
        cur = self.current
        if cur is None:
            return self._switch(cand)
        self.missing = 0 if cur in present else self.missing + 1
        if self.missing >= self.lost_frames:
            return self._switch(cand)
        if cand is None or cand == cur:
            self._clear_pending()
            return cur
        if cand_ttc_s is not None and not math.isnan(cand_ttc_s) and cand_ttc_s < self.bypass_ttc_s:
            return self._switch(cand)
        if cand == self.pending_id:
            self.pending_count += 1
        else:
            self.pending_id, self.pending_count = cand, 1
        return self._switch(cand) if self.pending_count >= self.confirm_frames else cur


def debounce_sequence(cands, ttcs, presents, **params) -> list:
    """The debounced lead of every frame: cands[i] = selector track id or None, ttcs[i] = its ttc_s or None, presents[i] = set of ids."""
    d = LeadDebounceMirror(**params)
    return [d.update(c, t, p) for c, t, p in zip(cands, ttcs, presents)]


# ---------------------------------------------------------------- run files


def read_tracks(tracks_csv: Path, present: str = "all") -> dict[int, dict]:
    """tracks.csv by frame_id: {"lead": track_id or None, "ttc": its ttc_s or None, "present": set(track_id)}.
    present = "all": every row of the frame (what AdasPipeline passes: tracker output incl. predicted boxes); "detected": predicted == 0 rows."""
    by_frame: dict[int, dict] = {}
    with open(tracks_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = {"frame_id", "track_id", "ttc_s", "is_lead"} - set(rd.fieldnames or [])
        if missing:
            raise SystemExit(f"{tracks_csv} has no column {sorted(missing)}: {rd.fieldnames}")
        for r in rd:
            d = by_frame.setdefault(int(float(r["frame_id"])), {"lead": None, "ttc": None, "level": 0, "present": set()})
            tid = int(float(r["track_id"]))
            if present == "all" or int(float(r.get("predicted") or 0)) == 0:
                d["present"].add(tid)
            if int(float(r["is_lead"] or 0)) == 1 and d["lead"] is None:
                d["lead"] = tid
                d["ttc"] = float(r["ttc_s"]) if (r["ttc_s"] or "").strip() else None
                d["level"] = int(float(r.get("level") or 0))
    return by_frame


def track_warnings(frames, frame_tns, tracks, min_level: int = MIN_LEVEL) -> list[dict]:
    """Warnings from tracks.csv (F15 runs log no warning rows in events.csv; the warning level is the "level" column of the lead row):
    one warning per rising edge of the selector lead level to >= min_level, at the t_ns of that frame."""
    out, prev = [], 0
    for f, tns in zip(frames, frame_tns):
        lv = tracks.get(f["frame_id"], {}).get("level", 0)
        if lv >= min_level and prev < min_level:
            out.append({"t_ns": tns, "level": lv, "kind": "tracks_lead_level", "detail": str(lv)})
        prev = lv
    return out


def read_frame_times(metrics_csv: Path) -> dict[int, int]:
    """metrics.csv: frame_id -> t_ns (events.csv rows carry the t_ns of their frame)."""
    with open(metrics_csv, newline="", encoding="utf-8") as f:
        return {int(float(r["frame_id"])): int(float(r["t_ns"])) for r in csv.DictReader(f)}


def event_level(row: dict) -> int | None:
    """Warning level of an events.csv row: its "level" column when the file has one (number or name), else the SafeGapRule state of a
    kind == "state" row; None for other rows (lane_state, lane_event, ...)."""
    if "level" in row:
        raw = (row.get("level") or "").strip()
    elif row.get("kind") == "state":
        raw = (row.get("detail") or "").strip()
    else:
        return None
    if not raw:
        return None
    if raw.upper() in LEVEL_NAMES:
        return LEVEL_NAMES[raw.upper()]
    try:
        return int(float(raw))
    except ValueError:
        return None


def read_warnings(events_csv: Path, min_level: int = MIN_LEVEL) -> list[dict]:
    """Warning rows of events.csv as [{"t_ns", "level", "kind", "detail"}] in file order."""
    out = []
    with open(events_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "t_ns" not in (rd.fieldnames or []):
            raise SystemExit(f"{events_csv} has no column t_ns: {rd.fieldnames}")
        for r in rd:
            lv = event_level(r)
            if lv is not None and lv >= min_level:
                out.append({"t_ns": int(float(r["t_ns"])), "level": lv, "kind": r.get("kind", ""), "detail": r.get("detail", "")})
    return out


# ---------------------------------------------------------------- scoring


def lead_switches(lead: list, t_s: list) -> dict:
    """B2 of box_flicker.py: changes of the lead track_id between consecutive frames that have a lead (None frames skipped),
    per minute of the span of the frames given."""
    switches, last = 0, None
    for tid in lead:
        if tid is None:
            continue
        if last is not None and tid != last:
            switches += 1
        last = tid
    span_s = float(t_s[-1] - t_s[0]) if len(t_s) >= 2 else 0.0
    minutes = span_s / 60.0
    return {"frames": len(t_s), "span_s": span_s, "minutes": minutes, "lead_switches": switches,
            "lead_switches_per_min": switches / minutes if minutes > 0 else None}


def warn_delays(t_s, selector, debounced, event_frames, horizon_s: float = HORIZON_S) -> list[dict]:
    """Per warning event (frame index i): the delay in ms until debounced[j] == selector[i], j >= i, within horizon_s (0 = already).
    Returns [{"frame_index", "lead_track", "delay_ms"}]; delay_ms None = lost; lead_track None = no selector lead (not scored)."""
    out = []
    for i in event_frames:
        tid = selector[i]
        if tid is None:
            out.append({"frame_index": i, "lead_track": None, "delay_ms": None})
            continue
        delay = None
        for j in range(i, len(t_s)):
            dt = t_s[j] - t_s[i]
            if dt > horizon_s:
                break
            if debounced[j] == tid:
                delay = dt * 1000.0
                break
        out.append({"frame_index": i, "lead_track": tid, "delay_ms": delay})
    return out


def gates_offline(b2_before, b2_after, delays_ms: list[float], lost: int) -> dict:
    """amendment_4c.gates.offline: B2 reduced >= 50 % relative, no warning event lost, p95 warn_delay <= 200 ms."""
    red = None
    if b2_before is not None and b2_after is not None and b2_before > 0:
        red = 1.0 - b2_after / b2_before
    p95 = float(np.percentile(delays_ms, 95)) if delays_ms else None
    parts = {"b2_reduction_rel": red, "b2_reduced_ge_50pct": None if red is None else bool(red >= B2_REDUCTION_MIN),
             "warning_events_lost": lost, "no_warning_event_lost": bool(lost == 0),
             "p95_warn_delay_ms": p95, "p95_le_200ms": None if p95 is None else bool(p95 <= P95_DELAY_MAX_MS)}
    checks = [parts["b2_reduced_ge_50pct"], parts["no_warning_event_lost"], parts["p95_le_200ms"]]
    parts["pass"] = None if any(c is None for c in checks) else all(checks)
    return parts


def analyze(frames, frame_tns, tracks, warnings, from_min: float = FROM_MIN, to_min: float = TO_MIN,
            horizon_s: float = HORIZON_S, **params) -> dict:
    """Replay on the frame list [{"frame_id", "t_s"}] (time order), frame_tns[i] = t_ns of frame i, tracks = read_tracks(), warnings =
    read_warnings(). Returns before / after B2, warn_delay and the offline gate for the frames with from_min <= minute <= to_min."""
    t = [f["t_s"] for f in frames]
    empty = {"lead": None, "ttc": None, "present": set()}
    rows = [tracks.get(f["frame_id"], empty) for f in frames]
    selector = [r["lead"] for r in rows]
    debounced = debounce_sequence(selector, [r["ttc"] for r in rows], [r["present"] for r in rows], **params)
    lo, hi = bisect.bisect_left(t, from_min * 60.0), bisect.bisect_right(t, to_min * 60.0)
    before = lead_switches(selector[lo:hi], t[lo:hi])
    after = lead_switches(debounced[lo:hi], t[lo:hi])
    event_frames, unmatched = [], 0
    for w in warnings:
        i = bisect.bisect_left(frame_tns, w["t_ns"])
        if i >= len(frames) or frame_tns[i] - w["t_ns"] > 1_000_000_000:
            unmatched += 1
            continue
        if lo <= i < hi:
            event_frames.append(i)
    res = warn_delays(t, selector, debounced, event_frames, horizon_s)
    scored = [r for r in res if r["lead_track"] is not None]
    delays = [r["delay_ms"] for r in scored if r["delay_ms"] is not None]
    lost = [r for r in scored if r["delay_ms"] is None]
    events = [{"frame_id": frames[r["frame_index"]]["frame_id"], "t_s": t[r["frame_index"]], "lead_track": r["lead_track"],
               "delay_ms": r["delay_ms"]} for r in res]
    wd = {"warning_events_in_window": len(res), "warning_events_without_selector_lead": len(res) - len(scored),
          "warning_events_outside_frames": unmatched, "warning_events_scored": len(scored), "delays_ms": delays,
          "p95_ms": float(np.percentile(delays, 95)) if delays else None, "max_ms": float(max(delays)) if delays else None,
          "delayed_events": sum(1 for d in delays if d > 0), "lost_events": len(lost), "events": events}
    b = before["lead_switches_per_min"]
    a = after["lead_switches_per_min"]
    return {"b2": {"before": before, "after": after, "reduction_rel": (1.0 - a / b) if b else None},
            "warn_delay": wd, "gates": {"offline": gates_offline(b, a, delays, len(lost))},
            "frames_total": len(frames), "frames_in_window": hi - lo,
            "debounced_switches_all_run": lead_switches(debounced, t)["lead_switches"],
            "selector_switches_all_run": lead_switches(selector, t)["lead_switches"]}


# ---------------------------------------------------------------- cli


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="phone run dir (tracks.csv, metrics.csv, events.csv)")
    ap.add_argument("--out", required=True, help="output json")
    ap.add_argument("--from-min", type=float, default=FROM_MIN)
    ap.add_argument("--to-min", type=float, default=TO_MIN)
    ap.add_argument("--confirm-frames", type=int, default=CONFIRM_FRAMES)
    ap.add_argument("--lost-frames", type=int, default=LOST_FRAMES)
    ap.add_argument("--bypass-ttc-s", type=float, default=BYPASS_TTC_S)
    ap.add_argument("--min-level", type=int, default=MIN_LEVEL, help="warning = events.csv level >= this (1 = MODERATE)")
    ap.add_argument("--warn-source", choices=("events", "tracks"), default="events",
                    help="warnings from events.csv rows (spec default) or rising edges of the lead row level in tracks.csv")
    ap.add_argument("--horizon-s", type=float, default=HORIZON_S, help="a warning lead not reached within this is a lost event")
    ap.add_argument("--present", choices=("all", "detected"), default="all",
                    help="present ids of a frame: all tracks.csv rows (as AdasPipeline passes them) or only predicted == 0 rows")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    run = Path(a.run)
    paths = {k: run / f"{k}.csv" for k in ("tracks", "metrics", "events")}
    for p in paths.values():
        if not p.exists():
            raise SystemExit(f"missing {p}")
    frames, basis = bf.read_frames(paths["metrics"])
    tns = read_frame_times(paths["metrics"])
    frame_tns = [tns[f["frame_id"]] for f in frames]
    tracks = read_tracks(paths["tracks"], a.present)
    warnings = (read_warnings(paths["events"], a.min_level) if a.warn_source == "events"
                else track_warnings(frames, frame_tns, tracks, a.min_level))
    res = analyze(frames, frame_tns, tracks, warnings, a.from_min, a.to_min, a.horizon_s,
                  confirm_frames=a.confirm_frames, lost_frames=a.lost_frames, bypass_ttc_s=a.bypass_ttc_s)
    params = {"run": a.run, "window_min": [a.from_min, a.to_min], "time_basis": basis, "present": a.present,
              "lead_debounce": {"confirm_frames": a.confirm_frames, "lost_frames": a.lost_frames, "bypass_ttc_s": a.bypass_ttc_s},
              "warning_min_level": a.min_level, "warn_source": a.warn_source, "warning_rows": len(warnings), "horizon_s": a.horizon_s,
              "gate_offline": {"b2_reduction_min": B2_REDUCTION_MIN, "p95_warn_delay_max_ms": P95_DELAY_MAX_MS, "no_warning_event_lost": True},
              "protocol": "docs/reports/app/app_fps_protocol_v1.json amendment_4c"}
    _write_json(Path(a.out), {"params": params, **res})
    g = res["gates"]["offline"]
    print(json.dumps({"cmd": "lead_debounce_replay", "b2_before": res["b2"]["before"]["lead_switches_per_min"],
                      "b2_after": res["b2"]["after"]["lead_switches_per_min"], "b2_reduction_rel": g["b2_reduction_rel"],
                      "warn_events": res["warn_delay"]["warning_events_scored"], "p95_ms": g["p95_warn_delay_ms"],
                      "max_ms": res["warn_delay"]["max_ms"], "lost": g["warning_events_lost"], "gate_pass": g["pass"], "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
