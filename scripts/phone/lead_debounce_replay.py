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

Warning rows of events.csv (amendment 5, EV): when the file has rows with kind == "warning" (detail "level=<n>;track=<id>;ttc=<s>;range=<m>",
one per rising edge of the lead's warning level; kind == "warning_end" rows are the falls) those rows, with level >= --min-level, are the
warnings and the "state" rows are not read; without them the state rows are used as before (--warn-source events).

--ttc-gate (amendment 5, S1c) mirrors the app's ttc_gate=on on the real rows of tracks.csv (a row is real when range_m is present and
predicted == 0; a track's history is dropped when the track is absent from a frame, cap 120 samples, as AdasPipeline.trackRangeHist):
  - the per-track TTC is recomputed with TtcEstimatorMirror (TtcEstimator.kt, same window rule);
  - TtcGate: the TTC of a track is None unless its history spans >= 1.0 s and its last range <= 60 m;
  - the debounce candidate's TTC (safety bypass) is the gated TTC of the selector lead; the debounced lead's TTC is None when it is not the
    selector lead of one of the last 3 frames (LeadHold's lead, current frame included), else the gated TTC of its track;
  - warnings of the replay = rising edges of (gated TTC <= 2.7 s) of the debounced lead; FW = those onsets whose lead range is > 60 m.
  The result gets a "ttc_gate" block with the gated and the ungated (same recomputed TTC, no gate) onsets and FW; B2 and warn_delay then use
  the debounced lead of the gated replay.

--ttc-gate-mode on|on40 (amendment_5c, S1d; default on = S1c as above) mirrors ttc_gate=on40 of the app: TtcGate with MAX_RANGE_M_S1D = 40 m and,
after the TtcEstimator mirror, a per-track TTC is None when last range / ttc > MAX_CLOSING_MPS = 25 m/s (TtcGate.limitClosing; a TTC of 0 s at a
range above 0 m is dropped). The ungated replay is unchanged. on40 implies --ttc-gate. The "ttc_gate" block then also has, for the gated and
the ungated replay, the onsets on targets > 40 m (every onset has "gt_40m"; FW stays the onsets > 60 m).
--false-labels <json> ({"false": [{"t_s": 612.3, "track": 1352}, ...]}, t_s on the time basis of the run's frames, i.e. the "t_s" of the onsets
in the result) marks the onsets whose (t_s, track) match a label (|dt| <= 1 s, same track; implies --ttc-gate): every onset gets "false_label"
and the block gets "false_onsets_gated" / "false_onsets_ungated" (count of matched onsets) and "labels_matched_gated" / "labels_unmatched_gated".

  python scripts/phone/lead_debounce_replay.py --run E:/adastest_data/runs/P/F15_r1 --out D:/FA26AI71_d4/out/lane_a4/lead_debounce_f15_r1.json
  python scripts/phone/lead_debounce_replay.py --run E:/adastest_data/runs/P/F15_r1 --ttc-gate --out D:/FA26AI71_d4/out/lane_a4/lead_debounce_ttc_gate_f15_r1.json
  python scripts/phone/lead_debounce_replay.py --run E:/adastest_data/runs/amend5_20261119/P/F18_r1 --ttc-gate --ttc-gate-mode on40 --false-labels D:/FA26AI71_d4/out/lane_a4/f18_r1_false_labels.json --out D:/FA26AI71_d4/out/lane_a4/lead_debounce_s1d_f18_r1.json

Output: JSON (indent 1) with a "params" block; stdout gets one JSON summary line. numpy + the standard library only.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
from collections import deque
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
# amendment_5.S1c (TtcGate.kt) and the warning band of TracksCsv.WARN_S
GATE_MIN_HISTORY_S = 1.0
GATE_MAX_RANGE_M = 60.0
# amendment_5c.S1d (TtcGate.MAX_RANGE_M_S1D / MAX_CLOSING_MPS): ttc_gate=on40
GATE_MAX_RANGE_M_S1D = 40.0
MAX_CLOSING_MPS = 25.0
GATE_MODES = ("on", "on40")
LABEL_TOL_S = 1.0             # --false-labels: an onset matches a label within +-1 s on the same track
LEAD_RECENT_FRAMES = 3
WARN_BAND_S = 2.7
HIST_CAP = 120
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
    """tracks.csv by frame_id: {"lead": track_id or None, "ttc": its ttc_s or None, "present": set(track_id), "rows": [(track_id, range_m or
    None, predicted 0/1)]} ("rows" feeds the --ttc-gate replay).
    present = "all": every row of the frame (what AdasPipeline passes: tracker output incl. predicted boxes); "detected": predicted == 0 rows."""
    by_frame: dict[int, dict] = {}
    with open(tracks_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = {"frame_id", "track_id", "ttc_s", "is_lead"} - set(rd.fieldnames or [])
        if missing:
            raise SystemExit(f"{tracks_csv} has no column {sorted(missing)}: {rd.fieldnames}")
        for r in rd:
            d = by_frame.setdefault(int(float(r["frame_id"])), {"lead": None, "ttc": None, "level": 0, "present": set(), "rows": []})
            tid = int(float(r["track_id"]))
            pred = int(float(r.get("predicted") or 0))
            rng = (r.get("range_m") or "").strip()
            d["rows"].append((tid, float(rng) if rng else None, pred))
            if present == "all" or pred == 0:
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


def parse_detail(detail: str) -> dict:
    """`level=1;track=7;ttc=2.5;range=18.0` (events.csv kind == "warning" detail) -> {"level": "1", "track": "7", ...}."""
    out = {}
    for part in (detail or "").split(";"):
        k, sep, v = part.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


def event_level(row: dict) -> int | None:
    """Warning level of an events.csv row: the level= field of a kind == "warning" row (amendment 5, EV), else its "level" column when the
    file has one (number or name), else the SafeGapRule state of a kind == "state" row; None for other rows (warning_end, lane_state, ...)."""
    if row.get("kind") == "warning":
        raw = parse_detail(row.get("detail", "")).get("level", "")
    elif row.get("kind") == "warning_end":
        return None
    elif "level" in row:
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
    """Warning rows of events.csv as [{"t_ns", "level", "kind", "detail"}] in file order. When the file has kind == "warning" rows (amendment 5)
    only those are returned (the state rows describe the same warnings); otherwise the state / level rows of amendments 1-4."""
    out, has_warning_kind = [], False
    with open(events_csv, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "t_ns" not in (rd.fieldnames or []):
            raise SystemExit(f"{events_csv} has no column t_ns: {rd.fieldnames}")
        for r in rd:
            has_warning_kind = has_warning_kind or r.get("kind") == "warning"
            lv = event_level(r)
            if lv is not None and lv >= min_level:
                out.append({"t_ns": int(float(r["t_ns"])), "level": lv, "kind": r.get("kind", ""), "detail": r.get("detail", "")})
    return [w for w in out if w["kind"] == "warning"] if has_warning_kind else out


# ---------------------------------------------------------------- mirrors of TtcEstimator.kt and TtcGate.kt (amendment 5, S1c)


def ttc_estimate(hist, now_ns: int, min_window_s: float = 0.5):
    """TtcEstimator.ttc: hist = [(t_ns, range_m)] oldest first. TTC = newest range / closing speed against the OLDEST sample with
    t <= now - min_window_s (the first sample of the list when none is old enough: Kotlin's firstOrNull takes the first match in list
    order, so the window is the whole history); None when < 2 samples, dt < min_window_s / 2 or the closing speed is <= 1e-3 m/s."""
    if len(hist) < 2:
        return None
    newest = hist[-1]
    cutoff = now_ns - int(min_window_s * 1e9)
    old = next((s for s in hist if s[0] <= cutoff), hist[0])
    dt = (newest[0] - old[0]) / 1e9
    if dt < min_window_s * 0.5:
        return None
    dr = newest[1] - old[1]
    closing = -dr / dt
    if closing <= 1e-3:
        return None
    return max(newest[1] / closing, 0.0)


def gate_max_range_m(mode: str = "on") -> float:
    """TtcGate.maxRangeM: 40 m for on40, else 60 m."""
    if mode not in GATE_MODES:
        raise ValueError(f"ttc gate mode {mode!r} not in {GATE_MODES}")
    return GATE_MAX_RANGE_M_S1D if mode == "on40" else GATE_MAX_RANGE_M


def ttc_gate(hist, mode: str = "on") -> bool:
    """TtcGate.gate: history span (last t - first t) >= 1.0 s AND last range <= 60 m (on40: 40 m); an empty history fails."""
    max_range = gate_max_range_m(mode)
    if not hist:
        return False
    return (hist[-1][0] - hist[0][0]) / 1e9 >= GATE_MIN_HISTORY_S and hist[-1][1] <= max_range


def limit_closing(hist, ttc, mode: str = "on"):
    """TtcGate.limitClosing (amendment_5c, S1d): with on40 the TTC is None when last range / ttc > 25 m/s (ttc 0 at a range > 0 m: dropped);
    mode on (S1c), a None ttc or an empty history returns ttc unchanged. Any other mode raises ValueError (the app's off never gets here)."""
    gate_max_range_m(mode)
    if mode != "on40" or ttc is None or not hist:
        return ttc
    rng = hist[-1][1]
    too_fast = rng > 0.0 if ttc <= 0.0 else rng / ttc > MAX_CLOSING_MPS
    return None if too_fast else ttc


class LeadRangeHistoryMirror:
    """AdasPipeline with lead_debounce off and ttc_gate on: rangeHist is the lead's history, cleared when the lead id differs from the
    previous frame's (null counts as a different id), TTC None unless TtcGate.gate(rangeHist); mode on40: 40 m and the closing-speed bound.
    update() once per frame."""

    def __init__(self, gate: bool = True, mode: str = "on"):
        gate_max_range_m(mode)
        self.gate = gate
        self.mode = mode
        self.hist: list = []
        self.prev_id = None

    def update(self, lead_id, t_ns: int, range_m, det_ran: bool = True) -> None:
        if self.gate and lead_id != self.prev_id:
            self.hist.clear()
        self.prev_id = lead_id
        if det_ran and lead_id is not None and range_m is not None:
            self.hist.append((t_ns, range_m))
            del self.hist[:-HIST_CAP]

    def ttc(self, now_ns: int):
        if self.gate and not ttc_gate(self.hist, self.mode):
            return None
        ttc = ttc_estimate(self.hist, now_ns)
        return limit_closing(self.hist, ttc, self.mode) if self.gate else ttc


class TrackRangeHistories:
    """AdasPipeline.trackRangeHist: per track id the (t_ns, range_m) of its real rows (range_m present, predicted == 0), cap 120, a track's
    history dropped when the track is not in the frame. ttc(): the track's own TtcEstimator value, None unless TtcGate.gate when gate
    (mode on40: 40 m and the closing-speed bound on the estimator's value)."""

    def __init__(self):
        self.h: dict = {}

    def update(self, t_ns: int, rows) -> None:
        for tid, rng, pred in rows:
            if rng is None or pred:
                continue
            h = self.h.setdefault(tid, [])
            h.append((t_ns, rng))
            del h[:-HIST_CAP]
        ids = {r[0] for r in rows}
        for tid in [k for k in self.h if k not in ids]:
            del self.h[tid]

    def ttc(self, tid, now_ns: int, gate: bool, mode: str = "on"):
        h = self.h.get(tid)
        if gate and not ttc_gate(h or [], mode):
            return None
        if h is None:
            return None
        ttc = ttc_estimate(h, now_ns)
        return limit_closing(h, ttc, mode) if gate else ttc


def replay_ttc(frames, frame_tns, tracks, lo: int, hi: int, gate: bool, mode: str = "on", **debounce_params) -> dict:
    """Debounce replay with per-track TTC recomputed from the tracks.csv ranges. The candidate's TTC (safety bypass) is the TTC of the selector's
    lead; with gate the debounced lead's TTC is None unless it was the selector lead within the last LEAD_RECENT_FRAMES frames (current included).
    Warning onsets = rising edges of (TTC <= WARN_BAND_S) of the debounced lead, listed for frames lo <= i < hi (state carried from frame 0);
    FW = onsets whose lead range (its tracks.csv row) is > GATE_MAX_RANGE_M; "gt_40m" = onsets whose lead range is > GATE_MAX_RANGE_M_S1D.
    mode (gate only): "on" = S1c, "on40" = S1d (40 m range limit + closing-speed bound)."""
    gate_max_range_m(mode)
    empty = {"lead": None, "ttc": None, "present": set(), "rows": []}
    hist, deb = TrackRangeHistories(), LeadDebounceMirror(**debounce_params)
    recent = deque(maxlen=LEAD_RECENT_FRAMES)
    selector, debounced, onsets = [], [], []
    prev_band = False
    for i, (f, tns) in enumerate(zip(frames, frame_tns)):
        row = tracks.get(f["frame_id"], empty)
        rows = row.get("rows", [])
        hist.update(tns, rows)
        cand = row["lead"]
        recent.append(cand)
        lead = deb.update(cand, hist.ttc(cand, tns, gate, mode) if cand is not None else None, row["present"])
        ttc = None if (lead is None or (gate and lead not in recent)) else hist.ttc(lead, tns, gate, mode)
        band = ttc is not None and ttc <= WARN_BAND_S
        if band and not prev_band and lo <= i < hi:
            rng = next((r[1] for r in rows if r[0] == lead), None)
            onsets.append({"frame_id": f["frame_id"], "t_s": f["t_s"], "track": lead, "ttc_s": ttc, "range_m": rng,
                           "far": bool(rng is not None and rng > GATE_MAX_RANGE_M),
                           "gt_40m": bool(rng is not None and rng > GATE_MAX_RANGE_M_S1D)})
        prev_band = band
        selector.append(cand)
        debounced.append(lead)
    return {"selector": selector, "debounced": debounced, "onsets": onsets}


def read_false_labels(path: Path) -> list[dict]:
    """--false-labels json {"false": [{"t_s": float, "track": int}, ...]} -> [{"t_s", "track"}]."""
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return [{"t_s": float(e["t_s"]), "track": int(e["track"])} for e in obj["false"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f'--false-labels {path}: expected {{"false": [{{"t_s": .., "track": ..}}]}}: {exc!r}')


def mark_false_onsets(onsets: list, labels: list, tol_s: float = LABEL_TOL_S) -> dict:
    """Sets onset["false_label"] (True when a label has the same track and |t_s - label t_s| <= tol_s) on every onset, in place. Returns
    {"false_onsets": matched onsets, "labels_total", "labels_matched": labels with at least one onset, "labels_unmatched"}."""
    hit = [False] * len(labels)
    for o in onsets:
        o["false_label"] = False
        for j, lab in enumerate(labels):
            if o["track"] == lab["track"] and abs(o["t_s"] - lab["t_s"]) <= tol_s:
                o["false_label"] = True
                hit[j] = True
    return {"false_onsets": sum(1 for o in onsets if o["false_label"]), "labels_total": len(labels),
            "labels_matched": sum(hit), "labels_unmatched": len(hit) - sum(hit)}


def _gate_block(r: dict) -> dict:
    return {"warning_onsets": len(r["onsets"]), "fw": sum(1 for o in r["onsets"] if o["far"]), "events": r["onsets"]}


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
            horizon_s: float = HORIZON_S, with_ttc_gate: bool = False, ttc_gate_mode: str = "on", false_labels=None, **params) -> dict:
    """Replay on the frame list [{"frame_id", "t_s"}] (time order), frame_tns[i] = t_ns of frame i, tracks = read_tracks(), warnings =
    read_warnings(). Returns before / after B2, warn_delay and the offline gate for the frames with from_min <= minute <= to_min.
    with_ttc_gate=True (amendment 5, S1c): the debounced lead comes from replay_ttc with the gated per-track TTC, and the result gets a "ttc_gate"
    block (gated / ungated warning onsets and FW). ttc_gate_mode "on40" (amendment_5c, S1d) gates with 40 m + the closing-speed bound and adds the
    onsets > 40 m to the block; false_labels = read_false_labels() marks the onsets matching a label. Both only act with with_ttc_gate."""
    gate_max_range_m(ttc_gate_mode)
    t = [f["t_s"] for f in frames]
    empty = {"lead": None, "ttc": None, "present": set()}
    rows = [tracks.get(f["frame_id"], empty) for f in frames]
    selector = [r["lead"] for r in rows]
    lo, hi = bisect.bisect_left(t, from_min * 60.0), bisect.bisect_right(t, to_min * 60.0)
    gate_res = ungated_res = None
    if with_ttc_gate:
        gate_res = replay_ttc(frames, frame_tns, tracks, lo, hi, True, ttc_gate_mode, **params)
        ungated_res = replay_ttc(frames, frame_tns, tracks, lo, hi, False, ttc_gate_mode, **params)
        debounced = gate_res["debounced"]
    else:
        debounced = debounce_sequence(selector, [r["ttc"] for r in rows], [r["present"] for r in rows], **params)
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
    gate_extra = {}
    if with_ttc_gate:
        gate_extra = {"ttc_gate": {"gated": _gate_block(gate_res), "ungated": _gate_block(ungated_res),
                                   "fw_gated": _gate_block(gate_res)["fw"], "fw_ungated": _gate_block(ungated_res)["fw"]}}
        tg = gate_extra["ttc_gate"]
        if ttc_gate_mode == "on40":
            tg["mode"] = "on40"
            tg["onsets_gt_40m_gated"] = sum(1 for o in gate_res["onsets"] if o["gt_40m"])
            tg["onsets_gt_40m_ungated"] = sum(1 for o in ungated_res["onsets"] if o["gt_40m"])
        if false_labels is not None:
            fg = mark_false_onsets(gate_res["onsets"], false_labels)
            fu = mark_false_onsets(ungated_res["onsets"], false_labels)
            tg["false_onsets_gated"], tg["false_onsets_ungated"] = fg["false_onsets"], fu["false_onsets"]
            tg["false_labels"] = {"total": fg["labels_total"], "tol_s": LABEL_TOL_S, "matched_gated": fg["labels_matched"],
                                  "unmatched_gated": fg["labels_unmatched"], "matched_ungated": fu["labels_matched"],
                                  "unmatched_ungated": fu["labels_unmatched"]}
    return {"b2": {"before": before, "after": after, "reduction_rel": (1.0 - a / b) if b else None},
            "warn_delay": wd, "gates": {"offline": gates_offline(b, a, delays, len(lost))},
            "frames_total": len(frames), "frames_in_window": hi - lo,
            "debounced_switches_all_run": lead_switches(debounced, t)["lead_switches"],
            "selector_switches_all_run": lead_switches(selector, t)["lead_switches"],
            **gate_extra}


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
    ap.add_argument("--ttc-gate", action="store_true",
                    help="mirror ttc_gate=on (amendment 5, S1c): per-track TTC recomputed from tracks.csv range_m, TtcGate (history >= 1 s, "
                         "range <= 60 m), warnings = rising edges of gated TTC <= 2.7 s of the debounced lead; reports FW (onsets with range > 60 m)")
    ap.add_argument("--ttc-gate-mode", choices=GATE_MODES, default="on",
                    help="on = S1c (60 m); on40 = S1d (amendment_5c): 40 m range limit + TTC dropped when range / ttc > 25 m/s; on40 implies --ttc-gate")
    ap.add_argument("--false-labels", default=None,
                    help='json {"false": [{"t_s": .., "track": ..}]}: onsets whose (t_s, track) match a label (+-1 s) are counted as false; implies --ttc-gate')
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    run = Path(a.run)
    with_gate = bool(a.ttc_gate or a.ttc_gate_mode == "on40" or a.false_labels)
    labels = read_false_labels(Path(a.false_labels)) if a.false_labels else None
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
    res = analyze(frames, frame_tns, tracks, warnings, a.from_min, a.to_min, a.horizon_s, with_ttc_gate=with_gate,
                  ttc_gate_mode=a.ttc_gate_mode, false_labels=labels,
                  confirm_frames=a.confirm_frames, lost_frames=a.lost_frames, bypass_ttc_s=a.bypass_ttc_s)
    kinds = {w["kind"] for w in warnings}
    gate_params = None
    if with_gate:
        gate_params = {"min_history_s": GATE_MIN_HISTORY_S, "max_range_m": gate_max_range_m(a.ttc_gate_mode),
                       "lead_recent_frames": LEAD_RECENT_FRAMES, "warn_band_s": WARN_BAND_S, "history_cap": HIST_CAP}
        if a.ttc_gate_mode == "on40":
            gate_params["max_closing_mps"] = MAX_CLOSING_MPS
    params = {"run": a.run, "window_min": [a.from_min, a.to_min], "time_basis": basis, "present": a.present,
              "lead_debounce": {"confirm_frames": a.confirm_frames, "lost_frames": a.lost_frames, "bypass_ttc_s": a.bypass_ttc_s},
              "warning_min_level": a.min_level, "warn_source": a.warn_source, "warning_rows": len(warnings), "horizon_s": a.horizon_s,
              "warning_row_kind": "warning" if kinds == {"warning"} else ("tracks_lead_level" if a.warn_source == "tracks" else "state/level"),
              "ttc_gate": gate_params,
              "ttc_gate_mode": a.ttc_gate_mode if with_gate else None,
              "false_labels": ({"file": a.false_labels, "count": len(labels), "tol_s": LABEL_TOL_S} if labels is not None else None),
              "gate_offline": {"b2_reduction_min": B2_REDUCTION_MIN, "p95_warn_delay_max_ms": P95_DELAY_MAX_MS, "no_warning_event_lost": True},
              "protocol": "docs/reports/app/app_fps_protocol_v1.json amendment_4c"
                          + (" + amendment_5 (S1c ttc_gate, EV warning rows)" if with_gate else "")
                          + (" + amendment_5c (S1d ttc_gate on40)" if with_gate and a.ttc_gate_mode == "on40" else "")}
    _write_json(Path(a.out), {"params": params, **res})
    g = res["gates"]["offline"]
    summary = {"cmd": "lead_debounce_replay", "b2_before": res["b2"]["before"]["lead_switches_per_min"],
               "b2_after": res["b2"]["after"]["lead_switches_per_min"], "b2_reduction_rel": g["b2_reduction_rel"],
               "warn_events": res["warn_delay"]["warning_events_scored"], "p95_ms": g["p95_warn_delay_ms"],
               "max_ms": res["warn_delay"]["max_ms"], "lost": g["warning_events_lost"], "gate_pass": g["pass"], "out": str(a.out)}
    if with_gate:
        tg = res["ttc_gate"]
        summary.update({"ttc_gate": True, "onsets_gated": tg["gated"]["warning_onsets"], "fw_gated": tg["fw_gated"],
                        "onsets_ungated": tg["ungated"]["warning_onsets"], "fw_ungated": tg["fw_ungated"]})
        if a.ttc_gate_mode == "on40":
            summary.update({"ttc_gate_mode": "on40", "onsets_gt_40m_gated": tg["onsets_gt_40m_gated"],
                            "onsets_gt_40m_ungated": tg["onsets_gt_40m_ungated"]})
        if labels is not None:
            summary.update({"false_onsets_gated": tg["false_onsets_gated"], "false_onsets_ungated": tg["false_onsets_ungated"]})
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
