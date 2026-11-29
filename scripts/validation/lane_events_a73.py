"""Offline A73 lane-event evaluation CLI (crossing_v1 component).

Protocol reference: configs/validation/lane_events_protocol_v1.json
  This script reads the protocol but does NOT edit it.

Subcommands
-----------
run         Decode MP4 sessions → per-session frames.jsonl.gz + events.json
candidates  Merge detector events + IMU/GPS candidates; generate contact sheets
labels      (document) silver_labels.json format (reviewer writes the file)
review-page Self-contained HTML spot-check page
score       Compute metrics + gates G1-G4 + per-session table
parity      G5 phone vs PC parity comparison
make-bench  Export ordered JPEG frames for phone bench

Pure functions (importable without videos)
------------------------------------------
integrate_imu, sliding_imu_candidates, random_windows,
score_gates, parity_stats, nms_events, merge_candidates
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Reusable pure functions (no video / ONNX required)
# ---------------------------------------------------------------------------

def integrate_imu(
    gyro_z_rads: np.ndarray,
    speed_mps: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate gyro-z to heading and speed to lateral displacement.

    Left = positive convention (left turn → positive heading change).

    Args:
        gyro_z_rads: (N,) angular velocity around vehicle z-axis (rad/s, left-positive).
        speed_mps:   (N,) vehicle speed (m/s).
        dt_s:        time step between samples (s).

    Returns:
        (heading_rad, lateral_disp_m) both (N,) arrays.
        heading_rad[i]     = cumulative heading change up to sample i.
        lateral_disp_m[i] = cumulative lateral displacement up to sample i.
    """
    heading_rad = np.zeros(len(gyro_z_rads))
    lateral_disp_m = np.zeros(len(gyro_z_rads))
    for i in range(1, len(gyro_z_rads)):
        heading_rad[i] = heading_rad[i - 1] + gyro_z_rads[i] * dt_s
        # lateral velocity = speed * sin(heading change from start)
        lateral_disp_m[i] = lateral_disp_m[i - 1] + speed_mps[i] * math.sin(heading_rad[i]) * dt_s
    return heading_rad, lateral_disp_m


def sliding_imu_candidates(
    timestamps_s: np.ndarray,
    lat_disp_m: np.ndarray,
    heading_rad: np.ndarray,
    min_disp_m: float = 2.5,
    max_heading_deg: float = 3.0,
    min_duration_s: float = 3.0,
    max_duration_s: float = 8.0,
    nms_s: float = 4.0,
) -> list[dict]:
    """Sliding-window IMU lane-change candidate detection.

    Criteria:
      - Window 3..8 s long
      - |lateral_disp| >= 2.5 m (total)
      - |net heading change| <= 3 deg (returned to original heading)

    NMS: after collecting all qualifying windows, suppress overlapping windows
    within nms_s seconds (keep highest |disp|).

    Args:
        timestamps_s: (N,) timestamps in seconds.
        lat_disp_m:   (N,) cumulative lateral displacement (m).
        heading_rad:  (N,) cumulative heading change (rad).
        ...

    Returns:
        List of candidate dicts with keys:
          t_start_s, t_end_s, lat_disp_m, heading_delta_deg, source="imu"
    """
    n = len(timestamps_s)
    raw: list[dict] = []
    j = 0
    for i in range(n):
        # advance j so that window [i, j) spans <= max_duration_s
        while j < n and timestamps_s[j] - timestamps_s[i] <= max_duration_s:
            j += 1
        # try all sub-windows ending at k = j-1 downward until duration < min
        for k in range(j - 1, i, -1):
            dur = timestamps_s[k] - timestamps_s[i]
            if dur < min_duration_s:
                break
            net_disp = lat_disp_m[k] - lat_disp_m[i]
            net_hdg_deg = math.degrees(heading_rad[k] - heading_rad[i])
            if abs(net_disp) >= min_disp_m and abs(net_hdg_deg) <= max_heading_deg:
                raw.append({
                    "t_start_s": float(timestamps_s[i]),
                    "t_end_s": float(timestamps_s[k]),
                    "lat_disp_m": float(net_disp),
                    "heading_delta_deg": float(net_hdg_deg),
                    "source": "imu",
                })
    return nms_events(raw, nms_s, key="t_start_s", score_key="lat_disp_m")


def nms_events(
    events: list[dict],
    nms_s: float,
    key: str = "t_start_s",
    score_key: str = "lat_disp_m",
) -> list[dict]:
    """Non-maximum suppression: suppress events within nms_s of a higher-scoring event.

    Keeps highest |score_key| within each nms_s cluster.
    """
    if not events:
        return []
    scored = sorted(events, key=lambda e: -abs(e.get(score_key, 0)))
    kept: list[dict] = []
    suppressed: set[int] = set()
    for i, ev in enumerate(scored):
        if i in suppressed:
            continue
        kept.append(ev)
        t_i = ev.get(key, 0.0)
        for j, other in enumerate(scored):
            if j != i and j not in suppressed:
                t_j = other.get(key, 0.0)
                if abs(t_j - t_i) < nms_s:
                    suppressed.add(j)
    return sorted(kept, key=lambda e: e.get(key, 0.0))


def random_windows(
    n: int,
    window_s: float,
    total_s: float,
    seed: int = 17,
) -> list[float]:
    """Return n random window start times (seconds) with seed for determinism.

    Windows are uniformly drawn in [0, total_s - window_s].

    Args:
        n:        number of windows.
        window_s: window duration in seconds.
        total_s:  total video/session duration in seconds.
        seed:     random seed (default 17 per protocol).

    Returns:
        Sorted list of start times in seconds.
    """
    rng = random.Random(seed)
    max_start = max(0.0, total_s - window_s)
    times = [rng.uniform(0.0, max_start) for _ in range(n)]
    return sorted(times)


def merge_candidates(
    candidate_lists: list[list[dict]],
    merge_gap_s: float = 3.0,
    t_key: str = "t_start_s",
) -> list[dict]:
    """Merge candidates from multiple sources closer than merge_gap_s seconds.

    If two candidates from different sources are within merge_gap_s, keep the
    one with the larger |lat_disp_m|, merging sources into a list.
    """
    all_cands = []
    for clist in candidate_lists:
        all_cands.extend(clist)
    if not all_cands:
        return []
    all_cands = sorted(all_cands, key=lambda c: c.get(t_key, 0.0))
    merged: list[dict] = []
    i = 0
    while i < len(all_cands):
        group = [all_cands[i]]
        j = i + 1
        while j < len(all_cands) and all_cands[j].get(t_key, 0) - group[0].get(t_key, 0) < merge_gap_s:
            group.append(all_cands[j])
            j += 1
        # Keep best by |lat_disp_m|
        best = max(group, key=lambda c: abs(c.get("lat_disp_m", 0.0)))
        best = dict(best)
        best["sources"] = list({c.get("source", "?") for c in group})
        merged.append(best)
        i = j
    return merged


def score_gates(metrics: dict, protocol: dict) -> dict[str, bool]:
    """Check protocol gates G1-G4 from a metrics dict.

    Args:
        metrics: dict with keys recall, precision, direction_accuracy,
                 crossed_marking_accuracy (floats or NaN).
        protocol: protocol JSON (gates_test section).

    Returns:
        dict mapping gate name → passed (bool).
    """
    gates = protocol.get("gates_test", {})

    def _threshold(gate_str: str) -> float:
        # e.g. ">= 0.80" → 0.80
        parts = gate_str.split()
        for p in parts:
            try:
                return float(p)
            except ValueError:
                continue
        return float("nan")

    result: dict[str, bool] = {}
    g1 = _threshold(gates.get("G1_recall", ">= 0.80"))
    g2 = _threshold(gates.get("G2_precision", ">= 0.80"))
    g3 = _threshold(gates.get("G3_direction", ">= 0.95"))
    g4 = _threshold(gates.get("G4_crossed_marking", ">= 0.85"))

    r = metrics.get("recall", float("nan"))
    p = metrics.get("precision", float("nan"))
    da = metrics.get("direction_accuracy", float("nan"))
    ma = metrics.get("crossed_marking_accuracy", float("nan"))

    result["G1_recall"] = not math.isnan(r) and r >= g1
    result["G2_precision"] = not math.isnan(p) and p >= g2
    result["G3_direction"] = not math.isnan(da) and da >= g3
    result["G4_crossed_marking"] = not math.isnan(ma) and ma >= g4
    return result


def parity_stats(
    phone_events: list[dict],
    pc_events: list[dict],
    phone_marking_frames: list[dict] | None = None,
    pc_marking_frames: list[dict] | None = None,
    dt_event_ns: int = int(0.5e9),
) -> dict[str, Any]:
    """Compute G5 parity statistics.

    Args:
        phone_events: list of event dicts from phone bench (timestamp_ns, type).
        pc_events:    list of event dicts from PC reference.
        phone_marking_frames: list of per-frame marking dicts (optional, for type parity).
        pc_marking_frames:    list of per-frame marking dicts (optional).
        dt_event_ns:  match window for events (default 0.5 s).

    Returns:
        dict with event_parity, marking_type_parity, crossing_state_parity (0–1 or NaN).
    """
    # Event parity: fraction of phone events matched in PC within dt
    matched = 0
    for pe in phone_events:
        pt = pe.get("timestamp_ns", 0)
        pd = "LEFT" if "LEFT" in pe.get("type", "") else "RIGHT"
        for ce in pc_events:
            ct = ce.get("timestamp_ns", 0)
            cd = "LEFT" if "LEFT" in ce.get("type", "") else "RIGHT"
            if abs(pt - ct) <= dt_event_ns and pd == cd:
                matched += 1
                break
    event_parity = matched / len(phone_events) if phone_events else float("nan")

    # Marking type parity (per-frame)
    marking_parity = float("nan")
    if phone_marking_frames and pc_marking_frames:
        n_match = 0
        n_total = min(len(phone_marking_frames), len(pc_marking_frames))
        for pf, cf in zip(phone_marking_frames[:n_total], pc_marking_frames[:n_total]):
            for side in ("left", "right"):
                pt_type = (pf.get(side) or {}).get("type")
                ct_type = (cf.get(side) or {}).get("type")
                if pt_type == ct_type:
                    n_match += 1
        marking_parity = n_match / (2 * n_total) if n_total > 0 else float("nan")

    return {
        "event_parity": event_parity,
        "marking_type_parity": marking_parity,
        "crossing_state_parity": float("nan"),  # filled if state arrays provided
    }


# ---------------------------------------------------------------------------
# Session / drive helpers
# ---------------------------------------------------------------------------

def _load_protocol(repo_root: Path) -> dict:
    p = repo_root / "configs" / "validation" / "lane_events_protocol_v1.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _session_ids(spec: str, protocol: dict) -> list[str]:
    """Expand 'dev', 'test' or comma-separated IDs."""
    data = protocol.get("data", {})
    if spec == "dev":
        return list(data.get("dev_sessions", []))
    if spec == "test":
        return list(data.get("test_sessions", []))
    return [s.strip() for s in spec.split(",") if s.strip()]


def _read_frames_jsonl(path: Path) -> list[dict]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_frames_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Contact-sheet helpers (work on synthetic arrays in tests)
# ---------------------------------------------------------------------------

def _frames_for_window(
    video_path: Path | None,
    t_center_s: float,
    n_frames: int = 5,
    offsets_s: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0),
    target_size: tuple[int, int] = (640, 360),
) -> list[Any]:
    """Return a list of (n_frames,) BGR ndarrays from video at t_center +/- offsets.

    If video_path is None (tests), returns synthetic blue arrays.

    Args:
        video_path:  MP4 path or None for synthetic.
        t_center_s:  centre time in seconds.
        n_frames:    number of frames to extract.
        offsets_s:   per-frame time offsets in seconds.
        target_size: (W, H) target size after resize.

    Returns:
        List of (H, W, 3) uint8 arrays.
    """
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        cv2 = None

    if video_path is None or cv2 is None:
        W, H = target_size
        return [np.full((H, W, 3), (30 + i * 20, 60, 90), dtype=np.uint8) for i in range(n_frames)]

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    results = []
    for off in offsets_s:
        t = max(0.0, t_center_s + off)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        else:
            W, H = target_size
            frame = np.zeros((H, W, 3), dtype=np.uint8)
        results.append(frame)
    cap.release()
    return results


def make_contact_sheet(
    frames: list[Any],
    label: str = "",
) -> Any:
    """Concatenate frames horizontally into a contact sheet.

    Args:
        frames: list of (H, W, 3) uint8 arrays (all same size).
        label:  optional text to overlay on first frame.

    Returns:
        (H, W*N, 3) uint8 ndarray.
    """
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        cv2 = None

    if not frames:
        return np.zeros((360, 640, 3), dtype=np.uint8)

    sheet = np.concatenate(frames, axis=1)
    if label and cv2 is not None:
        cv2.putText(sheet, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1, cv2.LINE_AA)
    return sheet


# ---------------------------------------------------------------------------
# Silver labels documentation (labels subcommand)
# ---------------------------------------------------------------------------

_SILVER_LABELS_SCHEMA = """
silver_labels.json schema (reviewer writes this file, do NOT auto-generate):

[
  {
    "session_id":       "20261004_082052",
    "t_center_s":       142.3,                // centre of reviewed window
    "lane_change":      "left" | "right" | "none",
    "event_time_s":     142.1,                // +/- 0.5 s; null if none
    "crossed_marking":  "solid" | "broken" | "double" | "none_visible",
    "marking_color":    "white" | "yellow" | null,
    "unsure":           false,                // if true: excluded from metrics, counted separately
    "reviewer":         "claude-3-5-sonnet",  // model or username
    "notes":            ""
  },
  ...
]

Gates: unsure windows are excluded from recall/precision but their count is reported.
"""


# ---------------------------------------------------------------------------
# Review-page builder
# ---------------------------------------------------------------------------

def build_review_page(
    labels_path: Path,
    candidates_path: Path,
    n_spot: int = 20,
    seed: int = 17,
    sheets_dir: Path | None = None,
) -> str:
    """Build a self-contained HTML spot-check review page.

    Args:
        labels_path:     silver_labels.json path.
        candidates_path: candidates.json path.
        n_spot:          number of random windows to include.
        seed:            random seed.
        sheets_dir:      directory containing <session>_<t_ms>.jpg contact sheets.

    Returns:
        HTML string (self-contained, sheets embedded as base64).
    """
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.is_file() else []
    candidates = json.loads(candidates_path.read_text(encoding="utf-8")) if candidates_path.is_file() else []

    rng = random.Random(seed)
    sample = rng.sample(candidates, min(n_spot, len(candidates)))

    rows_html = []
    for cand in sample:
        sid = cand.get("session_id", "?")
        t_s = cand.get("t_start_s") or cand.get("t_center_s") or 0.0
        t_ms = int(t_s * 1000)

        # Try to embed contact sheet
        img_html = ""
        if sheets_dir is not None:
            sheet_path = sheets_dir / f"{sid}_{t_ms}.jpg"
            if sheet_path.is_file():
                b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
                img_html = f'<img src="data:image/jpeg;base64,{b64}" style="max-width:100%;margin:4px 0;">'

        cand_json = json.dumps(cand, ensure_ascii=False)
        rows_html.append(f"""
        <div class="window" data-cand='{cand_json}'>
          <div class="win-title">{sid} @ {t_s:.1f}s</div>
          {img_html}
          <div class="controls">
            <label>Lane change:
              <select class="lc-sel">
                <option value="">--</option>
                <option value="left">left</option>
                <option value="right">right</option>
                <option value="none">none</option>
              </select>
            </label>
            <label>Marking:
              <select class="mk-sel">
                <option value="">--</option>
                <option value="solid">solid</option>
                <option value="broken">broken</option>
                <option value="double">double</option>
                <option value="none_visible">none_visible</option>
              </select>
            </label>
            <label><input type="checkbox" class="unsure-cb"> Unsure</label>
          </div>
        </div>""")

    body = "\n".join(rows_html)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Lane Events Spot Check</title>
<style>
  body {{ font-family: sans-serif; background: #0f1419; color: #e7eef7; margin: 1rem; }}
  .window {{ border: 1px solid #2a3644; padding: 0.7rem; margin-bottom: 0.7rem; background: #1a222c; }}
  .win-title {{ font-weight: bold; margin-bottom: 0.4rem; }}
  .controls {{ display: flex; gap: 1rem; flex-wrap: wrap; margin-top: 0.4rem; }}
  label {{ color: #8aa0b5; }}
  select, input {{ margin-left: 0.3rem; background: #243141; color: #e7eef7; border: 1px solid #3a4b5e; }}
  button {{ padding: 0.6rem 1.2rem; background: #1f8f4e; color: white; border: none; cursor: pointer; margin-top: 1rem; }}
</style>
</head><body>
<h2>Lane Events Spot Check ({n_spot} windows, seed={seed})</h2>
{body}
<button onclick="exportJSON()">Export JSON</button>
<script>
function exportJSON() {{
  const results = [];
  document.querySelectorAll('.window').forEach(w => {{
    const cand = JSON.parse(w.dataset.cand);
    results.push({{
      ...cand,
      user_lane_change: w.querySelector('.lc-sel').value,
      user_marking: w.querySelector('.mk-sel').value,
      user_unsure: w.querySelector('.unsure-cb').checked,
    }});
  }});
  const blob = new Blob([JSON.stringify(results, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'user_spot_check.json'; a.click();
}}
</script>
</body></html>"""


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_metrics(
    events_path: Path | None,
    silver_path: Path,
    candidates_path: Path | None = None,
    spot_check_path: Path | None = None,
    dt_match_ns: int = int(1.5e9),
) -> dict[str, Any]:
    """Compute full metrics from detector events and silver labels.

    Returns dict with recall, precision, direction_accuracy,
    crossed_marking_accuracy, random_window_fa_per_hour.
    """
    silver: list[dict] = json.loads(silver_path.read_text(encoding="utf-8")) if silver_path.is_file() else []
    events: list[dict] = []
    if events_path is not None and events_path.is_file():
        events = json.loads(events_path.read_text(encoding="utf-8"))

    # Exclude unsure from recall/precision
    silver_sure = [sv for sv in silver if not sv.get("unsure")]
    n_unsure = len(silver) - len(silver_sure)

    # Import score_crossing from lane_events module
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from adas_baselines.app.lane_events import score_crossing  # noqa: PLC0415
    base_metrics = score_crossing(events, [
        {"timestamp_ns": int(sv["event_time_s"] * 1e9) if sv.get("event_time_s") else 0,
         "direction": sv.get("lane_change", "").upper()}
        for sv in silver_sure
        if sv.get("lane_change") in ("left", "right")
    ], dt_match_ns=dt_match_ns)

    # Crossed marking accuracy
    crossing_correct = 0
    crossing_total = 0
    for sv in silver_sure:
        sv_mk = sv.get("crossed_marking")
        if sv_mk in (None, "none_visible"):
            continue
        sv_t_ns = int((sv.get("event_time_s") or 0) * 1e9)
        sv_dir = sv.get("lane_change", "").upper()
        for ev in events:
            if abs(ev.get("timestamp_ns", 0) - sv_t_ns) <= dt_match_ns:
                ev_dir = "LEFT" if "LEFT" in ev.get("type", "") else "RIGHT"
                if ev_dir == sv_dir:
                    # Compare marking: "solid"/"double" vs "broken"
                    ev_type = ev.get("severity", "")
                    ev_is_solid = "VIOLATION_SOLID" in ev_type
                    sv_is_solid = sv_mk in ("solid", "double")
                    if ev_is_solid == sv_is_solid:
                        crossing_correct += 1
                    crossing_total += 1
                    break

    crossing_acc = crossing_correct / crossing_total if crossing_total > 0 else float("nan")

    # Spot-check agreement
    user_spot: list[dict] = []
    if spot_check_path and spot_check_path.is_file():
        user_spot = json.loads(spot_check_path.read_text(encoding="utf-8"))

    return {
        **base_metrics,
        "crossed_marking_accuracy": crossing_acc,
        "n_unsure": n_unsure,
        "n_silver_sure": len(silver_sure),
        "n_events": len(events),
        "n_spot_check": len(user_spot),
    }


def build_summary_md(
    metrics: dict,
    gates: dict,
    per_session: list[dict] | None = None,
) -> str:
    """Build a summary.md string from metrics + gates."""
    lines = ["# Lane Events Evaluation Summary", ""]
    lines += [
        f"- Recall (G1): {metrics.get('recall', float('nan')):.3f} {'✓' if gates.get('G1_recall') else '✗'}",
        f"- Precision (G2): {metrics.get('precision', float('nan')):.3f} {'✓' if gates.get('G2_precision') else '✗'}",
        f"- Direction accuracy (G3): {metrics.get('direction_accuracy', float('nan')):.3f} {'✓' if gates.get('G3_direction') else '✗'}",
        f"- Crossed marking accuracy (G4): {metrics.get('crossed_marking_accuracy', float('nan')):.3f} {'✓' if gates.get('G4_crossed_marking') else '✗'}",
        "",
        f"- Silver sure: {metrics.get('n_silver_sure', 0)} (unsure excluded: {metrics.get('n_unsure', 0)})",
        f"- Detector events: {metrics.get('n_events', 0)}",
        "",
    ]
    if per_session:
        lines += ["## Per-session", ""]
        lines += ["| session | recall | precision | events |"]
        lines += ["|---------|--------|-----------|--------|"]
        for s in per_session:
            lines += [f"| {s.get('session_id','?')} | {s.get('recall', float('nan')):.3f} "
                      f"| {s.get('precision', float('nan')):.3f} | {s.get('n_events', 0)} |"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def _providers(ort):
    # ORT >= 1.21 GPU wheels need the pip CUDA/cuDNN libs preloaded, else CUDA EP silently falls back to CPU
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: preload_dlls failed: {exc}", file=sys.stderr)
    avail = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]


def cmd_run(args: argparse.Namespace) -> int:
    """Decode A73 MP4 sessions and run the full lane-event pipeline."""
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        print("ERROR: cv2 not available", file=sys.stderr)
        return 1

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "src"))
    from adas_baselines.app.lane_events import LaneEventEngine, load_camera_profile  # noqa: PLC0415
    from adas_baselines.app.marking_ref import MarkingRef  # noqa: PLC0415

    protocol = _load_protocol(repo_root)
    session_ids = _session_ids(args.sessions, protocol)
    out_root = Path(args.out)
    drive_root = Path(args.drive_root)
    profiles_dir = Path(args.profiles)

    onnx_sess = None
    if args.marking:
        try:
            import onnxruntime as ort  # noqa: PLC0415
            onnx_sess = ort.InferenceSession(str(args.marking), providers=_providers(ort))
        except Exception as exc:
            print(f"WARN: marking ONNX not loaded: {exc}", file=sys.stderr)

    clrnet_sess = None
    if args.clrnet:
        try:
            import onnxruntime as ort  # noqa: PLC0415
            clrnet_sess = ort.InferenceSession(str(args.clrnet), providers=_providers(ort))
        except Exception as exc:
            print(f"WARN: CLRNet ONNX not loaded: {exc}", file=sys.stderr)

    for sid in session_ids:
        out_dir = out_root / sid
        frames_out = out_dir / "frames.jsonl.gz"
        events_out = out_dir / "events.json"
        if frames_out.is_file() and events_out.is_file():
            print(f"SKIP {sid} (already complete)", flush=True)
            continue

        # Load camera profile
        profile_path = profiles_dir / f"{sid}.json"
        if not profile_path.is_file():
            print(f"WARN: no profile for {sid}, skipping", file=sys.stderr)
            continue
        try:
            profile = load_camera_profile(profile_path)
            # frames are processed at 1280x720 (phone stream size): scale intrinsics like the phone app (LaneEvents.kt)
            import dataclasses as _dc  # noqa: PLC0415
            _s = 1280.0 / float(profile.image_width)
            profile = _dc.replace(profile, image_width=1280, image_height=int(round(profile.image_height * _s)),
                                  fx=profile.fx * _s, fy=profile.fy * _s, cx=profile.cx * _s, cy=profile.cy * _s)
        except Exception as exc:
            print(f"WARN: profile load failed for {sid}: {exc}", file=sys.stderr)
            continue

        # Find video
        # A73 drive structure: <drive_root>/Documents/LaneTeach/<session>/<session>.mp4
        video_cands = [
            drive_root / "Movies" / "LaneTeach" / f"LaneTeach_{sid}.mp4",  # LaneTeach 0.5.1 layout
            drive_root / "Documents" / "LaneTeach" / sid / f"{sid}.mp4",
            drive_root / f"{sid}.mp4",
        ]
        video_path = next((p for p in video_cands if p.is_file()), None)
        if video_path is None:
            print(f"WARN: no video for {sid}", file=sys.stderr)
            continue

        print(f"Processing {sid}...", flush=True)
        engine = LaneEventEngine(profile)
        marking_ref = MarkingRef()

        cap = cv2.VideoCapture(str(video_path))
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 29.97
        step = max(1, int(round(fps_src / 10.0)))  # every 3rd frame → 10 fps
        frame_idx = 0
        mark_counter = 0
        frame_rows: list[dict] = []
        all_events: list[dict] = []
        t_max_s = float(args.minutes) * 60.0 if args.minutes else float("inf")
        last_mf = None

        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            t_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t_s > t_max_s:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            # Resize to 1280x720
            bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
            t_ns = int(t_s * 1e9)

            # CLRNet phone replica (vendored phone_pipeline_pc.clrnet_lanes, app crop top 0.17); errors propagate
            from adas_baselines.app.phone_lane import run_clrnet  # noqa: PLC0415
            lanes = run_clrnet(clrnet_sess, bgr) if clrnet_sess is not None else []

            # Marking every 3rd processed frame (voter state carries between runs, as on the phone)
            mark_counter += 1
            if mark_counter % 3 == 1 and lanes:
                last_mf = marking_ref.process(bgr, lanes, onnx_session=onnx_sess)

            # Ego indices for THIS frame's lanes (same egoGeometry rule as the marking); missing -> -1,
            # the engine still updates (trackers coast / state UNKNOWN) so time continuity is kept
            from adas_baselines.app.marking_ref import ego_geometry_indices  # noqa: PLC0415
            geo = ego_geometry_indices(lanes, 1280, 720) if lanes else None
            left_idx, right_idx = (geo[0], geo[1]) if geo is not None else (-1, -1)

            mk_left = last_mf.results["left"].voted if last_mf and "left" in last_mf.results else None
            mk_right = last_mf.results["right"].voted if last_mf and "right" in last_mf.results else None

            fe = engine.update(t_ns, lanes, left_idx, right_idx, mk_left, mk_right)
            row = {"t_s": t_s, **fe.to_dict()}
            # raw inputs kept so the engine can be re-run / audited without re-inferring CLRNet + C16
            row["lanes"] = [np.round(np.asarray(ln["pts"], dtype=np.float64), 1).tolist() for ln in lanes]
            row["ego_idx"] = [int(left_idx), int(right_idx)]
            row["mark"] = {
                side: (None if mk is None else {"type": getattr(mk, "type", None),
                                                "multiplicity": getattr(mk, "multiplicity", None),
                                                "color": getattr(mk, "color", None)})
                for side, mk in (("left", mk_left), ("right", mk_right))
            }
            frame_rows.append(row)
            all_events.extend(ev.to_dict() for ev in fe.events)

        cap.release()
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_frames_jsonl(frames_out, frame_rows)
        events_out.write_text(json.dumps(all_events, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {sid}: {len(frame_rows)} frames, {len(all_events)} events", flush=True)

    return 0


def cmd_candidates(args: argparse.Namespace) -> int:
    """Generate union of detector + IMU/GPS candidates."""
    run_dir = Path(args.run)
    drive_root = Path(args.drive_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_candidates: list[dict] = []

    for session_dir in sorted(run_dir.iterdir()):
        if not session_dir.is_dir():
            continue
        sid = session_dir.name

        # Detector events
        events_path = session_dir / "events.json"
        det_events: list[dict] = []
        if events_path.is_file():
            raw = json.loads(events_path.read_text(encoding="utf-8"))
            for ev in raw:
                det_events.append({
                    "session_id": sid,
                    "t_start_s": ev["timestamp_ns"] / 1e9,
                    "t_center_s": ev["timestamp_ns"] / 1e9,
                    "lat_disp_m": 3.5,  # placeholder (from detector, not IMU)
                    "source": "detector",
                    "event_type": ev.get("type"),
                    "severity": ev.get("severity"),
                })

        # IMU candidates from session imu.csv, gps.csv, frames.csv
        # Expected columns in imu.csv:  t_ns, gyro_x, gyro_y, gyro_z (rad/s)
        # Expected columns in gps.csv:  t_ns, speed_mps, bearing_deg
        # (integrate lateral displacement = speed * sin(heading from gyro-z))
        imu_cands: list[dict] = []
        imu_csv = drive_root / "Documents" / "LaneTeach" / sid / "imu.csv"
        gps_csv = drive_root / "Documents" / "LaneTeach" / sid / "gps.csv"
        if imu_csv.is_file() and gps_csv.is_file():
            try:
                import csv  # noqa: PLC0415
                with imu_csv.open(encoding="utf-8") as f:
                    imu_rows = list(csv.DictReader(f))
                with gps_csv.open(encoding="utf-8") as f:
                    gps_rows = list(csv.DictReader(f))
                if imu_rows and gps_rows:
                    t_imu = np.array([float(r["t_ns"]) / 1e9 for r in imu_rows])
                    gyro_z = np.array([float(r["gyro_z"]) for r in imu_rows])  # rad/s, left-positive
                    t_gps = np.array([float(r["t_ns"]) / 1e9 for r in gps_rows])
                    spd = np.array([float(r["speed_mps"]) for r in gps_rows])
                    # Interpolate speed to IMU timestamps
                    spd_interp = np.interp(t_imu, t_gps, spd)
                    dt = float(np.diff(t_imu).mean()) if len(t_imu) > 1 else 0.1
                    heading, lat_disp = integrate_imu(gyro_z, spd_interp, dt)
                    raw_cands = sliding_imu_candidates(t_imu, lat_disp, heading)
                    for c in raw_cands:
                        c["session_id"] = sid
                        imu_cands.append(c)
            except Exception as exc:
                print(f"WARN: IMU integration failed for {sid}: {exc}", file=sys.stderr)

        # Random windows (40 per split, seed 17, from protocol)
        # Use total session duration from frames
        frames_gz = session_dir / "frames.jsonl.gz"
        total_s = 0.0
        if frames_gz.is_file():
            rows = _read_frames_jsonl(frames_gz)
            if rows:
                total_s = rows[-1].get("t_s", 0.0)
        rwin_starts = random_windows(40, 6.0, total_s, seed=17)
        rwin_cands = [{"session_id": sid, "t_start_s": t, "t_center_s": t + 3.0,
                       "lat_disp_m": 0.0, "source": "random"} for t in rwin_starts]

        # Merge all sources for this session
        session_cands = merge_candidates([det_events, imu_cands, rwin_cands], merge_gap_s=3.0)
        all_candidates.extend(session_cands)

        # Generate contact sheets
        sheets_dir = out_dir / "sheets"
        sheets_dir.mkdir(exist_ok=True)
        video_cands = [
            drive_root / "Movies" / "LaneTeach" / f"LaneTeach_{sid}.mp4",  # LaneTeach 0.5.1 layout
            drive_root / "Documents" / "LaneTeach" / sid / f"{sid}.mp4",
            drive_root / f"{sid}.mp4",
        ]
        video_path = next((p for p in video_cands if p.is_file()), None)
        for cand in session_cands[:5]:  # limit to first 5 for speed
            t_c = cand.get("t_center_s") or cand.get("t_start_s", 0.0)
            t_ms = int(t_c * 1000)
            frames_fwd = _frames_for_window(video_path, t_c)
            sheet = make_contact_sheet(frames_fwd, label=f"{sid}@{t_c:.1f}s")
            try:
                import cv2  # noqa: PLC0415
                cv2.imwrite(str(sheets_dir / f"{sid}_{t_ms}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            except Exception:
                pass

    out_dir.mkdir(parents=True, exist_ok=True)
    cands_path = out_dir / "candidates.json"
    cands_path.write_text(json.dumps(all_candidates, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(all_candidates)} candidates to {cands_path}", flush=True)
    return 0


def cmd_labels(args: argparse.Namespace) -> int:
    """Document silver_labels.json format (reviewer writes the file)."""
    print(_SILVER_LABELS_SCHEMA)
    return 0


def cmd_review_page(args: argparse.Namespace) -> int:
    """Build self-contained HTML spot-check review page."""
    out_path = Path(args.out)
    labels_path = Path(args.labels)
    candidates_path = Path(args.candidates)
    sheets_dir = Path(args.sheets) if getattr(args, "sheets", None) else None
    html = build_review_page(labels_path, candidates_path, args.n, args.seed, sheets_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote review page to {out_path}", flush=True)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """Compute metrics + gates G1-G4."""
    repo_root = Path(__file__).resolve().parents[2]
    protocol = _load_protocol(repo_root)

    run_dir = Path(args.run)
    silver_path = Path(args.labels)
    candidates_path = Path(args.candidates) if args.candidates else None
    spot_path = Path(args.spot_check) if getattr(args, "spot_check", None) else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Aggregate all events
    all_events: list[dict] = []
    per_session: list[dict] = []
    for sdir in sorted(run_dir.iterdir()):
        if not sdir.is_dir():
            continue
        ep = sdir / "events.json"
        if ep.is_file():
            evs = json.loads(ep.read_text(encoding="utf-8"))
            all_events.extend(evs)
            per_session.append({"session_id": sdir.name, "n_events": len(evs)})

    events_tmp = out_dir / "_all_events.json"
    events_tmp.write_text(json.dumps(all_events, ensure_ascii=False), encoding="utf-8")

    metrics = compute_metrics(events_tmp, silver_path, candidates_path, spot_path)
    gates = score_gates(metrics, protocol)

    (out_dir / "metrics.json").write_text(json.dumps({**metrics, "gates": gates}, indent=2, ensure_ascii=False), encoding="utf-8")
    md = build_summary_md(metrics, gates, per_session)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    """G5 phone vs PC parity comparison."""
    phone_path = Path(args.phone)
    pc_path = Path(args.pc)
    out_path = Path(args.out)

    phone_results = json.loads(phone_path.read_text(encoding="utf-8")) if phone_path.is_file() else {}
    phone_events = phone_results.get("events", [])

    pc_rows = _read_frames_jsonl(pc_path) if pc_path.is_file() else []
    pc_events = [ev for row in pc_rows for ev in row.get("events", [])]
    pc_marking = [{"left": row.get("left"), "right": row.get("right")} for row in pc_rows]

    phone_marking = phone_results.get("marking_frames", None)
    stats = parity_stats(phone_events, pc_events, phone_marking, pc_marking)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def cmd_make_bench(args: argparse.Namespace) -> int:
    """Export ordered JPEG frames for phone A12 bench."""
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        print("ERROR: cv2 required", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = args.session
    drive_root = Path(args.drive_root) if args.drive_root else None
    repo_root = Path(__file__).resolve().parents[2]

    # Find video
    video_path = None
    if drive_root:
        cands = [
            drive_root / "Movies" / "LaneTeach" / f"LaneTeach_{sid}.mp4",  # LaneTeach 0.5.1 layout
            drive_root / "Documents" / "LaneTeach" / sid / f"{sid}.mp4",
            drive_root / f"{sid}.mp4",
        ]
        video_path = next((p for p in cands if p.is_file()), None)
    if video_path is None:
        print("WARN: video not found; writing empty manifest", file=sys.stderr)
        (out_dir / "manifest.json").write_text("{}", encoding="utf-8")
        return 0

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    step = max(1, int(round(fps / 10.0)))
    start_ms = args.start_s * 1000.0
    end_ms = start_ms + args.seconds * 1000.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start_ms)

    frame_list = []
    idx = 0
    fi = 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_ms > end_ms:
            break
        if fi % step != 0:
            fi += 1
            continue
        fi += 1
        bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
        fname = f"frame_{idx:05d}.jpg"
        cv2.imwrite(str(out_dir / fname), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frame_list.append({"frame_index": idx, "filename": fname, "pos_ms": pos_ms})
        idx += 1

    cap.release()
    manifest = {"session_id": sid, "frames": frame_list, "fps_target": 10}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {idx} frames to {out_dir}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with subcommands."""
    ap = argparse.ArgumentParser(
        description="Offline A73 lane-event evaluation (crossing_v1). "
                    "Protocol: configs/validation/lane_events_protocol_v1.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="subcommand", help="subcommand")

    # --- run ---
    p_run = sub.add_parser("run", help="Decode MP4 sessions and run lane-event pipeline")
    p_run.add_argument("--sessions", required=True,
                       help="comma-separated session IDs, or 'dev' or 'test'")
    p_run.add_argument("--drive-root", required=True, metavar="DIR",
                       help="root of A73 drive data (contains Documents/LaneTeach/)")
    p_run.add_argument("--profiles", required=True, metavar="DIR",
                       help="directory with per-session camera-profile-v1 JSON files")
    p_run.add_argument("--clrnet", required=True, metavar="ONNX",
                       help="CLRNet-R18 ONNX model path")
    p_run.add_argument("--marking", required=True, metavar="ONNX",
                       help="marking C16 ensemble ONNX model path")
    p_run.add_argument("--out", required=True, metavar="DIR",
                       help="output directory (per-session sub-dirs)")
    p_run.add_argument("--minutes", type=float, default=None,
                       help="limit processing to first N minutes per session")

    # --- candidates ---
    p_cands = sub.add_parser("candidates",
                              help="Merge detector events + IMU/GPS candidates; generate contact sheets")
    p_cands.add_argument("--run", required=True, metavar="DIR",
                         help="output directory from 'run' subcommand")
    p_cands.add_argument("--drive-root", required=True, metavar="DIR")
    p_cands.add_argument("--out", required=True, metavar="DIR")

    # --- labels ---
    p_labels = sub.add_parser("labels",
                               help="Document silver_labels.json format (reviewer writes the file)")

    # --- review-page ---
    p_review = sub.add_parser("review-page",
                               help="Build self-contained HTML spot-check review page")
    p_review.add_argument("--labels", required=True, metavar="JSON")
    p_review.add_argument("--candidates", required=True, metavar="JSON")
    p_review.add_argument("--n", type=int, default=20,
                           help="number of random windows")
    p_review.add_argument("--seed", type=int, default=17)
    p_review.add_argument("--sheets", metavar="DIR", default=None,
                           help="directory containing contact-sheet JPEGs")
    p_review.add_argument("--out", required=True, metavar="HTML")

    # --- score ---
    p_score = sub.add_parser("score", help="Compute metrics + gates G1-G4")
    p_score.add_argument("--run", required=True, metavar="DIR")
    p_score.add_argument("--candidates", default=None, metavar="JSON")
    p_score.add_argument("--labels", required=True, metavar="JSON")
    p_score.add_argument("--spot-check", default=None, metavar="JSON")
    p_score.add_argument("--protocol", default=None, metavar="JSON",
                          help="protocol JSON (default: configs/validation/lane_events_protocol_v1.json)")
    p_score.add_argument("--out", required=True, metavar="DIR")

    # --- parity ---
    p_parity = sub.add_parser("parity", help="G5 phone vs PC parity comparison")
    p_parity.add_argument("--phone", required=True, metavar="JSON",
                           help="phone bench results.json")
    p_parity.add_argument("--pc", required=True, metavar="JSONL.GZ",
                           help="PC frames.jsonl.gz from 'run' subcommand")
    p_parity.add_argument("--out", required=True, metavar="JSON")

    # --- make-bench ---
    p_bench = sub.add_parser("make-bench",
                              help="Export ordered JPEG frames for phone A12 bench")
    p_bench.add_argument("--session", required=True, metavar="ID")
    p_bench.add_argument("--drive-root", required=True, metavar="DIR")
    p_bench.add_argument("--start-s", type=float, default=0.0)
    p_bench.add_argument("--seconds", type=float, default=180.0)
    p_bench.add_argument("--out", required=True, metavar="DIR")

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand is None:
        parser.print_help()
        return 0
    handlers = {
        "run": cmd_run,
        "candidates": cmd_candidates,
        "labels": cmd_labels,
        "review-page": cmd_review_page,
        "score": cmd_score,
        "parity": cmd_parity,
        "make-bench": cmd_make_bench,
    }
    fn = handlers.get(args.subcommand)
    if fn is None:
        parser.print_help()
        return 1
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
