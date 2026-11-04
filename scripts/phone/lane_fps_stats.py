"""Stats and lane-event comparison for phone_lane_fps_protocol_v1 (docs/reports/lane/phone_lane_fps_protocol_v1.json).

  python scripts/phone/lane_fps_stats.py stats <run_dir> [<run_dir> ...] [--out stats.json]
  python scripts/phone/lane_fps_stats.py events <run_a> <run_b>        # gate G3, a = reference (sync, same model)

A run dir is one pulled AdasProto log (metrics.csv, events.csv, thermal.csv, run.json, thermal_host.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

EVENT_TOL_MS = 500.0  # protocol G3: +-0.5 s video time
THERMAL_NAMES = {0: "NONE", 1: "LIGHT", 2: "MODERATE", 3: "SEVERE", 4: "CRITICAL", 5: "EMERGENCY", 6: "SHUTDOWN"}


def _rows(p: Path) -> list[dict]:
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def stats(run: Path) -> dict:
    m = _rows(run / "metrics.csv")
    t = [int(r["t_ns"]) for r in m]
    t0 = t[0]
    per_min: dict[int, int] = {}
    for x in t:
        per_min[(x - t0) // 60_000_000_000] = per_min.get((x - t0) // 60_000_000_000, 0) + 1
    meta0 = json.loads((run / "run.json").read_text(encoding="utf-8"))
    dur_s = int((meta0.get("settings", {}).get("headless") or {}).get("duration_s") or 0)
    # amendment 3: minutes over the requested duration (SEVERE minutes without frames count as 0)
    last = dur_s // 60 if dur_s else (t[-1] - t0) // 60_000_000_000
    fps_min = [per_min.get(k, 0) / 60.0 for k in range(last)]  # last partial minute dropped
    det = [float(r["det_ms"]) for r in m]
    lane = [float(r["lane_ms"]) for r in m if float(r["lane_ms"] or 0) > 0]
    age = [float(r["lane_age_ms"]) for r in m if r.get("lane_age_ms")]
    host = _rows(run / "thermal_host.csv") if (run / "thermal_host.csv").exists() else []
    status_s: dict[str, float] = {}
    for h in host:
        if h["thermal_status"] == "":
            continue
        k = THERMAL_NAMES.get(int(h["thermal_status"]), h["thermal_status"])
        status_s[k] = status_s.get(k, 0.0) + 10.0
    ap = [float(h["AP_c"]) for h in host if h.get("AP_c")]
    skin = [float(h["SKIN_c"]) for h in host if h.get("SKIN_c")]
    # SEVERE pauses inference: gaps > 2 s between inferred frames
    gaps = [(b - a) / 1e9 for a, b in zip(t, t[1:]) if (b - a) / 1e9 > 2.0]
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    return {
        "run": run.name,
        "headless": meta.get("settings", {}).get("headless"),
        "frames": len(m),
        "span_s": (t[-1] - t0) / 1e9,
        "fps_overall": (len(m) - 1) / ((t[-1] - t0) / 1e9),
        "fps_10min": len(m) / dur_s if dur_s else None,
        "fps_min_p50": statistics.median(fps_min) if fps_min else None,
        "fps_min_p10": _pct(fps_min, 0.10),
        "fps_per_minute": fps_min,
        "fps_first_2min": sum(per_min.get(k, 0) for k in (0, 1)) / 120.0,  # amendment 2: before thermal throttling
        "det_ms_p50": _pct(det, 0.5), "det_ms_p95": _pct(det, 0.95),
        "lane_results": len(lane),
        "lane_ms_p50": _pct(lane, 0.5), "lane_ms_p95": _pct(lane, 0.95),
        "lane_age_ms_p50": _pct(age, 0.5), "lane_age_ms_p95": _pct(age, 0.95),
        "lane_results_per_s": len(lane) / ((t[-1] - t0) / 1e9),
        "dropped_frames": int(m[-1].get("dropped_frames") or 0),
        "thermal_status_s": status_s,
        "severe_s": sum(v for k, v in status_s.items() if k in ("SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN")),
        "pause_gaps_s": sum(gaps),
        "ap_c_max": max(ap) if ap else None, "skin_c_max": max(skin) if skin else None,
        "lane_events": len(lane_events(run)),
    }


def lane_events(run: Path) -> list[dict]:
    """lane_event rows of events.csv with video time (video_ms of the metrics row with the same t_ns)."""
    vid = {r["t_ns"]: float(r["video_ms"]) for r in _rows(run / "metrics.csv") if r.get("video_ms")}
    out = []
    for e in _rows(run / "events.csv"):
        if e["kind"] != "lane_event":
            continue
        if e["t_ns"] not in vid:
            raise SystemExit(f"{run}: lane_event t_ns {e['t_ns']} has no metrics row")
        kind, side, sev = (e["detail"].split(";") + ["", ""])[:3]
        out.append({"t_ms": vid[e["t_ns"]], "kind": kind, "side": side, "severity": sev})
    return out


def _match(a: list[dict], b: list[dict]) -> tuple[int, list[dict]]:
    used, n, unmatched_b = set(), 0, []
    for x in a:
        best = None
        for j, y in enumerate(b):
            if j in used or y["kind"] != x["kind"] or abs(y["t_ms"] - x["t_ms"]) > EVENT_TOL_MS:
                continue
            if best is None or abs(y["t_ms"] - x["t_ms"]) < abs(b[best]["t_ms"] - x["t_ms"]):
                best = j
        if best is not None:
            used.add(best)
            n += 1
    unmatched_b = [y for j, y in enumerate(b) if j not in used]
    return n, unmatched_b


def compare_events(a_dir: Path, b_dir: Path) -> dict:
    a, b = lane_events(a_dir), lane_events(b_dir)
    # both runs replay the same clip but may cover different video spans: compare on the common span
    va = [float(r["video_ms"]) for r in _rows(a_dir / "metrics.csv") if r.get("video_ms")]
    vb = [float(r["video_ms"]) for r in _rows(b_dir / "metrics.csv") if r.get("video_ms")]
    lo, hi = max(min(va), min(vb)), min(max(va), max(vb))
    a = [e for e in a if lo <= e["t_ms"] <= hi]
    b = [e for e in b if lo <= e["t_ms"] <= hi]
    n, new_in_b = _match(a, b)
    denom = max(len(a), len(b))
    rate = n / denom if denom else 1.0
    new_viol = [e for e in new_in_b if "VIOLATION" in (e["kind"] + e["severity"]).upper()]
    return {"ref": a_dir.name, "run": b_dir.name, "video_span_ms": [lo, hi], "ref_events": len(a), "run_events": len(b),
            "matched": n, "match_rate": rate, "new_violation_events": new_viol,
            "G3_pass": rate >= 0.95 and not new_viol}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("runs", nargs="+", type=Path)
    s.add_argument("--out", type=Path)
    e = sub.add_parser("events")
    e.add_argument("ref", type=Path)
    e.add_argument("run", type=Path)
    p = sub.add_parser("parity")   # gate G1 (e5_phone_bench.score_lane: all lanes matched per image)
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--phone", type=Path, required=True)
    p.add_argument("--replica", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "parity":
        import e5_phone_bench as EB
        load = lambda q: json.loads(q.read_text(encoding="utf-8"))
        r = EB.score_lane(load(args.phone), load(args.replica), args.set)
        r["G1_pass"] = r["all_lanes_match_rate"] >= 0.95
        print(json.dumps(r))
        return
    if args.cmd == "stats":
        res = [stats(r) for r in args.runs]
        txt = json.dumps(res, indent=2)
        if args.out:
            args.out.write_text(txt, encoding="utf-8")
        for r in res:
            print(f"{r['run']}: fps_min_p50={r['fps_min_p50']} det_p50={r['det_ms_p50']:.1f} lane_p50={r['lane_ms_p50']} "
                  f"age_p50/p95={r['lane_age_ms_p50']}/{r['lane_age_ms_p95']} severe_s={r['severe_s']} events={r['lane_events']}")
    else:
        print(json.dumps(compare_events(args.ref, args.run), indent=2))


if __name__ == "__main__":
    main()
