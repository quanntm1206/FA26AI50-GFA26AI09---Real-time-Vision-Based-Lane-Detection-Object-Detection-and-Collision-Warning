"""amendment 59 step 7: parity of an ABBA B run (app onset_gate=s12) with the Python replay of the same run.

  python scripts/phone/s12_run_parity.py --run E:/adastest_data/runs/abba_s12/B_r1 --out E:/adastest_data/runs/abba_s12/B_r1_parity.json

The app blocks are the `S12_BLOCK` rows of events.csv (track id, t_ns -> the tracks.csv row of that frame). The Python blocks are the lead onsets that
warn_rules_replay.mirror lowers to level 0 with S12:m=M on the SAME tracks.csv (ego csv of ego_signals.py, offline calibration, road.csv built here by
osm_divided from the gps.csv and the osm_area.json), onset = previous lead row of the track at level 0. Reported: counts, exact (video_ms, track) agreement
and agreement within +-TOL_MS on the same track (the app and the mirror can start a warning one frame apart), plus the divided fraction of the lead rows.
Differences are expected where the app's online calibration and its live fused ego speed differ from the offline calibration / ego csv.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osm_divided as od  # noqa: E402
import warn_rules_replay as wr  # noqa: E402

TOL_MS = 150.0
DEFAULT_AREA = "E:/week_runs/a59/osm_area.json"
DEFAULT_EGO_DIR = "E:/week_runs/ego"
DEFAULT_CALIB = "E:/week_runs/a58/calib_a73_t11.json"


def app_blocks(run: Path) -> set[tuple[int, int]]:
    """{(video_ms, track_id)} of the S12_BLOCK events of the run (events.csv t_ns, kind, detail `track=<id>;...`)."""
    ev = pd.read_csv(run / "events.csv")
    ev = ev[ev["kind"] == "S12_BLOCK"]
    if ev.empty:
        return set()
    tr = pd.read_csv(run / "tracks.csv", usecols=["t_ns", "video_ms", "track_id", "is_lead"])
    tr = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1]
    key = {(int(t), int(i)): int(v) for t, v, i in zip(tr["t_ns"], tr["video_ms"], tr["track_id"]) if np.isfinite(v)}
    out = set()
    for t, d in zip(ev["t_ns"], ev["detail"]):
        m = re.search(r"track=(\d+)", str(d))
        if m and (int(t), int(m.group(1))) in key:
            out.add((key[(int(t), int(m.group(1)))], int(m.group(1))))
    return out


def python_blocks(tr: pd.DataFrame, params: dict, ego: pd.DataFrame, calib: dict, road: pd.DataFrame, m: float) -> set[tuple[int, int]]:
    """{(video_ms, track_id)} of the lead onsets S12 lowers to level 0 in the mirror of `tr`."""
    trm = wr.attach_ego(tr.reset_index(drop=True), ego)
    base, _ = wr.mirror(trm, params, "base", "all")
    sup = wr.parse_suppress(f"S12:m={m:g}")
    s12, _ = wr.mirror(trm, params, "base", "all", wr.U1_Z, sup, calib, None, road)
    tid = pd.to_numeric(trm["track_id"], errors="coerce").to_numpy(float)
    vm = pd.to_numeric(trm["video_ms"], errors="coerce").to_numpy(float)
    lead = np.nan_to_num(pd.to_numeric(trm["is_lead"], errors="coerce").to_numpy(float)) == 1
    prev: dict[int, int] = {}
    out = set()
    for i in range(len(trm)):
        if not lead[i] or not np.isfinite(tid[i]):
            continue
        k = int(tid[i])
        if base[i] >= 1 and prev.get(k, 0) == 0 and s12[i] == 0:
            out.add((int(round(vm[i])), k))
        prev[k] = int(s12[i])
    return out


def compare(app: set, py: set, tol_ms: float = TOL_MS) -> dict:
    """Exact and +-tol_ms (same track) agreement of two sets of (video_ms, track_id)."""
    exact = app & py

    def near(a: tuple[int, int], pool: set) -> bool:
        return any(t == a[1] and abs(v - a[0]) <= tol_ms for v, t in pool)

    app_in_py = sum(near(a, py) for a in app)
    py_in_app = sum(near(p, app) for p in py)
    union = len(app | py)
    return {"app_blocks": len(app), "python_blocks": len(py), "exact_both": len(exact), "exact_jaccard": (len(exact) / union) if union else 1.0,
            "tol_ms": tol_ms, "app_with_python_match": int(app_in_py), "python_with_app_match": int(py_in_app),
            "tol_agreement": ((app_in_py + py_in_app) / (len(app) + len(py))) if (app or py) else 1.0,
            "only_app": sorted(app - py)[:50], "only_python": sorted(py - app)[:50]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="pulled B run folder (tracks.csv, events.csv, headless.json)")
    ap.add_argument("--gps", type=Path, default=None, help="gps.csv with lat, lon, speed_mps, bearing_deg, video_ms; default: LaneTeach gps of the run's segment")
    ap.add_argument("--area", type=Path, default=Path(DEFAULT_AREA))
    ap.add_argument("--ego-dir", type=Path, default=Path(DEFAULT_EGO_DIR))
    ap.add_argument("--calib", type=Path, default=Path(DEFAULT_CALIB))
    ap.add_argument("--m", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    head = json.loads((a.run / "headless.json").read_text(encoding="utf-8"))
    sid = re.search(r"LaneTeach_(\d{8}_\d{6})", str(head.get("video", "")))
    if not sid:
        raise ValueError(f"cannot read the segment id from headless.json video {head.get('video')!r}")
    sid = sid.group(1)
    rc = {}
    if (a.run / "run.json").is_file():
        rc = (json.loads((a.run / "run.json").read_text(encoding="utf-8")).get("settings", {}) or {}).get("run_config", {}) or {}
    if rc.get("onset_gate") not in (None, "s12"):
        raise ValueError(f"run {a.run} has onset_gate={rc.get('onset_gate')}, not s12")
    gps = od.read_gps(a.gps or Path(od.GPS_ROOT) / sid / "gps.csv")
    area = json.loads(a.area.read_text(encoding="utf-8"))
    bb = area["meta"]["bbox"]
    index = od.WayIndex(area["ways"], (bb["lat_min"] + bb["lat_max"]) / 2.0, (bb["lon_min"] + bb["lon_max"]) / 2.0)
    fixes = od.match_fixes(gps, index)
    tr = pd.read_csv(a.run / "tracks.csv")
    road = od.road_rows(fixes, od.lead_video_ms(a.run / "tracks.csv"))
    ego = pd.read_csv(a.ego_dir / f"a73_{sid}.csv")
    calib = json.loads(a.calib.read_text(encoding="utf-8"))[sid]
    py = python_blocks(tr, wr.load_params(), ego, calib, road, a.m)
    app = app_blocks(a.run)
    res = {"run": str(a.run), "segment": sid, "m": a.m, "lead_rows_divided": float(road.divided.mean()) if len(road) else None,
           "gate_in_run_json": rc.get("onset_gate"), **compare(app, py)}
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
