"""Pick the E2 segments from GPS only (protocols/protocol_e2_phone.json), before any video frame is looked at.

  python scripts/08_pick_segments.py [--meta-dir <A73_META>] [--date 20261004]

60 s windows on a 1 s grid over each session's gps.csv (speed interpolated by adas.ego_speed.EgoSpeed), sessions in
name order; the first window that satisfies each rule wins. Writes outputs/<utc>_segments.json.
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import load_config  # noqa: E402
from adas.ego_speed import EgoSpeed  # noqa: E402

WIN_S = 60


def windows(e: EgoSpeed):
    t0, t1 = e.t[0] / 1000.0, e.t[-1] / 1000.0
    for s in np.arange(np.ceil(t0), t1 - WIN_S + 1e-9, 1.0):
        v = [e.at(1000.0 * (s + k)) for k in range(WIN_S + 1)]
        if any(x is None for x in v):
            continue
        yield float(s), np.array(v) * 3.6  # km/h


RULES = {
    "S1_cruise": lambda k: np.median(k) >= 30 and k.min() >= 20,
    "S2_stop_go": lambda k: (k < 5).sum() >= 10 and (k > 20).sum() >= 10,
    "S3_urban": lambda k: 10 <= np.median(k) < 30,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--meta-dir",
        default=os.environ.get("A73_META", "{drive}/adas/a73/laneteach_meta"),
    )
    ap.add_argument("--date", default="20261004")
    a = ap.parse_args()
    meta = Path(a.meta_dir.replace("{drive}", HERE.anchor.rstrip("\\/")))
    sessions = sorted(
        p.name
        for p in meta.iterdir()
        if p.name.startswith(a.date) and (p / "gps.csv").exists()
    )
    picked = {}
    for ses in sessions:
        e = EgoSpeed(meta / ses / "gps.csv")
        if len(e) < WIN_S:
            continue
        for s, k in windows(e):
            for name, rule in RULES.items():
                if name in picked or not rule(k):
                    continue
                if name == "S3_urban" and "S2_stop_go" in picked:
                    p2 = picked["S2_stop_go"]
                    if p2["session"] == ses and abs(p2["start_s"] - s) < WIN_S:
                        continue
                picked[name] = {
                    "session": ses,
                    "start_s": s,
                    "dur_s": WIN_S,
                    "speed_kmh_median": float(np.median(k)),
                    "speed_kmh_min": float(k.min()),
                    "speed_kmh_max": float(k.max()),
                }
        if len(picked) == len(RULES):
            break
    if "S1_cruise" in picked:
        picked["soak"] = {**picked["S1_cruise"], "dur_s": 600}
    cfg = load_config()
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_segments.json"
    out.write_text(
        json.dumps(
            {
                "rule": "protocols/protocol_e2_phone.json",
                "sessions_scanned": sessions,
                "segments": picked,
            },
            indent=1,
        )
    )
    print(json.dumps(picked, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
