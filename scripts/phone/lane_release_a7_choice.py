"""Step A7 of docs/reports/lane/phone_lane_release_protocol_v1.json: pick lane threads/spin by mJ per lane result.

  python scripts/phone/lane_release_a7_choice.py --stream-dir D:/FA26AI71_lane_phone/runs_rel/stream --out a7_choice.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane_fps_stats as lfs  # noqa: E402

WIN = (4, 10)  # minutes 5-10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = {}
    for d in sorted(a.stream_dir.iterdir()):
        mt = re.search(r"_A7_(xnnpack\d)_spin(on|off)_attempt1$", d.name)
        if not mt or not (d / "metrics.csv").exists():
            continue
        s = lfs.stats(d)
        m = lfs._rows(d / "metrics.csv")
        pm = lfs.lane_results_per_minute(m, int(m[0]["t_ns"]), len(s["fps_per_minute"]))
        rows[(mt.group(1), mt.group(2))] = {
            "run": d.name, "lane_rps_win": statistics.mean(pm[WIN[0]:WIN[1]]), "mj_per_lane": s["mj_per_lane"],
            "power_mw_mean": s["power_mw_mean"], "usb_powered_any": s["usb_powered_any"],
            "lane_infer_ms_p50": (s["stages_ms"].get("lane_infer_ms") or {}).get("p50"),
        }
    ref = rows.get(("xnnpack4", "on"))
    if ref is None or any(r["mj_per_lane"] is None or r["usb_powered_any"] for r in rows.values()):
        choice = {"lane_threads": "xnnpack4", "lane_spin": "on", "reason": "incomplete or USB-powered A7 runs: keep default"}
    else:
        ok = {k: r for k, r in rows.items() if r["lane_rps_win"] >= 0.95 * ref["lane_rps_win"]}
        best = min(ok.values(), key=lambda r: r["mj_per_lane"])["mj_per_lane"]
        # tie within 3 %: fewer threads, then spin on
        tied = [k for k, r in ok.items() if r["mj_per_lane"] <= best * 1.03]
        t, s = sorted(tied, key=lambda k: (int(k[0][-1]), k[1] != "on"))[0]
        choice = {"lane_threads": t, "lane_spin": s, "reason": "lowest mJ/lane (tie 3 %: fewer threads, spin on) with lane/s >= 0.95 x xnnpack4 spin on"}
    out = {**choice, "runs": {f"{k[0]}_spin{k[1]}": r for k, r in rows.items()}}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
