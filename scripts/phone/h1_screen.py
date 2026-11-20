"""amendment_12 H1 screening table: per run (10-minute S7 + htp_perf) on minutes 2-10 of the run (metrics.csv / thermal.csv t_ns):
mean power_mw, frame / object / lane Hz, lane_infer_ms p50, battery max (whole run), worst thermal status, htp_perf (run.json fps_config)
and lane_htp_perf (headless.json). Choice rule (registered): the lowest mean power among the non-burst values with frame, object and lane
Hz >= 0.95 x burst; none -> H1 dropped.

  python scripts/phone/h1_screen.py --runs-root E:/adastest_data/runs/amend12_h1 --out h1_screen.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

ORDER = ["NONE", "LIGHT", "MODERATE", "SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN"]


def _f(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def summarize(run: Path, lo_min: float = 2.0, hi_min: float = 10.0) -> dict:
    m = list(csv.DictReader(open(run / "metrics.csv", newline="")))
    t0 = int(m[0]["t_ns"])
    lo, hi = t0 + lo_min * 60e9, t0 + hi_min * 60e9
    win = [r for r in m if lo <= int(r["t_ns"]) < hi]
    dur = (hi - lo) / 1e9
    det = sum(1 for r in win if (_f(r["det_ms"]) or 0) > 0)
    seqs = {r["lane_seq"] for r in win if r.get("lane_seq") not in ("", None, "0")}
    infer = [_f(r["lane_infer_ms"]) for r in win if _f(r.get("lane_infer_ms")) is not None]
    th = list(csv.DictReader(open(run / "thermal.csv", newline="")))
    # thermal.csv t_ns is another clock than metrics.csv: the same minutes relative to its own first row
    tt0 = int(th[0]["t_ns"])
    pw = [_f(r["power_mw"]) for r in th if tt0 + lo_min * 60e9 <= int(r["t_ns"]) < tt0 + hi_min * 60e9 and _f(r["power_mw"]) is not None]
    batt = max(_f(r["battery_temp_c"]) or 0 for r in th)
    worst = max((r["thermal_status"] for r in th), key=lambda s: ORDER.index(s) if s in ORDER else -1)
    rj = json.load(open(run / "run.json"))
    hj = json.load(open(run / "headless.json")) if (run / "headless.json").exists() else {}
    return {"run": run.name, "htp_perf": rj["settings"]["headless"]["fps_config"].get("htp_perf"), "lane_htp_perf": hj.get("lane_htp_perf"),
            "lane_backend": hj.get("lane_backend"), "power_mw_mean": float(np.mean(pw)) if pw else None, "frame_hz": len(win) / dur,
            "det_hz": det / dur, "lane_hz": len(seqs) / dur, "lane_infer_p50_ms": float(np.median(infer)) if infer else None,
            "battery_max_c": batt, "worst_status": worst}


def choose(rows: list[dict]) -> dict:
    base = next((r for r in rows if r["htp_perf"] == "burst"), None)
    if base is None:
        return {"choice": None, "reason": "no burst run"}
    ok = [r for r in rows if r["htp_perf"] != "burst" and all(r[k] >= 0.95 * base[k] for k in ("frame_hz", "det_hz", "lane_hz"))]
    if not ok:
        return {"choice": None, "reason": "no non-burst value keeps frame / object / lane Hz >= 0.95 x burst -> H1 dropped"}
    best = min(ok, key=lambda r: r["power_mw_mean"])
    return {"choice": best["htp_perf"], "power_vs_burst": best["power_mw_mean"] / base["power_mw_mean"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    runs = sorted(Path(p) for p in glob.glob(os.path.join(a.runs_root, "H1_*", "P", "*")) if Path(p, "DONE").exists())
    rows = [summarize(r) for r in runs]
    res = {"rows": rows, **choose(rows)}
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("choice:", res.get("choice"), res.get("reason", ""), res.get("power_vs_burst", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
