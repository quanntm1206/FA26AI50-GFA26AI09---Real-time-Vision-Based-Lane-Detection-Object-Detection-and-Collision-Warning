"""Collect every pulled AdasTest run into docs/reports/app/app_test_v1.json (app_test_protocol_v1, groups A / C / F).

A run folder = files/AdasTest/<stamp>/ pulled from the phone (run.json, headless.json, summary.json, metrics.csv, thermal.csv,
tracks.csv). Each run is counted as valid or as a protocol deviation, never dropped silently:
  incomplete   no DONE marker or no summary.json
  powered      run.json settings.usb_powered or settings.charging true (thermal / battery numbers not comparable)
  lane_not_gpu lane_model ufldv2s800_gpu[_fp32] but lane_backend != gpu (does not count for student gate G5)
Config key = lane_model (or off) x det_variant x range x ttc. Per config: per-run values and mean of fps_5_20min, det / lane /
total p50 + p95, t_moderate / t_severe, battery %/min, battery temp max.

  python scripts/phone/app_test_summarize.py --runs E:/adastest_data/runs/groupA E:/adastest_data/runs/groupC --out docs/reports/app/app_test_v1.json
"""

import argparse
import json
from pathlib import Path


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


SEVERE_OR_WORSE = {"SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN"}


def thermal_times(d: Path, rj: dict):
    """First MODERATE-or-worse / SEVERE-or-worse time in s since the first metrics row. metrics.csv t_ns = System.nanoTime,
    thermal.csv t_ns = elapsedRealtimeNanos; run.json clock_* (read at the same instant) gives the offset between them.
    (The on-phone summary.json of app 0.5.1-adastest mixed the two clocks.)"""
    import csv
    if not (d / "metrics.csv").is_file() or not (d / "thermal.csv").is_file() or "clock_nano_time_ns" not in rj:
        return None, None
    with open(d / "metrics.csv", encoding="utf-8") as f:
        first = next(csv.DictReader(f), None)
    if not first:
        return None, None
    off = int(rj["clock_elapsed_realtime_ns"]) - int(rj["clock_nano_time_ns"])
    t0 = int(first["t_ns"]) + off
    mod = sev = None
    with open(d / "thermal.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = (int(r["t_ns"]) - t0) / 1e9
            s = r["thermal_status"]
            if mod is None and (s == "MODERATE" or s in SEVERE_OR_WORSE):
                mod = t
            if sev is None and s in SEVERE_OR_WORSE:
                sev = t
    return mod, sev


def run_record(d: Path) -> dict:
    rj, head, summ = load(d / "run.json") or {}, load(d / "headless.json") or {}, load(d / "summary.json")
    if summ is not None:
        summ = dict(summ)
        summ["t_moderate_s"], summ["t_severe_s"] = thermal_times(d, rj)
    st = rj.get("settings", {})
    rc = head.get("run_config") or st.get("run_config") or {}
    lane = "off" if head.get("lane") == "off" else head.get("lane_model", "?")
    det = head.get("det_variant") or "544x960_fp16"
    flags = []
    if not (d / "DONE").is_file() or summ is None:
        flags.append("incomplete")
    if st.get("usb_powered") or st.get("charging"):
        flags.append("powered")
    lane_backend = (summ or {}).get("lane_backend") or head.get("lane_backend")
    if lane.startswith("ufldv2s800_gpu") and lane_backend != "gpu":
        flags.append("lane_not_gpu")
    return {"dir": d.name, "group": d.parent.name, "video": head.get("video"), "lane": lane, "det": det,
            "range": rc.get("range", "app"), "ttc": rc.get("ttc", "app"), "thermal_policy": head.get("thermal_policy"),
            "lane_backend": lane_backend, "detector_backend": head.get("detector_backend"), "flags": flags,
            "valid": not flags, "summary": summ}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def aggregate(runs: list) -> dict:
    out = {}
    for r in runs:
        key = f"lane={r['lane']},det={r['det']},range={r['range']},ttc={r['ttc']}"
        c = out.setdefault(key, {"lane": r["lane"], "det": r["det"], "range": r["range"], "ttc": r["ttc"], "runs": [], "n_valid": 0})
        s = r["summary"] or {}
        g = lambda k, sub=None: (s.get(k) or {}).get(sub) if sub else s.get(k)  # noqa: E731
        c["runs"].append({"dir": r["dir"], "valid": r["valid"], "flags": r["flags"], "fps_5_20min": g("fps_5_20min"),
                          "fps_all": g("fps_all"), "det_p50": g("det_ms", "p50"), "det_p95": g("det_ms", "p95"),
                          "lane_p50": g("lane_ms", "p50"), "lane_p95": g("lane_ms", "p95"), "total_p50": g("total_ms", "p50"),
                          "total_p95": g("total_ms", "p95"), "t_moderate_s": g("t_moderate_s"), "t_severe_s": g("t_severe_s"),
                          "battery_pct_per_min": g("battery_pct_per_min"), "battery_temp_max_c": g("battery_temp_max_c"),
                          "ego_lane_frac": g("ego_lane_frac"), "lane_events": g("lane_events")})
        c["n_valid"] += r["valid"]
    for c in out.values():
        valid = [x for x in c["runs"] if x["valid"]]
        c["mean_valid"] = {k: mean([x[k] for x in valid]) for k in
                           ("fps_5_20min", "fps_all", "det_p50", "det_p95", "lane_p50", "total_p50", "total_p95",
                            "t_moderate_s", "t_severe_s", "battery_pct_per_min", "battery_temp_max_c", "ego_lane_frac")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="group folders, each with one sub-folder per run")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = [run_record(d) for g in a.runs for d in sorted(g.iterdir()) if (d / "run.json").is_file()]
    res = {"version": "app_test_v1", "n_runs": len(runs), "n_valid": sum(r["valid"] for r in runs),
           "n_deviation": sum(not r["valid"] for r in runs),
           "deviations": [{"dir": r["dir"], "flags": r["flags"]} for r in runs if not r["valid"]],
           "configs": aggregate(runs), "runs": [{k: v for k, v in r.items() if k != "summary"} for r in runs]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"runs {res['n_runs']} valid {res['n_valid']} deviation {res['n_deviation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
