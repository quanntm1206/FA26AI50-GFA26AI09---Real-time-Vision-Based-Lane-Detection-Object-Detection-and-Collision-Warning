"""Aggregate repeated stream runs for docs/reports/lane/phone_lane_release_protocol_v1.json.

  python scripts/phone/lane_release_stats.py --stream-dir D:/FA26AI71_lane_phone/runs_rel/stream \
      --out docs/reports/lane/phone_lane_release_v1

Run dirs are push_bench stream outputs named stream_..._<tag>_r<k>_attempt1, with tag in CONFIGS. Per run: mean FPS and
lane results/s over minutes 5-20 (WINDOW), L3 safety; per config: mean +- 95 % CI (t distribution) across runs.
Writes <out>.json and <out>/{fps_per_minute,lane_rps_per_minute}.png (charts from the JSON numbers).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane_fps_stats as lfs  # noqa: E402

CONFIGS = ["baseline", "A", "Aplus", "Aplus_v7"]  # pre-registered order; baseline = reference for CI comparison
WINDOW = (4, 20)  # minute indexes 4..19 = minutes 5-20
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci(xs: list[float]) -> dict:
    n = len(xs)
    if n == 0:
        return {"n": 0}
    m = statistics.mean(xs)
    if n == 1:
        return {"n": 1, "mean": m, "lo": None, "hi": None}
    h = T95.get(n - 1, 1.96) * statistics.stdev(xs) / n ** 0.5
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h}


def run_metrics(run: Path) -> dict:
    s = lfs.stats(run)
    m = lfs._rows(run / "metrics.csv")
    n_min = len(s["fps_per_minute"])
    lane_pm = lfs.lane_results_per_minute(m, int(m[0]["t_ns"]), n_min)
    a, b = WINDOW[0], min(WINDOW[1], n_min)
    th = lfs._rows(run / "thermal.csv") if (run / "thermal.csv").exists() else []
    bat = [float(r["battery_temp_c"]) for r in th if r.get("battery_temp_c")]
    dur = len(s["fps_per_minute"]) * 60
    l3 = (s["thermal_status_s"].get("CRITICAL", 0) == 0 and (max(bat) if bat else 0) < 45.0
          and s["span_s"] >= 0.98 * dur and min(s["fps_per_minute"] or [0]) > 0)
    return {
        "run": run.name, "fps_win": statistics.mean(s["fps_per_minute"][a:b]) if b > a else None,
        "lane_rps_win": statistics.mean(lane_pm[a:b]) if b > a else None,
        "fps_per_minute": s["fps_per_minute"], "lane_rps_per_minute": lane_pm, "L3": l3,
        "battery_c_max": max(bat) if bat else None,
        **{k: s[k] for k in ("det_ms_p50", "det_ms_p95", "lane_ms_p50", "lane_ms_p95", "lane_age_ms_p50", "lane_age_ms_p95",
                             "severe_s", "skin_c_max", "thermal_status_s", "span_s", "stages_ms", "power_mw_mean",
                             "mj_per_frame", "mj_per_lane", "first_status_s")},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs: dict[str, list[dict]] = {c: [] for c in CONFIGS}
    for d in sorted(a.stream_dir.iterdir()):
        mt = re.search(r"_(baseline|A|Aplus|Aplus_v7)_r\d+_attempt\d+$", d.name)
        if mt and (d / "metrics.csv").exists():
            runs[mt.group(1)].append(run_metrics(d))
    summary = {}
    for c, rs in runs.items():
        summary[c] = {k: ci([r[k] for r in rs if r[k] is not None])
                      for k in ("fps_win", "lane_rps_win", "det_ms_p50", "lane_ms_p50", "severe_s", "skin_c_max",
                                "mj_per_frame", "mj_per_lane")}
        summary[c]["L3_all"] = bool(rs) and all(r["L3"] for r in rs)
    base = summary["baseline"]
    for c in CONFIGS[1:]:
        for k in ("fps_win", "lane_rps_win"):
            x, y = summary[c][k], base[k]
            summary[c][f"{k}_ci_above_baseline"] = (x.get("lo") is not None and y.get("hi") is not None and x["lo"] > y["hi"])
    out = {"window_minutes": [WINDOW[0] + 1, WINDOW[1]], "summary": summary, "runs": runs}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1))
    fig_dir = a.out
    fig_dir.mkdir(parents=True, exist_ok=True)
    for key, fname, ylab in (("fps_per_minute", "fps_per_minute.png", "pipeline FPS"),
                             ("lane_rps_per_minute", "lane_rps_per_minute.png", "lane results / s")):
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, (c, rs) in enumerate(runs.items()):
            for j, r in enumerate(rs):
                ax.plot(range(1, len(r[key]) + 1), r[key], color=f"C{i}", alpha=0.8, lw=1.2, label=c if j == 0 else None)
        ax.axvspan(WINDOW[0] + 0.5, WINDOW[1] + 0.5, color="0.9", zorder=0)
        ax.set_xlabel("minute")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("A73 release protocol v1 (each line = one run; shaded = minutes 5-20)")
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=120)
        plt.close(fig)
    print(json.dumps({c: {k: v.get("mean") if isinstance(v, dict) else v for k, v in s.items()} for c, s in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
