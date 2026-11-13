"""app_fps_protocol_v1 report (handoff 2026-11-12 section 4): per-variant means over the valid runs, targets T10 / T15, gates
L3, det_rate, G3, G5, and the decision rule, drawn from the app_test_summarize.py output and score_g3.py results.

  python scripts/phone/app_fps_report.py --summary <DataRoot>/summary/p.json --runs <DataRoot>/runs/main/P \
      --g3-dir <DataRoot>/summary --out docs/reports/app/app_fps_v1.json --png docs/reports/app/app_fps_v1.png

Rules (docs/reports/app/app_fps_protocol_v1.json): T10 fps_5_20min mean >= 10 (amendment 1b: warn_rate), T15 fps_0_5min mean >= 15;
L3 every run: no CRITICAL, battery < 45 C, 1200 s, >= 1 frame every minute; det_rate (minutes 5-20 mean) >= KITTI minimum 5 Hz
(amendment 1b); G3 lane events vs the CLRNet reference: match >= 0.90 and 0 VIOLATION lost; G5 lane_backend gpu (F2-F9) / htp (F11+).
Winner = highest mean warn_rate among variants passing every applicable gate on all runs. Gates are never relaxed.
"""
import argparse
import csv
import json
import re
import statistics as st
from pathlib import Path

DET_RATE_MIN_HZ = 5.0           # amendment 1b, kitti_fps_sweep_v1: 5 Hz not worse than 10 Hz
T10, T15 = 10.0, 15.0
CRITICAL_STATUS = {4, 5, 6}     # PowerManager THERMAL_STATUS_CRITICAL / EMERGENCY / SHUTDOWN
LANE_BACKEND = {"F0": "ort_cpu", "F11": "htp", "F11U": "htp", "F12": "htp"}  # others: gpu
REPORT_ONLY = {"F11U"}          # uncapped ceiling, 1 run, not a candidate


def variant_of(run_dir: str) -> tuple[str, int]:
    m = re.match(r"main(F\d+U?)_r(\d+)$", run_dir)
    if not m:
        raise ValueError(run_dir)
    return m.group(1), int(m.group(2))


def l3(run_root: Path, r: dict) -> dict:
    crit = 0
    with open(run_root / r["dir"] / "thermal.csv", newline="") as f:
        for row in csv.DictReader(f):
            try:
                crit += int(float(row["thermal_status"])) in CRITICAL_STATUS
            except (KeyError, ValueError):
                pass
    ok = crit == 0 and r["battery_temp_max_c"] < 45 and r["span_s"] >= 1199 and r["minutes_with_frames"] >= 20
    return {"critical_samples": crit, "battery_temp_max_c": r["battery_temp_max_c"], "span_s": round(r["span_s"], 1),
            "minutes_with_frames": r["minutes_with_frames"], "pass": ok}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--g3-dir", required=True, help="folder with g3_<run>.json from score_g3.py")
    ap.add_argument("--g3-ref", default="mainF0_r1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    a = ap.parse_args()

    summ = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    run_root = Path(a.runs)
    by_var: dict[str, list[dict]] = {}
    for cfg in summ["configs"].values():
        for r in cfg["runs"]:
            if r["valid"]:
                by_var.setdefault(variant_of(r["dir"])[0], []).append(r)

    variants = {}
    for v, rs in sorted(by_var.items(), key=lambda kv: (len(kv[0]), kv[0])):
        rs = sorted(rs, key=lambda r: r["dir"])
        runs = []
        for r in rs:
            g3_file = Path(a.g3_dir) / f"g3_{r['dir']}.json"
            g3 = json.loads(g3_file.read_text(encoding="utf-8")) if g3_file.exists() else None
            runs.append({
                "dir": r["dir"], "fps_0_5min": r["fps_0_5min"], "warn_rate_5_20min": r["warn_rate_5_20min"],
                "det_rate_5_20min": r["det_rate_5_20min"], "lane_p50_ms": r["lane_p50"], "L3": l3(run_root, r),
                "G3": g3})
        mean = lambda k: st.mean(x[k] for x in runs)
        backend_ok = all(json.loads((run_root / x["dir"] / "summary.json").read_text())["lane_backend"]
                         == LANE_BACKEND.get(v, "gpu") for x in runs)
        g3_known = [x["G3"] for x in runs if x["G3"] is not None]
        gates = {
            "L3": all(x["L3"]["pass"] for x in runs),
            "det_rate": mean("det_rate_5_20min") >= DET_RATE_MIN_HZ,
            "G5_backend": backend_ok,
            "G3": (all(g["G3_pass"] for g in g3_known) if len(g3_known) == len(runs) else None) if v != "F0" else "reference",
        }
        variants[v] = {
            "n_runs": len(runs), "report_only": v in REPORT_ONLY,
            "fps_0_5min_mean": mean("fps_0_5min"), "warn_rate_5_20min_mean": mean("warn_rate_5_20min"),
            "det_rate_5_20min_mean": mean("det_rate_5_20min"),
            "T10": mean("warn_rate_5_20min") >= T10, "T15": mean("fps_0_5min") >= T15,
            "gates": gates, "runs": runs,
        }

    def passes_all(v: str) -> bool:
        g = variants[v]["gates"]
        return (not variants[v]["report_only"]) and variants[v]["n_runs"] >= 3 and g["L3"] and g["det_rate"] \
            and g["G5_backend"] and g["G3"] in (True, "reference")

    eligible = [v for v in variants if passes_all(v)]
    winner = max(eligible, key=lambda v: variants[v]["warn_rate_5_20min_mean"]) if eligible else None
    best_student = max((v for v in variants if not variants[v]["report_only"] and v != "F0"),
                       key=lambda v: variants[v]["warn_rate_5_20min_mean"])
    out = {
        "version": "app_fps_v1", "protocol": "docs/reports/app/app_fps_protocol_v1.json",
        "summary_source": a.summary, "g3_reference": a.g3_ref,
        "n_valid": summ["n_valid"], "deviations": summ["deviations"],
        "variants": variants,
        "decision": {
            "eligible": eligible, "winner_by_rule": winner,
            "best_student_by_warn_rate": best_student,
            "T10_met_by": [v for v in variants if variants[v]["T10"] and not variants[v]["report_only"]],
            "T15_met_by": [v for v in variants if variants[v]["T15"] and not variants[v]["report_only"]],
            "default_change": False,
        },
    }
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["decision"]))

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [v for v in variants]
        x = range(len(names))
        fig, ax = plt.subplots(figsize=(9, 4.2))
        w = 0.38
        f05 = [variants[v]["fps_0_5min_mean"] for v in names]
        w520 = [variants[v]["warn_rate_5_20min_mean"] for v in names]
        ax.bar([i - w / 2 for i in x], f05, w, label="FPS 0-5 min (T15)")
        ax.bar([i + w / 2 for i in x], w520, w, label="warn_rate 5-20 min (T10)")
        for v_i, v in enumerate(names):
            for r in variants[v]["runs"]:
                ax.plot(v_i - w / 2, r["fps_0_5min"], "k.", ms=4)
                ax.plot(v_i + w / 2, r["warn_rate_5_20min"], "k.", ms=4)
        ax.axhline(T15, ls="--", lw=1, color="tab:blue")
        ax.axhline(T10, ls="--", lw=1, color="tab:orange")
        ax.set_xticks(list(x), [f"{v}\n(n={variants[v]['n_runs']})" for v in names])
        ax.set_ylabel("frames / s")
        ax.set_title("AdasTest A73, a73_130656_20min.mp4, battery, 1200 s per run (dots = runs)")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(a.png, dpi=120)


if __name__ == "__main__":
    main()
