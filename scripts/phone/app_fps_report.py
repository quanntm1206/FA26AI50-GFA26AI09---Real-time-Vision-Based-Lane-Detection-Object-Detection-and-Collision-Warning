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
LANE_BACKEND = {"F0": "ort_cpu", "F0L": "ort_cpu", "F11": "htp", "F11U": "htp", "F12": "htp", "F12L": "htp",
                "F12S": "htp", "F13": "htp"}  # others: gpu
REPORT_ONLY = {"F11U"}          # uncapped ceiling, 1 run, not a candidate
A2 = ("F12L", "F13")            # amendment 2 variants: decided by their own rule (G3_frame non-inferiority), not the v1 rule
A2_MARGIN = 0.03                # amendment_2.G3_frame.gate: mean agree(F13) >= mean agree(F12L) - 0.03
A3 = ("F0L", "F12S")            # amendment 3 variants (F0L = CLRNet on the phone, G3_frame ceiling)
A3_CANDIDATES = ("F12L", "F12S", "F13")
A3_MARGIN = 0.05                # amendment_3.default_change_rule: agree >= agree(F0L) - 0.05
R1_FPS, R1_LANE_HZ = 3.31, 1.16  # gates.release_R1


def variant_of(run_dir: str) -> tuple[str, int]:
    m = re.match(r"main(F\d+[A-Z]?)_r(\d+)$", run_dir)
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


def thermal_counts(run_root: Path, dirs: list[str]) -> dict:
    """thermal.csv samples per thermal_status (0 NONE .. 3 SEVERE), summed over runs and per run."""
    names = {0: "NONE", 1: "LIGHT", 2: "MODERATE", 3: "SEVERE", 4: "CRITICAL", 5: "EMERGENCY", 6: "SHUTDOWN"}
    per = {}
    for d in dirs:
        c: dict[str, int] = {}
        with open(run_root / d / "thermal.csv", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    k = names.get(int(float(row["thermal_status"])), row["thermal_status"])
                except (KeyError, ValueError):
                    k = str(row.get("thermal_status"))
                c[k] = c.get(k, 0) + 1
        per[d] = c
    return per


def lane_rate_5_20(run_root: Path, run_dir: str) -> float:
    """gates.release_R1: distinct lane results (lane_seq) per s over minutes 5-20 of the run (t_ns from the first row)."""
    seen = set()
    t0 = None
    with open(run_root / run_dir / "metrics.csv", newline="") as f:
        for row in csv.DictReader(f):
            t = int(row["t_ns"])
            t0 = t if t0 is None else t0
            if 300e9 <= t - t0 < 1200e9 and row.get("lane_seq") not in (None, "", "-1"):
                seen.add(row["lane_seq"])
    return len(seen) / 900.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--g3-dir", required=True, help="folder with g3_<run>.json from score_g3.py")
    ap.add_argument("--g3-ref", default="mainF0_r1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default="")
    ap.add_argument("--stability", default="", help="lane_stability.py json (amendment 2)")
    ap.add_argument("--png-a2", default="", help="amendment 2 chart (F12 / F12L / F13)")
    ap.add_argument("--png-a3", default="", help="amendment 3 chart (F0L ceiling, F12L / F12S / F13)")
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
            if v in A2 + A3 or v == "F12":
                gf = run_root / r["dir"] / "g3_frame.json"
                g3f = json.loads(gf.read_text(encoding="utf-8")) if gf.exists() else None
                # summary only; the per-result rows stay in <run>/g3_frame.json
                runs[-1]["G3_frame"] = {k: g3f[k] for k in ("n", "agree_rate", "left_rate", "right_rate") if k in g3f} \
                    if g3f else None
                runs[-1]["lane_rate_5_20min"] = lane_rate_5_20(run_root, r["dir"])
                hl = json.loads((run_root / r["dir"] / "headless.json").read_text(encoding="utf-8"))
                runs[-1]["lanes_csv"] = (run_root / r["dir"] / "lanes.csv").exists()
                fc = hl.get("fps_config", {})
                runs[-1]["lane_smooth"] = fc.get("lane_smooth", hl.get("lane_smooth"))
                runs[-1]["lane_log"] = fc.get("lane_log", hl.get("lane_log"))
                runs[-1]["lane_every"] = fc.get("lane_every")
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

    v1_names = [v for v in variants if v not in A2 + A3]
    eligible = [v for v in v1_names if passes_all(v)]
    winner = max(eligible, key=lambda v: variants[v]["warn_rate_5_20min_mean"]) if eligible else None
    best_student = max((v for v in v1_names if not variants[v]["report_only"] and v != "F0"),
                       key=lambda v: variants[v]["warn_rate_5_20min_mean"])
    out = {
        "version": "app_fps_v1", "protocol": "docs/reports/app/app_fps_protocol_v1.json",
        "summary_source": a.summary, "g3_reference": a.g3_ref,
        "n_valid": summ["n_valid"], "deviations": summ["deviations"],
        "variants": variants,
        "decision": {
            "eligible": eligible, "winner_by_rule": winner,
            "best_student_by_warn_rate": best_student,
            "T10_met_by": [v for v in v1_names if variants[v]["T10"] and not variants[v]["report_only"]],
            "T15_met_by": [v for v in v1_names if variants[v]["T15"] and not variants[v]["report_only"]],
            "default_change": False,
        },
    }
    if all(v in variants for v in A2):
        stab = json.loads(Path(a.stability).read_text(encoding="utf-8"))["runs"] if a.stability else []
        stab_by = {s["run"]: s for s in stab}
        a2 = {"rule": "amendment_2: mean agree_rate(F13) >= mean agree_rate(F12L) - 0.03; other gates as F12 "
                      "(T10 / T15, L3 3/3, R1, det_rate >= 5, G5); thresholds unchanged", "variants": {}}
        lane_v = {}
        for v in [x for x in ("F12", "F0L", "F12L", "F12S", "F13") if x in variants]:
            vv = variants[v]
            rs = vv["runs"]
            agree = [x["G3_frame"]["agree_rate"] for x in rs if x.get("G3_frame")]
            def smean(key):
                vals = [stab_by[x["dir"]][key] for x in rs if x["dir"] in stab_by and stab_by[x["dir"]][key] is not None]
                return st.mean(vals) if vals else None
            r1 = vv["warn_rate_5_20min_mean"] >= R1_FPS and st.mean(x["lane_rate_5_20min"] for x in rs) >= R1_LANE_HZ
            lane_v[v] = {
                "n_runs": vv["n_runs"], "fps_0_5min_mean": vv["fps_0_5min_mean"],
                "warn_rate_5_20min_mean": vv["warn_rate_5_20min_mean"], "det_rate_5_20min_mean": vv["det_rate_5_20min_mean"],
                "lane_rate_5_20min_mean": st.mean(x["lane_rate_5_20min"] for x in rs),
                "agree_rate_mean": st.mean(agree) if len(agree) == len(rs) else None,
                "agree_rate_runs": agree,
                "event_G3_match_runs": [x["G3"]["match_rate"] if x["G3"] else None for x in rs],
                "loss_left_mean": smean("loss_left"), "loss_right_mean": smean("loss_right"),
                "far_jump_left_p90_px_mean": smean("far_jump_left_px_p90"),
                "far_jump_right_p90_px_mean": smean("far_jump_right_px_p90"),
                "far_jump_left_gt40_mean": smean("far_jump_left_share_gt40px"),
                "far_jump_right_gt40_mean": smean("far_jump_right_share_gt40px"),
                "lanes_csv_all": all(x.get("lanes_csv") for x in rs),
                "headless_flags": [(x.get("lane_smooth"), x.get("lane_log")) for x in rs],
                "gates": {"T10": vv["T10"], "T15": vv["T15"], "L3": vv["gates"]["L3"], "R1": r1,
                          "det_rate": vv["gates"]["det_rate"], "G5": vv["gates"]["G5_backend"],
                          "event_G3": vv["gates"]["G3"]},
                "thermal_samples": thermal_counts(run_root, [x["dir"] for x in rs]),
            }
        a2["variants"] = {v: lane_v[v] for v in ("F12",) + A2}
        f12l, f13 = a2["variants"]["F12L"]["agree_rate_mean"], a2["variants"]["F13"]["agree_rate_mean"]
        g = f12l is not None and f13 is not None and f13 >= f12l - A2_MARGIN
        o = a2["variants"]["F13"]["gates"]
        a2["decision"] = {"G3_frame_noninferiority": g, "F13_minus_F12L": (f13 - f12l) if g is not None and f12l and f13 else None,
                          "F13_all_gates": bool(g and o["T10"] and o["L3"] and o["R1"] and o["det_rate"] and o["G5"]),
                          "T15": o["T15"], "default_change": False,
                          "note": "no absolute agree floor is registered; a default change needs a user decision"}
        out["amendment_2"] = a2
        print(json.dumps(a2["decision"]))
        if all(v in lane_v for v in A3):
            ceil = lane_v["F0L"]["agree_rate_mean"]
            thr = ceil - A3_MARGIN
            cand = {}
            for v in A3_CANDIDATES:
                g = lane_v[v]["gates"]
                ag = lane_v[v]["agree_rate_mean"]
                checks = {"agree_ge_threshold": ag is not None and ag >= thr, "T10": g["T10"], "L3": g["L3"], "R1": g["R1"],
                          "det_rate": g["det_rate"], "G5": g["G5"]}
                cand[v] = {"agree_rate_mean": ag, "warn_rate_5_20min_mean": lane_v[v]["warn_rate_5_20min_mean"],
                           "checks": checks, "pass": all(checks.values()), "T15": g["T15"]}
            passing = [v for v in cand if cand[v]["pass"]]
            winner = max(passing, key=lambda v: cand[v]["warn_rate_5_20min_mean"]) if passing else None

            def delta(a_, b_, k):
                x, y = lane_v[a_][k], lane_v[b_][k]
                return None if x is None or y is None else y - x
            keys = ("loss_left_mean", "loss_right_mean", "far_jump_left_gt40_mean", "far_jump_right_gt40_mean",
                    "far_jump_left_p90_px_mean", "far_jump_right_p90_px_mean", "agree_rate_mean",
                    "lane_rate_5_20min_mean", "warn_rate_5_20min_mean")
            out["amendment_3"] = {
                "rule": "amendment_3.default_change_rule: mean agree >= mean agree(F0L) - 0.05, T10, L3 3/3, R1, "
                        "det_rate >= 5, G5; among passing, highest warn_rate 5-20 min; default change is its own commit",
                "variants": {v: lane_v[v] for v in ("F0L",) + A3_CANDIDATES},
                "ceiling_F0L_agree": ceil, "threshold": thr, "candidates": cand,
                "attribution": {
                    "F12L_to_F12S_smoother": {k: delta("F12L", "F12S", k) for k in keys},
                    "F12S_to_F13_speed_spacing": {k: delta("F12S", "F13", k) for k in keys},
                },
                "decision": {"passing": passing, "winner_by_rule": winner, "default_change_in_this_commit": False},
            }
            print(json.dumps(out["amendment_3"]["decision"]))
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["decision"]))

    if a.png_a2 and "amendment_2" in out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a2v = out["amendment_2"]["variants"]
        names = list(a2v)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        w = 0.38
        x = range(len(names))
        ax1.bar([i - w / 2 for i in x], [a2v[v]["fps_0_5min_mean"] for v in names], w, label="FPS 0-5 min (T15)")
        ax1.bar([i + w / 2 for i in x], [a2v[v]["warn_rate_5_20min_mean"] for v in names], w, label="warn_rate 5-20 min (T10)")
        for i, v in enumerate(names):
            for r in variants[v]["runs"]:
                ax1.plot(i - w / 2, r["fps_0_5min"], "k.", ms=4)
                ax1.plot(i + w / 2, r["warn_rate_5_20min"], "k.", ms=4)
        ax1.axhline(T15, ls="--", lw=1, color="tab:blue")
        ax1.axhline(T10, ls="--", lw=1, color="tab:orange")
        ax1.set_xticks(list(x), names)
        ax1.set_ylabel("frames / s")
        ax1.legend(loc="lower right", fontsize=8)
        ax1.set_title("FPS (3 runs each, dots = runs)")
        g = [v for v in names if a2v[v]["agree_rate_mean"] is not None]
        ax2.bar(range(len(g)), [a2v[v]["agree_rate_mean"] for v in g], 0.5, color="tab:green")
        for i, v in enumerate(g):
            for y in a2v[v]["agree_rate_runs"]:
                ax2.plot(i, y, "k.", ms=4)
        if "F12L" in g:
            ax2.axhline(a2v["F12L"]["agree_rate_mean"] - A2_MARGIN, ls="--", lw=1, color="tab:red",
                        label="F12L mean - 0.03 (F13 gate)")
        ax2.set_xticks(range(len(g)), g)
        ax2.set_ylim(0.7, 0.9)
        ax2.set_ylabel("per-frame ego-lane agree rate vs CLRNet")
        ax2.legend(loc="lower right", fontsize=8)
        ax2.set_title("G3_frame (amendment 2)")
        fig.suptitle("app_fps amendment 2, A73, a73_130656_20min.mp4, battery, 1200 s")
        fig.tight_layout()
        fig.savefig(a.png_a2, dpi=120)

    if a.png_a3 and "amendment_3" in out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a3 = out["amendment_3"]
        names = ["F0L", "F12L", "F12S", "F13"]
        vs = a3["variants"]
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        ax = axs[0]
        ax.bar(range(4), [vs[v]["agree_rate_mean"] for v in names], 0.55,
               color=["tab:gray", "tab:green", "tab:green", "tab:green"])
        for i, v in enumerate(names):
            for y in vs[v]["agree_rate_runs"]:
                ax.plot(i, y, "k.", ms=4)
        ax.axhline(a3["threshold"], ls="--", lw=1, color="tab:red", label=f"F0L mean - 0.05 = {a3['threshold']:.3f}")
        ax.set_xticks(range(4), names)
        ax.set_ylim(0.7, 0.9)
        ax.set_ylabel("G3_frame agree rate vs CLRNet (PC)")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title("agree (F0L = CLRNet on the phone)")
        ax = axs[1]
        ax.bar(range(4), [vs[v]["warn_rate_5_20min_mean"] for v in names], 0.55, color="tab:orange")
        for i, v in enumerate(names):
            for r in variants[v]["runs"]:
                ax.plot(i, r["warn_rate_5_20min"], "k.", ms=4)
        ax.axhline(T10, ls="--", lw=1, color="tab:orange", label="T10 = 10")
        ax.set_xticks(range(4), names)
        ax.set_ylabel("warn_rate 5-20 min (frames / s)")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title("warn_rate (dots = runs)")
        ax = axs[2]
        st_names = ["F12L", "F12S", "F13"]
        w = 0.2
        series = [("loss_left_mean", "lost left"), ("loss_right_mean", "lost right"),
                  ("far_jump_left_gt40_mean", "far jump >40px left"), ("far_jump_right_gt40_mean", "far jump >40px right")]
        for k, (key, lab) in enumerate(series):
            ax.bar([i + (k - 1.5) * w for i in range(3)], [100 * (vs[v][key] or 0) for v in st_names], w, label=lab)
        ax.set_xticks(range(3), st_names)
        ax.set_ylabel("% of consecutive lane results")
        ax.legend(fontsize=7)
        ax.set_title("lane stability (lanes.csv)")
        fig.suptitle("app_fps amendment 3, A73, a73_130656_20min.mp4, battery, 1200 s")
        fig.tight_layout()
        fig.savefig(a.png_a3, dpi=120)

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = v1_names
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
