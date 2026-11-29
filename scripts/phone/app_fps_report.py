"""app_fps_protocol_v1 report (handoff 2026-11-12 section 4): per-variant means over the valid runs, targets T10 / T15, gates
L3, det_rate, G3, G5, and the decision rule, drawn from the app_test_summarize.py output and score_g3.py results.

  python scripts/phone/app_fps_report.py --summary <DataRoot>/summary/p.json --runs <DataRoot>/runs/main/P \
      --g3-dir <DataRoot>/summary --out docs/reports/app/app_fps_v1.json --png docs/reports/app/app_fps_v1.png

Rules (docs/reports/app/app_fps_protocol_v1.json): T10 fps_5_20min mean >= 10 (amendment 1b: warn_rate), T15 fps_0_5min mean >= 15;
L3 every run: no CRITICAL, battery < 45 C, 1200 s, >= 1 frame every minute; det_rate (minutes 5-20 mean) >= KITTI minimum 5 Hz
(amendment 1b); G3 lane events vs the CLRNet reference: match >= 0.90 and 0 VIOLATION lost; G5 lane_backend gpu (F2-F9) / htp (F11+).
Winner = highest mean warn_rate among variants passing every applicable gate on all runs. Gates are never relaxed.

Conclusion (K11): `conclusion(data)` builds the "conclusion" block from the values already in app_fps_v1.json (T10 / T15 per
variant with 3 valid runs, F11U vs F11 / F12 / F13, amendment 3 winner, F12S thermal state, F14 not run). A full run writes it into
--out. Without the run data root:

  python scripts/phone/app_fps_report.py --conclusion-only --json docs/reports/app/app_fps_v1.json

reads the json, sets "conclusion", rewrites the json and appends (or replaces) the "## Conclusion" section of the .md next to it.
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
CAP_UNCAPPED = "F11U"           # conclusion: uncapped ceiling run (report only) ...
CAP_COMPARE = ("F11", "F12", "F13")  # ... compared with these capped variants
CONCLUSION_HEADING = "## Conclusion"
F12S_NOTE = "3 runs only: an association between thermal state and warn_rate, not a tested cause"
F12S_FALLBACK = "the thermal state of F12S r1/r2 vs r3 is in the amendment 3 notes (section 'F12S thermal')"
NOT_RUN = {"F14": "thermal app_v10, future work"}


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


def _r(x, n: int = 2):
    return None if x is None else round(x, n)


def conclusion(data: dict) -> dict:
    """Conclusion block computed ONLY from values already in app_fps_v1.json (pure, no I/O).

    Needs data["variants"][v] with n_runs, report_only, fps_0_5min_mean, warn_rate_5_20min_mean; optional data["amendment_3"]
    (decision, variants.F12S.thermal_samples). Missing optional parts give None / available False, never an exception.
    """
    variants = data.get("variants", {})
    full = {n: v for n, v in variants.items() if v.get("n_runs", 0) >= 3 and not v.get("report_only")}
    best = max(full, key=lambda n: full[n]["fps_0_5min_mean"]) if full else None
    t15_pass = [n for n, v in full.items() if v["fps_0_5min_mean"] >= T15]
    targets = {
        "T10": {"rule": f"warn_rate_5_20min mean >= {T10:g}", "variants_checked": list(full),
                "pass": [n for n, v in full.items() if v["warn_rate_5_20min_mean"] >= T10]},
        "T15": {"rule": f"fps_0_5min mean >= {T15:g}", "variants_checked": list(full), "pass": t15_pass,
                "failed_for_all": bool(full) and not t15_pass,
                "best": {"variant": best, "fps_0_5min_mean": _r(full[best]["fps_0_5min_mean"])} if best else None},
    }

    cap = None
    u = variants.get(CAP_UNCAPPED)
    refs = [n for n in CAP_COMPARE if n in variants]
    if u and refs:
        uf, uw = u["fps_0_5min_mean"], u["warn_rate_5_20min_mean"]
        cap = {
            "uncapped": CAP_UNCAPPED, "n_runs": u.get("n_runs"), "report_only": u.get("report_only"),
            "fps_0_5min_mean": _r(uf), "warn_rate_5_20min_mean": _r(uw), "reaches_T15": uf >= T15,
            "higher_than_all": all(uf > variants[n]["fps_0_5min_mean"] and uw > variants[n]["warn_rate_5_20min_mean"]
                                   for n in refs),
            "vs": {n: {"fps_0_5min_mean": _r(variants[n]["fps_0_5min_mean"]),
                       "warn_rate_5_20min_mean": _r(variants[n]["warn_rate_5_20min_mean"]),
                       "fps_delta": _r(uf - variants[n]["fps_0_5min_mean"]),
                       "warn_rate_delta": _r(uw - variants[n]["warn_rate_5_20min_mean"])} for n in refs},
        }

    a3 = data.get("amendment_3") or {}
    winner = (a3.get("decision") or {}).get("winner_by_rule")
    default_change = {
        "amendment": "amendment_3", "passing": (a3.get("decision") or {}).get("passing", []), "winner_by_rule": winner,
        "winner_warn_rate_5_20min_mean": _r(variants[winner]["warn_rate_5_20min_mean"]) if winner in variants else None,
        "note": f"see git log: app default = {winner}" if winner else "no amendment 3 winner by rule; the default does not change",
    }

    thermal = ((a3.get("variants") or {}).get("F12S") or {}).get("thermal_samples")
    if thermal:
        warn_by = {r["dir"]: r.get("warn_rate_5_20min") for r in variants.get("F12S", {}).get("runs", [])}
        runs = []
        for d in sorted(thermal):
            total = sum(thermal[d].values())
            mod = thermal[d].get("MODERATE", 0)
            runs.append({"run": d, "moderate_samples": mod, "total_samples": total,
                         "moderate_share": round(mod / total, 3) if total else None,
                         "warn_rate_5_20min": _r(warn_by.get(d))})
        f12s = {"available": True, "warn_rate_5_20min_mean": _r(variants.get("F12S", {}).get("warn_rate_5_20min_mean")),
                "runs": runs, "note": F12S_NOTE}
    else:
        f12s = {"available": False, "note": F12S_FALLBACK}

    return {"targets": targets, "thermal_cap": cap, "default_change": default_change, "f12s_thermal": f12s,
            "not_run": dict(NOT_RUN)}


def conclusion_md(c: dict) -> str:
    """Markdown "## Conclusion" section (ends with one newline) rendered from conclusion()."""
    def f2(x):
        return "n/a" if x is None else f"{x:.2f}"

    def names(ns):
        return ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " and " + ns[-1]

    t = c["targets"]
    n = len(t["T10"]["variants_checked"])
    lines = [CONCLUSION_HEADING, "",
             "Computed from the values in `app_fps_v1.json` only. Regenerate with "
             "`python scripts/phone/app_fps_report.py --conclusion-only --json docs/reports/app/app_fps_v1.json`.", "",
             f"- **T10** (warn_rate 5-20 min ≥ {T10:g}), {n} variants with 3 valid runs: PASS "
             f"**{', '.join(t['T10']['pass']) or 'none'}**."]
    if t["T15"]["failed_for_all"]:
        b = t["T15"]["best"]
        lines.append(f"- **T15** (FPS 0-5 min ≥ {T15:g}): **failed for all** {n} variants with 3 valid runs. "
                     f"Best: {b['variant']} at {f2(b['fps_0_5min_mean'])}.")
    else:
        lines.append(f"- **T15** (FPS 0-5 min ≥ {T15:g}), {n} variants with 3 valid runs: PASS "
                     f"**{', '.join(t['T15']['pass']) or 'none'}**.")
    lines.append("")

    cap = c["thermal_cap"]
    if cap:
        lines += [f"**Thermal cap.** {cap['uncapped']} (uncapped, {cap['n_runs']} run, report only) against the capped variants:", "",
                  "| Variant | FPS 0-5 min | warn_rate 5-20 min | FPS gap (F11U minus variant) | warn_rate gap (F11U minus variant) |",
                  "|---|---|---|---|---|",
                  f"| {cap['uncapped']} (uncapped, {cap['n_runs']} run) | {f2(cap['fps_0_5min_mean'])} | "
                  f"{f2(cap['warn_rate_5_20min_mean'])} | | |"]
        for v, x in cap["vs"].items():
            lines.append(f"| {v} | {f2(x['fps_0_5min_mean'])} | {f2(x['warn_rate_5_20min_mean'])} | "
                         f"{x['fps_delta']:+.2f} | {x['warn_rate_delta']:+.2f} |")
        hi = cap["higher_than_all"]
        s = f"{cap['uncapped']} is {'' if hi else 'not '}higher than {names(list(cap['vs']))} on both metrics"
        if cap["reaches_T15"]:
            s += f", and it reaches T15{'' if t['T15']['pass'] else ' while no variant with 3 valid runs does'}"
        s += ". " + ("This fits a thermal cap limiting FPS." if hi else "This does not show that a thermal cap limits FPS.")
        if cap["n_runs"] == 1:
            s += f" {cap['uncapped']} has 1 valid run, so the table shows no run-to-run spread."
        lines += ["", s]
    else:
        lines.append(f"**Thermal cap.** No {CAP_UNCAPPED} run in the json.")
    lines.append("")

    d = c["default_change"]
    if d["winner_by_rule"]:
        lines.append(f"**Default change.** Amendment 3 winner by rule: **{d['winner_by_rule']}** (warn_rate 5-20 min "
                     f"{f2(d['winner_warn_rate_5_20min_mean'])}; passing: {', '.join(d['passing'])}). "
                     f"The default was changed in a separate commit: {d['note']}.")
    else:
        lines.append("**Default change.** Amendment 3 has no winner by rule; the default does not change.")
    lines.append("")

    f = c["f12s_thermal"]
    if f["available"]:
        m = f["warn_rate_5_20min_mean"]
        lines += [f"**Caveat: F12S thermal state.** F12S warn_rate mean {f2(m)} "
                  f"({'below' if m is not None and m < T10 else 'at or above'} T10). "
                  "Share of thermal samples in MODERATE per run:", "",
                  "| Run | MODERATE samples | Share | warn_rate 5-20 min |", "|---|---|---|---|"]
        for r in f["runs"]:
            share = "n/a" if r["moderate_share"] is None else f"{100 * r['moderate_share']:.1f} %"
            lines.append(f"| {r['run']} | {r['moderate_samples']} / {r['total_samples']} | {share} | "
                         f"{f2(r['warn_rate_5_20min'])} |")
        lines += ["", f"{f['note'][0].upper()}{f['note'][1:]}."]
    else:
        lines.append(f"**Caveat: F12S thermal state.** Not in the json: {f['note']}.")
    lines.append("")

    lines.append("**Not run:** " + ", ".join(f"{k} ({v})" for k, v in c["not_run"].items()) + ".")
    return "\n".join(lines) + "\n"


def put_md_section(text: str, section: str) -> str:
    """Append `section` to `text`, or replace an existing "## Conclusion" section (up to the next "## " heading or the end)."""
    sec = section.rstrip("\n") + "\n"
    pat = re.compile(rf"^{re.escape(CONCLUSION_HEADING)}[^\n]*\n.*?(?=^## |\Z)", re.M | re.S)
    m = pat.search(text)
    if not m:
        return text.rstrip("\n") + "\n\n" + sec
    return text[:m.start()] + sec + ("\n" if text[m.end():] else "") + text[m.end():]


def _read_lf(p: Path) -> tuple[str, str]:
    raw = p.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" if "\r\n" in raw else "\n"


def _write_nl(p: Path, text: str, nl: str) -> None:
    p.write_bytes(text.replace("\n", nl).encode("utf-8"))


def conclusion_only(json_path: str, md_path: str = "") -> dict:
    """Add "conclusion" to an existing app_fps_v1.json and set the "## Conclusion" section of its .md (idempotent)."""
    jp = Path(json_path)
    mp = Path(md_path) if md_path else jp.with_suffix(".md")
    text, nl = _read_lf(jp)
    data = json.loads(text)
    data.pop("conclusion", None)
    data["conclusion"] = conclusion(data)
    _write_nl(jp, json.dumps(data, indent=1) + ("\n" if text.endswith("\n") else ""), nl)
    mtext, mnl = _read_lf(mp)
    _write_nl(mp, put_md_section(mtext, conclusion_md(data["conclusion"])), mnl)
    return data["conclusion"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary")
    ap.add_argument("--runs")
    ap.add_argument("--g3-dir", help="folder with g3_<run>.json from score_g3.py")
    ap.add_argument("--g3-ref", default="mainF0_r1")
    ap.add_argument("--out")
    ap.add_argument("--png", default="")
    ap.add_argument("--stability", default="", help="lane_stability.py json (amendment 2)")
    ap.add_argument("--png-a2", default="", help="amendment 2 chart (F12 / F12L / F13)")
    ap.add_argument("--png-a3", default="", help="amendment 3 chart (F0L ceiling, F12L / F12S / F13)")
    ap.add_argument("--conclusion-only", action="store_true",
                    help="no run data: read --json, add the conclusion block, rewrite the json and the .md section")
    ap.add_argument("--json", default="", help="existing app_fps_v1.json (with --conclusion-only)")
    ap.add_argument("--md", default="", help="report .md (default: --json with .md)")
    a = ap.parse_args(argv)

    if a.conclusion_only:
        if not a.json:
            ap.error("--conclusion-only needs --json")
        print(json.dumps(conclusion_only(a.json, a.md)["targets"]))
        return
    missing = [k for k in ("summary", "runs", "g3_dir", "out") if not getattr(a, k)]
    if missing:
        ap.error("required: " + ", ".join("--" + k.replace("_", "-") for k in missing))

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
    out["conclusion"] = conclusion(out)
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
