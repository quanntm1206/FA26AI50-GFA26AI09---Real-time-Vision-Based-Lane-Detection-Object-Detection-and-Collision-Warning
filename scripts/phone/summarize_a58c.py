"""amendment 58c: tables from E:/week_runs/a58/level3_overnight/raw (Part A sustained, Part B level-3). Writes summary_A.json / summary_B.json / tables.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "E:/week_runs/a58/level3_overnight")


def pct(a, p):   # nearest rank, as OpBenchPlan.stats
    s = np.sort(np.asarray(a, float))
    return float(s[max(int(np.ceil(p / 100 * len(s))) - 1, 0)])


def load(n):
    return json.loads((OUT / "raw" / f"{n}.json").read_text(encoding="utf-8"))


def part_a():
    rows, md = [], []
    for name in ["A_op_qdq_htp_fwd", "A_app_lane_htp_fwd", "A_app_det_fwd", "A_app_det_rev", "A_app_lane_htp_rev", "A_op_qdq_htp_rev"]:
        d = load(name)
        s = d["sustained"]
        st, lat = np.array(s["start_ms"]) / 1000.0, np.array(s["latency_ms"])
        first, last = lat[st < 120], lat[st >= s["duration_s"] - 120]
        f50, l50 = pct(first, 50), pct(last, 50)
        bins = s["bins"]
        smp = s["samples"]
        r = {"run": name, "variant": d["variant"], "ep": d.get("ep"), "htp_strict_ok": d.get("htp_strict_ok"), "aborted": s["aborted"], "n": s["n"],
             "p50_all": pct(lat, 50), "p95_all": pct(lat, 95), "hz_all": 1000.0 / float(np.mean(lat)),
             "first2_p50": f50, "last2_p50": l50, "ratio": l50 / f50, "throttled": bool(l50 > 1.15 * f50),
             "per_min_p50": [round(b["p50_ms"], 2) for b in bins], "per_min_p95": [round(b["p95_ms"], 2) for b in bins],
             "per_min_n": [b["n"] for b in bins],
             "battery_start": s["battery_start"], "battery_end": s["battery_end"], "battery_drop_pct": s["battery_drop_pct"],
             "max_battery_temp_c": s["max_battery_temp_c"], "max_thermal_status": s["max_thermal_status"],
             "plugged_seen": sorted({x["plugged"] for x in smp} | {s["battery_start"]["plugged"], s["battery_end"]["plugged"]}),
             "thermal_by_minute": [max([x["thermal"] for x in smp if int(x["t_s"] // 60) == m] or [None]) for m in range(len(bins))]}
        ss = json.loads((OUT / "raw" / f"{name}.samples.json").read_text(encoding="utf-8-sig"))
        ss = ss if isinstance(ss, list) else [ss]
        r["max_skin_c"] = max(x["skin"] for x in ss if x.get("skin") is not None)
        r["max_thermal_status_dumpsys"] = max(x["thermal"] for x in ss)
        r["powered_any_dumpsys"] = any(x["powered"] for x in ss)
        rows.append(r)
    (OUT / "summary_A.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    md.append("| run | n | p50 / p95 ms (10 min) | Hz | first-2-min p50 | last-2-min p50 | ratio | throttled | batt % start->end | max skin C | max thermal | max batt C |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        md.append(f"| {r['run']} | {r['n']} | {r['p50_all']:.2f} / {r['p95_all']:.2f} | {r['hz_all']:.1f} | {r['first2_p50']:.2f} | {r['last2_p50']:.2f} | {r['ratio']:.3f} | "
                  f"{'YES' if r['throttled'] else 'no'} | {r['battery_start']['pct']}->{r['battery_end']['pct']} | {r['max_skin_c']} | {max(r['max_thermal_status'], r['max_thermal_status_dumpsys'])} | {r['max_battery_temp_c']} |")
    md.append("")
    for r in rows:
        md.append(f"{r['run']} per-min p50: {r['per_min_p50']}")
        md.append(f"{r['run']} per-min p95: {r['per_min_p95']}")
        md.append(f"{r['run']} thermal per min (in-app): {r['thermal_by_minute']}")
    return md


def part_b():
    out, md = {}, ["", "| model (run) | EP | n | p50 ms | p95 ms | Hz | batt % |", "|---|---|---|---|---|---|---|"]
    pooled: dict[str, list] = {}
    for t in ["fp_qdq_htp", "fp_fp32_cpu", "app_det"]:
        for p in (1, 2):
            d = load(f"B_{t}_p{p}")
            for i, r in enumerate(d["runs"], 1):
                lat = np.array(r.get("latency_ms") or [])
                keys = ", ".join(f"{k}={v}" for k, v in r.items() if k in ("n", "p50_ms", "p95_ms", "hz", "p50", "p95", "mean_ms"))
                out.setdefault(t, []).append({"pass": p, "run": i, **{k: v for k, v in r.items() if k != "latency_ms"}})
                md.append(f"| {t} p{p}r{i} | {d.get('ep') or d.get('det_backend_used')} | {r['n']} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['hz']:.1f} | "
                          f"{r['battery_start']['pct']}->{r['battery_end']['pct']} (plugged {r['battery_start']['plugged']}/{r['battery_end']['plugged']}), thermal max {r['max_thermal_status']}, batt {r['max_battery_temp_c']} C |")
                if len(lat):
                    pooled.setdefault(t, []).extend(lat.tolist())
            out[t].append({"pass": p, "ep": d.get("ep"), "htp_strict_ok": d.get("htp_strict_ok"), "model_bytes": d.get("model_bytes"),
                           "warmup_inferences": d.get("warmup_inferences")})
    (OUT / "summary_B.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for t, v in pooled.items():
        md.append(f"| **{t} pooled** | | {len(v)} | {pct(v, 50):.2f} | {pct(v, 95):.2f} | {1000.0 / np.mean(v):.1f} | |")
    return md, out, pooled


if __name__ == "__main__":
    md = part_a()
    mdb, out, pooled = part_b()
    print("\n".join(md))
    print(json.dumps(out["fp_qdq_htp"][:2], indent=1))
    (OUT / "tables.md").write_text("\n".join(md + mdb), encoding="utf-8")
