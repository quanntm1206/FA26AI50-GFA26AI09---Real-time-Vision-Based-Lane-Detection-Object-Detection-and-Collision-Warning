"""phone_lane_fps_protocol_v1: gather gates G1-G4 + stream stats into one JSON and draw the charts (charts drawn from that JSON).

  python scripts/phone/lane_fps_report.py --runs D:/FA26AI71_lane_phone/runs_a2/stream --lane D:/FA26AI71_lane_phone/runs/lane \
      --val D:/FA26AI71_lane_phone/val --parity D:/FA26AI71_lane_phone/parity_g1.json --out docs/reports/lane/phone_lane_fps_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lane_fps_stats as S

VAL_KEY = {"clrnet800": "clrnet800_fp32", "clrnet800_int8": "clrnet800_int8", "clrnet640": "clrnet640_fp32",
           "clrnet640_int8": "clrnet640_int8", "clrnet640_split_gpu": "clrnet640_fp32"}


def lat(lane_dir: Path, model: str) -> dict:
    d = json.loads((lane_dir / f"culane_lat_{model}" / "results.json").read_text(encoding="utf-8"))
    v = sorted(float(x["lane_clrnet"]["infer_ms"]) for x in d["items"][30:] if x.get("lane_clrnet"))
    return {"n": len(v), "p50": S._pct(v, 0.5), "p95": S._pct(v, 0.95)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--lane", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--parity", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    parity = {k: json.loads(v) for k, v in json.loads(a.parity.read_text(encoding="utf-8-sig")).items()}
    f1 = {k: json.loads((a.val / k / "val_f1.json").read_text())["f_measure"] for k in set(VAL_KEY.values())}
    g2_thr = f1["clrnet800_fp32"] - 0.01
    variants = {m: {"static_infer_ms": lat(a.lane, m), "G1_parity": parity[m]["all_lanes_match_rate"],
                    "G1_pass": parity[m]["G1_pass"], "val_f1_app_path": f1[VAL_KEY[m]],
                    "G2_pass": f1[VAL_KEY[m]] >= g2_thr} for m in VAL_KEY}
    runs = sorted(p for p in a.runs.iterdir() if p.is_dir() and not p.name.endswith(tuple(f"_attempt{i}" for i in range(1, 4))))
    stats = {p.name: S.stats(p) for p in runs}
    base = next(k for k in stats if "_sync_clrnet800_default" in k)
    b = stats[base]
    streams = {}
    for k, s in stats.items():
        model = s["headless"]["lane_model"]
        same_sync = next((x for x in stats if f"_sync_{model}_default" in x), None)
        g3 = S.compare_events(a.runs / (same_sync or base), a.runs / k) if k != base else None
        g4 = s["det_ms_p50"] <= 1.10 * b["det_ms_p50"] and s["severe_s"] <= b["severe_s"]
        streams[k] = {**{x: s[x] for x in ("headless", "frames", "fps_10min", "fps_min_p50", "fps_min_p10", "fps_first_2min", "fps_per_minute",
                                            "det_ms_p50", "det_ms_p95", "lane_ms_p50", "lane_ms_p95", "lane_age_ms_p50",
                                            "lane_age_ms_p95", "lane_results_per_s", "thermal_status_s", "severe_s",
                                            "pause_gaps_s", "ap_c_max", "skin_c_max", "lane_events")},
                      "G3": g3, "G4_pass": g4 if k != base else None,
                      "G1_G2_pass": variants[model]["G1_pass"] and variants[model]["G2_pass"]}
    elig = {k: v for k, v in streams.items() if v["headless"]["lane_mode"] == "async" and v["G1_G2_pass"]
            and v["G3"] and v["G3"]["G3_pass"] and v["G4_pass"]}
    sel = None
    if elig:
        best = max(elig, key=lambda k: elig[k]["fps_min_p50"])
        b800 = [k for k in elig if elig[k]["headless"]["lane_model"].startswith("clrnet800")]
        best800 = max(b800, key=lambda k: elig[k]["fps_min_p50"]) if b800 else None
        sel = best800 if best800 and elig[best800]["fps_min_p50"] >= 0.95 * elig[best]["fps_min_p50"] else best
    doc = {"protocol": "docs/reports/lane/phone_lane_fps_protocol_v1.json", "baseline": base, "G2_threshold": g2_thr,
           "variants": variants, "streams": streams, "eligible": sorted(elig), "selected": sel}
    (a.out / "phone_lane_fps_v1.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    charts(doc, a.out)
    print("selected", sel, "eligible", sorted(elig))


def charts(doc: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = doc["streams"]
    names = sorted(st, key=lambda k: (st[k]["headless"]["lane_mode"] != "sync", k))
    label = lambda k: f"{st[k]['headless']['lane_mode']}\n{st[k]['headless']['lane_model']}\n{st[k]['headless']['lane_threads']}"
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], [st[k]["fps_first_2min"] for k in names], 0.4, label="first 2 min", color="#9ecae1")
    ax.bar([i + 0.2 for i in x], [st[k]["fps_min_p50"] for k in names], 0.4, label="10 min, p50 per minute", color="#3182bd")
    ax.set_xticks(list(x), [label(k) for k in names], fontsize=8)
    ax.set_ylabel("pipeline FPS (inferred frames / s)")
    ax.set_title("AdasProto on A73, detector 544x960 fp16 GPU, 10-min clip, uncapped")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fps_by_config.png", dpi=150)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for k in names:
        ax.plot(range(1, len(st[k]["fps_per_minute"]) + 1), st[k]["fps_per_minute"], marker="o", label=label(k).replace("\n", " "))
    ax.set_xlabel("minute")
    ax.set_ylabel("FPS")
    ax.set_title("FPS per minute (drops = Android SEVERE pauses inference)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fps_per_minute.png", dpi=150)
    v = doc["variants"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ks = list(v)
    ax.bar(ks, [v[k]["static_infer_ms"]["p50"] for k in ks], color="#756bb1")
    ax.set_ylabel("lane infer ms, p50 (300 CULane VAL images, phone)")
    ax.set_title("Static lane latency on A73")
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "lane_static_latency.png", dpi=150)


if __name__ == "__main__":
    main()
