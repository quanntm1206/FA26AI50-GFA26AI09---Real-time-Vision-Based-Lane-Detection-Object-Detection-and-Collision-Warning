"""Data + charts for docs/reports/lane/LANE_FULL_REPORT.md (A73 lane FPS part), computed from the pulled run logs.

  python scripts/phone/lane_full_report_charts.py --runs-root D:/FA26AI71_lane_phone

Writes docs/reports/lane/lane_full_report/{streams.json, static.json, lane_rps_per_minute.png, skin_per_minute.png,
static_latency.png}. Every stream run = one pulled AdasProto log dir (metrics.csv, thermal_host.csv, run.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "reports" / "lane" / "lane_full_report"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane_fps_stats  # noqa: E402

# label -> run dir relative to --runs-root (attempt1 = official run)
STREAMS = {
    "sync, policy v1 (old app)": "runs_tp2/stream/stream_544x960_fp16_gpu_app_v1_sync_app_v1_attempt1",
    "async, policy v1": "runs_tp2/stream/stream_544x960_fp16_gpu_app_v1_async_app_v1_attempt1",
    "sync, policy v2": "runs_tp2/stream/stream_544x960_fp16_gpu_app_sync_app_attempt1",
    "async, policy v2": "runs_tp2/stream/stream_544x960_fp16_gpu_app_async_app_attempt1",
    "async, v2, xnnpack4 (previous default)": "runs_v4/stream/stream_544x960_fp16_gpu_app_async_app_xnn4_attempt1",
    "async, v3 SEVERE lane/2, xnnpack4": "runs_tp3/stream/stream_544x960_fp16_gpu_app_v3_async_app_v3_xnn4_attempt1",
    "async, v4 headroom, xnnpack4 (new default)": "runs_v6/stream/stream_544x960_fp16_gpu_app_v4_async_app_v4_xnnpack4_attempt1",
    "async, v5 SEVERE lane/3, xnnpack4": "runs_v6/stream/stream_544x960_fp16_gpu_app_v5_async_app_v5_xnnpack4_attempt1",
    "async, v6 SEVERE 2fps lane/2, xnnpack4": "runs_v6/stream/stream_544x960_fp16_gpu_app_v6_async_app_v6_xnnpack4_attempt1",
}
# label -> culane_lat dir (static bench, CULane VAL 330 images)
STATIC = {
    "800 fp32 default": "runs/lane/culane_lat_clrnet800",
    "800 fp32 4 thr": "runs_v3/lane/culane_lat_clrnet800_t4",
    "800 fp32 xnnpack2": "runs_v6/lane/culane_lat_clrnet800_txnnpack2",
    "800 fp32 xnnpack3": "runs_v6/lane/culane_lat_clrnet800_txnnpack3",
    "800 fp32 xnnpack4": "runs_v3/lane/culane_lat_clrnet800_txnnpack4",
    "800 fp32 nnapi": "runs_v6/lane/culane_lat_clrnet800_tnnapi",
    "800 fp32 nnapi_fp16": "runs_v6/lane/culane_lat_clrnet800_tnnapi_fp16",
    "800 int8": "runs/lane/culane_lat_clrnet800_int8",
    "640 fp32": "runs/lane/culane_lat_clrnet640",
    "640 int8": "runs/lane/culane_lat_clrnet640_int8",
    "640 split GPU": "runs/lane/culane_lat_clrnet640_split_gpu",
    "800 GridSample rewrite": "runs_v4/lane/culane_lat_clrnet800_gs",
    "800 gs xnnpack4": "runs_v4/lane/culane_lat_clrnet800_gs_txnnpack4",
    "800 split gs": "runs_v4/lane/culane_lat_clrnet800_split_gs",
    "640 split gs": "runs_v4/lane/culane_lat_clrnet640_split_gs",
}


def lane_rps_per_minute(run: Path) -> list[float]:
    rows = list(csv.DictReader((run / "metrics.csv").open(newline="", encoding="utf-8")))
    t0 = int(rows[0]["t_ns"])
    if "lane_seq" not in rows[0]:
        return []
    seen: dict[str, int] = {}
    for r in rows:
        if r["lane_seq"] and r["lane_seq"] not in seen:
            seen[r["lane_seq"]] = int(r["lane_src_t_ns"] or r["t_ns"])
    pm = [0] * 10
    for t in seen.values():
        m = (t - t0) // 60_000_000_000
        if 0 <= m < 10:
            pm[m] += 1
    return [round(c / 60, 3) for c in pm]


def skin_per_minute(run: Path) -> list[float | None]:
    rows = list(csv.DictReader((run / "thermal_host.csv").open(newline="", encoding="utf-8")))
    t0 = int(rows[0]["elapsed_realtime_ns"])
    out: list[float | None] = []
    for m in range(10):
        v = [float(r["SKIN_c"]) for r in rows if r["SKIN_c"] and m <= (int(r["elapsed_realtime_ns"]) - t0) / 60e9 < m + 1]
        out.append(round(max(v), 1) if v else None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    streams = {}
    for label, rel in STREAMS.items():
        run = a.runs_root / rel
        if not (run / "metrics.csv").exists():
            print("missing", label, run)
            continue
        s = lane_fps_stats.stats(run)
        bat = [float(r["BAT_c"]) for r in csv.DictReader((run / "thermal_host.csv").open()) if r["BAT_c"]]
        pm = lane_rps_per_minute(run)
        streams[label] = {
            "run": rel, "fps_10min": s["fps_10min"], "fps_per_minute": s["fps_per_minute"], "det_ms_p50": s["det_ms_p50"],
            "lane_ms_p50": s["lane_ms_p50"], "lane_age_ms_p50": s["lane_age_ms_p50"], "lane_age_ms_p95": s["lane_age_ms_p95"],
            "thermal_status_s": s["thermal_status_s"], "skin_c_max": s["skin_c_max"], "ap_c_max": s["ap_c_max"],
            "bat_c_max": max(bat) if bat else None, "span_s": s["span_s"], "lane_rps_per_minute": pm,
            "lane_rps_sustained_min4_10": round(sum(pm[3:]) / 7, 3) if pm else None, "skin_c_per_minute": skin_per_minute(run),
        }
    static = {}
    for label, rel in STATIC.items():
        f = a.runs_root / rel / "results.json"
        if not f.exists():
            print("missing", label, f)
            continue
        it = json.loads(f.read_text())["items"]
        ms = [i["lane_clrnet"]["infer_ms"] for i in it if "infer_ms" in i.get("lane_clrnet", {})]
        static[label] = {"dir": rel, "n": len(ms), "errors": len(it) - len(ms),
                         "infer_ms_p50": round(statistics.median(ms), 1) if ms else None}
    (OUT / "streams.json").write_text(json.dumps(streams, indent=1))
    (OUT / "static.json").write_text(json.dumps(static, indent=1))

    for key, fname, ylab in (("lane_rps_per_minute", "lane_rps_per_minute.png", "lane results / s"),
                             ("skin_c_per_minute", "skin_per_minute.png", "max SKIN temp in minute (C)")):
        fig, ax = plt.subplots(figsize=(9, 5))
        for label, d in streams.items():
            ys = d[key]
            if ys:
                ax.plot(range(1, len(ys) + 1), [y if y is not None else float("nan") for y in ys], "o-", ms=3, label=label)
        ax.set_xlabel("minute of the 10-min clip")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("Samsung A73, yolo11n 544x960 GPU + CLRNet-R18 800x320")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=120)
        plt.close(fig)

    lab = [k for k, v in static.items() if v["infer_ms_p50"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(lab, [static[k]["infer_ms_p50"] for k in lab], color="#4C78A8")
    for i, k in enumerate(lab):
        ax.text(static[k]["infer_ms_p50"] + 3, i, f'{static[k]["infer_ms_p50"]:.0f}', va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("CLRNet infer p50 on A73 (ms), static bench, CULane VAL 330")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "static_latency.png", dpi=120)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
