"""amendment 18 (G3) analysis: where does the A73 frame rate go when the phone is hot? (read-only, no gate)

For every finished run folder (metrics.csv + thermal.csv + host_power.csv), per thermal status (NONE / LIGHT / MODERATE / SEVERE):
share of run time, frame Hz (metrics.csv rows per second), the app's fps_cap and lane_every_nth (thermal.csv, app thermal policy), and the
median stage times of metrics.csv (det_ms, lane_infer_ms, video_convert_ms, tracker_ms, frame_ms). thermal.csv samples are matched to
metrics rows by time since each file's first row (the two files use different clock bases; nearest earlier sample). Writes <out>.json and a figure <out>.png (frame Hz and fps_cap over time, coloured by thermal
status, one panel per run); the figure is drawn from the json data by this script (charts as code).

  python scripts/phone/thermal_fps_analysis.py --runs E:/adastest_data/runs/amend12_D13/*/P/* E:/adastest_data/runs/amend12_H1/*/P/* \
      --out D:/FA26AI71_d4/out/amend18/thermal_fps
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ["det_ms", "lane_infer_ms", "video_convert_ms", "tracker_ms", "frame_ms", "total_ms"]
ORDER = ["NONE", "LIGHT", "MODERATE", "SEVERE", "CRITICAL"]


def analyse(run: Path) -> dict:
    m = pd.read_csv(run / "metrics.csv").sort_values("t_ns")
    th = pd.read_csv(run / "thermal.csv").sort_values("t_ns")
    # metrics.csv and thermal.csv use different clock bases (constant offset): align both on time since their own first row
    m = m.assign(t_rel=m.t_ns - m.t_ns.iloc[0])
    th = th.assign(t_rel=th.t_ns - th.t_ns.iloc[0])
    j = pd.merge_asof(m, th[["t_rel", "thermal_status", "fps_cap", "lane_every_nth", "power_mw", "battery_temp_c"]].rename(columns={"lane_every_nth": "th_lane_every"}), on="t_rel",
                      direction="backward").dropna(subset=["thermal_status"])
    t = j.t_rel / 1e9
    j = j.assign(t_s=t, sec=np.floor(t).astype(int))
    per_sec = j.groupby("sec").agg(hz=("t_ns", "size"), status=("thermal_status", "last"), cap=("fps_cap", "last"))
    out = {"run": run.name, "duration_s": float(t.iloc[-1]), "frame_hz_mean": float(len(j) / max(t.iloc[-1], 1e-9)), "by_status": {}}
    for s in ORDER:
        g, ps = j[j.thermal_status == s], per_sec[per_sec.status == s]
        if not len(g):
            continue
        out["by_status"][s] = {"time_share": float(len(ps) / len(per_sec)), "frame_hz": float(ps.hz.mean()),
                               "fps_cap_p50": float(g.fps_cap.median()), "lane_every_p50": float(g.th_lane_every.median()),
                               "power_mw_p50": float(g.power_mw.median()),
                               **{f"{c}_p50": float(g[c].median()) for c in STAGES if c in g}}
    out["series"] = {"t": per_sec.index.tolist(), "hz": per_sec.hz.tolist(), "cap": per_sec.cap.tolist(), "status": per_sec.status.tolist()}
    return out


def plot(res: list[dict], png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"NONE": "#2b8a3e", "LIGHT": "#f08c00", "MODERATE": "#e03131", "SEVERE": "#862e9c", "CRITICAL": "#000000"}
    fig, axs = plt.subplots(len(res), 1, figsize=(11, 1.9 * len(res)), sharex=True, squeeze=False)
    for ax, r in zip(axs[:, 0], res):
        s = r["series"]
        ax.scatter(s["t"], s["hz"], c=[col.get(x, "#888") for x in s["status"]], s=3)
        ax.plot(s["t"], s["cap"], color="#1c7ed6", lw=1, label="fps_cap")
        ax.set_ylabel("Hz")
        ax.set_title(f'{r["run"]}  mean {r["frame_hz_mean"]:.1f} Hz', fontsize=9, loc="left")
        ax.set_ylim(0, 22)
    axs[-1, 0].set_xlabel("run time (s); dots = frames per second coloured by thermal status (green NONE, orange LIGHT, red MODERATE)")
    fig.tight_layout()
    fig.savefig(png, dpi=110)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = [analyse(r) for r in a.runs if (r / "metrics.csv").is_file() and (r / "thermal.csv").is_file()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    plot(res, a.out.with_suffix(".png"))
    for r in res:
        print(r["run"], round(r["frame_hz_mean"], 2), {s: (round(v["time_share"], 2), round(v["frame_hz"], 1), v["fps_cap_p50"],
                                                          round(v.get("det_ms_p50", 0), 1), round(v.get("video_convert_ms_p50", 0), 1))
                                                       for s, v in r["by_status"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
