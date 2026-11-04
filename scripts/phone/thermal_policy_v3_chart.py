"""Chart for phone_thermal_policy_v3.md from docs/reports/lane/phone_thermal_policy_v3.json (+ thermal_host.csv of both runs).

  python scripts/phone/thermal_policy_v3_chart.py --runs-root D:/FA26AI71_lane_phone
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "docs" / "reports" / "lane"
SUB = {"v2_ref": "runs_v4/stream", "v3": "runs_tp3/stream"}
LABEL = {"v2_ref": "v2: SEVERE lane/5", "v3": "v3: SEVERE lane/2"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    a = ap.parse_args()
    d = json.loads((REP / "phone_thermal_policy_v3.json").read_text())
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for k, c in (("v2_ref", "#4C78A8"), ("v3", "#E45756")):
        pm = d[k]["lane_rps_per_minute"]
        ax1.plot(range(1, 11), pm, "o-", color=c, label=LABEL[k])
        rows = list(csv.DictReader((a.runs_root / SUB[k] / d[k]["run"] / "thermal_host.csv").open()))
        t0 = int(rows[0]["elapsed_realtime_ns"])
        ax2.plot([(int(r["elapsed_realtime_ns"]) - t0) / 60e9 + 1 for r in rows], [float(r["SKIN_c"]) for r in rows], color=c,
                 label=LABEL[k])
        crit = [(int(r["elapsed_realtime_ns"]) - t0) / 60e9 + 1 for r in rows if int(r["thermal_status"]) >= 4]
        if crit:
            ax2.axvspan(min(crit), max(crit) + 1 / 6, color=c, alpha=0.15, label="CRITICAL (app stops)")
    ax1.set_ylabel("lane results / s")
    ax1.set_title("A73, async lane clrnet800 xnnpack4 + yolo11n GPU, 10-min clip")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.set_ylabel("SKIN temp (C)")
    ax2.set_xlabel("minute")
    ax2.legend()
    ax2.grid(alpha=0.3)
    out = REP / "phone_thermal_policy_v3.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
