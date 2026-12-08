"""E4 / E4b summary: tablet M1 runs (fps, stage p50) + gates -> e4_summary.json + fps bar chart.


  python scripts/18_e4_summary.py --runs <run dir> ... --labels "<label>" ... --pass 1 0 ... [--out-png fig.png]

fps = processed frames / wall time (run.json, as the E2 tables); stages = p50 after 20 warm-up frames. --pass marks whether the configuration passes all locked metric gates (only those are coloured as eligible).
"""

import argparse
import datetime
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
WARMUP = 20
STAGES = ("ms_convert", "det_infer", "lane_infer", "lane_wait", "e2e")


def summarize(run: Path) -> dict:
    rows = [json.loads(line) for line in (run / "frames.jsonl").read_text().splitlines() if line.strip()]
    meta = json.loads((run / "run.json").read_text())
    fps = meta["n_frames"] / meta["wall_s"]  # same definition as the E2 tables
    w = rows[WARMUP:] if len(rows) > 2 * WARMUP else rows
    st = {k: float(np.median([r[k] if k in r else r["ms"][k] for r in w])) for k in STAGES}
    ran = [r["ms"]["lane_infer"] for r in w if r["ms"]["lane_infer"] > 0]  # frames where CLRNet ran
    st["lane_infer_when_run"] = float(np.median(ran)) if ran else None
    return {
        "run": run.name,
        "fps": fps,
        "stages_p50": st,
        "meta": {k: meta.get(k) for k in ("det_model", "det_backend", "lane_model", "lane_every", "threads_det",
                                          "threads_lane", "litert", "lane_litert", "thermal_start", "thermal_end")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--pass", dest="ok", nargs="+", type=int, required=True)
    ap.add_argument("--out-png")
    a = ap.parse_args()
    res = []
    for run, lab, ok in zip(a.runs, a.labels, a.ok):
        s = summarize(Path(run))
        s.update(label=lab, gates_pass=bool(ok))
        res.append(s)
        print(
            f"{lab:40s} fps {s['fps']:.2f} "
            + " ".join(f"{k} {v:.0f}" for k, v in s["stages_p50"].items() if v)
        )
    out = (
        HERE
        / "outputs"
        / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_e4_summary"
        )
    )
    out.mkdir(parents=True)
    (out / "e4_summary.json").write_text(json.dumps(res, indent=1))
    if a.out_png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(res) + 1.0), dpi=200)
        y = np.arange(len(res))[::-1]
        cols = ["#E8833A" if r["gates_pass"] else "#B9BEC4" for r in res]
        ax.barh(y, [r["fps"] for r in res], color=cols)
        for yi, r in zip(y, res):
            ax.text(r["fps"] + 0.05, yi, f"{r['fps']:.2f}", va="center", fontsize=8)
        ax.set_yticks(y, [r["label"] for r in res], fontsize=8)
        ax.set_xlabel("model frames per second (Tab S9 FE, M1, S1 60 s)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(
            "orange = passes all locked metric gates; grey = fails a gate", fontsize=8
        )
        fig.tight_layout()
        fig.savefig(a.out_png)
    print("wrote", out / "e4_summary.json")


if __name__ == "__main__":
    main()
