"""amendment 79: operating curve of OURS (B12) over the level-1 TTC threshold warn_s on the 11 A73 test segments (descriptive).

  python scripts/ext78/curve79.py --out E:/week_runs/a79
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import score78 as s78  # noqa: E402

WARN = [1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    lab_lvl = s78.le.load_labels(s78.LABELS)
    lab_t = s78.te.attach_tiers(s78.te.load_label_table(s78.LABELS), s78.te.load_tiers(s78.TIERS))
    rows = []
    for w in WARN:
        fil = s78.replay(a.out, f"W{w:g}", 0, ["--suppress", "S12:m=2", "--warn-s", str(w)])
        seg = s78.segs_only(s78.cs.per_segment(fil, lab_lvl, lab_t))
        sm = s78.cs.summary(seg)
        tt = s78.ttcs(fil, lab_lvl)
        n_on = sum(len(p["onsets"]) for sg, p in s78.le.load_point(fil).items() if sg in s78.SEGS)
        h = sm["hours"]
        rows.append({"warn_s": w, "false_per_h_pess": sm["l1_false_per_h_pess"]["value"], "false_per_h_opt": sm["l1_false_per_h_opt"]["value"],
                     "poisson95_pess": sm["l1_false_per_h_pess"]["poisson95"], "threats": sm["valid_threats_caught"],
                     "median_ttc_first": float(np.median(tt)) if tt else None, "onsets_per_h": n_on / h, "hours": h})
        print(json.dumps(rows[-1]), flush=True)
    ok = [r for r in rows if r["warn_s"] == 2.7][0]
    res = {"curve": rows, "control_2.7_equals_B12": abs(ok["false_per_h_pess"] - 80 / ok["hours"]) < 1e-9 and ok["threats"] == 97}
    (a.out / "curve.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("control", res["control_2.7_equals_B12"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    th = [r["threats"] for r in rows]
    fp = [r["false_per_h_pess"] for r in rows]
    fo = [r["false_per_h_opt"] for r in rows]
    ax.fill_between(th, fo, fp, color="#9ecae1", alpha=0.5, label="unlabelled onsets (opt - pess)")
    ax.plot(th, fp, "o-", color="#08519c", label="false / h, unlabelled = false")
    ax.plot(th, fo, "o--", color="#6baed6", label="false / h, unlabelled = neutral")
    for r in rows:
        ax.annotate(f"{r['warn_s']:g} s", (r["threats"], r["false_per_h_pess"]), textcoords="offset points", xytext=(4, 6), fontsize=8,
                    fontweight="bold" if r["warn_s"] == 2.7 else "normal")
    ax.set_xlabel("valid threats caught (11 A73 segments, 2.98 h)")
    ax.set_ylabel("false level>=1 warnings per hour")
    ax.set_title("OURS (S12) operating curve over the level-1 TTC threshold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(a.out / "curve.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
