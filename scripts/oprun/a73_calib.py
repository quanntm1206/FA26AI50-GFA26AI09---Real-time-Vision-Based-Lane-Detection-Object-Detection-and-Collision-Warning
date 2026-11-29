"""amendment 58: per-segment camera calibration {cx, v0, H} for the 11 A73 test segments (amendment 47 method, E:/week_runs/a47_path.py calib()).

E:/week_runs/calib_a73.json only holds 6 of the 15 group-T runs (082052, 084053 and four non-test ones). This script recomputes calib() for every
requested segment from the phone run's lanes.csv (same code as a47_path.calib / make_calib.py), reports how the segments already in calib_a73.json
compare, and writes a merged map (entries of the existing file are kept as they are) to --out. calib_a73.json itself is not modified.

  python scripts/oprun/a73_calib.py --t-segments E:/week_runs/t_segments.txt --phone E:/week_runs/tier2/T --out E:/week_runs/a58/calib_a73_t11.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
from score_g3_frame import app_crop, ego_pair, x_at  # noqa: E402

LANE_W_M = 3.5
EXCLUDED = ("090054", "094055", "100056", "122655")      # spec: group T minus these four = the 11 test segments


def parse_lanes(s):
    if not isinstance(s, str) or not s:
        return []
    return [[tuple(float(v) for v in p.split(":")) for p in ln.split(";") if p] for ln in s.split("|")]


def calib(phone_run: Path) -> dict:
    """a47_path.calib verbatim (camera height from the median ego lane width at the app's lane row, vanishing point from lanes.csv)."""
    ln = pd.read_csv(phone_run / "lanes.csv")
    w, h = int(ln.img_w.iloc[0]), int(ln.img_h.iloc[0])
    v0 = float(ln.vp_y.dropna().median())
    cx = float(ln.vp_x.dropna().median())
    top, ch = app_crop(w, h, 0.17)
    lt = top + round(270 * ch / 590)
    v = lt + 0.85 * (top + ch - lt)
    widths = []
    for s in ln.lanes:
        lanes = [np.asarray(lane) for lane in parse_lanes(s) if len(lane) >= 2]
        left, right = ego_pair(lanes, w, v)
        if left is not None and right is not None:
            widths.append(abs(x_at(right, v) - x_at(left, v)))
    widths = np.array(widths)
    lo, hi = np.percentile(widths, [10, 90])
    wmed = float(np.median(widths[(widths >= lo) & (widths <= hi)]))
    return {"v0": v0, "cx": cx, "H": LANE_W_M * (v - v0) / wmed}


def test_segments(t_segments: Path) -> list[str]:
    names = [Path(p.strip()).stem.removeprefix("LaneTeach_") for p in t_segments.read_text().replace("\n", ",").split(",") if p.strip()]
    return [n for n in names if n.split("_")[-1] not in EXCLUDED]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--t-segments", type=Path, required=True)
    ap.add_argument("--phone", type=Path, required=True, help="folder with T_<seg> run folders (lanes.csv)")
    ap.add_argument("--existing", type=Path, default=Path("E:/week_runs/calib_a73.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    existing = json.loads(a.existing.read_text(encoding="utf-8")) if a.existing.is_file() else {}
    out, check = {}, {}
    for seg in test_segments(a.t_segments):
        c = calib(a.phone / f"T_{seg}")
        new = {"cx": round(c["cx"], 1), "v0": round(c["v0"], 1), "H": round(c["H"], 3)}
        if seg in existing:
            check[seg] = {k: [existing[seg][k], new[k]] for k in new}
            out[seg] = existing[seg]
        else:
            out[seg] = new
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"segments": len(out), "existing_vs_recomputed": check}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
