"""Lane stability from lanes.csv (app_fps_protocol_v1 amendment 2, F12L / F13): how often an ego lane is lost from one lane result to
the next, and how far its far end (smallest y) jumps.

Ego lanes as in score_g3_frame.py: at y_ref = crop_top + 0.85 * crop_h (app CropSpec), left = nearest lane left of the image centre,
right = nearest lane right of it. For consecutive lane results (by seq):
  loss_left / loss_right: share of pairs where the previous result had that ego lane and the current one has none;
  far_jump_px: |min y(current) - min y(previous)| of the same-side ego lane when both results have it (median, p90, share > 40 px);
  far_jump is also given relative to the bitmap height.
Descriptive only: amendment 2 registers no gate on these numbers.

  python scripts/phone/lane_stability.py --runs <run dir> [<run dir> ...] --crop-top-frac 0.17 --out lane_stability.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_g3_frame import Y_REF_FRAC, app_crop, ego_pair, parse_lanes  # noqa: E402

JUMP_PX = 40.0


def run_stability(run_dir: Path, crop_top_frac: float) -> dict:
    rows = []
    with open(run_dir / "lanes.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: int(r["seq"]))
    prev = None
    pairs = 0
    lost = {"left": 0, "right": 0}
    had = {"left": 0, "right": 0}
    jumps: dict[str, list[float]] = {"left": [], "right": []}
    img_h = None
    for r in rows:
        w, h = float(r["img_w"]), float(r["img_h"])
        img_h = h
        top, ch = app_crop(int(w), int(h), crop_top_frac)
        y_ref = top + Y_REF_FRAC * ch
        left, right = ego_pair(parse_lanes(r["lanes"]), w, y_ref)
        cur = {"left": left, "right": right}
        if prev is not None:
            pairs += 1
            for s in ("left", "right"):
                if prev[s] is not None:
                    had[s] += 1
                    if cur[s] is None:
                        lost[s] += 1
                    else:
                        jumps[s].append(abs(float(cur[s][:, 1].min()) - float(prev[s][:, 1].min())))
        prev = cur
    out = {"run": run_dir.name, "lane_results": len(rows), "pairs": pairs}
    for s in ("left", "right"):
        j = np.asarray(jumps[s], dtype=float)
        out[f"loss_{s}"] = lost[s] / had[s] if had[s] else None
        out[f"far_jump_{s}_px_median"] = float(np.median(j)) if j.size else None
        out[f"far_jump_{s}_px_p90"] = float(np.percentile(j, 90)) if j.size else None
        out[f"far_jump_{s}_share_gt{int(JUMP_PX)}px"] = float((j > JUMP_PX).mean()) if j.size else None
        out[f"far_jump_{s}_p90_rel_h"] = float(np.percentile(j, 90) / img_h) if j.size and img_h else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--crop-top-frac", type=float, default=0.17)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = [run_stability(Path(r), a.crop_top_frac) for r in a.runs]
    Path(a.out).write_text(json.dumps({"crop_top_frac": a.crop_top_frac, "jump_px": JUMP_PX, "runs": res}, indent=1),
                           encoding="utf-8")
    for r in res:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
