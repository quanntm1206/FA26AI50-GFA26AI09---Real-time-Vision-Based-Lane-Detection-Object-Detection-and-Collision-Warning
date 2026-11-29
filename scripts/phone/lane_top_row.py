"""Lane far-end (top row) vs CLRNet-R18 (app_fps_protocol_v1 amendment 11, step 1 gate "ego-pair top row p50 at least 40 px closer
to the CLRNet ego-pair top row p50").

For every lane result in the window (lanes.csv of a phone run, or offline_run.json of lane_replay simulate) whose CLRNet reference is in
the score_g3_frame ref cache (key "<video_ms>:<W>x<H>:<crop_top>"): the ego pair (score_g3_frame.ego_pair at y_ref = crop_top + 0.85 crop_h)
of the run lanes and of the reference; top row = smallest y of the lane (image rows). Per side, frames where both the run and the reference
have that side are paired. Output: p50 top row of run / reference per side and pooled, p50 of (run top - reference top) (> 0 = run lane
ends lower = shorter), and the number of paired sides. Run score_g3_frame.py with --ref-cache first so the cache holds the references.

  python scripts/phone/lane_top_row.py --offline-run SIM/offline_run.json --ref-cache D:/FA26AI71_d4/out/lane_a4/g3_ref_cache.json \
      --crop-top-frac 0.17 --window-min 5.27,15 --out top.json
"""
import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_g3_frame as G  # noqa: E402

def read_items(run: str | None, offline_run: str | None) -> list[dict]:
    if offline_run:
        return json.loads(Path(offline_run).read_text(encoding="utf-8"))["items"]
    rows = []
    with open(Path(run) / "lanes.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({"video_ms": int(float(r["video_ms"])), "img_w": int(r["img_w"]), "img_h": int(r["img_h"]), "lanes": r["lanes"]})
    return rows


def top_rows(items, cache: dict, crop_top_frac: float, lo_ms: float, hi_ms: float) -> dict:
    run_t = {"left": [], "right": []}
    ref_t = {"left": [], "right": []}
    diff = []
    n_items = n_ref = 0
    for it in items:
        t = float(it["video_ms"])
        if not lo_ms <= t <= hi_ms:
            continue
        n_items += 1
        w, h = int(it["img_w"]), int(it["img_h"])
        top, ch = G.app_crop(w, h, crop_top_frac)       # same crop / cache key as score_g3_frame
        key = f"{int(it['video_ms'])}:{w}x{h}:{top}"
        if key not in cache:
            continue
        n_ref += 1
        y_ref = top + G.Y_REF_FRAC * ch
        rl, rr = G.ego_pair(G.parse_lanes(it["lanes"]), w, y_ref)
        fl, fr = G.ego_pair(G.parse_lanes(cache[key]), w, y_ref)
        for side, a, b in (("left", rl, fl), ("right", rr, fr)):
            if a is None or b is None:
                continue
            ta, tb = float(a[:, 1].min()), float(b[:, 1].min())
            run_t[side].append(ta)
            ref_t[side].append(tb)
            diff.append(ta - tb)
    pooled_run = run_t["left"] + run_t["right"]
    pooled_ref = ref_t["left"] + ref_t["right"]
    med = lambda v: st.median(v) if v else None  # noqa: E731
    return {"items": n_items, "items_with_ref": n_ref, "paired_sides": len(diff),
            "run_top_p50": med(pooled_run), "ref_top_p50": med(pooled_ref), "gap_p50": med(diff),
            "run_top_p50_left": med(run_t["left"]), "run_top_p50_right": med(run_t["right"]),
            "ref_top_p50_left": med(ref_t["left"]), "ref_top_p50_right": med(ref_t["right"]),
            "abs_gap_of_p50": (abs(med(pooled_run) - med(pooled_ref)) if pooled_run else None)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run")
    src.add_argument("--offline-run")
    ap.add_argument("--ref-cache", required=True)
    ap.add_argument("--crop-top-frac", type=float, default=0.17)
    ap.add_argument("--window-min", default="0,1e9")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (float(v) * 60000.0 for v in a.window_min.split(","))
    cache = json.loads(Path(a.ref_cache).read_text(encoding="utf-8"))
    res = top_rows(read_items(a.run, a.offline_run), cache, a.crop_top_frac, lo, hi)
    res["params"] = {"run": a.run, "offline_run": a.offline_run, "ref_cache": a.ref_cache, "crop_top_frac": a.crop_top_frac,
                     "window_min": a.window_min}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "params"}))


if __name__ == "__main__":
    main()
