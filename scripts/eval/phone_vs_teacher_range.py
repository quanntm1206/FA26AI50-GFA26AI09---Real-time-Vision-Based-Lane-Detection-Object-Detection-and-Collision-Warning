"""Range fidelity of the phone against a reference range on the same objects: AbsRel overall and per reference-distance bin.

Registered protocol: docs/reports/app/phone_vs_teacher_v1.json (range: phone range_m vs FUc on the matched teacher box, IoU >= 0.5).
A phone box and a reference object are the same object when they have the same class and IoU >= 0.5 (greedy, highest IoU first, each box
used once). The pair is (phone range, reference range) and is dropped when either range is NaN, infinite or <= 0. Matching is done on the
boxes first, so a phone box without a range still takes its reference object and is not replaced by a second box on the same object.
AbsRel = mean |p - r| / r. Bins are by reference range: 0-15, 15-30, 30-50, >50 m (lower edge inclusive). The 95% CI is a percentile
bootstrap (2000 resamples, seed 17) that resamples 60 s segments of the clip (or sequences, for KITTI) with replacement.

The reference of the A73 clip is written by scripts/eval/fuc_reference.py, not here. Reference json:
{"frames": [{"video_ms", "objects": [{"x1", "y1", "x2", "y2", "cls", "range_m"}]}]}. Phone detections are the tracks.csv rows with
predicted == 0 at the video_ms of each reference frame (exact match). Phone class names are mapped to the 7 teacher classes by name;
other names are ignored and counted in the output ("unmapped_phone_classes").

  python scripts/eval/phone_vs_teacher_range.py a73 --run <run dir> --ref-json ref.json --out range_fidelity.json [--column range_m|v2m_m]

The pure functions (pair, abs_rel, bins, bootstrap_ci) need numpy only.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from phone_vs_teacher_object import CLASSES, IOU_THR, SEG_MS, BOOT_N, BOOT_SEED, iou, load_json, map_class, read_img_size, segments, write_json

BIN_EDGES = (0, 15, 30, 50, math.inf)
COLUMNS = ("range_m", "v2m_m")


# ---------------------------------------------------------------- pure functions

def _valid_range(v):
    """True for a finite range > 0 (None, NaN, inf, non-numbers and <= 0 are invalid)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


def match_boxes(phone_rows, ref_objects, iou_thr=0.5):
    """Greedy one-to-one matching of one frame. Returns [(phone_idx, ref_idx)].

    Only same-class candidates with IoU >= iou_thr are considered; the highest IoU is taken first (ties: phone index, then ref index).
    Boxes are dicts with cls, x1, y1, x2, y2.
    """
    cand = []
    for i, p in enumerate(phone_rows):
        pb = (p["x1"], p["y1"], p["x2"], p["y2"])
        for j, r in enumerate(ref_objects):
            if p["cls"] != r["cls"]:
                continue
            v = iou(pb, (r["x1"], r["y1"], r["x2"], r["y2"]))
            if v >= iou_thr:
                cand.append((-v, i, j))
    cand.sort()
    used_p, used_r, out = set(), set(), []
    for _, i, j in cand:
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        out.append((i, j))
    return out


def pair(phone_rows, ref_objects, iou_thr=0.5, column="range_m"):
    """[(phone_range, ref_range)] for the objects found in both lists (one frame).

    phone_rows: dicts with cls, x1, y1, x2, y2 and the phone range under `column` (default "range_m"). ref_objects: same box keys and
    "range_m". Pairs where either range is NaN, infinite or <= 0 are skipped.
    """
    out = []
    for i, j in match_boxes(phone_rows, ref_objects, iou_thr):
        p, r = phone_rows[i].get(column), ref_objects[j].get("range_m")
        if _valid_range(p) and _valid_range(r):
            out.append((float(p), float(r)))
    return out


def abs_rel(pairs):
    """Mean |p - r| / r over (phone_range, ref_range) pairs. None when there are no pairs."""
    pairs = list(pairs)
    if not pairs:
        return None
    return float(np.mean([abs(p - r) / r for p, r in pairs]))


def _bin_label(lo, hi):
    return f">{lo:g}" if math.isinf(hi) else f"{lo:g}-{hi:g}"


def bins(pairs, edges=BIN_EDGES):
    """{label: {"abs_rel", "n"}} by reference range; a bin is [lo, hi). Labels "0-15", "15-30", "30-50", ">50" for the default edges.

    abs_rel is None for an empty bin. Pairs outside the edges are not counted.
    """
    pairs = list(pairs)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [(p, r) for p, r in pairs if lo <= r < hi]
        out[_bin_label(lo, hi)] = {"abs_rel": abs_rel(sel), "n": len(sel)}
    return out


def bootstrap_ci(pairs, segs, n=2000, seed=17):
    """95% percentile CI (2.5, 97.5) of AbsRel, resampling segments (or sequences) with replacement.

    segs[i] is the segment id of pairs[i]; only segments that hold at least one pair are resampled. Returns (None, None) when there
    are no pairs. Deterministic for a given seed.
    """
    pairs, segs = list(pairs), list(segs)
    if len(pairs) != len(segs):
        raise ValueError(f"{len(pairs)} pairs vs {len(segs)} segment ids")
    if not pairs:
        return (None, None)
    ids = sorted(set(segs))
    pos = {s: k for k, s in enumerate(ids)}
    idx = np.array([pos[s] for s in segs])
    err = np.array([abs(p - r) / r for p, r in pairs])
    n_seg = len(ids)
    err_sum = np.bincount(idx, weights=err, minlength=n_seg)
    cnt = np.bincount(idx, minlength=n_seg).astype(np.float64)
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for it in range(n):
        w = np.bincount(rng.integers(0, n_seg, size=n_seg), minlength=n_seg).astype(np.float64)
        vals[it] = (w @ err_sum) / (w @ cnt)  # every segment holds >= 1 pair, so the denominator is > 0
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


# ---------------------------------------------------------------- I/O (stdlib only)

def _float_or_nan(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def read_phone_rows(tracks_csv, wanted_ms, column="range_m"):
    """{video_ms: [{cls (raw name), x1, y1, x2, y2, <column>}]} for the predicted == 0 rows whose video_ms is in wanted_ms (exact)."""
    wanted = set(wanted_ms)
    out = {}
    with open(tracks_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if _float_or_nan(row["predicted"]) != 0:
                continue
            ms = int(round(float(row["video_ms"])))
            if ms not in wanted:
                continue
            out.setdefault(ms, []).append({"cls": row["cls"], "x1": float(row["x1"]), "y1": float(row["y1"]),
                                           "x2": float(row["x2"]), "y2": float(row["y2"]), column: _float_or_nan(row[column])})
    return out


def _map_cls(items, unmapped):
    """Copies of the dicts with a teacher class name; the others are counted by original name in `unmapped` and dropped."""
    out = []
    for it in items:
        c = map_class(it["cls"])
        if c is None:
            unmapped[str(it["cls"])] += 1
            continue
        out.append({**it, "cls": c})
    return out


# ---------------------------------------------------------------- a73 mode

def evaluate_a73(run, ref_json, column="range_m", iou_thr=IOU_THR):
    """Phone range vs reference range on the reference frames of the clip. Returns the result dict."""
    if column not in COLUMNS:
        raise SystemExit(f"--column must be one of {COLUMNS}, got {column!r}")
    run = Path(run)
    ref = load_json(ref_json)
    frames = sorted(ref["frames"], key=lambda f: f["video_ms"])
    if not frames:
        raise SystemExit(f"{ref_json} has no frames")
    lanes = run / "lanes.csv"
    if lanes.exists():
        size = read_img_size(lanes)
        bad = sorted({(f["img_w"], f["img_h"]) for f in frames if "img_w" in f and (f["img_w"], f["img_h"]) != size})
        if bad:
            raise SystemExit(f"reference frame size {bad} differs from the phone bitmap size {size} in {lanes}")

    ms_list = [int(f["video_ms"]) for f in frames]
    phone_raw = read_phone_rows(run / "tracks.csv", ms_list, column)
    unmapped_phone, unmapped_ref = Counter(), Counter()
    pairs, pair_segs = [], []
    n_phone = n_ref = n_ref_valid = n_matched = 0
    for f, seg in zip(frames, segments(ms_list, SEG_MS)):
        phone = _map_cls(phone_raw.get(int(f["video_ms"]), []), unmapped_phone)
        objs = _map_cls(f["objects"], unmapped_ref)
        n_phone += len(phone)
        n_ref += len(objs)
        n_ref_valid += sum(1 for o in objs if _valid_range(o.get("range_m")))
        n_matched += len(match_boxes(phone, objs, iou_thr))
        fp = pair(phone, objs, iou_thr, column)
        pairs.extend(fp)
        pair_segs.extend([seg] * len(fp))

    lo, hi = bootstrap_ci(pairs, pair_segs, BOOT_N, BOOT_SEED)
    return {
        "params": {"mode": "a73", "run": str(run), "ref_json": str(ref_json), "column": column, "iou_thr": iou_thr,
                   "bin_edges": [e if math.isfinite(e) else "inf" for e in BIN_EDGES], "classes": CLASSES, "seg_ms": SEG_MS,
                   "bootstrap_n": BOOT_N, "bootstrap_seed": BOOT_SEED, "bootstrap_unit": "60 s segment"},
        "abs_rel": abs_rel(pairs),
        "abs_rel_ci95": [lo, hi],
        "bins": bins(pairs),
        "n_pairs": len(pairs),
        "n_segments_with_pairs": len(set(pair_segs)),
        "frames_used": len(frames),
        "frames_without_phone_rows": sum(1 for ms in ms_list if ms not in phone_raw),
        "phone_boxes": n_phone,
        "ref_objects": n_ref,
        "ref_objects_with_range": n_ref_valid,
        "boxes_matched": n_matched,
        "matched_without_valid_range": n_matched - len(pairs),
        "unmapped_phone_classes": dict(unmapped_phone),
        "unmapped_ref_classes": dict(unmapped_ref),
    }


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("a73", help="phone run of the A73 clip vs a reference range json")
    a.add_argument("--run", required=True, help="phone run dir with tracks.csv (and lanes.csv)")
    a.add_argument("--ref-json", required=True, help='reference json {"frames": [{"video_ms", "objects": [...]}]}')
    a.add_argument("--out", required=True)
    a.add_argument("--column", choices=COLUMNS, default="range_m", help="tracks.csv range column of the phone")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = evaluate_a73(args.run, args.ref_json, args.column)
    write_json(args.out, result)
    print(json.dumps({"mode": "a73", "out": str(args.out), "column": args.column, "abs_rel": result["abs_rel"],
                      "abs_rel_ci95": result["abs_rel_ci95"], "n_pairs": result["n_pairs"],
                      "frames_used": result["frames_used"], "unmapped_phone_classes": result["unmapped_phone_classes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
