"""Layer A (labeled) of the range part of phone_vs_teacher_v1: KITTI Tracking replay, AbsRel of range=app / v2m / fuc against GT and against FUc.

Registered protocol: docs/reports/app/phone_vs_teacher_v1.json (layer_A_labeled.range): per distance bin 0-15 / 15-30 / 30-50 / >50 m.
The numbers come from the phone runs of docs/reports/app/kitti_replay_v1.json (the runs with ttc=app: R0_* range=app, R1_* range=v2m,
R2_* range=fuc, one run per KITTI sequence in the runs folder). Per object, with the functions of scripts/eval/phone_vs_teacher_range.py:
  vs GT   pairs (phone range_m, GT near-face distance z_near) of the phone boxes matched to a GT object by scripts/phone/kitti_replay_score.py
          (match_run: dtt greedy_match, IoU >= yolo.match_iou), binned by GT range;
  vs FUc  pairs (phone range_m, range_m of the range=fuc run of the same sequence) of boxes with the same class and IoU >= 0.5 in the same
          frame (pair), binned by FUc range. The range=fuc row of vs FUc is the run against itself (a sanity check, AbsRel 0).
AbsRel = mean |p - r| / r, 95% CI = percentile bootstrap over sequences (2000, seed 17). frame = rint(video_ms * fps / 1000) as the scorer.
A range whose runs are not all in the runs folder, or when pandas / dtt cannot be loaded, gets "per_object": false and only the numbers
already in kitti_replay_v1.json (its own bins 0-20 / 20-40 / 40+ m) under "replay_json". "replay_json" is always written, to compare the
recomputed AbsRel with the registered one (the pairs here also drop range_m <= 0).

  python scripts/eval/kitti_layer_a.py --replay-json docs/reports/app/kitti_replay_v1.json --runs <ADAS_TEST_DATA>/runs/B \
      --dtt "<ADAS_PROJECT_ROOT>/Distance_TTC_v2" --out <ADAS_EVAL_ROOT>/kitti_layer_a.json

The pure functions (range_runs, find_runs, gt_pairs, fuc_pairs, summarize, replay_numbers, layer_a) need numpy only; pandas and dtt are
imported inside load_rows(). Output JSON indent 1 with a "params" block; a one-line JSON summary is printed.
"""

import os
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import phone_vs_teacher_range as pr  # noqa: E402
from phone_vs_teacher_object import BOOT_N, BOOT_SEED, IOU_THR, load_json, write_json  # noqa: E402

PHONE_SCRIPTS = HERE.parent / "phone"
RANGES = ("app", "v2m", "fuc")
DEFAULT_REPLAY_JSON = REPO_ROOT / "docs" / "reports" / "app" / "kitti_replay_v1.json"
DEFAULT_RUNS = os.path.join(os.environ.get("ADAS_TEST_DATA", "local_data/adastest_data"), "runs/B")
DEFAULT_DTT = os.path.join(os.environ.get("ADAS_PROJECT_ROOT", "local_data/project"), "Distance_TTC_v2")
DEFAULT_OUT = os.path.join(os.environ.get("ADAS_EVAL_ROOT", "local_data/week_runs/eval"), "kitti_layer_a.json")
ROW_KEYS = ("frame", "cls", "x1", "y1", "x2", "y2", "range_m", "z_near")


# ---------------------------------------------------------------- pure functions

def range_runs(replay):
    """{range: {seq: run dir name}} for the runs of the replay json with ttc == "app" (the range-only variants)."""
    out = {r: {} for r in RANGES}
    for run in replay["runs"]:
        if run.get("ttc") == "app" and run.get("range") in out:
            out[run["range"]][run["seq"]] = run["dir"]
    return out


def find_runs(plan, runs_dir):
    """{range: {"runs": {seq: tracks.csv path}, "missing": [dir names without a tracks.csv]}} for the plan of range_runs."""
    runs_dir = Path(runs_dir)
    out = {}
    for rng, seqs in plan.items():
        found, missing = {}, []
        for seq, d in sorted(seqs.items()):
            p = runs_dir / d / "tracks.csv"
            if p.is_file():
                found[seq] = p
            else:
                missing.append(d)
        out[rng] = {"runs": found, "missing": missing}
    return out


def gt_pairs(rows_by_seq):
    """([(phone_range, gt_range)], [seq]) over rows with a GT near-face distance; invalid ranges (NaN, inf, <= 0) are dropped."""
    pairs, segs = [], []
    for seq, rows in sorted(rows_by_seq.items()):
        for r in rows:
            p, g = r.get("range_m"), r.get("z_near")
            if pr._valid_range(p) and pr._valid_range(g):
                pairs.append((float(p), float(g)))
                segs.append(seq)
    return pairs, segs


def fuc_pairs(rows_by_seq, fuc_by_seq, iou_thr=IOU_THR):
    """([(phone_range, fuc_range)], [seq]): per sequence and frame, K4 pair() of the rows of a run against the range=fuc run rows."""
    pairs, segs = [], []
    for seq, rows in sorted(rows_by_seq.items()):
        ref = fuc_by_seq.get(seq)
        if ref is None:
            continue
        ref_by_frame = {}
        for r in ref:
            ref_by_frame.setdefault(r["frame"], []).append(r)
        by_frame = {}
        for r in rows:
            by_frame.setdefault(r["frame"], []).append(r)
        for frame in sorted(by_frame):
            fp = pr.pair(by_frame[frame], ref_by_frame.get(frame, []), iou_thr)
            pairs.extend(fp)
            segs.extend([seq] * len(fp))
    return pairs, segs


def summarize(pairs, segs):
    """{"abs_rel", "abs_rel_ci95", "n", "n_sequences", "bins"} of (phone, reference) pairs; segs[i] is the sequence of pairs[i]."""
    lo, hi = pr.bootstrap_ci(pairs, segs, BOOT_N, BOOT_SEED)
    return {"abs_rel": pr.abs_rel(pairs), "abs_rel_ci95": [lo, hi], "n": len(pairs), "n_sequences": len(set(segs)),
            "bins": pr.bins(pairs)}


def replay_numbers(replay, rng):
    """The range metrics already in the replay json for range=<rng>,ttc=app,lead=app (its own bins 0-20 / 20-40 / 40-inf), or None."""
    key = f"range={rng},ttc=app,lead=app"
    v = replay.get("variants", {}).get(key)
    if v is None:
        return None
    d = v["metrics"]["distance"]
    boot = (v.get("boot") or {}).get("range") or {}
    return {"variant": key, "n": d["n"], "abs_rel": d["abs_rel"], "delta10": d["delta10"], "bias": d["bias"],
            "abs_rel_by_gt_bin_0_20_20_40_40_inf": d["by_bin"], "abs_rel_ci95": boot.get("ci95"),
            "sequences": v["sequences"]}


def layer_a(replay, rows, reasons=None):
    """Result per range. rows = {range: {seq: [row dicts with ROW_KEYS]}} for the ranges with per-object data; reasons = {range: why not}."""
    reasons = reasons or {}
    fuc_rows = rows.get("fuc")
    out = {}
    for rng in RANGES:
        entry = {"per_object": rng in rows, "replay_json": replay_numbers(replay, rng)}
        if rng in rows:
            entry["n_runs"] = len(rows[rng])
            entry["vs_gt"] = summarize(*gt_pairs(rows[rng]))
            entry["vs_fuc"] = summarize(*fuc_pairs(rows[rng], fuc_rows)) if fuc_rows else None
            if not fuc_rows:
                entry["vs_fuc_reason"] = "no per-object data of range=fuc"
        else:
            entry["vs_gt"] = None
            entry["vs_fuc"] = None
            entry["reason"] = reasons.get(rng, "no per-object data")
        out[rng] = entry
    return out


# ---------------------------------------------------------------- per-object rows (heavy: pandas, dtt)

def load_rows(found, replay, dtt_root):
    """{range: {seq: [row dicts]}} from the tracks.csv files of `found` (find_runs output, complete ranges only).

    Uses scripts/phone/kitti_replay_score.py (load_dtt, gt_sequence, match_run) so the GT matching is the one of the registered scorer.
    """
    sys.path.insert(0, str(PHONE_SCRIPTS))
    import pandas as pd  # noqa: E402
    import kitti_replay_score as krs  # noqa: E402

    tio, label_refs, greedy_match = krs.load_dtt(Path(dtt_root))
    cfg = tio.load_config()
    fps, iou_min = cfg["ttc"]["fps"], cfg["yolo"]["match_iou"]
    gt_cache = {}
    out = {}
    for rng, info in found.items():
        out[rng] = {}
        for seq, tracks_csv in info["runs"].items():
            if seq not in gt_cache:
                gt_cache[seq] = krs.gt_sequence(tio, label_refs, cfg, seq)
            rows = krs.match_run(gt_cache[seq], pd.read_csv(tracks_csv), greedy_match, iou_min, fps)
            out[rng][seq] = rows[list(ROW_KEYS)].to_dict("records")
    return out


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay-json", default=str(DEFAULT_REPLAY_JSON))
    ap.add_argument("--runs", default=DEFAULT_RUNS, help="folder with the phone run dirs (R0_*, R1_*, R2_*) of the replay json")
    ap.add_argument("--dtt", default=DEFAULT_DTT, help="Distance_TTC_v2 checkout (KITTI GT and matching)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    replay = load_json(args.replay_json)
    found = find_runs(range_runs(replay), args.runs)
    reasons = {}
    complete = {}
    for rng, info in found.items():
        if not info["runs"]:
            reasons[rng] = f"no run found under {args.runs}"
        elif info["missing"]:
            reasons[rng] = f"missing tracks.csv of {info['missing']}"
        else:
            complete[rng] = info
    rows = {}
    if complete:
        try:
            rows = load_rows(complete, replay, args.dtt)
        except (ImportError, OSError) as e:
            rows = {}
            for rng in complete:
                reasons[rng] = f"pandas / dtt not loadable: {type(e).__name__}: {e}"
    ranges = layer_a(replay, rows, reasons)
    result = {
        "params": {"protocol": "docs/reports/app/phone_vs_teacher_v1.json layer_A_labeled.range", "replay_json": str(args.replay_json),
                   "runs": str(args.runs), "dtt": str(args.dtt), "iou_thr": IOU_THR,
                   "bin_edges": [e if math.isfinite(e) else "inf" for e in pr.BIN_EDGES], "bootstrap_n": BOOT_N,
                   "bootstrap_seed": BOOT_SEED, "bootstrap_unit": "sequence",
                   "vs_gt": "phone range_m vs GT near-face distance of the matched GT object (kitti_replay_score.match_run)",
                   "vs_fuc": "phone range_m vs range_m of the range=fuc run, same sequence, same class, IoU >= iou_thr, same frame"},
        "per_object": all(v["per_object"] for v in ranges.values()),
        "ranges": ranges,
    }
    write_json(args.out, result)
    print(json.dumps({"out": str(args.out), "per_object": result["per_object"],
                      "ranges": {k: {"per_object": v["per_object"],
                                     "abs_rel_vs_gt": (v["vs_gt"] or {}).get("abs_rel"),
                                     "abs_rel_vs_fuc": (v["vs_fuc"] or {}).get("abs_rel"),
                                     "replay_json_abs_rel": (v["replay_json"] or {}).get("abs_rel")} for k, v in ranges.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
