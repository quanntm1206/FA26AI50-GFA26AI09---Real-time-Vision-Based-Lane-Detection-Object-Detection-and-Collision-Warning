"""Fold B AP7 of one a73_adapt run, plus the paired session bootstrap used by the gate.

Scorer = the one behind "D-d vs D-b" in docs/reports/object/FA26AI71_Object_Report.md (script D:/FA26AI71_d4/w4/e5_dd_foldB.sh):
d4_eval.py predict (FP16, conf 0.05, imgsz 960) -> d4_eval.py score (conf >= 0.25, IoU 0.5, remap on/off, auto-mislocalized 0.1,
truth GT4w2 fold B) -> seven_class_lib.ap7 (AP50 pooled over the 7 classes) and seven_class_lib.cluster_of (session group).
Those modules live outside this repo (wt_d4 package, wt_e5 review2 charts); they are imported, not copied.

Pure functions (align_frames, paired_session_bootstrap) need numpy only; the scorer imports happen inside functions.

  ~/adas_object_work/.venv/bin/python foldb_eval.py --run X1_s29 --seed 29 --out-dir /mnt/d/FA26AI71_d4/out/a73_adapt/X1_s29
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

POSIX = os.name == "posix"
D_ROOT = Path("/mnt/d/FA26AI71_d4" if POSIX else "D:/FA26AI71_d4")
E_ROOT = Path("/mnt/e" if POSIX else "E:/")
PKG_CANDIDATES = [Path("/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang"), Path("E:/wt_d4/Phân chia/Integration_Triet_Khang")]
CHARTS_CANDIDATES = [Path("/mnt/e/wt_e5/docs/reports/review2/charts"), Path("E:/wt_e5/docs/reports/review2/charts")]
FRAME_KEYS = ("frame_file", "conf", "tp", "label", "n_obj_by_class")
BOOT_DRAWS = 2000
BOOT_SEED = 17
SCORER = ("d4_eval.py predict (FP16 conf 0.05 imgsz 960) + score (conf >= 0.25, IoU 0.5, remap on, auto-mislocalized 0.1, "
          "truth GT4w2 fold B) + seven_class_lib.ap7; same as D:/FA26AI71_d4/w4/e5_dd_foldB.sh")


def first_existing(paths: list[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise SystemExit("none of these exists: %s" % ", ".join(str(p) for p in paths))


def tag_of(run: str) -> str:
    """Model key for d4_eval (it splits `<name>_test<fold>`): lower case, no separators."""
    return "".join(ch for ch in run.lower() if ch.isalnum())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- pure statistics
def align_frames(series: list[list[dict]]) -> list[list[dict]]:
    """Keep the frames present in every series, sorted by frame_file (same rule as a73_fold_ap._align)."""
    if not series:
        return []
    maps = [{str(fr["frame_file"]): fr for fr in s} for s in series]
    common = sorted(set.intersection(*[set(m) for m in maps]))
    return [[m[k] for k in common] for m in maps]


def paired_session_bootstrap(left: list[list[dict]], right: list[list[dict]], ap_fn, draws: int = BOOT_DRAWS,
                             seed: int = BOOT_SEED) -> dict:
    """Paired bootstrap of mean_over_left_series(AP) - mean_over_right_series(AP), resampling session groups.

    Each frame dict carries "group" (its session group). One draw picks groups with replacement and every series is scored on
    the same frames, so the pairing is kept. Percentile CI 2.5 / 97.5, rng = numpy default_rng(seed)."""
    if not left or not right:
        raise ValueError("both sides need at least one series")
    aligned = align_frames(list(left) + list(right))
    lft, rgt = aligned[:len(left)], aligned[len(left):]
    if not lft[0]:
        raise ValueError("no frames shared by all series")
    groups = [str(fr["group"]) for fr in lft[0]]
    names = sorted(set(groups))
    members = {g: [i for i, x in enumerate(groups) if x == g] for g in names}

    def diff(idx) -> float:
        pick = (lambda s: s) if idx is None else (lambda s: [s[i] for i in idx])
        return float(np.mean([ap_fn(pick(s)) for s in lft]) - np.mean([ap_fn(pick(s)) for s in rgt]))

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(int(draws)):
        chosen = rng.choice(len(names), size=len(names), replace=True)
        diffs.append(diff([i for c in chosen for i in members[names[c]]]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean": diff(None), "ci95": [float(lo), float(hi)], "ci_above_zero": bool(lo > 0), "n_frames": len(groups),
            "n_groups": len(names), "draws": int(draws), "seed": int(seed), "group_by": "session"}


def slim_frames(per_frame: list[dict], group_fn) -> list[dict]:
    """Per-image match record kept in foldb.json: what ap7 and the bootstrap need, plus the session group."""
    out = []
    for fr in per_frame:
        if not isinstance(fr.get("n_obj_by_class"), dict):
            raise SystemExit("frame %s has no n_obj_by_class: AP7 would use a wrong denominator" % fr.get("frame_file"))
        row = {k: fr.get(k) for k in FRAME_KEYS}
        row["group"] = group_fn(str(fr["frame_file"]))
        out.append(row)
    return out


# ---------------------------------------------------------------- scorer imports (outside this repo)
def scoring_lib():
    """seven_class_lib (ap7, cluster_of) with the wt_d4 package on sys.path."""
    pkg = first_existing(PKG_CANDIDATES)
    for sub in ("dataset/a73", "machine/exp"):
        sys.path.insert(0, str(pkg / sub))
    sys.path.insert(0, str(first_existing(CHARTS_CANDIDATES)))
    import seven_class_lib as lib
    return lib


def load_score_frames(score_json: Path, group_fn) -> list[dict]:
    doc = json.loads(Path(score_json).read_text(encoding="utf-8"))
    if doc.get("schema") != "a73-score-model-v1":
        raise SystemExit("%s is not an a73-score-model-v1 file" % score_json)
    return slim_frames(list(doc.get("per_frame") or []), group_fn)


# ---------------------------------------------------------------- predict + score
def eval_args() -> tuple[list[str], Path]:
    """COMMON arguments of d4_eval.py as in e5_dd_foldB.sh, and the GT4w2 fold B truth directory."""
    a = E_ROOT / "FA26AI71_Quan/artifacts/lane/a73_drive_20261004"
    r = a / "eval_review_v1"
    reviews = [r / "exports/a73_eval_review_p01_partial51.json"] + sorted((r / "exports/drive_20261020").glob("a73_eval_review_p*.json"))
    common = ["--a-root", str(a), "--objects", str(a / "objects_v2/object_frames.jsonl"), "--union", str(r / "eval_union.jsonl"),
              "--reviews", *[str(p) for p in reviews], "--human-frames", str(a / "d4/human_pack_v1/frames.json")]
    return common, D_ROOT / "d5/gt4w2/B"


def run_d4_eval(argv: list[str]) -> None:
    os.environ["D4_EVAL_IMGSZ"] = "960"          # read by d4_eval at import time
    pkg = first_existing(PKG_CANDIDATES)
    sys.path.insert(0, str(pkg / "machine/exp"))
    import d4_eval
    rc = d4_eval.main(argv)
    if rc:
        raise SystemExit("d4_eval %s failed with %s" % (argv[0], rc))


def score_fold_b(run: str, best_pt: Path, out_dir: Path) -> Path:
    """Predict + score `best_pt` on the 299 fold B frames; returns the remap-on score json.

    d4_eval skips outputs that exist, so a re-run after a crash continues where it stopped."""
    tag = tag_of(run)
    common, truth = eval_args()
    work, sdir = out_dir / "eval", out_dir / "eval_gt4w2_B"
    (work / "no_runs").mkdir(parents=True, exist_ok=True)
    (work / "results").mkdir(exist_ok=True)
    (sdir / "preds").mkdir(parents=True, exist_ok=True)
    for f in ("A", "B"):
        for d in (work, sdir):
            shutil.copy2(D_ROOT / "eval_taskC" / ("frames_test_%s.txt" % f), d / ("frames_test_%s.txt" % f))
    result = work / "results" / ("%s.json" % tag)
    if not result.exists():     # minimal result json the predict tool reads (best_pt path + sha)
        result.write_text(json.dumps({"model": "yolo11n", "run": run, "best_pt": {"path": str(best_pt), "sha256": sha256_file(best_pt)}}) + "\n",
                          encoding="utf-8")
    run_d4_eval(["predict", *common, "--work", str(work), "--runs", str(work / "no_runs"), "--baselines", "%s=%s" % (tag, result)])
    pred = work / "preds" / ("%s_testB.jsonl" % tag)
    if not pred.is_file():
        raise SystemExit("predict wrote no %s" % pred)
    shutil.copy2(pred, sdir / "preds" / pred.name)
    run_d4_eval(["score", *common, "--work", str(sdir), "--unjudged-union", str(truth / "union.jsonl"),
                 "--unjudged-reviews", str(truth / "review.json"), "--min-conf", "0.25", "--remap", "off", "on",
                 "--auto-mislocalized", "0.1"])
    score = sdir / "scores" / ("%s_testB_remapon.json" % tag)
    if not score.is_file():
        raise SystemExit("score wrote no %s" % score)
    return score


def run_foldb(run: str, seed: int, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    final = out_dir / "foldb.json"
    if final.exists():
        doc = json.loads(final.read_text(encoding="utf-8"))
        print("foldb done already", run, "AP7 %.4f" % doc["ap7"], file=sys.stderr)
        return doc
    best = out_dir / "train/weights/best.pt"
    if not best.is_file():
        raise SystemExit("no %s: train %s first" % (best, run))
    score = score_fold_b(run, best, out_dir)
    lib = scoring_lib()
    frames = load_score_frames(score, lib.cluster_of)
    doc = {"run": run, "seed": int(seed), "fold": "B", "truth": "GT4w2", "remap": "on", "min_conf": 0.25, "iou": 0.5,
           "ap7": float(lib.ap7(frames)), "n_frames": len(frames), "n_groups": len({fr["group"] for fr in frames}),
           "best_pt_sha256": sha256_file(best), "score_file": str(score), "scorer": SCORER,
           "utc": datetime.now(timezone.utc).isoformat(),
           "params": {"imgsz": 960, "predict_conf": 0.05, "score_min_conf": 0.25, "auto_mislocalized": 0.1,
                      "classes": list(lib.SEVEN)},
           "per_frame": frames}
    final.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True, help="run directory containing train/weights/best.pt")
    args = ap.parse_args(argv)
    doc = run_foldb(args.run, args.seed, args.out_dir)
    print(json.dumps({"run": doc["run"], "ap7": doc["ap7"], "n_frames": doc["n_frames"], "n_groups": doc["n_groups"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
