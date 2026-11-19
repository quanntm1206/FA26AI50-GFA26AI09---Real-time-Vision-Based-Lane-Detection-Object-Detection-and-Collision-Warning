"""H1 reproduction gate (Lane RV3): re-run frozen evaluations from the vendored ``adas_baselines.lane.rv2`` package and compare
with the frozen metrics files. Renders nothing and trains nothing; reads frozen samples, labels, raw lane predictions and
models from the artifact tree (QUAN_LANE_ARTIFACTS).

Checks (all must match exactly on the compared fields):
  1. Town13x marking, C13 (selection v6)       -> du_town13x_oneshot_20261003/town13x_marking_v6_metrics.json
  2. Town13x crossing, FT1r4 profile           -> du_town13x_oneshot_20261003/town13x_metrics_FT1r4_v1.json
  3. BDD100K val f=800 marking, C14 selection  -> dv_bdd_marking_20261003/val_f800_C14_metrics.json

Usage: python scripts/lane/rv2_reproduce.py --out-dir <new dir> [--only marking,crossing,bdd]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

from adas_baselines.lane.rv2.paths import artifacts_root

TAGS13X = [f"{w}_r{r}" for w in ("ClearNoon", "WetCloudySunset") for r in (24, 25, 26, 265, 269, 1132)]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(new: Path, frozen: Path, fields: list[str]) -> dict:
    a = json.loads(new.read_text(encoding="utf-8"))
    b = json.loads(frozen.read_text(encoding="utf-8"))
    res = {}
    for f in fields:
        res[f] = json.dumps(a.get(f), sort_keys=True) == json.dumps(b.get(f), sort_keys=True)
    return {"frozen": str(frozen), "frozen_sha256": sha(frozen), "new": str(new), "fields": res, "match": all(res.values())}


def run_marking(root: Path, out: Path) -> dict:
    from adas_baselines.lane.rv2 import c12
    s = root / "du_town13x_oneshot_20261003"
    pairs = [f"{t}={s}/s5_town13x_{t}.npz={s}/s6_town13x_{t}.npz={s}/gt5_town13x_{t}.json" for t in TAGS13X]
    dst = out / "town13x_marking_v6_metrics.json"
    c12.cmd_evaluate(Namespace(selection=str(root / "do_marking_v6_20261003/marking_v6_selection_v6.json"), pairs=pairs, out=str(dst)))
    return compare(dst, s / "town13x_marking_v6_metrics.json", ["strata", "predictions", "vetoed", "unknown_reasons"])


def run_crossing(root: Path, out: Path) -> dict:
    from adas_baselines.lane.rv2 import arms_score_r4
    s = root / "du_town13x_oneshot_20261003"
    dst = out / "town13x_metrics_FT1r4_v1.json"
    arms_score_r4.cmd_evaluate(Namespace(profile=str(root / "di_round4_20261002/profile_FT1r4_frozen_v1.json"),
                                         input=str(s / "merged/town13x/raw_lanes.jsonl"), labels=str(s / "labels_town13x_eval.json"), out=str(dst)))
    return compare(dst, s / "town13x_metrics_FT1r4_v1.json", ["strata", "per_episode", "predictions", "profile_sha256", "labels_sha256", "input_sha256"])


def run_bdd(root: Path, out: Path) -> dict:
    from adas_baselines.lane.rv2 import bdd_marking
    s = root / "dv_bdd_marking_20261003"
    dst = out / "val_f800_C14_metrics.json"
    bdd_marking.cmd_evaluate(Namespace(samples=str(s / "val_f800.npz"), out=str(dst), selection=str(s / "bdd_c14_selection_v1.json")))
    return compare(dst, s / "val_f800_C14_metrics.json", ["strata", "confusion", "vetoed", "unknown_reasons", "samples_sha256", "selection_sha256"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default="marking,crossing,bdd")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    root = artifacts_root()
    report = {"schema": "quan-lane-rv2-reproduce-v1", "artifacts_root": str(root), "python": sys.version.split()[0], "checks": {}}
    for name, fn in (("marking", run_marking), ("crossing", run_crossing), ("bdd", run_bdd)):
        if name not in a.only.split(","):
            continue
        t0 = time.time()
        r = fn(root, out)
        r["seconds"] = round(time.time() - t0, 1)
        report["checks"][name] = r
        print(f"{name:9s} {'MATCH' if r['match'] else 'MISMATCH'} {r['fields']} ({r['seconds']} s)", flush=True)
    report["all_match"] = all(c["match"] for c in report["checks"].values())
    (out / "reproduce_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("ALL MATCH" if report["all_match"] else "MISMATCH")
    return 0 if report["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
