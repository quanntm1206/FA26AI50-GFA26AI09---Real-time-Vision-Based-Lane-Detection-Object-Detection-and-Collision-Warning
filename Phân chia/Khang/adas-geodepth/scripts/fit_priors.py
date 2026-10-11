"""Fit class (G1) and prediction-conditioned vehicle-type (A) height priors on the train split.

Usage: python scripts/fit_priors.py [--train-field split_day]
"""
from __future__ import annotations

import argparse

from geodepth.config import PROJECT_ROOT, paths
from geodepth.data.table import load_table
from geodepth.depth.size_prior import TypeAwareSizePrior
from geodepth.io import new_run_dir, run_path, update_runs, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-field", default="split_day")
    args = ap.parse_args()
    rows = load_table()
    a = TypeAwareSizePrior(train_field=args.train_field)
    a.fit(rows)
    run = new_run_dir(paths()["outputs"], f"priors_{args.train_field}")
    write_json(run / "priors.json", {"train_field": args.train_field, "objects_run": run_path("objects_run").name,
                                     "type_probs_run": run_path("type_probs_run").name, **a.state()})
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", f"priors_{args.train_field}", run)
    print(run)


if __name__ == "__main__":
    main()
