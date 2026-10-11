"""Train one ensemble method from an eval config (by label) on the train split and export it for the runtime hook.

Usage: python scripts/export_residual.py --eval-config configs/eval/p_day_final_rt48.yaml --label b_shape_ens_48
Writes outputs/<stamp>_export_<label>/b_residual.json and records runs.yaml key 'export_<label>'.
"""
from __future__ import annotations

import argparse

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.data.table import load_table
from geodepth.depth.base import build_method
from geodepth.eval.runner import FIT_EXTRA_SPLITS
from geodepth.io import new_run_dir, run_path, update_runs, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-config", required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    cfg = load_yaml(PROJECT_ROOT / args.eval_config)
    mcfg = next(m for m in cfg["methods"] if m.get("label") == args.label)
    rows = load_table(cfg.get("type_probs_key", "type_probs_run"))
    fit = [r for r in rows if r.get(cfg["split_field"]) in set(cfg["fit_splits"]) | set(FIT_EXTRA_SPLITS)]
    method = build_method({k: v for k, v in mcfg.items() if k != "label"})
    method.fit(fit)
    members = getattr(method, "members", [method])
    run = new_run_dir(paths()["outputs"], f"export_{args.label}")
    write_json(run / "b_residual.json", {"label": args.label, "eval_config": args.eval_config,
                                         "objects_run": run_path("objects_run").name,
                                         "members": [m.export() for m in members]})
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", f"export_{args.label}", run)
    print(run)


if __name__ == "__main__":
    main()
