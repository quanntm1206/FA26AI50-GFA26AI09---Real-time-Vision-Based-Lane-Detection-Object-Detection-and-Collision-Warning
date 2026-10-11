"""Evaluate all methods of an eval config on one split and write results.json + tables.md + predictions.jsonl.

Usage: python scripts/evaluate.py --eval-config configs/eval/p_day.yaml --split val
The test split may be opened once per eval config (outputs/TEST_OPENED.json); --confirm-reopen overrides and is logged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.data.table import load_table
from geodepth.eval.report_tables import markdown_table
from geodepth.eval.runner import evaluate
from geodepth.io import new_run_dir, run_path, update_runs, write_json, write_jsonl

TEST_SPLITS = {"test"}


def resolve_runs(value):
    """Strings 'runs.<key>' in a method config become the run directory recorded in configs/runs.yaml."""
    if isinstance(value, str) and value.startswith("runs."):
        return str(run_path(value[len("runs."):]))
    if isinstance(value, dict):
        return {k: resolve_runs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_runs(v) for v in value]
    return value


def guard_test(cfg_name: str, cfg_sha: str, confirm: bool) -> None:
    marker = paths()["outputs"] / "TEST_OPENED.json"
    data = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    if cfg_name in data and not confirm:
        raise SystemExit(f"test split already opened for {cfg_name} at {data[cfg_name]['utc']}; use --confirm-reopen")
    data.setdefault(cfg_name, {"utc": datetime.now(timezone.utc).isoformat(), "config_sha256": cfg_sha, "reopens": []})
    if confirm:
        data[cfg_name]["reopens"].append({"utc": datetime.now(timezone.utc).isoformat(), "config_sha256": cfg_sha})
    write_json(marker, data, overwrite=True)


def tables(res: dict, bins_order: list[str]) -> str:
    out = [f"Common set n = {res['common_n']} (of {res['n_eval_rows']} eval rows); primary = {res['primary']}\n"]
    rows = [{"method": n, **m["overall"], "own_coverage": m["own_coverage"]} for n, m in res["methods"].items()]
    rows.sort(key=lambda r: r["abs_rel"])
    out.append(markdown_table(rows, ["method", "n", "abs_rel", "mae", "rmse", "delta1", "p90_abs_err", "own_coverage"]))
    out.append("\nAbsRel by GT range bin\n")
    out.append(markdown_table([{"method": n, **{b: m["bins"][b]["abs_rel"] for b in bins_order}} for n, m in res["methods"].items()],
                              ["method", *bins_order]))
    out.append("\nMAE (m) by GT range bin\n")
    out.append(markdown_table([{"method": n, **{b: m["bins"][b]["mae"] for b in bins_order}} for n, m in res["methods"].items()],
                              ["method", *bins_order]))
    classes = sorted({c for m in res["methods"].values() for c in m["by_class"]})
    out.append("\nAbsRel by class\n")
    out.append(markdown_table([{"method": n, **{c: m["by_class"].get(c, {}).get("abs_rel") for c in classes}}
                               for n, m in res["methods"].items()], ["method", *classes]))
    out.append(f"\nPaired bootstrap vs {res['baseline']} (delta of per-object {res['primary']} error; better = CI95 high < 0)\n")
    out.append(markdown_table([{"method": n, **d} for n, d in res["paired_vs_baseline"].items()],
                              ["method", "delta", "ci_low", "ci_high", "better", "n"]))
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-config", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--confirm-reopen", action="store_true")
    args = ap.parse_args()
    cfg_path = PROJECT_ROOT / args.eval_config
    cfg = load_yaml(cfg_path)
    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    if args.split in TEST_SPLITS:
        guard_test(cfg["name"], cfg_sha, args.confirm_reopen)
    rows = load_table(cfg.get("type_probs_key", "type_probs_run"))
    methods = resolve_runs(cfg["methods"])
    res = evaluate(rows, methods, split_field=cfg["split_field"], fit_splits=tuple(cfg["fit_splits"]), eval_split=args.split,
                   bins=cfg["bins"], baseline=cfg["baseline"], primary=cfg["primary"], class_filter=cfg.get("class_filter"))
    run = new_run_dir(paths()["outputs"], f"eval_{cfg['name']}_{args.split}")
    preds = res.pop("_predictions")
    sig = res.pop("_sigmas")
    ids, ans = res.pop("_object_ids"), res.pop("_answered")
    states = res.pop("_states")
    tp_key = cfg.get("type_probs_key", "type_probs_run")
    try:
        type_probs_run = run_path(tp_key).name
    except KeyError:
        type_probs_run = None
    res.update({"eval_config": args.eval_config, "eval_config_sha256": cfg_sha, "split": args.split,
                "objects_run": run_path("objects_run").name,
                "type_probs_run": type_probs_run})
    write_json(run / "results.json", res)
    write_json(run / "method_states.json", states)
    write_jsonl(run / "predictions.jsonl", [{"object_id": i, "answered": a, **{f"z_{n}": preds[n][k] for n in preds},
                                             **{f"s_{n}": sig[n][k] for n in sig}} for k, (i, a) in enumerate(zip(ids, ans))])
    bins_order = list(next(iter(res["methods"].values()))["bins"])
    (run / "tables.md").write_text(tables(res, bins_order), encoding="utf-8")
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", f"eval_{cfg['name']}_{args.split}", run)
    print(run)
    print((run / "tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
