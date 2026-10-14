"""Assemble metrics_h4v2.json + decision_h4v2.json (Town13x label/eval definitions).

Attribution: gate thresholds and strata keys match du_town13x_oneshot_20261003 /
do_marking_v6 c12 evaluate + di_round4 arms_score_r4 (coverage / type_accuracy / F1 / stay_fp).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from h4v2_lib import assemble_decision, summarize_metrics  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build H4 v2 metrics + decision JSON.")
    ap.add_argument("--probe", type=Path, required=True, help="route_probe_town06_v2.json")
    ap.add_argument("--label-metrics", type=Path, required=True, help="JSON: {weather: {coverage: float}}")
    ap.add_argument("--marking-metrics", type=Path, required=True, help="marking metrics with strata")
    ap.add_argument("--crossing-metrics", type=Path, required=True, help="crossing metrics with strata")
    ap.add_argument("--out-dir", type=Path, default=HERE, help="Writes metrics_h4v2.json + decision_h4v2.json")
    return ap


def _strata(obj: dict) -> dict:
    if "strata" in obj and isinstance(obj["strata"], dict):
        return obj["strata"]
    return obj


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    routes = list(probe.get("chosen") or probe.get("picked") or [])
    label = json.loads(args.label_metrics.read_text(encoding="utf-8"))
    marking = _strata(json.loads(args.marking_metrics.read_text(encoding="utf-8")))
    crossing = _strata(json.loads(args.crossing_metrics.read_text(encoding="utf-8")))
    metrics = summarize_metrics(
        routes=routes,
        label_by_weather=label,
        marking_strata=marking,
        crossing_strata=crossing,
    )
    decision = assemble_decision(
        routes=routes,
        label_by_weather=label,
        marking_strata=marking,
        crossing_strata=crossing,
        created_utc=datetime.now(timezone.utc).isoformat(),
        probe_path=str(args.probe),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mpath = args.out_dir / "metrics_h4v2.json"
    dpath = args.out_dir / "decision_h4v2.json"
    mpath.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    dpath.write_text(json.dumps(decision, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": str(mpath), "decision": str(dpath), "status": decision["decision"]}, indent=1))


if __name__ == "__main__":
    main()
