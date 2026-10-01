"""Finalize CLRNet CULane evidence in an isolated process."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

from adas_baselines.lane.clrnet_finalize import (
    benchmark_clrnet_runtime,
    ensure_clrnet_predictions,
    finalize_clrnet_run,
    resolve_clrnet_run_artifacts,
)
from adas_baselines.lane.laneatt_finalize import run_official_culane_evaluation


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--run-id", default="clrnet_screen_seed17")
    parser.add_argument("--completed-epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--benchmark-frames", type=int, default=200)
    parser.add_argument("--warmup-iterations", type=int, default=20)
    parser.add_argument("--stage", choices=("evaluation", "runtime", "all"), default="all")
    return parser


def run_evaluation_stage(args: argparse.Namespace) -> dict:
    culane_root = args.data_root.resolve() / "canonical" / "CULane"
    artifacts = resolve_clrnet_run_artifacts(
        args.project_root,
        args.run_id,
        completed_epochs=args.completed_epochs,
        artifact_root=args.artifact_root,
    )
    test_list = culane_root / "list" / "test.txt"
    expected = sum(bool(line.strip()) for line in test_list.read_text(encoding="utf-8").splitlines())
    predictions = ensure_clrnet_predictions(
        project_root=args.project_root,
        culane_root=culane_root,
        artifacts=artifacts,
        expected_count=expected,
        seed=args.seed,
    )
    official = run_official_culane_evaluation(
        project_root=args.project_root,
        culane_root=culane_root,
        predictions=predictions,
        output_dir=artifacts.finalization_dir / "official_culane",
    )
    report = {
        "status": "FINAL_TEST_COMPLETE",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(artifacts.checkpoint),
        "checkpoint_sha256": _sha256(artifacts.checkpoint),
        "config": str(artifacts.config),
        "test_list": str(test_list),
        "test_list_sha256": _sha256(test_list),
        "expected_predictions": expected,
        "prediction_files": sum(1 for path in predictions.rglob("*.lines.txt") if path.is_file()),
        "predictions": str(predictions),
        "official_culane": official,
    }
    output = artifacts.finalization_dir / "test_evaluation_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(output)
    return report


def run_runtime_stage(args: argparse.Namespace) -> dict:
    artifacts = resolve_clrnet_run_artifacts(
        args.project_root,
        args.run_id,
        completed_epochs=args.completed_epochs,
        artifact_root=args.artifact_root,
    )
    reports = [
        benchmark_clrnet_runtime(
            project_root=args.project_root,
            culane_root=args.data_root.resolve() / "canonical" / "CULane",
            checkpoint=artifacts.checkpoint,
            config=artifacts.config,
            frames=args.benchmark_frames,
            warmup_runs=args.warmup_iterations,
            isolated_process=True,
        )
        for _ in range(2)
    ]
    medians = [float(item["total_ms"]["median"]) for item in reports]
    lower = min(medians)
    relative_delta = (max(medians) - lower) / lower if lower else math.inf
    report = dict(reports[0])
    report.update(
        {
            "repeat_count": 2,
            "repeat_total_median_ms": medians,
            "repeat_median_relative_delta": relative_delta,
            "stability_warning": relative_delta > 0.10,
            "repeat_reports": reports,
        }
    )
    output = artifacts.finalization_dir / "runtime" / "clrnet_runtime.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(output)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "evaluation":
        report = run_evaluation_stage(args)
    elif args.stage == "runtime":
        report = run_runtime_stage(args)
    else:
        report = finalize_clrnet_run(
            bundle_root=args.project_root,
            project_root=args.project_root,
            culane_root=args.data_root / "canonical" / "CULane",
            artifact_root=args.artifact_root,
            run_id=args.run_id,
            completed_epochs=args.completed_epochs,
            seed=args.seed,
            benchmark_frames=args.benchmark_frames,
            warmup_runs=args.warmup_iterations,
            isolated_process=True,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
