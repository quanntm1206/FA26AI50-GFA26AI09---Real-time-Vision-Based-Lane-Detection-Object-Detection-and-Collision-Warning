"""Prepare, train, infer and officially evaluate LSTR on CULane."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Sequence, TextIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.culane import CULANE_OFFICIAL_TEST_SPLITS, CULaneEvaluationReport
from adas_baselines.lane.lstr import (
    LSTR_OFFICIAL_REPOSITORY,
    LSTR_OFFICIAL_REVISION,
    LSTR_PAPER_URL,
    build_lstr_culane_config,
    discover_latest_lstr_checkpoint,
)


def _line_count(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_run(
    *,
    repo_root: Path,
    canonical_root: Path,
    run_root: Path,
    epochs: int,
    batch_size: int,
    workers: int,
    seed: int,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    canonical_root = canonical_root.resolve()
    run_root = run_root.resolve()
    if workers <= 0:
        raise ValueError("workers must be positive")
    base_config_path = repo_root / "config" / "LSTR_CULANE.json"
    if not base_config_path.is_file():
        raise FileNotFoundError(base_config_path)
    list_root = canonical_root / "CULane" / "list"
    counts = {split: _line_count(list_root / f"{split}.txt") for split in ("train", "val", "test")}
    base_config = json.loads(base_config_path.read_text(encoding="utf-8"))
    config = build_lstr_culane_config(
        base_config,
        canonical_root=canonical_root,
        run_root=run_root,
        train_samples=counts["train"],
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
    )
    config_dir = run_root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "LSTR_CULANE.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "LSTR_CULANE",
        "paper_url": LSTR_PAPER_URL,
        "official_repository": LSTR_OFFICIAL_REPOSITORY,
        "official_revision": LSTR_OFFICIAL_REVISION,
        "repo_root": str(repo_root),
        "canonical_root": str(canonical_root),
        "run_root": str(run_root),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "workers": workers,
        "train_samples": counts["train"],
        "val_samples": counts["val"],
        "test_samples": counts["test"],
        "steps_per_epoch": math.ceil(counts["train"] / batch_size),
        "max_iter": config["system"]["max_iter"],
        "status": "PREPARED",
        "warning": "CULane test is reserved for final evaluation; training and checkpoint selection use train/val only.",
    }
    (run_root / "run_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


class _Tee:
    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _load_config(run_root: Path) -> dict[str, Any]:
    path = run_root / "config" / "LSTR_CULANE.json"
    if not path.is_file():
        raise FileNotFoundError(f"prepare the run first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _activate_official_repo(repo_root: Path, config: dict[str, Any]) -> tuple[Any, Any]:
    if os.name != "posix":
        raise RuntimeError("LSTR training/inference must run inside WSL2/Linux")
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))
    import numpy as np

    if "bool" not in np.__dict__:
        np.bool = np.bool_  # type: ignore[attr-defined]
    from config import system_configs

    system_configs.update_config(config["system"])
    from db.datasets import datasets

    return system_configs, datasets


def train_run(*, repo_root: Path, run_root: Path, workers: int, resume: str) -> dict[str, Any]:
    run_root = run_root.resolve()
    config = _load_config(run_root)
    system_configs, datasets = _activate_official_repo(repo_root.resolve(), config)
    import numpy as np
    import torch
    from train import train as official_train

    seed = int(config["system"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for LSTR training")
    latest = discover_latest_lstr_checkpoint(run_root)
    if resume == "auto":
        start_iter = latest[0] if latest else 0
    else:
        start_iter = int(resume)
    max_iter = int(system_configs.max_iter)
    if start_iter >= max_iter:
        return {"status": "ALREADY_COMPLETE", "start_iter": start_iter, "max_iter": max_iter}

    dataset_name = system_configs.dataset
    training_dbs = [datasets[dataset_name](config["db"], system_configs.train_split) for _ in range(workers)]
    validation_db = datasets[dataset_name](config["db"], system_configs.val_split)
    log_path = run_root / "training.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous_stdout, previous_stderr = sys.stdout, sys.stderr
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = _Tee(previous_stdout, log)
        sys.stderr = _Tee(previous_stderr, log)
        try:
            print(
                json.dumps(
                    {
                        "event": "LSTR_TRAIN_START",
                        "gpu": torch.cuda.get_device_name(0),
                        "torch": torch.__version__,
                        "seed": seed,
                        "start_iter": start_iter,
                        "max_iter": max_iter,
                    },
                    ensure_ascii=False,
                )
            )
            official_train(training_dbs, validation_db, start_iter=start_iter, freeze=False)
        finally:
            sys.stdout, sys.stderr = previous_stdout, previous_stderr
    latest = discover_latest_lstr_checkpoint(run_root)
    return {
        "status": "COMPLETE" if latest and latest[0] >= max_iter else "STOPPED",
        "max_iter": max_iter,
        "latest_iteration": latest[0] if latest else None,
        "checkpoint": str(latest[1]) if latest else None,
        "training_log": str(log_path),
    }


def infer_run(*, repo_root: Path, run_root: Path, split: str, iteration: int | None) -> dict[str, Any]:
    run_root = run_root.resolve()
    config = _load_config(run_root)
    system_configs, datasets = _activate_official_repo(repo_root.resolve(), config)
    import torch
    import test as official_test

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for LSTR inference")
    latest = discover_latest_lstr_checkpoint(run_root)
    selected_iteration = iteration if iteration is not None else (latest[0] if latest else None)
    if selected_iteration is None:
        raise FileNotFoundError("no LSTR checkpoint found")
    dataset_split = {"val": system_configs.val_split, "test": system_configs.test_split}[split]
    testing_db = datasets[system_configs.dataset](config["db"], dataset_split)
    label = "validation" if split == "val" else "testing"
    official_test.test(testing_db, label, selected_iteration, modality="eval", batch=1)
    prediction_root = Path(system_configs.result_dir) / str(selected_iteration) / label
    return {
        "status": "PREDICTIONS_READY",
        "split": split,
        "iteration": selected_iteration,
        "prediction_root": str(prediction_root),
    }


def official_evaluate(
    *,
    culane_root: Path,
    prediction_root: Path,
    evaluator: Path,
    output_root: Path,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    if not evaluator.is_file():
        raise FileNotFoundError(evaluator)
    split_files = {"aggregate": Path("list/test.txt"), **CULANE_OFFICIAL_TEST_SPLITS}
    outputs: dict[str, str] = {}
    for name, relative_list in split_files.items():
        output_file = output_root / f"{name}.txt"
        command = [
            str(evaluator.resolve()),
            "-a",
            str(culane_root.resolve()),
            "-d",
            str(prediction_root.resolve()),
            "-i",
            str(culane_root.resolve()),
            "-l",
            str((culane_root / relative_list).resolve()),
            "-w",
            "30",
            "-t",
            "0.5",
            "-c",
            "1640",
            "-r",
            "590",
            "-f",
            "1",
            "-o",
            str(output_file.resolve()),
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        text = output_file.read_text(encoding="utf-8") if output_file.is_file() else completed.stdout + completed.stderr
        outputs[name] = text
    report = CULaneEvaluationReport.from_outputs(outputs)
    payload = report.to_dict()
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (output_root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("scenario", "precision", "recall", "f_measure", "tp", "fp", "fn"))
        writer.writeheader()
        rows = {"aggregate": report.aggregate, **report.scenarios}
        for name, result in rows.items():
            if result is None:
                continue
            writer.writerow(
                {
                    "scenario": name,
                    "precision": result.precision,
                    "recall": result.recall,
                    "f_measure": result.f_measure,
                    "tp": result.true_positives,
                    "fp": result.false_positives,
                    "fn": result.false_negatives,
                }
            )
    return {"status": "OFFICIAL_EVALUATION_COMPLETE", "summary": str(summary_path), **payload}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo-root", type=Path, required=True)
    common.add_argument("--run-root", type=Path, required=True)
    prepare = sub.add_parser("prepare", parents=[common])
    prepare.add_argument("--canonical-root", type=Path, required=True)
    prepare.add_argument("--epochs", type=int, default=15)
    prepare.add_argument("--batch-size", type=int, default=16)
    prepare.add_argument("--workers", type=int, default=4)
    prepare.add_argument("--seed", type=int, default=17)
    train = sub.add_parser("train", parents=[common])
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--resume", default="auto", help="auto or an iteration number")
    infer = sub.add_parser("infer", parents=[common])
    infer.add_argument("--split", choices=("val", "test"), default="test")
    infer.add_argument("--iteration", type=int)
    evaluate = sub.add_parser("official-eval")
    evaluate.add_argument("--culane-root", type=Path, required=True)
    evaluate.add_argument("--prediction-root", type=Path, required=True)
    evaluate.add_argument("--evaluator", type=Path, required=True)
    evaluate.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        result = prepare_run(
            repo_root=args.repo_root,
            canonical_root=args.canonical_root,
            run_root=args.run_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            workers=args.workers,
            seed=args.seed,
        )
    elif args.command == "train":
        result = train_run(repo_root=args.repo_root, run_root=args.run_root, workers=args.workers, resume=args.resume)
    elif args.command == "infer":
        result = infer_run(repo_root=args.repo_root, run_root=args.run_root, split=args.split, iteration=args.iteration)
    else:
        result = official_evaluate(
            culane_root=args.culane_root,
            prediction_root=args.prediction_root,
            evaluator=args.evaluator,
            output_root=args.output_root,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
