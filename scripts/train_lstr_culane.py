"""Prepare, train, infer and officially evaluate LSTR on CULane."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence, TextIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.culane import (
    CULANE_OFFICIAL_TEST_SPLITS,
    CULaneEvaluationReport,
    parse_culane_evaluator_output,
)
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


def _load_official_test_entrypoint(repo_root: Path) -> Any:
    repo_root = repo_root.resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    entrypoint = repo_root / "test.py"
    spec = importlib.util.spec_from_file_location("lstr_official_test_entrypoint", entrypoint)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load LSTR test entrypoint: {entrypoint}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_culane_split_coverage(database: Any, *, culane_root: Path, split: str) -> dict[str, int]:
    """Add CULane empty-lane images that the upstream LSTR loader skips."""

    import numpy as np

    split_path = culane_root / "list" / f"{split}.txt"
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    relative_paths = [line.strip().replace("\\", "/") for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    original_records = len(database._image_ids)
    existing_paths = {
        annotation["old_anno"]["org_path"].replace("\\", "/")
        for annotation in database._annotations.values()
    }
    next_image_id = max(database._image_ids, default=-1) + 1
    added = 0
    for relative_path in relative_paths:
        if relative_path in existing_paths:
            continue
        image_path = culane_root / relative_path.lstrip("/\\")
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        old_annotation = {
            "path": str(image_path),
            "org_path": relative_path,
            "org_lanes": [],
            "lanes": [],
            "aug": False,
            "y_samples": [],
            "categories": [],
        }
        database._image_file.append(str(image_path))
        database._image_ids.append(next_image_id)
        database._annotations[next_image_id] = database._transform_annotation(old_annotation)
        existing_paths.add(relative_path)
        next_image_id += 1
        added += 1
    database._db_inds = np.arange(len(database._image_ids))
    return {
        "expected_records": len(relative_paths),
        "original_records": original_records,
        "added_empty_lane_records": added,
    }


def _prediction_coverage(*, culane_root: Path, prediction_root: Path, split: str) -> dict[str, Any]:
    split_path = culane_root / "list" / f"{split}.txt"
    relative_paths = [line.strip().replace("\\", "/") for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [
        relative_path[:-4] + ".lines.txt"
        for relative_path in relative_paths
        if not (prediction_root / (relative_path[:-4] + ".lines.txt").lstrip("/\\")).is_file()
    ]
    return {
        "expected_records": len(relative_paths),
        "prediction_records": len(relative_paths) - len(missing),
        "coverage": 0.0 if not relative_paths else (len(relative_paths) - len(missing)) / len(relative_paths),
        "missing_predictions": missing,
    }


def evenly_spaced_indices(population: int, samples: int) -> list[int]:
    if population <= 0 or samples <= 0:
        raise ValueError("population and samples must be positive")
    if samples > population:
        raise ValueError("samples cannot exceed population")
    if samples == 1:
        return [0]
    return [round(index * (population - 1) / (samples - 1)) for index in range(samples)]


def summarize_latency_ms(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("latency values cannot be empty")
    ordered = sorted(float(value) for value in values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[p95_index],
        "min": ordered[0],
        "max": ordered[-1],
    }


def benchmark_lstr_runtime(
    *,
    repo_root: Path,
    run_root: Path,
    split: str,
    iteration: int | None,
    warmup_iterations: int,
    measured_iterations: int,
    output_path: Path,
) -> dict[str, Any]:
    """Benchmark LSTR in an isolated CLI process with image I/O excluded."""

    if warmup_iterations < 0 or measured_iterations <= 0:
        raise ValueError("warmup_iterations must be non-negative and measured_iterations positive")
    repo_root = repo_root.resolve()
    run_root = run_root.resolve()
    output_path = output_path.resolve()
    config = _load_config(run_root)
    system_configs, datasets = _activate_official_repo(repo_root, config)

    import cv2
    import numpy as np
    import resource
    import torch
    import torch.nn.functional as functional
    from nnet.py_factory import NetworkFactory
    from utils import normalize_

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for LSTR runtime benchmark")
    latest = discover_latest_lstr_checkpoint(run_root)
    selected_iteration = iteration if iteration is not None else (latest[0] if latest else None)
    if selected_iteration is None:
        raise FileNotFoundError("no LSTR checkpoint found")
    dataset_split = {"val": system_configs.val_split, "test": system_configs.test_split}[split]
    database = datasets[system_configs.dataset](config["db"], dataset_split)
    culane_root = Path(config["system"]["data_dir"]) / "CULane"
    coverage = ensure_culane_split_coverage(database, culane_root=culane_root, split=split)
    indices = evenly_spaced_indices(len(database), measured_iterations)
    images = []
    for index in indices:
        image = cv2.imread(database.image_file(index))
        if image is None:
            raise FileNotFoundError(database.image_file(index))
        images.append(image)

    network = NetworkFactory()
    network.load_params(selected_iteration)
    network.cuda()
    network.eval_mode()
    input_height, input_width = database.configs["input_size"]

    def run_once(image: Any) -> tuple[float, float, float, float]:
        total_start = time.perf_counter()
        preprocess_start = total_start
        height, width = image.shape[:2]
        resized_image = cv2.resize(image, (input_width, input_height)).astype(np.float32) / 255.0
        normalize_(resized_image, database.mean, database.std)
        resized_image = resized_image.transpose(2, 0, 1)
        resized_mask = cv2.resize(np.zeros((height, width, 1), dtype=np.float32), (input_width, input_height))
        image_tensor = torch.from_numpy(resized_image[None]).cuda(non_blocking=True)
        mask_tensor = torch.from_numpy(resized_mask[None, None]).cuda(non_blocking=True)
        target_sizes = torch.tensor([[input_height, input_width]], device="cuda")
        torch.cuda.synchronize(0)
        preprocess_end = time.perf_counter()

        inference_start = preprocess_end
        outputs, _weights = network.test([image_tensor, mask_tensor])
        torch.cuda.synchronize(0)
        inference_end = time.perf_counter()

        postprocess_start = inference_end
        probabilities = functional.softmax(outputs["pred_logits"], -1)
        _scores, labels = probabilities.max(-1)
        labels[labels != 1] = 0
        result = torch.cat([labels.unsqueeze(-1).float(), outputs["pred_curves"]], dim=-1)
        _ = result.cpu().numpy(), target_sizes.cpu().numpy()
        postprocess_end = time.perf_counter()
        return (
            (preprocess_end - preprocess_start) * 1000.0,
            (inference_end - inference_start) * 1000.0,
            (postprocess_end - postprocess_start) * 1000.0,
            (postprocess_end - total_start) * 1000.0,
        )

    for index in range(warmup_iterations):
        run_once(images[index % len(images)])
    torch.cuda.reset_peak_memory_stats()
    samples = [run_once(image) for image in images]
    preprocess, inference, postprocess, total = map(list, zip(*samples))
    report = {
        "model": "LSTR Transformer",
        "split": split,
        "checkpoint_iteration": selected_iteration,
        "batch_size": 1,
        "warmup_iterations": warmup_iterations,
        "measured_iterations": measured_iterations,
        "sampling": "evenly_spaced",
        "disk_io_included": False,
        "isolated_process": True,
        "input_resolution": {"width": input_width, "height": input_height},
        "preprocess_ms": summarize_latency_ms(preprocess),
        "inference_ms": summarize_latency_ms(inference),
        "postprocess_ms": summarize_latency_ms(postprocess),
        "total_ms": summarize_latency_ms(total),
        "fps": 1000.0 / statistics.fmean(total),
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024**2),
        "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "parameter_count": sum(parameter.numel() for parameter in network.model.parameters()),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "dataset_coverage": coverage,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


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
    repo_root = repo_root.resolve()
    run_root = run_root.resolve()
    config = _load_config(run_root)
    system_configs, datasets = _activate_official_repo(repo_root, config)
    import torch

    official_test = _load_official_test_entrypoint(repo_root)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for LSTR inference")
    latest = discover_latest_lstr_checkpoint(run_root)
    selected_iteration = iteration if iteration is not None else (latest[0] if latest else None)
    if selected_iteration is None:
        raise FileNotFoundError("no LSTR checkpoint found")
    dataset_split = {"val": system_configs.val_split, "test": system_configs.test_split}[split]
    testing_db = datasets[system_configs.dataset](config["db"], dataset_split)
    culane_root = Path(config["system"]["data_dir"]) / "CULane"
    dataset_coverage = ensure_culane_split_coverage(testing_db, culane_root=culane_root, split=split)
    label = "validation" if split == "val" else "testing"
    official_test.test(testing_db, label, selected_iteration, modality="eval", batch=1)
    prediction_root = Path(system_configs.result_dir) / str(selected_iteration) / label
    prediction_coverage = _prediction_coverage(
        culane_root=culane_root,
        prediction_root=prediction_root,
        split=split,
    )
    if prediction_coverage["missing_predictions"]:
        preview = prediction_coverage["missing_predictions"][:5]
        raise RuntimeError(
            f"LSTR inference coverage incomplete: {prediction_coverage['prediction_records']}/"
            f"{prediction_coverage['expected_records']}; missing examples: {preview}"
        )
    return {
        "status": "PREDICTIONS_READY",
        "split": split,
        "iteration": selected_iteration,
        "prediction_root": str(prediction_root),
        "dataset_coverage": dataset_coverage,
        "prediction_coverage": prediction_coverage,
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
    culane_dir = str(culane_root.resolve()) + os.sep
    prediction_dir = str(prediction_root.resolve()) + os.sep
    split_files = {"aggregate": Path("list/test.txt"), **CULANE_OFFICIAL_TEST_SPLITS}
    outputs: dict[str, str] = {}
    for name, relative_list in split_files.items():
        output_file = output_root / f"{name}.txt"
        command = [
            str(evaluator.resolve()),
            "-a",
            culane_dir,
            "-d",
            prediction_dir,
            "-i",
            culane_dir,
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


def official_evaluate_validation(
    *,
    culane_root: Path,
    prediction_root: Path,
    evaluator: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Evaluate the validation split only; this never reads the test manifest."""

    output_root.mkdir(parents=True, exist_ok=True)
    source_list = culane_root / "list" / "val.txt"
    image_list = output_root / "val_images.txt"
    images = [line.split()[0] for line in source_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_list.write_text("\n".join(images) + "\n", encoding="utf-8")
    output_file = output_root / "validation.txt"
    command = [
        str(evaluator.resolve()),
        "-a", str(culane_root.resolve()) + os.sep,
        "-d", str(prediction_root.resolve()) + os.sep,
        "-i", str(culane_root.resolve()) + os.sep,
        "-l", str(image_list.resolve()),
        "-w", "30", "-t", "0.5", "-c", "1640", "-r", "590", "-f", "1",
        "-o", str(output_file.resolve()),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    result = parse_culane_evaluator_output(output_file.read_text(encoding="utf-8"))
    payload = {
        "status": "VALIDATION_EVALUATION_COMPLETE",
        "split": "validation",
        "expected_predictions": len(images),
        "metrics": result.to_dict(),
        "manifest": str(source_list),
        "manifest_sha256": _sha256(source_list),
        "image_only_manifest": str(image_list),
        "evaluator": str(evaluator.resolve()),
        "evaluator_sha256": _sha256(evaluator),
        "raw_output": str(output_file),
        "command": command,
    }
    summary_path = output_root / "validation_summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload["summary"] = str(summary_path)
    return payload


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
    benchmark = sub.add_parser("benchmark", parents=[common])
    benchmark.add_argument("--split", choices=("val", "test"), default="test")
    benchmark.add_argument("--iteration", type=int)
    benchmark.add_argument("--warmup-iterations", type=int, default=20)
    benchmark.add_argument("--measured-iterations", type=int, default=200)
    benchmark.add_argument("--output", type=Path, required=True)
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
    elif args.command == "benchmark":
        result = benchmark_lstr_runtime(
            repo_root=args.repo_root,
            run_root=args.run_root,
            split=args.split,
            iteration=args.iteration,
            warmup_iterations=args.warmup_iterations,
            measured_iterations=args.measured_iterations,
            output_path=args.output,
        )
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
