"""Official evaluation, runtime benchmark, and artifact export for CLRNet."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .laneatt_finalize import run_official_culane_evaluation, summarize_runtime_samples


ProgressCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class CLRNetRunArtifacts:
    run_root: Path
    work_dir: Path
    checkpoint: Path
    config: Path
    predictions: Path
    training_log: Path
    finalization_dir: Path


def resolve_clrnet_run_artifacts(
    bundle_root: str | Path,
    run_id: str,
    *,
    completed_epochs: int = 15,
    artifact_root: str | Path | None = None,
) -> CLRNetRunArtifacts:
    """Resolve the zero-based CLRNet checkpoint for a completed training run."""
    bundle = Path(bundle_root).resolve()
    artifacts_root = Path(artifact_root).resolve() if artifact_root is not None else bundle / "artifacts"
    run_root = artifacts_root / "experiments" / run_id
    checkpoint_name = f"{completed_epochs - 1}.pth"
    candidates = list((run_root / "output").glob(f"*/ckpt/{checkpoint_name}"))
    if not candidates:
        expected = run_root / "output" / "<timestamp>" / "ckpt" / checkpoint_name
        raise FileNotFoundError(f"Không tìm thấy CLRNet checkpoint hoàn tất: {expected}")
    checkpoint = max(candidates, key=lambda path: (path.stat().st_mtime_ns, str(path)))
    work_dir = checkpoint.parent.parent
    config = work_dir / "config.py"
    training_log = run_root / "output" / "train.log"
    missing = [path for path in (config, training_log) if not path.is_file()]
    if missing:
        raise FileNotFoundError("CLRNet run thiếu artifacts: " + ", ".join(str(path) for path in missing))
    return CLRNetRunArtifacts(
        run_root=run_root,
        work_dir=work_dir,
        checkpoint=checkpoint,
        config=config,
        predictions=work_dir,
        training_log=training_log,
        finalization_dir=run_root / "finalization",
    )


def strip_data_parallel_prefix(state: Mapping[str, Any]) -> dict[str, Any]:
    """Convert MMDataParallel checkpoint keys for loading into the bare network."""
    return {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}


def _prediction_count(root: Path) -> int:
    return sum(1 for _ in root.rglob("*.lines.txt"))


def _write_eval_config(source: Path, target: Path, culane_root: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        source.read_text(encoding="utf-8")
        + "\n\n# Finalization-only overrides: no download and locked dataset root.\n"
        + "backbone['pretrained'] = False\n"
        + f"dataset_path = r'''{culane_root}'''\n"
        + "dataset['train']['data_root'] = dataset_path\n"
        + "dataset['val']['data_root'] = dataset_path\n"
        + "dataset['test']['data_root'] = dataset_path\n",
        encoding="utf-8",
    )


def ensure_clrnet_predictions(
    *,
    project_root: str | Path,
    culane_root: str | Path,
    artifacts: CLRNetRunArtifacts,
    expected_count: int,
    seed: int = 17,
    progress: ProgressCallback = print,
) -> Path:
    """Use saved test predictions, or regenerate them from the final checkpoint."""
    if _prediction_count(artifacts.predictions) == expected_count:
        progress(f"  Dùng {expected_count:,} predictions đã lưu trong training work directory")
        return artifacts.predictions

    project = Path(project_root).resolve()
    dataset = Path(culane_root).resolve()
    repo = project / "external" / "lane" / "clrnet"
    inference_root = artifacts.finalization_dir / "prediction_generation"
    eval_config = inference_root / "clrnet_final_eval.py"
    _write_eval_config(artifacts.config, eval_config, dataset)
    command = [
        sys.executable,
        str(repo / "main.py"),
        str(eval_config),
        "--gpus",
        "0",
        "--seed",
        str(seed),
        "--work_dirs",
        str(inference_root),
        "--load_from",
        str(artifacts.checkpoint),
        "--test",
    ]
    progress("  Predictions chưa đủ; chạy official CLRNet test inference từ checkpoint cuối")
    subprocess.run(
        command,
        cwd=repo,
        check=True,
        env={**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"},
    )
    candidates = [path for path in inference_root.iterdir() if path.is_dir()]
    candidates.sort(key=lambda path: (path.stat().st_mtime_ns, str(path)), reverse=True)
    for candidate in candidates:
        if _prediction_count(candidate) == expected_count:
            return candidate
    raise RuntimeError(
        f"CLRNet prediction generation không tạo đủ {expected_count:,} files dưới {inference_root}"
    )


def _evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        raise ValueError("dataset size and benchmark frame count must be positive")
    count = min(total, count)
    if count == 1:
        return [0]
    return [round(index * (total - 1) / (count - 1)) for index in range(count)]


def benchmark_scope_for_gpu(gpu_name: str) -> str:
    return "final_rtx5060_ti" if gpu_name.strip().upper() == "NVIDIA GEFORCE RTX 5060 TI" else "development_non_final_hardware"


def benchmark_clrnet_runtime(
    *,
    project_root: str | Path,
    culane_root: str | Path,
    checkpoint: str | Path,
    config: str | Path,
    frames: int = 200,
    warmup_runs: int = 20,
    isolated_process: bool = False,
    progress: ProgressCallback = print,
) -> dict[str, Any]:
    """Benchmark official CLRNet preprocessing, inference, decode/NMS, and VRAM."""
    if os.name != "posix":
        raise RuntimeError("CLRNet runtime benchmark phải chạy trong WSL/Linux.")

    import cv2
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng; không chạy CPU fallback cho runtime benchmark.")

    project = Path(project_root).resolve()
    dataset_root = Path(culane_root).resolve()
    checkpoint_path = Path(checkpoint).resolve()
    config_path = Path(config).resolve()
    repo = project / "external" / "lane" / "clrnet"
    test_list = dataset_root / "list" / "test.txt"
    relative_images = [line.split()[0].lstrip("/\\") for line in test_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    indices = _evenly_spaced_indices(len(relative_images), frames)

    previous_cwd = Path.cwd()
    repo_string = str(repo)
    try:
        os.chdir(repo)
        if repo_string not in sys.path:
            sys.path.insert(0, repo_string)
        from clrnet.models.registry import build_net
        from clrnet.utils.config import Config

        cfg = Config.fromfile(str(config_path))
        cfg.backbone.pretrained = False
        cfg.seed = 17
        for split in (cfg.dataset.train, cfg.dataset.val, cfg.dataset.test):
            split.data_root = str(dataset_root)
        model = build_net(cfg)
        checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = strip_data_parallel_prefix(checkpoint_payload["net"])
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"CLRNet checkpoint mismatch: missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        model = model.cuda().eval()

        raw_images = []
        for index in indices:
            image_path = dataset_root / relative_images[index]
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            raw_images.append(image)
        first = raw_images[0]

        def preprocess(raw: Any):
            cropped = raw[int(cfg.cut_height):, :, :]
            resized = cv2.resize(cropped, (int(cfg.img_w), int(cfg.img_h)))
            normalized = resized.astype(np.float32) / 255.0
            return torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).cuda()

        progress(f"  Warmup: {warmup_runs} runs")
        with torch.inference_mode():
            for _ in range(warmup_runs):
                tensor = preprocess(first)
                output = model({"img": tensor})
                model.heads.get_lanes(output)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            preprocess_samples: list[float] = []
            inference_samples: list[float] = []
            postprocess_samples: list[float] = []
            for position, raw in enumerate(raw_images, start=1):
                torch.cuda.synchronize()
                started = time.perf_counter()
                tensor = preprocess(raw)
                torch.cuda.synchronize()
                after_preprocess = time.perf_counter()

                output = model({"img": tensor})
                torch.cuda.synchronize()
                after_inference = time.perf_counter()

                lanes = model.heads.get_lanes(output)[0]
                torch.cuda.synchronize()
                finished = time.perf_counter()

                preprocess_samples.append((after_preprocess - started) * 1000.0)
                inference_samples.append((after_inference - after_preprocess) * 1000.0)
                postprocess_samples.append((finished - after_inference) * 1000.0)
                del tensor, output, lanes
                if position == len(indices) or position % 25 == 0:
                    progress(f"  Runtime benchmark: {position}/{len(indices)} frames")

        summary = summarize_runtime_samples(
            preprocess_ms=preprocess_samples,
            inference_ms=inference_samples,
            postprocess_ms=postprocess_samples,
            peak_allocated_mb=torch.cuda.max_memory_allocated() / (1024**2),
            peak_reserved_mb=torch.cuda.max_memory_reserved() / (1024**2),
        )
        gpu_name = torch.cuda.get_device_name(0)
        try:
            import resource

            process_peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except (ImportError, AttributeError):
            process_peak_rss_mb = None
        summary.update(
            {
                "model": "CLRNet-R18",
                "batch_size": 1,
                "warmup_runs": warmup_runs,
                "warmup_iterations": warmup_runs,
                "measured_iterations": len(indices),
                "isolated_process": isolated_process,
                "input_resolution": {"width": int(cfg.img_w), "height": int(cfg.img_h)},
                "crop_top_px": int(cfg.cut_height),
                "disk_io_included": False,
                "preprocess_scope": "top crop + resize + float/255 + CHW tensor + CPU-to-GPU transfer",
                "postprocess_scope": "official CLRNet get_lanes + CUDA NMS",
                "gpu": gpu_name,
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "platform": platform.platform(),
                "process_peak_rss_mb": process_peak_rss_mb,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "benchmark_scope": benchmark_scope_for_gpu(gpu_name),
            }
        )
        return summary
    finally:
        os.chdir(previous_cwd)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(project_root: Path) -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() or None


def export_clrnet_finalization_artifacts(report: Mapping[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Write CLRNet combined JSON and flat CSV summaries."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "clrnet_final_summary.json"
    csv_path = target / "clrnet_final_summary.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fields = [
        "section", "name", "precision", "recall", "f1", "tp", "fp", "fn",
        "fps", "p95_latency_ms", "peak_vram_allocated_mb",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        official = report.get("official_culane", {})
        rows = [("aggregate", official.get("aggregate", {})), *official.get("scenarios", {}).items()]
        for name, metrics in rows:
            writer.writerow(
                {
                    "section": "official_culane",
                    "name": name,
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f_measure"),
                    "tp": metrics.get("true_positives"),
                    "fp": metrics.get("false_positives"),
                    "fn": metrics.get("false_negatives"),
                }
            )
        runtime = report.get("runtime", {})
        writer.writerow(
            {
                "section": "runtime",
                "name": runtime.get("benchmark_scope", "runtime"),
                "fps": runtime.get("fps"),
                "p95_latency_ms": runtime.get("total_ms", {}).get("p95"),
                "peak_vram_allocated_mb": runtime.get("peak_vram_allocated_mb"),
            }
        )
    return {"json": json_path, "csv": csv_path}


def finalize_clrnet_run(
    *,
    bundle_root: str | Path,
    project_root: str | Path,
    culane_root: str | Path,
    run_id: str = "clrnet_screen_seed17",
    completed_epochs: int = 15,
    seed: int = 17,
    benchmark_frames: int = 200,
    warmup_runs: int = 20,
    artifact_root: str | Path | None = None,
    isolated_process: bool = False,
    progress: ProgressCallback = print,
) -> dict[str, Any]:
    """Finalize a completed CLRNet run without repeating training."""
    bundle = Path(bundle_root).resolve()
    project = Path(project_root).resolve()
    dataset = Path(culane_root).resolve()
    artifacts = resolve_clrnet_run_artifacts(
        bundle,
        run_id,
        completed_epochs=completed_epochs,
        artifact_root=artifact_root,
    )
    test_list = dataset / "list" / "test.txt"
    expected_predictions = sum(1 for line in test_list.read_text(encoding="utf-8").splitlines() if line.strip())

    progress("[1/3] Kiểm tra/generate CLRNet predictions và chạy official CULane evaluator")
    predictions = ensure_clrnet_predictions(
        project_root=project,
        culane_root=dataset,
        artifacts=artifacts,
        expected_count=expected_predictions,
        seed=seed,
        progress=progress,
    )
    official = run_official_culane_evaluation(
        project_root=project,
        culane_root=dataset,
        predictions=predictions,
        output_dir=artifacts.finalization_dir / "official_culane",
        progress=progress,
    )

    progress("[2/3] Benchmark CLRNet runtime: batch=1, synchronized CUDA")
    runtime = benchmark_clrnet_runtime(
        project_root=project,
        culane_root=dataset,
        checkpoint=artifacts.checkpoint,
        config=artifacts.config,
        frames=benchmark_frames,
        warmup_runs=warmup_runs,
        isolated_process=isolated_process,
        progress=progress,
    )
    runtime_dir = artifacts.finalization_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = runtime_dir / "clrnet_runtime.json"
    runtime_path.write_text(json.dumps(runtime, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    progress("[3/3] Ghi CLRNet summary JSON/CSV và provenance")
    report: dict[str, Any] = {
        "schema_version": "clrnet-finalization-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "model": {"name": "CLRNet", "variant": "ResNet-18", "completed_epochs": completed_epochs},
        "dataset": {
            "name": "CULane",
            "split": "official test scenarios",
            "test_records": expected_predictions,
            "test_list": str(test_list),
            "test_list_sha256": _sha256(test_list),
        },
        "artifacts": {
            "checkpoint": str(artifacts.checkpoint),
            "checkpoint_sha256": _sha256(artifacts.checkpoint),
            "config": str(artifacts.config),
            "config_sha256": _sha256(artifacts.config),
            "predictions": str(predictions),
            "prediction_files": _prediction_count(predictions),
            "training_log": str(artifacts.training_log),
            "runtime_json": str(runtime_path),
        },
        "git_revision": _git_revision(project),
        "official_culane": official,
        "runtime": runtime,
        "limitations": [
            "Upstream per-epoch metric uses the test split and is diagnostic only; do not tune on it.",
            "Runtime is final only when benchmark_scope is final_rtx5060_ti; other GPUs are development evidence.",
            "Disk image loading is excluded; crop/resize/transfer, inference, and official decode/NMS are measured.",
        ],
    }
    paths = export_clrnet_finalization_artifacts(report, artifacts.finalization_dir)
    report["final_artifact_paths"] = {name: str(path) for name, path in paths.items()}
    paths["json"].write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    progress(f"Hoàn tất: {paths['json']}")
    return report


__all__ = [
    "CLRNetRunArtifacts",
    "benchmark_clrnet_runtime",
    "benchmark_scope_for_gpu",
    "ensure_clrnet_predictions",
    "export_clrnet_finalization_artifacts",
    "finalize_clrnet_run",
    "resolve_clrnet_run_artifacts",
    "strip_data_parallel_prefix",
]
