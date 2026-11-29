"""Run the shared batch-1 lane runtime protocol in an isolated process."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ufld", "laneatt", "clrnet"), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--warmup-iterations", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path)
    return parser


def evenly_spaced_indices(population: int, count: int) -> list[int]:
    if population <= 0 or count <= 0 or count > population:
        raise ValueError("population must be positive and at least count")
    if count == 1:
        return [0]
    return [round(index * (population - 1) / (count - 1)) for index in range(count)]


def benchmark_scope(gpu_name: str) -> str:
    return "final_rtx5060_ti" if gpu_name.strip().upper() == "NVIDIA GEFORCE RTX 5060 TI" else "development_non_final_hardware"


def consolidate_runtime_reports(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Keep measured runs intact and flag unstable repeated medians."""

    if len(reports) < 2:
        raise ValueError("at least two independent runtime reports are required")
    medians = []
    for report in reports:
        if report.get("warmup_iterations") != 20 or report.get("measured_iterations") != 200:
            raise ValueError("runtime repeat does not use 20 warmups and 200 measured iterations")
        if report.get("batch_size") != 1 or report.get("disk_io_included") is not False:
            raise ValueError("runtime repeat violates the shared batch-1 timing protocol")
        total = report.get("total_ms")
        if not isinstance(total, dict) or total.get("median") is None:
            raise ValueError("runtime repeat is missing total_ms.median")
        medians.append(float(total["median"]))
    lower = min(medians)
    relative_delta = (max(medians) - lower) / lower if lower else math.inf
    consolidated = dict(reports[0])
    consolidated.update(
        {
            "repeat_count": len(reports),
            "repeat_total_median_ms": medians,
            "repeat_median_relative_delta": relative_delta,
            "stability_warning": relative_delta > 0.10,
            "repeat_reports": reports,
        }
    )
    return consolidated


def _latency(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("latency values cannot be empty")
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)],
        "min": ordered[0],
        "max": ordered[-1],
    }


def _peak_rss_mb() -> float | None:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except (ImportError, AttributeError):
        return None


def _load_python_config(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("adas_ufld_runtime_config", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def benchmark_ufld(args: argparse.Namespace) -> dict[str, Any]:
    if os.name != "posix":
        raise RuntimeError("UFLD runtime benchmark must run inside WSL2/Linux")
    import numpy as np
    from PIL import Image
    import torch

    project = args.project_root.resolve()
    repo = project / "external" / "lane" / "ufld"
    config_path = (args.config or repo / "configs" / "culane.py").resolve()
    config = _load_python_config(config_path)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from model.model import parsingNet

    if args.batch_size != 1:
        raise ValueError("shared runtime protocol requires batch size 1")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    culane_root = args.data_root.resolve() / "canonical" / "CULane"
    records = [line.split()[0].lstrip("/\\") for line in (culane_root / "list" / "test.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    indices = evenly_spaced_indices(len(records), args.frames)
    images = []
    for index in indices:
        with Image.open(culane_root / records[index]) as image:
            images.append(image.convert("RGB").copy())

    model = parsingNet(
        pretrained=False,
        backbone=str(config.backbone),
        cls_dim=(int(config.griding_num) + 1, 18, int(config.num_lanes)),
        use_aux=False,
    )
    payload = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    model.load_state_dict(state, strict=False)
    model = model.cuda().eval()
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 1, 3)

    def run_once(image: Image.Image) -> tuple[float, float, float, float]:
        total_start = time.perf_counter()
        resized = image.resize((800, 288), Image.Resampling.BILINEAR)
        array = (np.asarray(resized, dtype=np.float32) / 255.0 - mean) / std
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).cuda(non_blocking=True)
        torch.cuda.synchronize()
        preprocess_end = time.perf_counter()
        output = model(tensor)
        torch.cuda.synchronize()
        inference_end = time.perf_counter()
        probabilities = torch.softmax(output[:, :-1, :, :], dim=1)
        locations = torch.sum(
            probabilities * torch.arange(1, int(config.griding_num) + 1, device="cuda").view(1, -1, 1, 1),
            dim=1,
        )
        winners = torch.argmax(output, dim=1)
        locations[winners == int(config.griding_num)] = 0
        _ = locations.cpu().numpy()
        postprocess_end = time.perf_counter()
        return (
            (preprocess_end - total_start) * 1000.0,
            (inference_end - preprocess_end) * 1000.0,
            (postprocess_end - inference_end) * 1000.0,
            (postprocess_end - total_start) * 1000.0,
        )

    with torch.inference_mode():
        for index in range(args.warmup_iterations):
            run_once(images[index % len(images)])
        torch.cuda.reset_peak_memory_stats()
        samples = [run_once(image) for image in images]
    preprocess, inference, postprocess, total = map(list, zip(*samples))
    gpu_name = torch.cuda.get_device_name(0)
    return {
        "model": "UFLD-R18",
        "batch_size": 1,
        "warmup_iterations": args.warmup_iterations,
        "measured_iterations": len(samples),
        "sampling": "evenly_spaced_culane_test",
        "disk_io_included": False,
        "isolated_process": True,
        "input_resolution": {"width": 800, "height": 288},
        "preprocess_ms": _latency(preprocess),
        "inference_ms": _latency(inference),
        "postprocess_ms": _latency(postprocess),
        "total_ms": _latency(total),
        "fps": 1000.0 / statistics.fmean(total),
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024**2),
        "process_peak_rss_mb": _peak_rss_mb(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "gpu": gpu_name,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "benchmark_scope": benchmark_scope(gpu_name),
    }


def benchmark_laneatt(args: argparse.Namespace) -> dict[str, Any]:
    from adas_baselines.lane.laneatt_finalize import benchmark_laneatt_runtime

    if args.batch_size != 1:
        raise ValueError("shared runtime protocol requires batch size 1")
    if args.config is None:
        raise ValueError("LaneATT runtime benchmark requires --config")
    report = benchmark_laneatt_runtime(
        project_root=args.project_root,
        culane_root=args.data_root.resolve() / "canonical" / "CULane",
        checkpoint=args.checkpoint,
        config=args.config,
        frames=args.frames,
        warmup_runs=args.warmup_iterations,
    )
    report.update(
        {
            "warmup_iterations": args.warmup_iterations,
            "measured_iterations": int(report.get("frames", args.frames)),
            "isolated_process": True,
            "process_peak_rss_mb": _peak_rss_mb(),
            "benchmark_scope": benchmark_scope(str(report.get("gpu", ""))),
        }
    )
    return report


def benchmark_clrnet(args: argparse.Namespace) -> dict[str, Any]:
    from adas_baselines.lane.clrnet_finalize import benchmark_clrnet_runtime

    if args.batch_size != 1:
        raise ValueError("shared runtime protocol requires batch size 1")
    if args.config is None:
        raise ValueError("CLRNet runtime benchmark requires --config")
    return benchmark_clrnet_runtime(
        project_root=args.project_root,
        culane_root=args.data_root.resolve() / "canonical" / "CULane",
        checkpoint=args.checkpoint,
        config=args.config,
        frames=args.frames,
        warmup_runs=args.warmup_iterations,
        isolated_process=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    benchmarks = {
        "ufld": benchmark_ufld,
        "laneatt": benchmark_laneatt,
        "clrnet": benchmark_clrnet,
    }
    report = benchmarks[args.model](args)
    output = args.output or args.artifact_root.resolve() / "experiments" / args.run_id / "finalization" / "runtime" / f"{args.model}_runtime.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "RUNTIME_COMPLETE", "output": str(output), **report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
