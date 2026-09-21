"""Run pinned UFLDv2 checkpoints and emit shared lane-prediction JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys
import types
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from scripts.run_lane_model_predictions import (
    _batches,
    _read_manifest,
    _safe_image_path,
    checkpoint_provenance,
    verify_repository_revision,
)


UFLDV2_MODEL_SPECS = {
    "ufldv2-r34-culane": {"dataset": "CULane", "config": "configs/culane_res34.py"},
    "ufldv2-r34-curvelanes": {"dataset": "CurveLanes", "config": "configs/curvelanes_res34.py"},
}


def model_spec(model_id: str) -> dict[str, str]:
    try:
        return dict(UFLDV2_MODEL_SPECS[model_id])
    except KeyError as error:
        raise ValueError(f"unsupported model: {model_id}") from error


def normalize_checkpoint_state(payload: Mapping[str, Any]) -> dict[str, Any]:
    state = payload.get("model")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("checkpoint does not contain a non-empty model state")
    return {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}


def _softmax(values: np.ndarray, axis: int = 0) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=axis, keepdims=True)


def _decode_head(
    loc: np.ndarray,
    exist: np.ndarray,
    *,
    anchors: np.ndarray,
    lane_indices: Iterable[int],
    width: int,
    height: int,
    head: str,
    minimum_fraction: float,
) -> dict[int, dict[str, Any]]:
    if loc.ndim != 3 or exist.shape != (2, loc.shape[1], loc.shape[2]):
        raise ValueError(f"invalid UFLDv2 {head} output shapes: loc={loc.shape}, exist={exist.shape}")
    if len(anchors) != loc.shape[1]:
        raise ValueError(f"{head} anchor count does not match output")
    valid = np.argmax(exist, axis=0)
    existence_probability = _softmax(exist, axis=0)[1]
    maximum_indices = np.argmax(loc, axis=0)
    result: dict[int, dict[str, Any]] = {}
    for lane_index in lane_indices:
        valid_indices = np.flatnonzero(valid[:, lane_index])
        if len(valid_indices) <= loc.shape[1] * minimum_fraction:
            continue
        points = []
        confidences = []
        for anchor_index in valid_indices:
            maximum = int(maximum_indices[anchor_index, lane_index])
            local_indices = np.arange(max(0, maximum - 1), min(loc.shape[0] - 1, maximum + 1) + 1)
            local_weights = _softmax(loc[local_indices, anchor_index, lane_index])
            coordinate = float(np.sum(local_weights * local_indices) + 0.5) / (loc.shape[0] - 1)
            if head == "row":
                x = coordinate * width
                y = float(anchors[anchor_index]) * height
            else:
                x = float(anchors[anchor_index]) * width
                y = coordinate * height
            points.append([round(min(max(x, 0.0), width - 1), 3), round(min(max(y, 0.0), height - 1), 3)])
            confidences.append(float(existence_probability[anchor_index, lane_index]))
        result[lane_index] = {
            "points_px": points,
            "confidence": round(float(np.mean(confidences)), 6),
            "source_head": head,
            "lane_index": lane_index,
        }
    return result


def decode_ufldv2_prediction(
    prediction: Mapping[str, np.ndarray],
    *,
    row_anchor: np.ndarray,
    col_anchor: np.ndarray,
    width: int,
    height: int,
    dataset: str,
) -> list[dict[str, Any]]:
    required = {"loc_row", "loc_col", "exist_row", "exist_col"}
    if set(prediction) < required:
        raise ValueError(f"UFLDv2 prediction is missing keys: {sorted(required - set(prediction))}")
    lane_count = prediction["loc_row"].shape[2]
    if dataset == "CULane":
        row_indices, col_indices = [1, 2], [0, 3]
        row_fraction, col_fraction = 0.5, 0.25
    elif dataset == "CurveLanes":
        row_indices = col_indices = list(range(lane_count))
        row_fraction = col_fraction = 0.25
    else:
        raise ValueError(f"unsupported UFLDv2 dataset: {dataset}")
    rows = _decode_head(
        np.asarray(prediction["loc_row"]),
        np.asarray(prediction["exist_row"]),
        anchors=np.asarray(row_anchor),
        lane_indices=row_indices,
        width=width,
        height=height,
        head="row",
        minimum_fraction=row_fraction,
    )
    columns = _decode_head(
        np.asarray(prediction["loc_col"]),
        np.asarray(prediction["exist_col"]),
        anchors=np.asarray(col_anchor),
        lane_indices=col_indices,
        width=width,
        height=height,
        head="col",
        minimum_fraction=col_fraction,
    )
    lanes = []
    for lane_index in sorted(set(rows) | set(columns)):
        parts = [part for part in (rows.get(lane_index), columns.get(lane_index)) if part]
        points = sorted(
            {(point[0], point[1]) for part in parts for point in part["points_px"]},
            key=lambda point: point[1],
            reverse=True,
        )
        if len(points) < 2:
            continue
        lanes.append(
            {
                "points_px": [[x, y] for x, y in points],
                "confidence": round(float(np.mean([part["confidence"] for part in parts])), 6),
                "source_head": "+".join(part["source_head"] for part in parts),
                "lane_index": lane_index,
            }
        )
    return lanes


def _load_config(repository: Path, config: str) -> dict[str, Any]:
    return {
        key: value
        for key, value in runpy.run_path(str(repository / config)).items()
        if not key.startswith("__")
    }


def install_ufldv2_common_compatibility() -> None:
    if "utils.common" in sys.modules:
        return
    import torch

    module = types.ModuleType("utils.common")

    def real_init_weights(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                real_init_weights(item)
        elif isinstance(value, torch.nn.Conv2d):
            torch.nn.init.kaiming_normal_(value.weight, nonlinearity="relu")
            if value.bias is not None:
                torch.nn.init.constant_(value.bias, 0)
        elif isinstance(value, torch.nn.Linear):
            value.weight.data.normal_(0.0, std=0.01)
        elif isinstance(value, torch.nn.BatchNorm2d):
            torch.nn.init.constant_(value.weight, 1)
            torch.nn.init.constant_(value.bias, 0)
        elif isinstance(value, torch.nn.Module):
            for item in value.children():
                real_init_weights(item)

    def initialize_weights(*models: Any) -> None:
        for model in models:
            real_init_weights(model)

    module.initialize_weights = initialize_weights
    sys.modules["utils.common"] = module


def _load_model(repository: Path, checkpoint: Path, config: Mapping[str, Any], device: str):
    import torch

    sys.path.insert(0, str(repository.resolve()))
    install_ufldv2_common_compatibility()
    try:
        if config["dataset"] == "CULane":
            from model.model_culane import parsingNet

            net = parsingNet(
                pretrained=False,
                backbone=config["backbone"],
                num_grid_row=config["num_cell_row"],
                num_cls_row=config["num_row"],
                num_grid_col=config["num_cell_col"],
                num_cls_col=config["num_col"],
                num_lane_on_row=config["num_lanes"],
                num_lane_on_col=config["num_lanes"],
                use_aux=False,
                input_height=config["train_height"],
                input_width=config["train_width"],
                fc_norm=config["fc_norm"],
            )
        else:
            from model.model_curvelanes import parsingNet

            net = parsingNet(
                pretrained=False,
                backbone=config["backbone"],
                num_grid_row=config["num_cell_row"],
                num_cls_row=config["num_row"],
                num_grid_col=config["num_cell_col"],
                num_cls_col=config["num_col"],
                num_lane_on_row=config["num_lanes"],
                num_lane_on_col=config["num_lanes"],
                use_aux=False,
                input_height=config["train_height"],
                input_width=config["train_width"],
            )
    finally:
        sys.path.pop(0)
    state = normalize_checkpoint_state(torch.load(checkpoint, map_location="cpu", weights_only=False))
    result = net.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"UFLDv2 checkpoint mismatch: missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    return net.to(device).eval()


def _image_tensor(path: Path, config: Mapping[str, Any]):
    import torch
    from PIL import Image

    resize_height = int(config["train_height"] / config["crop_ratio"])
    with Image.open(path) as image:
        image = image.convert("RGB").resize((config["train_width"], resize_height))
        image = image.crop((0, resize_height - config["train_height"], config["train_width"], resize_height))
        array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=tensor.dtype)[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), dtype=tensor.dtype)[:, None, None]
    return (tensor - mean) / std


def run_predictions(
    manifest: str | Path,
    *,
    data_root: str | Path,
    model: str,
    repository: str | Path,
    repository_revision: str,
    checkpoint: str | Path,
    output: str | Path,
    report: str | Path,
    batch_size: int,
    device: str,
) -> dict[str, Any]:
    import torch

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    spec = model_spec(model)
    manifest_path, root = Path(manifest), Path(data_root)
    repo, checkpoint_path = Path(repository), Path(checkpoint)
    output_path, report_path = Path(output), Path(report)
    rows = _read_manifest(manifest_path)
    verify_repository_revision(repo, repository_revision)
    provenance = checkpoint_provenance(checkpoint_path, model_id=model, repository_revision=repository_revision)
    config = _load_config(repo, spec["config"])
    net = _load_model(repo, checkpoint_path, config, device)
    row_anchor = np.linspace(0.42 if spec["dataset"] == "CULane" else 0.4, 1, config["num_row"])
    col_anchor = np.linspace(0, 1, config["num_col"])
    predictions = []
    for batch in _batches(rows, batch_size):
        inputs = torch.stack([_image_tensor(_safe_image_path(root, row), config) for row in batch]).to(
            device, non_blocking=True
        )
        with torch.inference_mode():
            outputs = net(inputs)
        output_arrays = {key: value.detach().cpu().numpy() for key, value in outputs.items() if key in {
            "loc_row", "loc_col", "exist_row", "exist_col"
        }}
        for index, row in enumerate(batch):
            prediction = {key: value[index] for key, value in output_arrays.items()}
            predictions.append(
                {
                    "image_id": row["image_id"],
                    "width": row["width"],
                    "height": row["height"],
                    "lanes": decode_ufldv2_prediction(
                        prediction,
                        row_anchor=row_anchor,
                        col_anchor=col_anchor,
                        width=row["width"],
                        height=row["height"],
                        dataset=spec["dataset"],
                    ),
                    "model": provenance,
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n" for value in predictions),
        encoding="utf-8",
    )
    lane_counts = [len(value["lanes"]) for value in predictions]
    result = {
        "release_class": "machine-reviewed/provisional",
        "human_verified": False,
        "model": provenance,
        "dataset": spec["dataset"],
        "manifest": str(manifest_path.resolve()),
        "images": len(predictions),
        "images_with_lanes": sum(bool(value) for value in lane_counts),
        "lanes": sum(lane_counts),
        "mean_lanes_per_image": sum(lane_counts) / len(lane_counts),
        "output": str(output_path.resolve()),
        "device": device,
        "batch_size": batch_size,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(UFLDV2_MODEL_SPECS), required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--repository-revision", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    result = run_predictions(
        args.manifest,
        data_root=args.data_root,
        model=args.model,
        repository=args.repository,
        repository_revision=args.repository_revision,
        checkpoint=args.checkpoint,
        output=args.output,
        report=args.report,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
