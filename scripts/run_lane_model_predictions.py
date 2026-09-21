"""Run pinned CLRNet or UFLD checkpoints and write generic lane prediction JSONL."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import types
from typing import Any, Iterable, Sequence

import numpy as np


CULANE_ROW_ANCHORS = (121, 131, 141, 150, 160, 170, 180, 189, 199, 209, 219, 228, 238, 248, 258, 267, 277, 287)

MODEL_RUNTIME_SPECS = {
    "clrnet-r18": {"family": "clrnet", "config": "configs/clrnet/clr_resnet18_culane.py"},
    "clrnet-dla34-culane": {"family": "clrnet", "config": "configs/clrnet/clr_dla34_culane.py"},
    "ufld-r18": {"family": "ufld-v1"},
    "laneatt-r18": {"family": "laneatt", "backbone": "resnet18"},
    "laneatt-r34-culane": {"family": "laneatt", "backbone": "resnet34"},
}

DEFAULT_CONFIDENCE_THRESHOLDS = {
    "clrnet-r18": 0.4,
    "clrnet-dla34-culane": 0.4,
    "laneatt-r18": 0.5,
    "laneatt-r34-culane": 0.5,
}


def model_runtime_spec(model_id: str) -> dict[str, str]:
    try:
        return dict(MODEL_RUNTIME_SPECS[model_id])
    except KeyError as error:
        raise ValueError(f"unsupported model: {model_id}") from error


def confidence_threshold_for(model_id: str, override: float | None) -> float | None:
    if override is not None and not 0.0 <= override <= 1.0:
        raise ValueError("confidence threshold must be between 0 and 1")
    return override if override is not None else DEFAULT_CONFIDENCE_THRESHOLDS.get(model_id)


def normalize_clrnet_confidence(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponent = math.exp(logit)
    return exponent / (1.0 + exponent)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_provenance(checkpoint: str | Path, *, model_id: str, repository_revision: str) -> dict[str, Any]:
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not model_id.strip() or not repository_revision.strip():
        raise ValueError("model_id and repository_revision are required")
    return {
        "model_id": model_id,
        "repository_revision": repository_revision,
        "checkpoint": str(path.resolve()),
        "checkpoint_sha256": _sha256(path),
    }


def verify_repository_revision(repository: str | Path, expected_revision: str) -> str:
    repo = Path(repository)
    try:
        actual = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            encoding="utf-8",
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"repository is not a readable Git checkout: {repo}") from error
    if actual != expected_revision:
        raise ValueError(f"repository revision mismatch: expected {expected_revision}, got {actual}")
    worktree_dirty = subprocess.run(
        ["git", "-C", str(repo), "diff", "--ignore-space-at-eol", "--quiet"],
        check=False,
    ).returncode
    index_dirty = subprocess.run(
        ["git", "-C", str(repo), "diff", "--cached", "--quiet"],
        check=False,
    ).returncode
    if worktree_dirty or index_dirty:
        raise ValueError(f"repository checkout is dirty: {repo}")
    return actual


def decode_ufld(logits: np.ndarray, *, width: int, height: int, griding_num: int = 200) -> list[dict[str, Any]]:
    if logits.shape != (griding_num + 1, len(CULANE_ROW_ANCHORS), 4):
        raise ValueError(f"unexpected UFLD output shape: {logits.shape}")
    values = logits[:, ::-1, :].astype(np.float64, copy=False)
    shifted = values[:-1] - values[:-1].max(axis=0, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    indices = np.arange(1, griding_num + 1, dtype=np.float64).reshape(-1, 1, 1)
    locations = np.sum(probabilities * indices, axis=0)
    classes = np.argmax(values, axis=0)
    locations[classes == griding_num] = 0
    confidence_grid = probabilities.max(axis=0)
    column_width = (800 - 1) / (griding_num - 1)

    lanes: list[dict[str, Any]] = []
    for lane_index in range(locations.shape[1]):
        valid = locations[:, lane_index] > 0
        if int(valid.sum()) <= 2:
            continue
        points: list[list[float]] = []
        confidences: list[float] = []
        for row_index in np.flatnonzero(valid):
            x = locations[row_index, lane_index] * column_width * width / 800 - 1
            y = height * (CULANE_ROW_ANCHORS[len(CULANE_ROW_ANCHORS) - 1 - row_index] / 288) - 1
            points.append([round(float(min(max(x, 0), width - 1)), 3), round(float(min(max(y, 0), height - 1)), 3)])
            confidences.append(float(confidence_grid[row_index, lane_index]))
        points.sort(key=lambda point: point[1], reverse=True)
        lanes.append({"points_px": points, "confidence": round(float(np.mean(confidences)), 6)})
    return lanes


def pure_lane_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    *,
    overlap: float,
    top_k: int,
) -> tuple[np.ndarray, int, np.ndarray]:
    if boxes.ndim != 2 or boxes.shape[1] != 77 or scores.shape != (boxes.shape[0],):
        raise ValueError("CLRNet NMS expects boxes shaped [N,77] and scores shaped [N]")
    order = np.argsort(-scores, kind="stable")
    suppressed = np.zeros(len(order), dtype=bool)
    keep: list[int] = []
    parents = np.zeros(len(order), dtype=np.int64)
    for order_position, source_index in enumerate(order):
        if suppressed[order_position]:
            continue
        keep.append(int(source_index))
        parent = len(keep)
        parents[source_index] = parent
        if len(keep) == top_k:
            break
        current = boxes[source_index]
        start_current = int(current[2] * 71 + 0.5)
        end_current = min(int(start_current + current[4] - 1 + 0.5 - int((current[4] - 1) < 0)), 71)
        for candidate_position in range(order_position + 1, len(order)):
            if suppressed[candidate_position]:
                continue
            candidate_index = int(order[candidate_position])
            candidate = boxes[candidate_index]
            start_candidate = int(candidate[2] * 71 + 0.5)
            end_candidate = min(
                int(start_candidate + candidate[4] - 1 + 0.5 - int((candidate[4] - 1) < 0)),
                71,
            )
            start = max(start_current, start_candidate)
            end = min(end_current, end_candidate)
            if end < start:
                continue
            distance = np.abs(current[5 + start : 5 + end + 1] - candidate[5 + start : 5 + end + 1]).sum()
            if distance < overlap * (end - start + 1):
                suppressed[candidate_position] = True
                parents[candidate_index] = parent
    padded = np.zeros(len(order), dtype=np.int64)
    padded[: len(keep)] = keep
    return padded, len(keep), parents


class _ConfigNode(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def haskey(self, name: str) -> bool:
        return name in self


def _config_node(value: Any) -> Any:
    if isinstance(value, dict):
        return _ConfigNode({key: _config_node(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_config_node(item) for item in value]
    return value


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError("manifest is empty")
    ids = [row.get("image_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("manifest image_id values must be non-empty and unique")
    if any(row.get("screening_status") != "machine_approved" for row in rows):
        raise ValueError("model inference requires a machine-approved provisional manifest")
    return rows


def _batches(values: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def _safe_image_path(data_root: Path, row: dict[str, Any]) -> Path:
    path = (data_root / row["image_path"]).resolve()
    path.relative_to(data_root.resolve())
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_ufld(repo: Path, checkpoint: Path, device: str):
    import torch

    sys.path.insert(0, str(repo.resolve()))
    try:
        from model.model import parsingNet

        net = parsingNet(pretrained=False, backbone="18", cls_dim=(201, 18, 4), use_aux=False)
    finally:
        sys.path.pop(0)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {key[7:] if key.startswith("module.") else key: value for key, value in payload["model"].items()}
    result = net.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"UFLD checkpoint mismatch: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    return net.to(device).eval()


def _run_ufld(rows: list[dict[str, Any]], data_root: Path, repo: Path, checkpoint: Path, batch_size: int, device: str):
    import torch
    from PIL import Image
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    net = _load_ufld(repo, checkpoint, device)
    transform = Compose([Resize((288, 800)), ToTensor(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    for batch in _batches(rows, batch_size):
        tensors = []
        for row in batch:
            with Image.open(_safe_image_path(data_root, row)) as image:
                tensors.append(transform(image.convert("RGB")))
        inputs = torch.stack(tensors).to(device, non_blocking=True)
        with torch.inference_mode():
            outputs = net(inputs).detach().cpu().numpy()
        for row, output in zip(batch, outputs, strict=True):
            yield {
                "image_id": row["image_id"],
                "width": row["width"],
                "height": row["height"],
                "lanes": decode_ufld(output, width=row["width"], height=row["height"]),
            }


def _install_clrnet_compatibility() -> None:
    import torch

    fake = types.ModuleType("clrnet.ops.nms_impl")

    def nms_forward(boxes, scores, overlap, top_k):
        keep, count, parents = pure_lane_nms(
            boxes.detach().cpu().numpy(),
            scores.detach().cpu().numpy(),
            overlap=float(overlap),
            top_k=int(top_k),
        )
        return (
            torch.as_tensor(keep, device=boxes.device, dtype=torch.long),
            torch.as_tensor(count, device=boxes.device, dtype=torch.long),
            torch.as_tensor(parents, device=boxes.device, dtype=torch.long),
        )

    fake.nms_forward = nms_forward
    sys.modules["clrnet.ops.nms_impl"] = fake
    import mmcv

    if not hasattr(mmcv, "jit"):
        mmcv.jit = lambda *args, **kwargs: (lambda function: function)
    runner = ensure_mmcv_runner()
    sys.modules["mmcv.runner"] = runner


def ensure_mmcv_runner(import_module=importlib.import_module):
    try:
        runner = import_module("mmcv.runner")
    except ImportError:
        runner = types.ModuleType("mmcv.runner")
    if not hasattr(runner, "auto_fp16"):
        runner.auto_fp16 = lambda *args, **kwargs: (lambda function: function)
    return runner


def _install_laneatt_compatibility() -> None:
    import torch

    fake = types.ModuleType("nms")

    def nms(boxes, scores, overlap, top_k):
        keep, count, parents = pure_lane_nms(
            boxes.detach().cpu().numpy(),
            scores.detach().cpu().numpy(),
            overlap=float(overlap),
            top_k=int(top_k),
        )
        return (
            torch.as_tensor(keep, device=boxes.device, dtype=torch.long),
            torch.as_tensor(count, device=boxes.device, dtype=torch.long),
            torch.as_tensor(parents, device=boxes.device, dtype=torch.long),
        )

    fake.nms = nms
    sys.modules["nms"] = fake


def validate_clrnet_checkpoint_result(result: Any) -> None:
    regenerated = {
        "heads.sample_x_indexs",
        "heads.prior_feat_ys",
        "heads.prior_ys",
        "heads.criterion.weight",
    }
    missing = set(result.missing_keys) - regenerated
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"CLRNet checkpoint mismatch: missing={sorted(missing)}, unexpected={result.unexpected_keys}"
        )


def _load_clrnet(repo: Path, checkpoint: Path, device: str, *, config: str):
    import torch

    if not hasattr(np, "bool"):
        np.bool = np.bool_
    sys.path.insert(0, str(repo.resolve()))
    _install_clrnet_compatibility()
    config_values = {
        key: value
        for key, value in runpy.run_path(str(repo / config)).items()
        if not key.startswith("__")
    }
    cfg = _config_node(config_values)
    cfg.backbone.pretrained = False
    try:
        import clrnet.models  # noqa: F401
        from clrnet.models.registry import build_net

        net = build_net(cfg)
    finally:
        sys.path.pop(0)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {key[7:] if key.startswith("module.") else key: value for key, value in payload["net"].items()}
    result = net.load_state_dict(state, strict=False)
    validate_clrnet_checkpoint_result(result)
    return net.to(device).eval(), cfg


def prepare_clrnet_image(image: np.ndarray, cfg: Any):
    import cv2
    import torch

    crop_start = round(cfg.cut_height * image.shape[0] / cfg.ori_img_h)
    cropped = image[crop_start:, :, :]
    resized = cv2.resize(cropped, (cfg.img_w, cfg.img_h), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1)


def _run_clrnet(
    rows: list[dict[str, Any]],
    data_root: Path,
    repo: Path,
    checkpoint: Path,
    batch_size: int,
    device: str,
    *,
    config: str,
    confidence_threshold: float,
):
    import cv2
    import torch

    net, cfg = _load_clrnet(repo, checkpoint, device, config=config)
    cfg.test_parameters.conf_threshold = confidence_threshold
    for batch in _batches(rows, batch_size):
        tensors = []
        for row in batch:
            image = cv2.imread(str(_safe_image_path(data_root, row)))
            if image is None:
                raise ValueError(f"cannot decode image: {row['image_path']}")
            tensors.append(prepare_clrnet_image(image, cfg))
        inputs = torch.stack(tensors).to(device, non_blocking=True)
        with torch.inference_mode():
            outputs = net(inputs)
            decoded = net.heads.get_lanes(outputs)
        for row, lanes in zip(batch, decoded, strict=True):
            values = []
            for lane in lanes:
                normalized = lane.to_array(cfg)
                points = [
                    [
                        round(float(min(max(x * row["width"] / cfg.ori_img_w, 0), row["width"] - 1)), 3),
                        round(float(min(max(y * row["height"] / cfg.ori_img_h, 0), row["height"] - 1)), 3),
                    ]
                    for x, y in normalized
                ]
                points.sort(key=lambda point: point[1], reverse=True)
                if len(points) >= 2:
                    confidence = lane.metadata.get("conf", 0.0)
                    if hasattr(confidence, "item"):
                        confidence = confidence.item()
                    values.append(
                        {
                            "points_px": points,
                            "confidence": round(normalize_clrnet_confidence(float(confidence)), 6),
                        }
                    )
            yield {
                "image_id": row["image_id"],
                "width": row["width"],
                "height": row["height"],
                "lanes": values,
            }


def _load_laneatt(repo: Path, checkpoint: Path, device: str, *, backbone: str):
    import torch

    if not hasattr(np, "bool"):
        np.bool = np.bool_
    sys.path.insert(0, str(repo.resolve()))
    _install_laneatt_compatibility()
    try:
        from lib.models.laneatt import LaneATT

        net = LaneATT(
            backbone=backbone,
            pretrained_backbone=False,
            S=72,
            img_w=640,
            img_h=360,
            anchors_freq_path=str(repo / "data" / "culane_anchors_freq.pt"),
            topk_anchors=1000,
        )
    finally:
        sys.path.pop(0)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    result = net.load_state_dict(payload["model"], strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"LaneATT checkpoint mismatch: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    return net.to(device).eval()


def _run_laneatt(
    rows: list[dict[str, Any]],
    data_root: Path,
    repo: Path,
    checkpoint: Path,
    batch_size: int,
    device: str,
    *,
    backbone: str,
    confidence_threshold: float,
):
    import torch
    from PIL import Image
    from torchvision.transforms import Compose, Resize, ToTensor

    net = _load_laneatt(repo, checkpoint, device, backbone=backbone)
    transform = Compose([Resize((360, 640)), ToTensor()])
    for batch in _batches(rows, batch_size):
        tensors = []
        for row in batch:
            with Image.open(_safe_image_path(data_root, row)) as image:
                tensors.append(transform(image.convert("RGB")))
        inputs = torch.stack(tensors).to(device, non_blocking=True)
        with torch.inference_mode():
            proposals = net(inputs, conf_threshold=confidence_threshold, nms_thres=50.0, nms_topk=4)
            decoded = net.decode(proposals, as_lanes=True)
        for row, lanes in zip(batch, decoded, strict=True):
            values = []
            for lane in lanes:
                points = [
                    [
                        round(float(min(max(x * row["width"], 0), row["width"] - 1)), 3),
                        round(float(min(max(y * row["height"], 0), row["height"] - 1)), 3),
                    ]
                    for x, y in lane.points
                ]
                points.sort(key=lambda point: point[1], reverse=True)
                if len(points) >= 2:
                    confidence = lane.metadata.get("conf", 0.0)
                    if hasattr(confidence, "item"):
                        confidence = confidence.item()
                    values.append({"points_px": points, "confidence": round(float(confidence), 6)})
            yield {
                "image_id": row["image_id"],
                "width": row["width"],
                "height": row["height"],
                "lanes": values,
            }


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
    confidence_threshold: float | None = None,
) -> dict[str, Any]:
    manifest_path, root = Path(manifest), Path(data_root)
    repo, checkpoint_path = Path(repository), Path(checkpoint)
    output_path, report_path = Path(output), Path(report)
    spec = model_runtime_spec(model)
    resolved_threshold = confidence_threshold_for(model, confidence_threshold)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rows = _read_manifest(manifest_path)
    verify_repository_revision(repo, repository_revision)
    provenance = checkpoint_provenance(checkpoint_path, model_id=model, repository_revision=repository_revision)
    if spec["family"] == "clrnet":
        predictions = list(
            _run_clrnet(
                rows,
                root,
                repo,
                checkpoint_path,
                batch_size,
                device,
                config=spec["config"],
                confidence_threshold=float(resolved_threshold),
            )
        )
    elif spec["family"] == "laneatt":
        predictions = list(
            _run_laneatt(
                rows,
                root,
                repo,
                checkpoint_path,
                batch_size,
                device,
                backbone=spec["backbone"],
                confidence_threshold=float(resolved_threshold),
            )
        )
    else:
        predictions = list(_run_ufld(rows, root, repo, checkpoint_path, batch_size, device))
    for prediction in predictions:
        prediction["model"] = provenance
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
        "manifest": str(manifest_path.resolve()),
        "images": len(predictions),
        "images_with_lanes": sum(bool(value) for value in lane_counts),
        "lanes": sum(lane_counts),
        "mean_lanes_per_image": sum(lane_counts) / len(lane_counts),
        "output": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "device": device,
        "batch_size": batch_size,
        "confidence_threshold": resolved_threshold,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(MODEL_RUNTIME_SPECS), required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--repository-revision", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confidence-threshold", type=float)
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
        confidence_threshold=args.confidence_threshold,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
