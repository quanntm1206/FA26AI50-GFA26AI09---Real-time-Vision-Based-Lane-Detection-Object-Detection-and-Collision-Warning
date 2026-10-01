"""Validation freeze and final CULane evaluation for Quân lane baselines."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterator, Mapping, Sequence

from .culane import CULANE_OFFICIAL_TEST_SPLITS, parse_culane_evaluator_output
from .laneatt_finalize import (
    aggregate_culane_results,
    build_culane_evaluator_command,
    validate_official_scenario_result,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_image_records(path: str | Path) -> list[str]:
    """Return only image paths from an official CULane list."""

    records = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#"):
            records.append(stripped.split()[0])
    if not records:
        raise ValueError(f"CULane split contains no image records: {path}")
    return records


def write_image_only_split(source: str | Path, output: str | Path) -> int:
    records = split_image_records(source)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(records) + "\n", encoding="utf-8")
    return len(records)


def checkpoint_epoch(path: str | Path, model: str) -> int:
    stem = Path(path).stem
    if model == "clrnet":
        if not stem.isdigit():
            raise ValueError(f"Cannot infer {model} checkpoint epoch from {path}")
        return int(stem) + 1
    prefix = "ep" if model == "ufld" else "model_"
    if not stem.startswith(prefix):
        raise ValueError(f"Cannot infer {model} checkpoint epoch from {path}")
    return int(stem.removeprefix(prefix))


def laneatt_native_image_size(config: Mapping[str, Any]) -> list[int]:
    parameters = config["model"]["parameters"]
    return [int(parameters["img_h"]), int(parameters["img_w"])]


def checkpoint_selection_payload(
    *,
    model: str,
    run_id: str,
    seed: int,
    checkpoint: Path,
    config: Path,
    split_list: Path,
    evaluator: Path,
    prediction_files: int,
    expected_predictions: int,
    validation_metrics: Mapping[str, Any],
    command: Sequence[str],
    code_revision: str | None,
) -> dict[str, Any]:
    if prediction_files != expected_predictions:
        raise RuntimeError(
            f"validation prediction coverage mismatch: {prediction_files}/{expected_predictions}"
        )
    return {
        "schema_version": "quan-checkpoint-freeze-v1",
        "status": "FROZEN",
        "model": model,
        "run_id": run_id,
        "seed": seed,
        "selection_split": "validation",
        "test_used_for_selection": False,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_epoch": checkpoint_epoch(checkpoint, model),
        "config": str(config.resolve()),
        "config_sha256": sha256_file(config),
        "validation": {
            "expected_predictions": expected_predictions,
            "prediction_files": prediction_files,
            "split_manifest": str(split_list.resolve()),
            "split_manifest_sha256": sha256_file(split_list),
            "official_culane": dict(validation_metrics),
        },
        "evaluator": {
            "path": str(evaluator.resolve()),
            "sha256": sha256_file(evaluator),
        },
        "command": list(command),
        "code_revision": code_revision,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _json_read(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _git_revision(project_root: Path) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    value = completed.stdout.strip()
    return value or None


@contextmanager
def _repo_imports(repo: Path) -> Iterator[None]:
    previous_cwd = Path.cwd()
    added = [str(repo / "lib" / "nms" / "src"), str(repo)]
    inserted: list[str] = []
    try:
        os.chdir(repo)
        for entry in reversed(added):
            if entry not in sys.path:
                sys.path.insert(0, entry)
                inserted.append(entry)
        yield
    finally:
        os.chdir(previous_cwd)
        for entry in inserted:
            if entry in sys.path:
                sys.path.remove(entry)


def _load_state_dict(checkpoint: Path) -> Mapping[str, Any]:
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, Mapping) and "model" in payload else payload
    if not isinstance(state, Mapping):
        raise ValueError(f"Checkpoint does not contain a model state dict: {checkpoint}")
    return {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}


def _infer_ufld(
    *,
    repo: Path,
    culane_root: Path,
    split_list: Path,
    checkpoint: Path,
    prediction_root: Path,
    batch_size: int,
    workers: int,
) -> int:
    import torch
    import torchvision.transforms as transforms

    with _repo_imports(repo):
        from data.dataset import LaneTestDataset
        from evaluation.eval_wrapper import generate_lines
        from model.model import parsingNet

        image_transform = transforms.Compose(
            [
                transforms.Resize((288, 800)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
        dataset = LaneTestDataset(str(culane_root), str(split_list), img_transform=image_transform)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
        )
        model = parsingNet(
            pretrained=False,
            backbone="18",
            cls_dim=(201, 18, 4),
            use_aux=False,
        )
        model.load_state_dict(_load_state_dict(checkpoint), strict=False)
        model = model.cuda().eval()
        prediction_root.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for images, names in loader:
                images = images.cuda(non_blocking=True)
                output = model(images)
                generate_lines(
                    output,
                    images[0, 0].shape,
                    names,
                    str(prediction_root),
                    200,
                    localization_type="rel",
                    flip_updown=True,
                )
    return sum(1 for _ in prediction_root.rglob("*.lines.txt"))


def _infer_laneatt(
    *,
    repo: Path,
    culane_root: Path,
    split: str,
    checkpoint: Path,
    config: Path,
    prediction_root: Path,
    batch_size: int,
    workers: int,
) -> int:
    import torch

    cache_root = prediction_root.parent / "upstream_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    with _repo_imports(repo):
        from lib.config import Config

        laneatt_config = Config(str(config))
        parameters = laneatt_config.config["datasets"][split]["parameters"]
        parameters["root"] = str(culane_root)
        parameters["split"] = split
        # The bundled val stanza uses 288x512, but LaneATT anchor indices are
        # constructed for the model-native 360x640 feature map.
        parameters["img_size"] = laneatt_native_image_size(laneatt_config.config)
        model = laneatt_config.get_model(pretrained_backbone=False)
        model.load_state_dict(_load_state_dict(checkpoint), strict=True)
        model = model.cuda().eval()
        test_parameters = laneatt_config.get_test_parameters()

        previous_cwd = Path.cwd()
        try:
            os.chdir(cache_root)
            dataset = laneatt_config.get_dataset(split)
        finally:
            os.chdir(previous_cwd)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
        )
        prediction_root.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for images, _, indices in loader:
                output = model(images.cuda(non_blocking=True), **test_parameters)
                decoded = model.decode(output, as_lanes=True)
                for prediction, raw_index in zip(decoded, indices.tolist()):
                    annotation = dataset.dataset.annotations[int(raw_index)]["old_anno"]
                    relative = str(annotation["org_path"]).lstrip("/\\")
                    output_path = prediction_root / Path(relative).with_suffix(".lines.txt")
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_text(dataset.dataset.get_prediction_string(prediction), encoding="utf-8")
    return sum(1 for _ in prediction_root.rglob("*.lines.txt"))


def _infer_clrnet(
    *,
    repo: Path,
    culane_root: Path,
    split: str,
    checkpoint: Path,
    config: Path,
    prediction_root: Path,
    batch_size: int,
    workers: int,
) -> int:
    import torch

    with _repo_imports(repo):
        from clrnet.datasets import build_dataloader
        from clrnet.models.registry import build_net
        from clrnet.utils.config import Config

        cfg = Config.fromfile(str(config))
        cfg.backbone.pretrained = False
        cfg.seed = 17
        cfg.gpus = 1
        cfg.batch_size = batch_size
        cfg.workers = workers
        for dataset_cfg in (cfg.dataset.train, cfg.dataset.val, cfg.dataset.test):
            dataset_cfg.data_root = str(culane_root)
        split_cfg = cfg.dataset.val if split == "val" else cfg.dataset.test
        split_cfg.split = split

        loader = build_dataloader(split_cfg, cfg, is_train=False)
        model = build_net(cfg)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping) or "net" not in payload:
            raise ValueError(f"CLRNet checkpoint does not contain a 'net' state dict: {checkpoint}")
        state = {
            key[7:] if key.startswith("module.") else key: value
            for key, value in payload["net"].items()
        }
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "CLRNet checkpoint mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        model = model.cuda().eval()

        predictions = []
        with torch.inference_mode():
            for batch in loader:
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.cuda(non_blocking=True)
                output = model(batch)
                predictions.extend(model.heads.get_lanes(output))

        dataset = loader.dataset
        if len(predictions) != len(dataset.data_infos):
            raise RuntimeError(
                f"CLRNet inference coverage mismatch: {len(predictions)}/{len(dataset.data_infos)}"
            )
        prediction_root.mkdir(parents=True, exist_ok=True)
        for prediction, info in zip(predictions, dataset.data_infos):
            output_path = prediction_root / Path(info["img_name"]).with_suffix(".lines.txt")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(dataset.get_prediction_string(prediction), encoding="utf-8")
    return sum(1 for _ in prediction_root.rglob("*.lines.txt"))


def infer_split(
    *,
    model: str,
    project_root: Path,
    culane_root: Path,
    split: str,
    split_list: Path,
    checkpoint: Path,
    config: Path,
    prediction_root: Path,
    batch_size: int = 8,
    workers: int = 4,
) -> int:
    if os.name != "posix":
        raise RuntimeError("UFLD/LaneATT inference must run in WSL2/Linux")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for lane inference") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is intentionally disabled")
    repo = project_root / "external" / "lane" / model
    if model == "ufld":
        return _infer_ufld(
            repo=repo,
            culane_root=culane_root,
            split_list=split_list,
            checkpoint=checkpoint,
            prediction_root=prediction_root,
            batch_size=batch_size,
            workers=workers,
        )
    if model == "laneatt":
        return _infer_laneatt(
            repo=repo,
            culane_root=culane_root,
            split=split,
            checkpoint=checkpoint,
            config=config,
            prediction_root=prediction_root,
            batch_size=batch_size,
            workers=workers,
        )
    if model == "clrnet":
        return _infer_clrnet(
            repo=repo,
            culane_root=culane_root,
            split=split,
            checkpoint=checkpoint,
            config=config,
            prediction_root=prediction_root,
            batch_size=batch_size,
            workers=workers,
        )
    raise ValueError(f"Unsupported model: {model}")


def _run_official_split(
    *,
    evaluator: Path,
    culane_root: Path,
    prediction_root: Path,
    split_list: Path,
    output_file: Path,
    scenario_name: str = "validation",
) -> tuple[dict[str, Any], list[str]]:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    command = build_culane_evaluator_command(
        executable=evaluator,
        culane_root=culane_root,
        predictions=prediction_root,
        split_file=split_list,
        output_file=output_file,
    )
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    if not output_file.is_file():
        raise RuntimeError(
            f"Official evaluator did not create {output_file}\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    result = parse_culane_evaluator_output(output_file.read_text(encoding="utf-8"))
    validate_official_scenario_result(scenario_name, result)
    return result.to_dict(), command


def freeze_checkpoint(
    *,
    model: str,
    project_root: str | Path,
    data_root: str | Path,
    artifact_root: str | Path,
    run_id: str,
    checkpoint: str | Path,
    config: str | Path,
    seed: int = 17,
    batch_size: int = 8,
    workers: int = 4,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    project = Path(project_root).resolve()
    culane_root = Path(data_root).resolve() / "canonical" / "CULane"
    root = Path(artifact_root).resolve() / "experiments" / run_id
    checkpoint_path = Path(checkpoint).resolve()
    config_path = Path(config).resolve()
    evaluator = project / "external" / "lane" / "ufld" / "evaluation" / "culane" / "evaluate"
    selection_path = root / "validation" / "checkpoint_selection.json"
    existing = _json_read(selection_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    if existing:
        if existing.get("checkpoint_sha256") != checkpoint_sha:
            raise RuntimeError("A different checkpoint is already validation-frozen for this run")
        return existing

    split_list = culane_root / "list" / "val.txt"
    run_key = f"{checkpoint_path.stem}-{checkpoint_sha[:12]}"
    validation_root = root / "validation" / run_key
    evaluator_list = validation_root / "val_images.txt"
    expected = write_image_only_split(split_list, evaluator_list)
    prediction_root = validation_root / "predictions"
    actual = infer_split(
        model=model,
        project_root=project,
        culane_root=culane_root,
        split="val",
        split_list=evaluator_list,
        checkpoint=checkpoint_path,
        config=config_path,
        prediction_root=prediction_root,
        batch_size=batch_size,
        workers=workers,
    )
    metrics, evaluator_command = _run_official_split(
        evaluator=evaluator,
        culane_root=culane_root,
        prediction_root=prediction_root,
        split_list=evaluator_list,
        output_file=validation_root / "official" / "validation.txt",
    )
    payload = checkpoint_selection_payload(
        model=model,
        run_id=run_id,
        seed=seed,
        checkpoint=checkpoint_path,
        config=config_path,
        split_list=split_list,
        evaluator=evaluator,
        prediction_files=actual,
        expected_predictions=expected,
        validation_metrics=metrics,
        command=command or evaluator_command,
        code_revision=_git_revision(project),
    )
    payload["validation"].update(
        {
            "image_only_manifest": str(evaluator_list),
            "image_only_manifest_sha256": sha256_file(evaluator_list),
            "predictions": str(prediction_root),
            "raw_evaluator_output": str(validation_root / "official" / "validation.txt"),
            "evaluator_command": evaluator_command,
        }
    )
    _json_write(selection_path, payload)
    return payload


def finalize_test(
    *,
    model: str,
    project_root: str | Path,
    data_root: str | Path,
    artifact_root: str | Path,
    run_id: str,
    checkpoint: str | Path,
    config: str | Path,
    batch_size: int = 8,
    workers: int = 4,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    project = Path(project_root).resolve()
    culane_root = Path(data_root).resolve() / "canonical" / "CULane"
    root = Path(artifact_root).resolve() / "experiments" / run_id
    checkpoint_path = Path(checkpoint).resolve()
    config_path = Path(config).resolve()
    checkpoint_sha = sha256_file(checkpoint_path)
    selection_path = root / "validation" / "checkpoint_selection.json"
    selection = _json_read(selection_path)
    if not selection or selection.get("status") != "FROZEN":
        raise RuntimeError("Run validation and freeze the checkpoint before final test")
    if selection.get("checkpoint_sha256") != checkpoint_sha:
        raise RuntimeError("Final test checkpoint does not match the validation-frozen checkpoint")
    if selection.get("test_used_for_selection") is not False:
        raise RuntimeError("Invalid freeze record: test was used for checkpoint selection")

    report_path = root / "finalization" / "test_evaluation_report.json"
    existing = _json_read(report_path)
    if existing:
        if existing.get("checkpoint_sha256") != checkpoint_sha:
            raise RuntimeError("A different checkpoint already has a final-test report for this run")
        return existing

    test_list = culane_root / "list" / "test.txt"
    run_key = f"{checkpoint_path.stem}-{checkpoint_sha[:12]}"
    test_root = root / "finalization" / "test" / run_key
    evaluator_list = test_root / "test_images.txt"
    expected = write_image_only_split(test_list, evaluator_list)
    prediction_root = test_root / "predictions"
    actual = infer_split(
        model=model,
        project_root=project,
        culane_root=culane_root,
        split="test",
        split_list=evaluator_list,
        checkpoint=checkpoint_path,
        config=config_path,
        prediction_root=prediction_root,
        batch_size=batch_size,
        workers=workers,
    )
    if actual != expected or expected != 34_680:
        raise RuntimeError(f"Final test coverage must be 34680/34680, got {actual}/{expected}")

    evaluator = project / "external" / "lane" / "ufld" / "evaluation" / "culane" / "evaluate"
    scenarios = {}
    commands = {}
    raw_outputs = {}
    for name, relative_split in CULANE_OFFICIAL_TEST_SPLITS.items():
        metrics, evaluator_command = _run_official_split(
            evaluator=evaluator,
            culane_root=culane_root,
            prediction_root=prediction_root,
            split_list=culane_root / relative_split,
            output_file=test_root / "official" / f"{name}.txt",
            scenario_name=name,
        )
        scenarios[name] = metrics
        commands[name] = evaluator_command
        raw_outputs[name] = str(test_root / "official" / f"{name}.txt")
    parsed = {
        name: parse_culane_evaluator_output(Path(raw_outputs[name]).read_text(encoding="utf-8"))
        for name in scenarios
    }
    aggregate = aggregate_culane_results(parsed).to_dict()
    payload = {
        "schema_version": "quan-final-test-v1",
        "status": "FINAL_TEST_COMPLETE",
        "model": model,
        "run_id": run_id,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "selection_record": str(selection_path),
        "selection_record_sha256": sha256_file(selection_path),
        "expected_predictions": expected,
        "prediction_files": actual,
        "predictions": str(prediction_root),
        "dataset": {
            "name": "CULane",
            "split": "test",
            "test_records": expected,
            "test_list": str(test_list),
            "test_list_sha256": sha256_file(test_list),
        },
        "evaluator": {
            "path": str(evaluator),
            "sha256": sha256_file(evaluator),
            "raw_outputs": raw_outputs,
        },
        "official_culane": {
            "protocol": {
                "lane_width_px": 30,
                "iou_threshold": 0.5,
                "image_width": 1640,
                "image_height": 590,
            },
            "aggregate": aggregate,
            "scenarios": scenarios,
            "commands": commands,
        },
        "command": list(command or sys.argv),
        "git_revision": _git_revision(project),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _json_write(report_path, payload)
    return payload


__all__ = [
    "checkpoint_epoch",
    "checkpoint_selection_payload",
    "finalize_test",
    "freeze_checkpoint",
    "infer_split",
    "laneatt_native_image_size",
    "sha256_file",
    "split_image_records",
    "write_image_only_split",
]
