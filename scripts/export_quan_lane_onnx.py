from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import sys
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


MODEL_IDS = {
    "clrnet": "clrnet-r18",
    "laneatt": "laneatt-r18",
    "ufld": "ufld-r18",
}


def export_device_for_model(model: str) -> str:
    if model not in MODEL_IDS:
        raise ValueError(f"unsupported model: {model}")
    return "cpu"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a frozen Quân lane candidate to ONNX and create parity fixtures.",
    )
    parser.add_argument("--model", choices=sorted(MODEL_IDS), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--comparison-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--fixtures", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    return parser


def linux_path(value: str | Path, *, platform_name: str | None = None) -> Path:
    text = str(value)
    platform_name = os.name if platform_name is None else platform_name
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if platform_name == "posix" and match:
        drive, rest = match.groups()
        return Path(f"/mnt/{drive.lower()}/{rest.replace(chr(92), '/')}")
    return Path(text)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def select_export_candidate(comparison_path: Path | str, model: str) -> dict[str, Any]:
    comparison = _read_json(Path(comparison_path))
    if comparison.get("selection_split") != "validation" or comparison.get("test_used_for_selection") is not False:
        raise ValueError("lane export selection is validation-only")
    model_id = MODEL_IDS[model]
    source_key = "seed17_screening" if model == "ufld" else "confirmation_runs"
    rows = comparison.get(source_key)
    if not isinstance(rows, list):
        raise ValueError(f"comparison field {source_key} must be an array")
    candidates = [
        row
        for row in rows
        if row.get("model_id") == model_id
        and row.get("split") == "validation"
        and row.get("selection_split") == "validation"
        and row.get("test_used_for_selection") is False
        and row.get("evidence_pass") is True
    ]
    if not candidates:
        raise ValueError(f"no frozen validation candidate found for {model_id}")
    return max(candidates, key=lambda row: (float(row["f1"]), -int(row.get("seed", 0))))


def parity_statistics(
    reference: Sequence[np.ndarray],
    candidate: Sequence[np.ndarray],
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    if len(reference) != len(candidate):
        return {
            "allclose": False,
            "output_count_match": False,
            "shape_match": False,
            "max_abs_error": None,
            "mean_abs_error": None,
        }
    differences: list[np.ndarray] = []
    shape_match = True
    allclose = True
    for expected, observed in zip(reference, candidate, strict=True):
        expected = np.asarray(expected)
        observed = np.asarray(observed)
        if expected.shape != observed.shape:
            shape_match = False
            allclose = False
            continue
        difference = np.abs(expected.astype(np.float64) - observed.astype(np.float64))
        differences.append(difference.reshape(-1))
        allclose = allclose and bool(np.allclose(expected, observed, atol=atol, rtol=rtol))
    if differences:
        merged = np.concatenate(differences)
        maximum = float(merged.max(initial=0.0))
        mean = float(merged.mean()) if merged.size else 0.0
    else:
        maximum = None
        mean = None
    return {
        "allclose": bool(allclose and shape_match),
        "output_count_match": True,
        "shape_match": shape_match,
        "max_abs_error": maximum,
        "mean_abs_error": mean,
        "atol": atol,
        "rtol": rtol,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    actual = _sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"{label} hash mismatch: expected {expected}, observed {actual}")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_python_config(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evenly_spaced_indices(length: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        raise ValueError("fixture source and count must be non-empty")
    if count >= length:
        return list(range(length))
    return [round(index * (length - 1) / (count - 1)) for index in range(count)] if count > 1 else [0]


def _decoded_parity(reference: Sequence[np.ndarray], candidate: Sequence[np.ndarray]) -> dict[str, Any]:
    if len(reference) != len(candidate):
        return {"match": False, "lane_count_match": False, "shape_match": False, "max_abs_error_px": None}
    maximum = 0.0
    for expected, observed in zip(reference, candidate, strict=True):
        expected = np.asarray(expected, dtype=np.float64)
        observed = np.asarray(observed, dtype=np.float64)
        if expected.shape != observed.shape:
            return {"match": False, "lane_count_match": True, "shape_match": False, "max_abs_error_px": None}
        if expected.size:
            maximum = max(maximum, float(np.max(np.abs(expected - observed))))
    return {
        "match": maximum <= 1e-3,
        "lane_count_match": True,
        "shape_match": True,
        "max_abs_error_px": maximum,
    }


def _serialize_lanes(lanes: Sequence[np.ndarray]) -> list[list[list[float]]]:
    return [np.asarray(lane, dtype=np.float64).tolist() for lane in lanes]


def validate_ufld_checkpoint_keys(
    *,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
) -> None:
    if missing_keys:
        raise ValueError(f"UFLD checkpoint has missing inference keys: {list(missing_keys)}")
    allowed_prefixes = ("aux_header2.", "aux_header3.", "aux_header4.", "aux_combine.")
    invalid = [key for key in unexpected_keys if not key.startswith(allowed_prefixes)]
    if invalid:
        raise ValueError(f"UFLD checkpoint has unexpected non-auxiliary keys: {invalid}")


def _load_ufld(
    project_root: Path,
    checkpoint: Path,
    config_path: Path,
) -> tuple[Any, tuple[int, ...], list[str], Callable[[Sequence[np.ndarray]], list[np.ndarray]], dict[str, Any]]:
    import torch

    repo = project_root / "external" / "lane" / "ufld"
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from model.model import parsingNet

    config = _load_python_config(config_path, "adas_ufld_onnx_config")
    model = parsingNet(
        pretrained=False,
        backbone=str(config.backbone),
        cls_dim=(int(config.griding_num) + 1, 18, int(config.num_lanes)),
        use_aux=False,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    incompatible = model.load_state_dict(state, strict=False)
    validate_ufld_checkpoint_keys(
        missing_keys=incompatible.missing_keys,
        unexpected_keys=incompatible.unexpected_keys,
    )
    model = model.eval()
    griding_num = int(config.griding_num)
    col_sample = np.linspace(0, 799, griding_num)
    col_sample_w = float(col_sample[1] - col_sample[0])

    def decode(outputs: Sequence[np.ndarray]) -> list[np.ndarray]:
        raw = np.asarray(outputs[0])[0][:, ::-1, :]
        logits = raw[:-1]
        logits = logits - logits.max(axis=0, keepdims=True)
        probability = np.exp(logits)
        probability /= probability.sum(axis=0, keepdims=True)
        locations = np.sum(
            probability * np.arange(1, griding_num + 1).reshape(-1, 1, 1),
            axis=0,
        )
        winners = np.argmax(raw, axis=0)
        locations[winners == griding_num] = 0
        lanes = []
        for lane_index in range(locations.shape[1]):
            if np.count_nonzero(locations[:, lane_index]) <= 2:
                continue
            points = []
            for row_index in range(locations.shape[0]):
                location = locations[row_index, lane_index]
                if location <= 0:
                    continue
                x = location * col_sample_w * 1640.0 / 800.0 - 1.0
                y = float(590 - row_index * 20 - 1)
                points.append((x, y))
            lanes.append(np.asarray(points, dtype=np.float64))
        return lanes

    return model, (1, 3, 288, 800), ["logits"], decode, {
        "input_resolution": {"width": 800, "height": 288},
        "preprocess": "RGB resize 800x288; float/255; ImageNet mean/std; NCHW",
        "decoder": "official UFLD softmax/expectation with CULane row anchors",
    }


def _load_clrnet(
    project_root: Path,
    data_root: Path,
    checkpoint: Path,
    config_path: Path,
) -> tuple[Any, tuple[int, ...], list[str], Callable[[Sequence[np.ndarray]], list[np.ndarray]], dict[str, Any]]:
    import torch

    repo = project_root / "external" / "lane" / "clrnet"
    previous_cwd = Path.cwd()
    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from clrnet.models.registry import build_net
        from clrnet.utils.config import Config

        cfg = Config.fromfile(str(config_path))
        cfg.backbone.pretrained = False
        for split in (cfg.dataset.train, cfg.dataset.val, cfg.dataset.test):
            split.data_root = str(data_root / "canonical" / "CULane")
        model = build_net(cfg)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["net"]
        state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        model = model.eval()
        decoder_model = build_net(cfg)
        decoder_model.load_state_dict(state, strict=True)
        decoder_model = decoder_model.cuda().eval()

        def decode(outputs: Sequence[np.ndarray]) -> list[np.ndarray]:
            tensor = torch.from_numpy(np.asarray(outputs[0])).cuda()
            with torch.inference_mode():
                lanes = decoder_model.heads.get_lanes(tensor)[0]
            return [sample_clrnet_culane_lane(lane, cfg) for lane in lanes]

        return model, (1, 3, int(cfg.img_h), int(cfg.img_w)), ["predictions"], decode, {
            "input_resolution": {"width": int(cfg.img_w), "height": int(cfg.img_h)},
            "crop_top_px": int(cfg.cut_height),
            "preprocess": "BGR top crop; resize; float/255; NCHW",
            "decoder": "official CLRNet confidence filter + CUDA NMS + CULane 8-pixel writer grid",
        }
    finally:
        os.chdir(previous_cwd)


def sample_clrnet_culane_lane(lane: Any, cfg: Any) -> np.ndarray:
    """Match CLRNet's official CULane dataset prediction writer exactly."""
    ys = np.arange(int(cfg.cut_height), int(cfg.ori_img_h), 8, dtype=np.float64)
    normalized_ys = ys / float(cfg.ori_img_h)
    normalized_xs = np.asarray(lane(normalized_ys), dtype=np.float64)
    valid = (normalized_xs >= 0.0) & (normalized_xs < 1.0)
    points = np.column_stack(
        (
            normalized_xs[valid] * float(cfg.ori_img_w),
            ys[valid],
        )
    )
    return points[::-1].copy()


def _load_laneatt(
    project_root: Path,
    checkpoint: Path,
    config_path: Path,
) -> tuple[Any, tuple[int, ...], list[str], Callable[[Sequence[np.ndarray]], list[np.ndarray]], dict[str, Any]]:
    import torch

    repo = project_root / "external" / "lane" / "laneatt"
    previous_cwd = Path.cwd()
    os.chdir(repo)
    for entry in (str(repo / "lib" / "nms" / "src"), str(repo)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    try:
        from lib.config import Config

        config = Config(str(config_path))
        model = config.get_model(pretrained_backbone=False)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        model.load_state_dict(state, strict=True)
        model = model.eval()
        decoder_model = config.get_model(pretrained_backbone=False)
        decoder_model.load_state_dict(state, strict=True)
        decoder_model = decoder_model.cuda().eval()
        test_parameters = config.get_test_parameters()
        original_nms = decoder_model.nms

        def raw_nms(
            _self: Any,
            batch_proposals: Any,
            batch_attention_matrix: Any,
            _nms_thres: Any,
            _nms_topk: Any,
            _conf_threshold: Any,
        ) -> tuple[Any, Any]:
            return batch_proposals, batch_attention_matrix

        model.nms = types.MethodType(raw_nms, model)

        class RawLaneATT(torch.nn.Module):
            def __init__(self, wrapped: Any) -> None:
                super().__init__()
                self.wrapped = wrapped

            def forward(self, images: Any) -> tuple[Any, Any]:
                return self.wrapped(images, **test_parameters)

        wrapper = RawLaneATT(model).eval()

        def decode(outputs: Sequence[np.ndarray]) -> list[np.ndarray]:
            proposals = torch.from_numpy(np.asarray(outputs[0])).cuda()
            attention = torch.from_numpy(np.asarray(outputs[1])).cuda()
            with torch.inference_mode():
                proposal_list = original_nms(
                    proposals,
                    attention,
                    test_parameters.get("nms_thres", 0),
                    test_parameters.get("nms_topk", 3000),
                    test_parameters.get("conf_threshold"),
                )
                lanes = decoder_model.decode(proposal_list, as_lanes=True)[0]
            return [
                np.column_stack(
                    (
                        (sample_x := lane(np.arange(590, dtype=np.float64) / 590.0))[sample_x >= 0][::-1]
                        * 1640.0,
                        (np.arange(590, dtype=np.float64) / 590.0)[sample_x >= 0][::-1]
                        * 590.0,
                    )
                )
                for lane in lanes
            ]

        parameters = config["model"]["parameters"]
        return wrapper, (1, 3, int(parameters["img_h"]), int(parameters["img_w"])), ["proposals", "attention"], decode, {
            "input_resolution": {"width": int(parameters["img_w"]), "height": int(parameters["img_h"])},
            "preprocess": "BGR resize; float/255; NCHW",
            "decoder": "official LaneATT confidence filter + CUDA NMS + original-coordinate restoration",
            "export_boundary": "raw proposals and attention; NMS remains outside ONNX",
            "test_parameters": dict(test_parameters),
        }
    finally:
        os.chdir(previous_cwd)


def _preprocess_image(model: str, image_path: Path, metadata: dict[str, Any]) -> np.ndarray:
    if model == "ufld":
        from PIL import Image

        with Image.open(image_path) as image:
            resized = image.convert("RGB").resize(
                (metadata["input_resolution"]["width"], metadata["input_resolution"]["height"]),
                Image.Resampling.BILINEAR,
            )
        array = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 1, 3)
        array = (array - mean) / std
    else:
        import cv2

        array = cv2.imread(str(image_path))
        if array is None:
            raise FileNotFoundError(image_path)
        if model == "clrnet":
            array = array[int(metadata["crop_top_px"]):]
        array = cv2.resize(
            array,
            (metadata["input_resolution"]["width"], metadata["input_resolution"]["height"]),
        ).astype(np.float32) / 255.0
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def _environment() -> dict[str, Any]:
    import onnx
    import onnxruntime
    import onnxscript
    import torch

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "onnxscript": onnxscript.__version__,
    }


def run_export(args: argparse.Namespace, command: Sequence[str]) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    import torch

    if os.name != "posix":
        raise RuntimeError("lane ONNX export must run inside WSL/Linux")
    if args.batch_size != 1:
        raise ValueError("Android export protocol requires static batch size 1")
    if args.model != "ufld" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for official decoder parity")

    project_root = args.project_root.resolve()
    data_root = args.data_root.resolve()
    comparison_path = args.comparison_json.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    candidate = select_export_candidate(comparison_path, args.model)
    checkpoint = linux_path(candidate["checkpoint"]).resolve()
    config = linux_path(candidate["config"]).resolve()
    evaluator_output = linux_path(candidate["raw_evaluator_output"]).resolve()
    _verify_hash(checkpoint, str(candidate["checkpoint_sha256"]), "checkpoint")
    _verify_hash(config, str(candidate["config_sha256"]), "config")
    if not evaluator_output.is_file():
        raise FileNotFoundError(evaluator_output)

    if args.model == "ufld":
        model, input_shape, output_names, decode, metadata = _load_ufld(project_root, checkpoint, config)
    elif args.model == "clrnet":
        model, input_shape, output_names, decode, metadata = _load_clrnet(
            project_root, data_root, checkpoint, config
        )
    else:
        model, input_shape, output_names, decode, metadata = _load_laneatt(project_root, checkpoint, config)

    validation_root = evaluator_output.parent.parent
    image_list = validation_root / "val_images.txt"
    relative_images = [
        line.split()[0].lstrip("/\\")
        for line in image_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indices = _evenly_spaced_indices(len(relative_images), args.fixtures)
    fixture_sources = [data_root / "canonical" / "CULane" / relative_images[index] for index in indices]
    tensors = [_preprocess_image(args.model, image_path, metadata) for image_path in fixture_sources]
    if tuple(tensors[0].shape) != input_shape:
        raise ValueError(f"preprocess shape mismatch: expected {input_shape}, observed {tensors[0].shape}")

    onnx_path = output_root / f"{MODEL_IDS[args.model]}.onnx"
    export_device = export_device_for_model(args.model)
    example = torch.from_numpy(tensors[0]).to(export_device)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            example,
            onnx_path,
            input_names=["images"],
            output_names=output_names,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    fixtures = []
    raw_checks = []
    decoded_checks = []
    fixture_root = output_root / "fixtures"
    for position, (source, tensor) in enumerate(zip(fixture_sources, tensors, strict=True)):
        fixture_id = f"{position:02d}"
        fixture_dir = fixture_root / fixture_id
        fixture_dir.mkdir(parents=True)
        copied_image = fixture_dir / source.name
        shutil.copy2(source, copied_image)
        np.save(fixture_dir / "input.npy", tensor)
        torch_tensor = torch.from_numpy(tensor).to(export_device)
        with torch.inference_mode():
            pytorch_value = model(torch_tensor)
        pytorch_outputs = list(pytorch_value) if isinstance(pytorch_value, (tuple, list)) else [pytorch_value]
        pytorch_arrays = [value.detach().cpu().numpy() for value in pytorch_outputs]
        onnx_arrays = session.run(None, {"images": tensor})
        np.savez_compressed(
            fixture_dir / "raw_outputs.npz",
            **{f"pytorch_{index}": value for index, value in enumerate(pytorch_arrays)},
            **{f"onnx_{index}": value for index, value in enumerate(onnx_arrays)},
        )
        raw_parity = parity_statistics(pytorch_arrays, onnx_arrays, atol=args.atol, rtol=args.rtol)
        pytorch_lanes = decode(pytorch_arrays)
        onnx_lanes = decode(onnx_arrays)
        decoded_parity = _decoded_parity(pytorch_lanes, onnx_lanes)
        _write_json(
            fixture_dir / "decoded_lanes.json",
            {"pytorch": _serialize_lanes(pytorch_lanes), "onnx": _serialize_lanes(onnx_lanes)},
        )
        raw_checks.append(raw_parity)
        decoded_checks.append(decoded_parity)
        fixtures.append(
            {
                "fixture_id": fixture_id,
                "source_image": str(source),
                "source_image_sha256": _sha256(source),
                "copied_image": str(copied_image),
                "input_tensor": str(fixture_dir / "input.npy"),
                "input_tensor_sha256": _sha256(fixture_dir / "input.npy"),
                "raw_outputs": str(fixture_dir / "raw_outputs.npz"),
                "raw_outputs_sha256": _sha256(fixture_dir / "raw_outputs.npz"),
                "decoded_lanes": str(fixture_dir / "decoded_lanes.json"),
                "decoded_lanes_sha256": _sha256(fixture_dir / "decoded_lanes.json"),
                "raw_parity": raw_parity,
                "decoded_parity": decoded_parity,
            }
        )

    success = all(check["allclose"] for check in raw_checks) and all(
        check["match"] for check in decoded_checks
    )
    report = {
        "schema": "quan-lane-onnx-export-v1",
        "status": "success" if success else "parity_failed",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "command": list(command),
        "model": args.model,
        "model_id": MODEL_IDS[args.model],
        "candidate_selection": {
            "basis": "highest frozen validation F1 for the requested architecture",
            "run_id": candidate["run_id"],
            "seed": candidate["seed"],
            "validation_f1": candidate["f1"],
            "test_used_for_selection": False,
        },
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": candidate["checkpoint_sha256"],
        "config": str(config),
        "config_sha256": candidate["config_sha256"],
        "source_revision": candidate.get("code_revision"),
        "environment": _environment(),
        "export": {
            "format": "ONNX",
            "opset": args.opset,
            "batch_mode": "static",
            "input_names": [item.name for item in session.get_inputs()],
            "input_shapes": [item.shape for item in session.get_inputs()],
            "input_types": [item.type for item in session.get_inputs()],
            "output_names": [item.name for item in session.get_outputs()],
            "output_shapes": [item.shape for item in session.get_outputs()],
            "output_types": [item.type for item in session.get_outputs()],
            "onnx_path": str(onnx_path),
            "onnx_sha256": _sha256(onnx_path),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "onnx_checker_pass": True,
            "runtime_provider": session.get_providers(),
            "pytorch_export_device": export_device,
        },
        "preprocess_decoder_contract": metadata,
        "parity": {
            "fixture_count": len(fixtures),
            "atol": args.atol,
            "rtol": args.rtol,
            "all_raw_outputs_close": all(check["allclose"] for check in raw_checks),
            "all_decoded_outputs_match": all(check["match"] for check in decoded_checks),
            "max_raw_abs_error": max(
                (check["max_abs_error"] or 0.0 for check in raw_checks),
                default=0.0,
            ),
            "max_decoded_abs_error_px": max(
                (check["max_abs_error_px"] or 0.0 for check in decoded_checks),
                default=0.0,
            ),
        },
        "fixtures": fixtures,
    }
    _write_json(output_root / "export_report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command_args = sys.argv[1:] if argv is None else argv
    command = (sys.executable, str(Path(__file__).resolve()), *command_args)
    output_root = args.output_root.resolve()
    try:
        report = run_export(args, command)
    except Exception as exc:
        output_root.mkdir(parents=True, exist_ok=True)
        report = {
            "schema": "quan-lane-onnx-export-v1",
            "status": "export_failed",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "command": list(command),
            "model": args.model,
            "model_id": MODEL_IDS[args.model],
            "environment": _environment(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json(output_root / "export_report.json", report)
    print(json.dumps({"status": report["status"], "report": str(output_root / "export_report.json")}, indent=2))
    return 0 if report["status"] == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
