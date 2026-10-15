"""Checklist 3.4.3: model file size and parameter count, read from the model files themselves (no typed numbers).

Run in WSL with the object venv (ultralytics + onnx + torch + safetensors):
  ~/adas_object_work/.venv/bin/python t2_model_sizes.py
Writes ch5_assets/model_sizes_v1.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import onnx
import torch
from onnx import numpy_helper
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
H = Path.home()
OW = H / "adas_object_work"
NX = Path("/mnt/e/FA26AI71_Quan/artifacts/lane/intrusion_next")
APP = Path("/mnt/e/wt_cursor_android/apps/android/app/src/proto/assets/models")
DAV2 = next((H / ".cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Metric-Outdoor-Small-hf/snapshots").glob("*/model.safetensors"))

MODELS = [  # (component, name, role, path)
    ("Object", "YOLOv10s", "baseline (machine 1)", OW / "results_machine_1_light/runs/yolov10s_seed17/weights/best.pt"),
    ("Object", "YOLO11s", "baseline (machine 2)", OW / "results_machine_2_medium/runs/yolo11s_seed17/weights/best.pt"),
    ("Object", "YOLOv8s", "detector chọn (@960 + BoT-SORT)", OW / "results_machine_3_heavy/runs/yolov8s_seed17/weights/best.pt"),
    ("Object", "YOLOv8s-seg ft960", "mask", OW / "results_finetune/yolov8s-seg_ft960_seed17/weights/best.pt"),
    ("Object", "yolo11s-cls car", "loại xe", OW / "results_machine_1_light/runs/yolo11s-cls-car_seed17/weights/best.pt"),
    ("Object", "yolo11s-cls truck", "loại xe", OW / "results_machine_1_light/runs/yolo11s-cls-truck_seed17/weights/best.pt"),
    ("Lane", "CLRNet-R18 (ONNX)", "lane chọn", NX / "ee_phone_screen_test_20261003/clrnet-r18.onnx"),
    ("Lane", "UFLD-R18 (ONNX)", "baseline 2 / fallback", NX / "ee_phone_screen_test_20261003/lane_detector.onnx"),
    ("Lane", "C16 marking (3-seed ONNX)", "loại vạch", NX / "ed_phone_marking_20261003/marking_c16_ensemble.onnx"),
    ("Depth", "Depth Anything V2 Metric-S", "baseline 1 / runtime", DAV2),
    ("Depth", "Metric3D v2 ViT-S", "baseline 2", H / "metric3d_torch_home/hub/checkpoints/metric_depth_vit_small_800k.pth"),
    ("Phone", "YOLOv8s-A73 int8 @320", "object trên điện thoại", APP / "yolov8s_a73_320_int8conv.onnx"),
    ("Phone", "yolo11s-cls car 224 (ONNX)", "loại xe trên điện thoại", APP / "vt_car_224.onnx"),
]


def n_params(p: Path) -> int:
    if p.suffix == ".onnx":
        m = onnx.load(str(p), load_external_data=False)
        return int(sum(numpy_helper.to_array(t).size for t in m.graph.initializer))
    if p.suffix == ".safetensors":
        with safe_open(str(p), "pt") as f:
            return int(sum(f.get_slice(k).get_shape().numel() if hasattr(f.get_slice(k).get_shape(), "numel")
                           else int(torch.Size(f.get_slice(k).get_shape()).numel()) for k in f.keys()))
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and ck.get("model") is not None and hasattr(ck["model"], "parameters"):  # ultralytics checkpoint
        return int(sum(t.numel() for t in ck["model"].parameters()))
    sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    return int(sum(v.numel() for v in sd.values() if torch.is_tensor(v)))


def main() -> None:
    rows = []
    for comp, name, role, p in MODELS:
        rows.append({"component": comp, "model": name, "role": role, "file": p.name, "size_mb": round(p.stat().st_size / 1e6, 2),
                     "params_m": round(n_params(p) / 1e6, 2), "sha256_16": hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
        print(rows[-1])
    out = HERE / "ch5_assets" / "model_sizes_v1.json"
    out.write_text(json.dumps({"schema": "fa26ai71-model-sizes-v1",
                               "note": "size = file on disk in MB (10^6 bytes) (ultralytics .pt include optimizer-free EMA weights in fp16); params = tensor elements",
                               "models": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
