from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_engine_sidecar(engine_path: Path, weights: Path, imgsz: int, half: bool = True) -> Path:
    """Write ``<engine>.json`` sidecar with build provenance (GPU/driver specific)."""
    try:
        import torch
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        gpu_name = None
    try:
        import tensorrt
        trt_ver = getattr(tensorrt, "__version__", None)
    except Exception:
        trt_ver = None
    try:
        import ultralytics
        ultra_ver = getattr(ultralytics, "__version__", None)
    except Exception:
        ultra_ver = None
    doc = {
        "weights_sha256": sha256_file(weights),
        "imgsz": int(imgsz),
        "half": bool(half),
        "gpu_name": gpu_name,
        "tensorrt_version": trt_ver,
        "ultralytics_version": ultra_ver,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    side = Path(str(engine_path) + ".json")
    side.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    return side


def percentile(arr, p: float) -> float:
    """Return p-th percentile (0-100) of arr."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return 0.0
    return float(np.percentile(arr, p))


def write_subset_yaml_first_n(data_yaml: Path, out_dir: Path, n: int) -> Path:
    """Write a copy of data.yaml that limits val to first N images."""
    import yaml
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    val_txt_path = Path(out_dir) / "val_first_n.txt"
    out_dir.mkdir(parents=True, exist_ok=True)
    val_key = cfg.get("val", "")
    base = Path(cfg.get("path", "."))
    val_dir = base / val_key if not Path(val_key).is_absolute() else Path(val_key)
    imgs = sorted(
        p for p in val_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )[:n]
    val_txt_path.write_text(
        chr(10).join(str(p) for p in imgs) + chr(10),
        encoding="utf-8", newline=chr(10)
    )
    new_cfg = dict(cfg)
    new_cfg["val"] = str(val_txt_path)
    out_yaml = out_dir / "data_first_n.yaml"
    import yaml as _yaml
    out_yaml.write_text(_yaml.dump(new_cfg), encoding="utf-8", newline=chr(10))
    return out_yaml


def build_report(
    pt_metrics: dict,
    engine_metrics: dict,
    pt_latency: list[float],
    engine_latency: list[float],
    task: str,
) -> dict:
    """Build the trt_report.json structure."""
    metric_key = "box" if task == "detect" else "seg"
    def _map_key(m: dict) -> float:
        box = m.get("box") or m.get("seg") or m
        if hasattr(box, "map"):
            return float(box.map)
        return float(box.get("map", box.get("mAP50-95", 0.0)))
    return {
        "task": task,
        "pt": {
            "mAP50-95": _map_key(pt_metrics),
            "latency_p50_ms": percentile(pt_latency, 50),
            "latency_p95_ms": percentile(pt_latency, 95),
        },
        "engine": {
            "mAP50-95": _map_key(engine_metrics),
            "latency_p50_ms": percentile(engine_latency, 50),
            "latency_p95_ms": percentile(engine_latency, 95),
        },
        "delta_map": _map_key(engine_metrics) - _map_key(pt_metrics),
    }


def _run_latency(model, data_yaml: Path, n_images: int = 300) -> list[float]:
    import cv2, yaml
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    val_key = cfg.get("val", "")
    base = Path(cfg.get("path", "."))
    val_dir = base / val_key if not Path(val_key).is_absolute() else Path(val_key)
    imgs = sorted(
        p for p in val_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )[:n_images]
    latencies = []
    for img_p in imgs:
        raw = np.fromfile(str(img_p), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            continue
        t0 = time.perf_counter()
        model.predict(img, imgsz=960, batch=1, half=True, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000)
    return latencies

def run_trt_export(
    weights: Path,
    task: str,
    imgsz: int,
    data: Path,
    out: Path,
) -> dict:
    """Export .pt to .engine and run parity + latency check."""
    out_report = Path(out) / "trt_report.json"
    refuse_overwrite(out_report)
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit(f"ultralytics not installed: {e}") from e
    Path(out).mkdir(parents=True, exist_ok=True)
    weights = Path(weights)
    pt_model = YOLO(str(weights))
    # Export to TensorRT engine (lazy check)
    engine_path = weights.with_suffix(".engine")
    if not engine_path.exists():
        try:
            exported = pt_model.export(format="engine", imgsz=imgsz, half=True)
            engine_path = Path(exported)
        except Exception as e:
            err = str(e).lower()
            if "tensorrt" in err or "engine" in err or "trt" in err:
                raise SystemExit(
                    "TensorRT not available. Install tensorrt and try again. "
                    f"Original error: {e}"
                ) from e
            raise
    if not engine_path.is_file():
        raise SystemExit(f"Engine file not found after export: {engine_path}")
    if not Path(str(engine_path) + ".json").exists():  # runtimes refuse engines without build provenance
        write_engine_sidecar(engine_path, weights, imgsz, half=True)
    engine_model = YOLO(str(engine_path))
    # Parity check on first 1000 val images
    data = Path(data)
    subset_dir = Path(out) / "subset_eval"
    subset_yaml = write_subset_yaml_first_n(data, subset_dir, 1000)
    pt_val = pt_model.val(data=str(subset_yaml), imgsz=imgsz, half=True, batch=16, verbose=False)
    engine_val = engine_model.val(data=str(subset_yaml), imgsz=imgsz, half=True, batch=1, verbose=False)
    pt_metrics = {"box": pt_val.box} if hasattr(pt_val, "box") else {"map": float(getattr(pt_val, "map", 0))}
    engine_metrics = {"box": engine_val.box} if hasattr(engine_val, "box") else {"map": float(getattr(engine_val, "map", 0))}
    # Latency
    pt_lat = _run_latency(pt_model, data, 300)
    engine_lat = _run_latency(engine_model, data, 300)
    report = build_report(pt_metrics, engine_metrics, pt_lat, engine_lat, task)
    out_report.write_text(json.dumps(report, indent=2) + chr(10), encoding="utf-8", newline=chr(10))
    print(json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TensorRT export + parity check")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--task", choices=["detect", "segment"], default="detect")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    run_trt_export(a.weights, a.task, a.imgsz, a.data, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
