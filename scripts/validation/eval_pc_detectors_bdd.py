#!/usr/bin/env python3
"""Re-evaluate PC YOLO detectors on BDD100K val via ultralytics YOLO.val.

Compares against protocol object.pc_recorded / gate_reproduce.
Offline research only — not a safety system.

  PYTHONPATH=src python scripts/validation/eval_pc_detectors_bdd.py \\
    --weights-list weights.json --data data.yaml --out out_dir
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from object_common import load_json, write_json, write_summary_md  # noqa: E402

NOTE = "offline research analysis; not a real-vehicle safety system"
PROTOCOL_PATH = REPO_ROOT / "configs" / "validation" / "validation_protocol_v1.json"


def load_weights_list(path: Path) -> list[dict[str, Any]]:
    """JSON list of {name, weights, imgsz, batch?} or {name: path, ...} map."""
    data = load_json(path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "weights" in data:
        return list(data["weights"])
    if isinstance(data, dict):
        # {name: {weights, imgsz, batch}} or {name: path}
        out = []
        for name, spec in data.items():
            if name.startswith("_"):
                continue
            if isinstance(spec, str):
                out.append({"name": name, "weights": spec, "imgsz": 640, "batch": 8})
            elif isinstance(spec, dict):
                entry = {"name": name, **spec}
                entry.setdefault("imgsz", 640)
                entry.setdefault("batch", 8)
                out.append(entry)
        return out
    raise ValueError("weights-list must be a JSON list or object")


def extract_ultralytics_metrics(metrics) -> dict[str, Any]:
    """Pull mAP / P / R / speed from ultralytics DetMetrics (version-tolerant)."""
    box = getattr(metrics, "box", metrics)
    result: dict[str, Any] = {}
    for key, attrs in (
        ("mAP50", ("map50", "Map50")),
        ("mAP50_95", ("map", "Map")),
        ("precision", ("mp", "p")),
        ("recall", ("mr", "r")),
    ):
        val = None
        for a in attrs:
            if hasattr(box, a):
                val = float(getattr(box, a))
                break
        result[key] = val
    # per-class AP50-95
    ap_per = getattr(box, "ap", None)
    names = getattr(metrics, "names", None) or getattr(box, "names", None) or {}
    per_class = {}
    ap50_by_id: dict[int, float] = {}
    ap95_by_id: dict[int, float] = {}
    if ap_per is not None:
        ap_arr = np_asarray(ap_per)
        # ap shape often (nc, 10) IoU thresholds — mean over IoU -> AP50-95
        if ap_arr.ndim == 2:
            ap95 = ap_arr.mean(axis=1)
        else:
            ap95 = ap_arr
        # rows of box.ap follow ap_class_index (classes present in GT), not 0..nc-1
        class_ids = getattr(box, "ap_class_index", None)
        class_ids = list(np_asarray(class_ids).astype(int)) if class_ids is not None else list(range(len(ap95)))
        ap50_arr = getattr(box, "ap50", None)
        ap50_arr = np_asarray(ap50_arr) if ap50_arr is not None else None
        for row, (cid, v) in enumerate(zip(class_ids, ap95)):
            label = names[cid] if isinstance(names, dict) and cid in names else (
                names[cid] if isinstance(names, (list, tuple)) and cid < len(names) else str(cid)
            )
            per_class[str(label)] = float(v)
            ap95_by_id[int(cid)] = float(v)
            if ap50_arr is not None and row < len(ap50_arr):
                ap50_by_id[int(cid)] = float(ap50_arr[row])
    result["AP50_95_per_class"] = per_class
    # Classes 0-7 (no traffic light/sign) are shared by every detector and the instance-seg models (8 classes):
    # report a same-classes mean so seg checkpoints are comparable.
    shared = [c for c in range(8) if c in ap95_by_id]
    result["mAP50_95_shared8"] = float(sum(ap95_by_id[c] for c in shared) / len(shared)) if shared else None
    result["mAP50_shared8"] = (
        float(sum(ap50_by_id[c] for c in shared) / len(shared)) if shared and all(c in ap50_by_id for c in shared) else None
    )
    speed = getattr(metrics, "speed", None)
    if isinstance(speed, dict):
        result["speed"] = {k: float(v) for k, v in speed.items() if isinstance(v, (int, float))}
    else:
        result["speed"] = speed
    return result


def np_asarray(x):
    import numpy as np

    return np.asarray(x, dtype=np.float64)


def evaluate_one(entry: dict[str, Any], data: Path, split: str = "val") -> dict[str, Any]:
    from ultralytics import YOLO

    weights = entry["weights"]
    imgsz = int(entry.get("imgsz", 640))
    batch = int(entry.get("batch", 8))
    model = YOLO(str(weights))
    # workers: 8 dataloader workers deadlocked in WSL (main blocked on unix_stream_read, workers in futex);
    # AGENTS.md allows overriding workers, it does not change metrics.
    workers = int(entry.get("workers", os.environ.get("EVAL_WORKERS", 2)))
    val_args = dict(data=str(data), imgsz=imgsz, batch=batch, conf=0.001, iou=0.7, split=split, plots=False, verbose=False, workers=workers)
    if model.task == "segment":
        # Box-only evaluation of a segmentation checkpoint on the detection pack (no masks):
        # the segment validator refuses a dataset without polygons, the detection validator
        # uses the box branch of the same forward pass (NMS keeps the first 4+nc channels).
        from ultralytics.models.yolo.detect import DetectionValidator

        model_nc = int(model.model.nc)

        class _BoxOnlyValidator(DetectionValidator):
            # Segment head returns ((pred[1, 4+nc+nm, N], protos), dict): keep the decoded tensor and drop the nm
            # mask coefficients, otherwise detect-task NMS (nc=0 -> inferred from channels) treats them as classes.
            def postprocess(self, preds):
                while isinstance(preds, (tuple, list)):
                    preds = preds[0]
                return super().postprocess(preds[:, : 4 + model_nc])

        validator = _BoxOnlyValidator(args={**val_args, "model": str(weights), "mode": "val"})
        validator(model=model.model)
        metrics = validator.metrics
    else:
        metrics = model.val(**val_args)
    extracted = extract_ultralytics_metrics(metrics)
    return {
        "name": entry.get("name", Path(weights).stem),
        "weights": str(weights),
        "imgsz": imgsz,
        "batch": batch,
        "conf": 0.001,
        "iou": 0.7,
        "split": split,
        **extracted,
        "note": NOTE,
    }


def compare_to_protocol(results: list[dict[str, Any]], protocol_object: dict) -> dict[str, Any]:
    recorded = protocol_object.get("pc_recorded") or {}
    comparisons = {}
    all_ok = True
    for row in results:
        name = row["name"]
        # allow aliases like yolov8s@640
        rec = recorded.get(name)
        if rec is None:
            continue
        ref = rec.get("mAP50_95")
        got = row.get("mAP50_95")
        delta = None if ref is None or got is None else abs(float(got) - float(ref))
        passed = delta is not None and delta <= 0.01
        comparisons[name] = {
            "recorded_mAP50_95": ref,
            "measured_mAP50_95": got,
            "abs_delta": delta,
            "pass": passed,
            "tol": 0.01,
        }
        all_ok = all_ok and passed
    return {"gate_reproduce": all_ok, "per_model": comparisons, "rule": protocol_object.get("gate_reproduce")}


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def run(weights_list: Path, data: Path, out_dir: Path, protocol: Path = PROTOCOL_PATH) -> dict:
    entries = load_weights_list(weights_list)
    # Per-model results are cached so a crash in one checkpoint does not lose the others (resume).
    per_model_dir = out_dir / "per_model"
    per_model_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in entries:
        cache = per_model_dir / (_safe_name(e.get("name", Path(e["weights"]).stem)) + ".json")
        if cache.is_file():
            rows.append(load_json(cache))
            continue
        row = evaluate_one(e, data)
        write_json(cache, row)
        rows.append(row)
    proto = load_json(protocol)
    comparison = compare_to_protocol(rows, proto.get("object") or {})
    payload = {
        "schema": "object-pc-detectors-bdd-v1",
        "data": str(data),
        "models": rows,
        "comparison": comparison,
        "note": NOTE,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "result.json", payload)
    md_rows = [(r["name"], f"mAP50_95={r.get('mAP50_95')}") for r in rows]
    md_rows.append(("gate_reproduce", str(comparison["gate_reproduce"])))
    write_summary_md(out_dir / "summary.md", "PC detectors BDD val", md_rows)
    return payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PC YOLO.val on BDD100K for protocol gate_reproduce")
    ap.add_argument("--weights-list", type=Path, required=True, help="JSON list/map of PC weights")
    ap.add_argument("--data", type=Path, required=True, help="YOLO data.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(args.weights_list, args.data, args.out, protocol=args.protocol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
