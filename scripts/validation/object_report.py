#!/usr/bin/env python3
"""Merge object-validation JSONs into comparison table, charts, and protocol gates.

  PYTHONPATH=src python scripts/validation/object_report.py \\
    --inputs a.json b.json ... --protocol configs/validation/validation_protocol_v1.json \\
    --out out_dir
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adas_baselines.app.phone_yolo import evaluate_object_gates  # noqa: E402
from object_common import load_json, write_json, write_summary_md  # noqa: E402

NOTE = "offline research analysis; not a real-vehicle safety system"
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "validation" / "validation_protocol_v1.json"


def _as_model_row(payload: dict[str, Any], source: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    schema = payload.get("schema", "")
    if schema.startswith("object-pc-detectors") or "models" in payload:
        for m in payload.get("models") or []:
            rows.append(
                {
                    "name": m.get("name"),
                    "source": source,
                    "kind": "pc",
                    "mAP50": m.get("mAP50"),
                    "mAP50_95": m.get("mAP50_95"),
                    "precision": m.get("precision"),
                    "recall": m.get("recall"),
                    "AP50_95_per_class": m.get("AP50_95_per_class") or {},
                    "speed": m.get("speed"),
                }
            )
        return rows
    if schema.startswith("object-phone-onnx") or payload.get("onnx"):
        name = Path(str(payload.get("onnx", source))).stem
        kind = "phone_int8" if "int8" in name.lower() else "phone_fp32"
        rows.append(
            {
                "name": name,
                "source": source,
                "kind": kind,
                "mAP50": payload.get("mAP50"),
                "mAP50_95": payload.get("mAP50_95"),
                "precision": (payload.get("operating_point") or {}).get("precision"),
                "recall": (payload.get("operating_point") or {}).get("recall"),
                "AP50_95_per_class": payload.get("AP50_95_per_class") or {},
                "latency_ms": payload.get("latency_ms"),
            }
        )
        return rows
    if schema.startswith("object-kitti") or "AP50_per_class" in payload:
        rows.append(
            {
                "name": payload.get("weights") or payload.get("onnx") or "kitti",
                "source": source,
                "kind": "kitti_cross_domain",
                "mAP50": payload.get("mAP50"),
                "mAP50_95": None,
                "AP50_per_class": payload.get("AP50_per_class") or {},
            }
        )
        return rows
    # generic single-model blob
    if "mAP50" in payload or "mAP50_95" in payload:
        rows.append(
            {
                "name": payload.get("name", Path(source).stem),
                "source": source,
                "kind": payload.get("kind", "unknown"),
                "mAP50": payload.get("mAP50"),
                "mAP50_95": payload.get("mAP50_95"),
                "AP50_95_per_class": payload.get("AP50_95_per_class") or {},
            }
        )
    return rows


def merge_inputs(paths: list[Path]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        payload = load_json(p)
        rows.extend(_as_model_row(payload, str(p)))
    return {"models": rows}


def build_gate_payload(merged: dict[str, Any]) -> dict[str, Any]:
    pc_models = {}
    phone: dict[str, Any] = {}
    pc960 = None
    for m in merged["models"]:
        name = m.get("name") or ""
        if m.get("kind") == "pc":
            pc_models[name] = {"mAP50": m.get("mAP50"), "mAP50_95": m.get("mAP50_95")}
            if "960" in str(name) and m.get("mAP50_95") is not None:
                pc960 = m.get("mAP50_95")
        elif m.get("kind") == "phone_fp32":
            phone["fp32"] = {"mAP50": m.get("mAP50"), "mAP50_95": m.get("mAP50_95")}
        elif m.get("kind") == "phone_int8":
            phone["int8"] = {"mAP50": m.get("mAP50"), "mAP50_95": m.get("mAP50_95")}
    if phone.get("fp32") and pc960 is not None and phone["fp32"].get("mAP50_95") is not None:
        phone["gap_vs_pc960"] = float(pc960) - float(phone["fp32"]["mAP50_95"])
    return {"pc_models": pc_models, "phone": phone}


def make_charts(merged: dict[str, Any], out_dir: Path) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    det_models = [m for m in merged["models"] if m.get("kind") in {"pc", "phone_fp32", "phone_int8"}]
    names = [str(m.get("name")) for m in det_models]
    map50 = [m.get("mAP50") or 0.0 for m in det_models]
    map95 = [m.get("mAP50_95") or 0.0 for m in det_models]

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.9), 4))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], map50, width=0.4, label="mAP50")
    ax.bar([i + 0.2 for i in x], map95, width=0.4, label="mAP50-95")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("AP")
    ax.set_title("mAP by model")
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "map_by_model.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    paths["map_by_model"] = str(p1)

    # per-class AP from first model that has AP50_95_per_class
    class_ap: dict[str, float] = {}
    for m in det_models:
        apc = m.get("AP50_95_per_class") or {}
        if apc:
            class_ap = {str(k): float(v) for k, v in apc.items()}
            break
    fig, ax = plt.subplots(figsize=(8, 4))
    if class_ap:
        labels = list(class_ap.keys())
        vals = [class_ap[k] for k in labels]
        xpos = range(len(labels))
        ax.bar(list(xpos), vals)
        ax.set_xticks(list(xpos))
        ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("AP50-95")
    ax.set_title("AP by class")
    fig.tight_layout()
    p2 = out_dir / "ap_by_class.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    paths["ap_by_class"] = str(p2)
    return paths


def run(inputs: list[Path], out_dir: Path, protocol: Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    merged = merge_inputs(inputs)
    proto = load_json(protocol)
    gate_input = build_gate_payload(merged)
    gates = evaluate_object_gates(gate_input, proto.get("object") or {})
    charts = make_charts(merged, out_dir)

    table = []
    for m in merged["models"]:
        table.append(
            {
                "name": m.get("name"),
                "kind": m.get("kind"),
                "mAP50": m.get("mAP50"),
                "mAP50_95": m.get("mAP50_95"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
            }
        )

    payload = {
        "schema": "object-validation-report-v1",
        "protocol": str(protocol),
        "inputs": [str(p) for p in inputs],
        "table": table,
        "models": merged["models"],
        "gates": gates,
        "charts": charts,
        "note": NOTE,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "object_validation.json", payload)
    md_rows = [(r["name"], f"mAP50={r.get('mAP50')} mAP50-95={r.get('mAP50_95')}") for r in table]
    md_rows.append(("overall_gate", str(gates.get("overall"))))
    write_summary_md(out_dir / "summary.md", "Object validation comparison", md_rows)
    return payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Merge object validation JSONs + protocol gates")
    ap.add_argument("--inputs", type=Path, nargs="+", required=True, help="result JSON paths")
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(args.inputs, args.out, protocol=args.protocol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
