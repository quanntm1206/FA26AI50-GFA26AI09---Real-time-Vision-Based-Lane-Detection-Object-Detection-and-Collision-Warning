"""Shared helpers for object validation CLIs (no dataset I/O at import time)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_summary_md(path: Path, title: str, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", "", "| key | value |", "| --- | --- |"]
    for k, v in rows:
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("_offline research analysis; not a real-vehicle safety system_")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_data_yaml(path: Path) -> dict[str, Any]:
    """Minimal YAML subset for Ultralytics data.yaml (names + path/val)."""
    text = path.read_text(encoding="utf-8")
    names: list[str] | dict[int, str] | None = None
    root = path.parent
    val = None
    path_key = None
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if isinstance(data, dict):
            names = data.get("names")
            val = data.get("val")
            path_key = data.get("path")
    except Exception:
        data = None

    if names is None:
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("path:"):
                path_key = s.split(":", 1)[1].strip().strip("'\"")
            elif s.startswith("val:"):
                val = s.split(":", 1)[1].strip().strip("'\"")
            elif s.startswith("names:"):
                rest = s.split(":", 1)[1].strip()
                if rest.startswith("["):
                    names = [x.strip().strip("'\"") for x in rest.strip("[]").split(",") if x.strip()]

    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    if not isinstance(names, list) or not names:
        raise ValueError(f"could not parse class names from {path}")

    if path_key:
        root = Path(path_key)
        if not root.is_absolute():
            root = (path.parent / root).resolve()
    val_path = Path(val) if val else root / "images" / "val"
    if not val_path.is_absolute():
        val_path = (root / val_path).resolve()
    labels_path = root / "labels" / "val"
    if not labels_path.is_dir():
        # YOLO layout: images/val -> labels/val sibling under dataset root
        labels_path = val_path.parent.parent / "labels" / val_path.name
    return {"names": names, "root": root, "val_images": val_path, "val_labels": labels_path, "yaml": path}


def yolo_label_to_xyxy(line: str, img_w: int, img_h: int) -> tuple[int, np.ndarray] | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls = int(float(parts[0]))
    cx, cy, w, h = map(float, parts[1:5])
    x1 = (cx - w / 2.0) * img_w
    y1 = (cy - h / 2.0) * img_h
    x2 = (cx + w / 2.0) * img_w
    y2 = (cy + h / 2.0) * img_h
    return cls, np.array([x1, y1, x2, y2], dtype=np.float64)


def parse_kitti_label_line(line: str) -> dict[str, Any] | None:
    """KITTI Tracking label_02: frame tid type trunc occ alpha x1 y1 x2 y2 ..."""
    parts = line.strip().split()
    if len(parts) < 17:
        return None
    return {
        "frame": int(parts[0]),
        "track_id": int(parts[1]),
        "type": parts[2],
        "bbox": np.array(
            [float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])],
            dtype=np.float64,
        ),
    }
