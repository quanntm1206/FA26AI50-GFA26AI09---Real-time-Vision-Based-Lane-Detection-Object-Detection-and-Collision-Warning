"""Shared helpers, statuses and thresholds for the Triết/Khang handoff gates (stdlib only)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema_lite import validate

PACKAGE = Path(__file__).resolve().parents[1]
CONTRACTS = PACKAGE / "contracts"
PROTOCOL = PACKAGE / "protocol" / "train_protocol_v1.json"
TRACKING_PROTOCOL_FILE = PACKAGE / "protocol" / "tracking_protocol_v2.json"
REGISTRY_FILE = PACKAGE / "protocol" / "dataset_registry_v1.json"
ASSIGNMENT = PACKAGE / "protocol" / "machine_assignment_v1.json"
MACHINE_ROLES = ("machine_1_light", "machine_2_medium", "machine_3_heavy")

PASS, FAIL, PENDING, PROVISIONAL = "PASS", "FAIL", "PENDING", "PROVISIONAL"

# All numeric acceptance thresholds live here (mirrored in REQUIREMENTS.md; tests assert the mirror).
THRESHOLDS = {
    "model_total_p95_ms_max": 12.0,
    "throughput_fps_min": 29.5,
    "dropped_frame_ratio_max": 0.01,
    "e2e_p95_ms_max": 66.0,
    "peak_vram_mb_max": 8192.0,
    "depth_every_n": 3,
    "source_fps": 30.0,
    "stale_ms": 300.0,
    "bbox_tolerance_px": 2.0,
    "track_id_ratio_min": 0.95,
    "median_track_length_min": 5,
    "seg_mask_ratio_min": 0.90,
    "final_gpu_substring": "4060",
}
DET_MODELS = ("yolov10s", "yolo11s", "yolov8s")
SEG_MODELS = ("yolo11s-seg", "yolov8s-seg")
VT_MODELS = ("yolo11s-cls-car", "yolo11s-cls-truck")  # vehicle body-type classifiers per detector class (VTC-01)
VT_PROTOCOL = PACKAGE / "protocol" / "vehicle_type_protocol_v1.json"
BDD_CLASSES = ("pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign")
SEG_CLASSES = BDD_CLASSES[:8]
ULTRALYTICS_PIN = "8.4.171"


@dataclass
class Result:
    req: str
    status: str
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"req": self.req, "status": self.status, "details": self.details}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


TRACKING_PROTOCOL = load_json(TRACKING_PROTOCOL_FILE)


def tracking_detector_imgsz() -> int:
    return int(TRACKING_PROTOCOL["detector"]["inference"]["imgsz"])


def tracking_detector_conf() -> float:
    return float(TRACKING_PROTOCOL["detector"]["inference"]["conf"])


def tracking_detector_half() -> bool:
    return bool(TRACKING_PROTOCOL["detector"]["inference"]["half"])


def tracking_tracker_name() -> str:
    return str(TRACKING_PROTOCOL["tracker"]["name"])


def tracking_tracker_config_sha() -> str:
    return str(TRACKING_PROTOCOL["tracker"]["config_sha256"])


def tracking_mask_settings() -> dict:
    return dict(TRACKING_PROTOCOL["masks"])


def tracking_selection_split() -> list[str]:
    return list(TRACKING_PROTOCOL["evaluation"]["selection_split"])


def tracking_report_split() -> list[str]:
    return list(TRACKING_PROTOCOL["evaluation"]["report_split"])


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{n}: invalid JSON ({exc.msg})") from exc
    return rows


def schema(name: str) -> dict:
    return load_json(CONTRACTS / f"{name}.schema.json")


def schema_errors(value: Any, name: str, limit: int = 5) -> list[str]:
    return validate(value, schema(name))[:limit]


def class_mapping() -> dict:
    return load_json(CONTRACTS / "class_mapping_v1.json")["bdd_to_broad"]


def accepted_protocol_shas() -> set[str]:
    proto = load_json(PROTOCOL)
    return {sha256(PROTOCOL), proto["inherits"]["sha256"]}


def insseg_pack_sha() -> str:
    return load_json(REGISTRY_FILE)["packs"]["bdd100k_insseg_yolo_v1"]["sha256"]


DET_PACK_KEY = "bdd100k_det_yolo_v2"  # v1 is INVALID: it has no pedestrian/motorcycle/bicycle boxes (see the registry)


def det_pack_sha() -> str:
    return load_json(REGISTRY_FILE)["packs"][DET_PACK_KEY]["sha256"]


def vt_head(model: str) -> dict:
    """protocol/vehicle_type_protocol_v1.json head for a run name (yolo11s-cls-car -> heads.car)."""
    heads = load_json(VT_PROTOCOL)["heads"]
    return next(h for h in heads.values() if h["run_name"] == model)


def vt_pack_sha(model: str) -> str:
    return load_json(REGISTRY_FILE)["packs"][vt_head(model)["pack_registry_key"]]["sha256"]


def role_vt_models(role: str) -> tuple[str, ...]:
    if role in MACHINE_ROLES:
        return tuple(m for m in VT_MODELS if m in load_json(ASSIGNMENT)["machines"][role]["train"])
    return VT_MODELS


def role_models(role: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(detection models, segmentation models) a role must deliver: all five for 'triet', the assigned ones per machine."""
    if role in MACHINE_ROLES:
        train = load_json(ASSIGNMENT)["machines"][role]["train"]
        return tuple(m for m in DET_MODELS if m in train), tuple(m for m in SEG_MODELS if m in train)
    return DET_MODELS, SEG_MODELS


def gpu_name(sub: Path) -> str | None:
    p = sub / "env" / "gate_env.json"
    if not p.is_file():
        return None
    try:
        return load_json(p).get("info", {}).get("gpu_name")
    except (json.JSONDecodeError, OSError):
        return None


def final_or_provisional(sub: Path, ok: bool, details: list[str], req: str) -> Result:
    """PASS only when measured on the final machine; same numbers elsewhere are PROVISIONAL."""
    if not ok:
        return Result(req, FAIL, details)
    name = gpu_name(sub)
    if name and THRESHOLDS["final_gpu_substring"] in name:
        return Result(req, PASS, details + [f"final machine: {name}"])
    return Result(req, PROVISIONAL, details + [f"thresholds met on '{name}', not the final RTX 4060 laptop"])
