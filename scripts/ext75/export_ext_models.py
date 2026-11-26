"""addendum 75c: ONNX files of the other projects' models for the on-device latency bench (BenchActivity op_fp32_cpu, ORT CPU EP).

Vehicle-CV-ADAS: yolov10n.pt (the COCO weights its tier-A run used) -> ONNX at its native 640 x 640 (Ultralytics export, opset 17, static).
self-driving-ish: its own ONNX files are used as shipped (YOLOX-nano, UFLD v1 CULane 288 x 800, LapDepth), only listed here with sha256.

  python scripts/ext75/export_ext_models.py --out /mnt/f/ext75/phone_models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

SDI = Path("/mnt/f/ext75/sdi_models/resource/model")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    f = Path(YOLO("/mnt/f/ext75/models/yolov10n.pt").export(format="onnx", imgsz=640, opset=17, dynamic=False, simplify=False))
    dst = a.out / "vca_yolov10n_640.onnx"
    shutil.move(str(f), dst)
    out = {"vca_yolov10n_640.onnx": sha(dst)}
    for p in sorted(SDI.glob("*.onnx")):
        out[p.name] = sha(p)
    (a.out / "manifest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
