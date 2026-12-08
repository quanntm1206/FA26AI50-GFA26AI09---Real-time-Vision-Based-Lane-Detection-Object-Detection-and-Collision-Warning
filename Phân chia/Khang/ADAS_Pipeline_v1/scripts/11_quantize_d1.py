"""phone-fast detector: D1 at 640 (same weights as d1_rfs_960) quantized to int8, and what it costs in accuracy.

  python scripts/11_quantize_d1.py [--calib 256] [--val-n 2000]

1. Static QDQ int8 (onnxruntime.quantization, per-channel weights, Conv only so the box decode stays fp32),
   calibrated on BDD100K *train* images (letterbox 640, as ultralytics predict) — never on val.
2. 7-class mAP50 / mAP50-95 on the first --val-n BDD val images for: .pt @960 (system detector), ONNX fp32 @640,
   ONNX int8 @640 — same ultralytics val call, same images.
Writes d1_640_int8.onnx next to d1_640.onnx and outputs/<utc>_quant_d1/quant.json.
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import file_sha256, load_config  # noqa: E402

SEVEN = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
BDD10 = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]


def letterbox(bgr, s=640):
    h, w = bgr.shape[:2]
    r = min(s / h, s / w)
    nw, nh = round(w * r), round(h * r)
    x = np.full((s, s, 3), 114, np.uint8)
    top, left = round((s - nh) / 2 - 0.1), round((s - nw) / 2 - 0.1)
    x[top : top + nh, left : left + nw] = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    return (x[:, :, ::-1].transpose(2, 0, 1)[None] / 255.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fp32",
        default=os.environ.get("D1_640_ONNX", "{drive}/adas/bench_models/d1_640.onnx"),
    )
    ap.add_argument(
        "--bdd-root",
        default=os.environ.get("BDD_DET_YOLO", "{drive}/d4_work/data/bdd100k_det_yolo"),
    )
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--val-n", type=int, default=2000)
    a = ap.parse_args()
    drive = HERE.anchor.rstrip("\\/")
    fp32, bdd = (
        Path(a.fp32.replace("{drive}", drive)),
        Path(a.bdd_root.replace("{drive}", drive)),
    )
    int8 = fp32.with_name(fp32.stem + "_int8.onnx")

    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    train = sorted((bdd / "images" / "train").glob("*.jpg"))
    rng = np.random.default_rng(17)
    calib = [train[i] for i in rng.choice(len(train), a.calib, replace=False)]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {"images": letterbox(cv2.imread(str(p)))}

    pre = fp32.with_name(fp32.stem + "_pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(
        str(pre),
        str(int8),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv"],
    )
    pre.unlink()

    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = HERE / "outputs" / f"{utc}_quant_d1"
    out.mkdir(parents=True)
    sub = out / "val_subset"
    (sub / "images").mkdir(parents=True)
    (sub / "labels").mkdir()
    for p in sorted((bdd / "images" / "val").glob("*.jpg"))[: a.val_n]:
        (sub / "images" / p.name).hardlink_to(p)
        lb = bdd / "labels" / "val" / (p.stem + ".txt")
        if lb.exists():
            (sub / "labels" / lb.name).hardlink_to(lb)
    yml = out / "val.yaml"
    yml.write_text(
        f"path: {sub.as_posix()}\ntrain: images\nval: images\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(BDD10))
    )

    from ultralytics import YOLO

    cfg = load_config(HERE / "config.yaml")
    res = {
        "calib_images": len(calib),
        "calib_source": "BDD100K train, seed 17",
        "val_images": a.val_n,
        "fp32_sha256": file_sha256(fp32),
        "int8_path": str(int8),
        "int8_sha256": file_sha256(int8),
        "int8_bytes": int8.stat().st_size,
        "fp32_bytes": fp32.stat().st_size,
        "models": {},
    }
    for name, path, sz in (
        ("pt_960", cfg["models"]["detector_pt"], 960),
        ("onnx_fp32_640", str(fp32), 640),
        ("onnx_int8_640", str(int8), 640),
    ):
        m = YOLO(path, task="detect").val(
            data=str(yml),
            imgsz=sz,
            batch=1 if "onnx" in name else 16,
            plots=False,
            verbose=False,
            project=str(out),
            name=name,
        )
        per = {
            BDD10[int(c)]: m.box.class_result(j)
            for j, c in enumerate(m.box.ap_class_index)
        }
        res["models"][name] = {
            "mAP50_7c": float(np.mean([per[c][2] for c in SEVEN])),
            "mAP50_95_7c": float(np.mean([per[c][3] for c in SEVEN])),
            "AP50": {c: float(per[c][2]) for c in SEVEN},
        }
        print(name, json.dumps(res["models"][name]))
    (out / "quant.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "quant.json")


if __name__ == "__main__":
    main()
