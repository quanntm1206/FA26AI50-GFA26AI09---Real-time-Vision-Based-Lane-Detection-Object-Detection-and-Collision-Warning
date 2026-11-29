"""Static int8 (QDQ) quantisation of the phone YOLOv8s-A73 ONNX + parity vs fp32 (research prototype).

Calibration: frames sampled from a DEV A73 session video (not the demo clip); parity on a disjoint set of
frames from another session. Reuses letterbox/decode/iou from export_phone_models.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from export_phone_models import decode, iou, letterbox, sample_frames, to_tensor


class FrameReader(CalibrationDataReader):
    def __init__(self, frames, size, input_name):
        self._it = iter([{input_name: to_tensor(letterbox(f, size))} for f in frames])

    def get_next(self):
        return next(self._it, None)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--calib-video", type=Path, required=True)
    ap.add_argument("--parity-video", type=Path, required=True)
    ap.add_argument("--calib-frames", type=int, default=120)
    ap.add_argument("--parity-frames", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import onnxruntime as ort

    args.out.mkdir(parents=True, exist_ok=True)
    pre = args.out / f"yolov8s_a73_{args.imgsz}_pre.onnx"
    quant_pre_process(str(args.fp32), str(pre))
    name = ort.InferenceSession(str(args.fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    calib = sample_frames(args.calib_video, args.calib_frames)
    q = args.out / f"yolov8s_a73_{args.imgsz}_int8conv.onnx"
    quantize_static(
        str(pre), str(q), FrameReader(calib, args.imgsz, name),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        per_channel=True,
        # only Conv: quantising the detect-head Concat/Mul mixes box pixels (0-320) with class scores (0-1)
        # in one scale and destroyed parity (43 % match in the first attempt)
        op_types_to_quantize=["Conv"],
    )
    s32 = ort.InferenceSession(str(args.fp32), providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(q), providers=["CPUExecutionProvider"])
    tp = n_ref = 0
    for f in sample_frames(args.parity_video, args.parity_frames):
        x = to_tensor(letterbox(f, args.imgsz))
        ref = decode(s32.run(None, {name: x})[0])
        got = decode(s8.run(None, {name: x})[0])
        n_ref += len(ref)
        for b in ref:
            same = got[got[:, 5] == b[5]] if len(got) else got
            tp += max((iou(b, o) for o in same), default=0.0) >= 0.5
    rate = tp / n_ref if n_ref else None
    res = {
        "fp32": str(args.fp32), "fp32_sha256": sha(args.fp32), "int8": q.name, "int8_sha256": sha(q),
        "int8_bytes": q.stat().st_size, "calib_video": args.calib_video.name, "parity_video": args.parity_video.name,
        "parity_boxes_fp32": n_ref, "parity_match_iou_ge_0_5": int(tp), "parity_match_rate": rate,
        "parity_pass": bool(rate is not None and rate >= 0.90),
        "note": "research prototype; int8 parity measured against fp32 detections (not ground truth)",
    }
    (args.out / "int8_parity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0 if res["parity_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
