"""Compare the backbone+neck TFLite (onnx2tf, NHWC) with the ONNX bn part and the full CLRNet through the ONNX head.

  python scripts/phone/clrnet_split_check.py --split-dir <dir with split_meta.json> --tflite <bn_float16.tflite> [--images a.jpg ...]
Prints, per TFLite output, which ONNX cut it matches (shape + max abs err) and the full-model prediction error when the
TFLite features (transposed to NCHW) are fed into the ONNX head. Writes tflite_check.json next to the tflite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # tensorflow fallback
    from tensorflow.lite.python.interpreter import Interpreter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--tflite", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    meta = json.loads((a.split_dir / "split_meta.json").read_text())
    so = ort.SessionOptions()
    bn = ort.InferenceSession(str(a.split_dir / meta["bn"]), so, providers=["CPUExecutionProvider"])
    head = ort.InferenceSession(str(a.split_dir / meta["head"]), so, providers=["CPUExecutionProvider"])
    it = Interpreter(model_path=str(a.tflite))
    it.allocate_tensors()
    ind, outd = it.get_input_details(), it.get_output_details()
    _, c, h, w = bn.get_inputs()[0].shape
    rng = np.random.default_rng(17)
    res = {"tflite_input": [list(map(int, d["shape"])) for d in ind],
           "tflite_outputs": [{"name": d["name"], "shape": list(map(int, d["shape"]))} for d in outd]}
    feat_err, pred_err, mapping = 0.0, 0.0, None
    for _ in range(a.n):
        x = rng.random((1, c, h, w), dtype=np.float32)
        ref = bn.run(None, {meta["input"]: x})
        it.set_tensor(ind[0]["index"], x.transpose(0, 2, 3, 1).copy())
        it.invoke()
        outs = [it.get_tensor(d["index"]).transpose(0, 3, 1, 2) for d in outd]
        if mapping is None:  # map each ONNX cut to the TFLite output with the same NCHW shape and least error
            mapping = []
            for r in ref:
                cands = [j for j, o in enumerate(outs) if o.shape == r.shape and j not in mapping]
                mapping.append(min(cands, key=lambda j: float(np.abs(outs[j] - r).max())))
        feats = [outs[j] for j in mapping]
        feat_err = max(feat_err, max(float(np.abs(f - r).max()) for f, r in zip(feats, ref)))
        p_ref = head.run(None, dict(zip(meta["cuts"], ref)))[0]
        p_tfl = head.run(None, dict(zip(meta["cuts"], feats)))[0]
        pred_err = max(pred_err, float(np.abs(p_ref - p_tfl).max()))
    res.update({"cut_to_tflite_output": mapping, "feature_max_abs_err": feat_err, "pred_max_abs_err": pred_err})
    (a.tflite.parent / "tflite_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
