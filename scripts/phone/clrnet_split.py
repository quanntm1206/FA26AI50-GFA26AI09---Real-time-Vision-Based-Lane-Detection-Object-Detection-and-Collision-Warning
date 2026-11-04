"""Split CLRNet ONNX at the 3 FPN outputs (phone_lane_fps_protocol_v1 clrnet*_split_gpu):
backbone+neck (-> TFLite fp16, GPU delegate) and head (ONNX fp32, ORT CPU; GridSample/ScatterND stay here).

  python scripts/phone/clrnet_split.py --model clrnet-r18-e5-640x256.onnx --input-wh 640 256 --out <dir>
Checks: head(bn(x)) == full(x) on 5 random inputs (max abs err printed), writes split_meta.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import utils

CUTS = [f"/neck/fpn_convs.{i}/conv/Conv_output_0" for i in range(3)]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input-wh", type=int, nargs=2, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    g = onnx.load(str(a.model)).graph
    inp, outp = g.input[0].name, g.output[0].name
    names = {o for n in g.node for o in n.output}
    assert all(c in names for c in CUTS), "cut tensors missing"
    stem = a.model.stem
    bn, head = a.out / f"{stem}.bn.onnx", a.out / f"{stem}.head.onnx"
    utils.extract_model(str(a.model), str(bn), [inp], CUTS)
    utils.extract_model(str(a.model), str(head), CUTS, [outp])
    so = ort.SessionOptions()
    full = ort.InferenceSession(str(a.model), so, providers=["CPUExecutionProvider"])
    sb = ort.InferenceSession(str(bn), so, providers=["CPUExecutionProvider"])
    sh = ort.InferenceSession(str(head), so, providers=["CPUExecutionProvider"])
    w, h = a.input_wh
    rng = np.random.default_rng(17)
    err = 0.0
    for _ in range(5):
        x = rng.random((1, 3, h, w), dtype=np.float32)
        ref = full.run(None, {inp: x})[0]
        feats = sb.run(None, {inp: x})
        got = sh.run(None, dict(zip(CUTS, feats)))[0]
        err = max(err, float(np.abs(ref - got).max()))
    shapes = {c: list(f.shape) for c, f in zip(CUTS, feats)}
    meta = {"model": a.model.name, "sha256": sha(a.model), "input": inp, "output": outp, "cuts": CUTS, "cut_shapes": shapes,
            "bn": bn.name, "bn_sha256": sha(bn), "head": head.name, "head_sha256": sha(head),
            "head_inputs": [i.name for i in sh.get_inputs()], "recompose_max_abs_err": err,
            "head_ops": sorted({n.op_type for n in onnx.load(str(head)).graph.node}),
            "bn_ops": sorted({n.op_type for n in onnx.load(str(bn)).graph.node})}
    (a.out / "split_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("cut_shapes", "recompose_max_abs_err", "bn_ops", "head_ops")}, indent=1))


if __name__ == "__main__":
    main()
