"""Recover UfldV2Student weights from the exported fp32 ONNX (BN folded into the conv) (app_fps_protocol_v1 amendment_12 D1 init).

Step 1 (any python with onnx + onnxruntime):  student_onnx_to_torch.py extract --onnx ufldv2s800_student.onnx --npz w.npz
  -> conv weights / biases in graph order, fc.1 / fc.3, plus 8 random inputs (seed 0) and the ONNX logits for them.
Step 2 (python with torch):                   student_onnx_to_torch.py build --npz w.npz --out init.pth [--grid 100 --hidden 512]
  -> each torch conv (module order) takes the first unused ONNX conv of the same weight shape; BN = identity carrying the folded bias
  (gamma 1, beta = bias, mean 0, var 1 - eps); parity max |logit| difference on the 8 inputs must be <= 1e-3 (else exit 1).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def extract(a) -> int:
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    m = onnx.load(str(a.onnx))
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    arrays = {}
    k = 0
    for n in m.graph.node:
        if n.op_type == "Conv":
            arrays[f"conv{k}_w"] = init[n.input[1]]
            arrays[f"conv{k}_b"] = init[n.input[2]] if len(n.input) > 2 else np.zeros(init[n.input[1]].shape[0], np.float32)
            k += 1
    for name in ("fc.1.weight", "fc.1.bias", "fc.3.weight", "fc.3.bias"):
        arrays[name] = init[name]
    rng = np.random.default_rng(0)
    x = rng.random((8, 3, 320, 800), dtype=np.float32)
    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    y = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i:i + 1]})[0] for i in range(8)])
    np.savez(a.npz, n_conv=k, x=x, y=y, **arrays)
    print(f"{k} convs, logits {y.shape}")
    return 0


def build(a) -> int:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ufldv2_student import UfldV2Student

    z = np.load(a.npz)
    model = UfldV2Student(grid=a.grid, hidden=a.hidden).eval()
    onnx_convs = [(z[f"conv{i}_w"], z[f"conv{i}_b"]) for i in range(int(z["n_conv"]))]
    used = [False] * len(onnx_convs)
    mods = dict(model.named_modules())
    sd = model.state_dict()
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Conv2d):
            continue
        j = next(i for i, (w, _) in enumerate(onnx_convs) if not used[i] and tuple(w.shape) == tuple(mod.weight.shape))
        used[j] = True
        w, b = onnx_convs[j]
        sd[f"{name}.weight"] = torch.from_numpy(w.copy())
        if mod.bias is not None:
            sd[f"{name}.bias"] = torch.from_numpy(b.copy())
            continue
        # the BN after this conv: backbone.<k> (conv1 -> bn1 in the stem, convN -> bnN in a block, downsample.0 -> downsample.1)
        if name == "backbone.0":
            bn = "backbone.1"
        elif name.endswith("downsample.0"):
            bn = name[:-1] + "1"
        else:
            bn = name.replace("conv", "bn")
        assert isinstance(mods[bn], torch.nn.BatchNorm2d), bn
        eps = mods[bn].eps
        sd[f"{bn}.weight"] = torch.ones_like(sd[f"{bn}.weight"])
        sd[f"{bn}.bias"] = torch.from_numpy(b.copy())
        sd[f"{bn}.running_mean"] = torch.zeros_like(sd[f"{bn}.running_mean"])
        sd[f"{bn}.running_var"] = torch.full_like(sd[f"{bn}.running_var"], 1.0 - eps)
    assert all(used), "unused ONNX convs"
    for name in ("fc.1.weight", "fc.1.bias", "fc.3.weight", "fc.3.bias"):
        sd[name] = torch.from_numpy(z[name].copy())
    model.load_state_dict(sd)
    with torch.no_grad():
        y = model(torch.from_numpy(z["x"])).numpy()
    diff = float(np.abs(y - z["y"]).max())
    print(f"parity max |dlogit| = {diff:.3g} (gate <= 1e-3)")
    if diff > 1e-3:
        return 1
    torch.save({"model": model.state_dict(), "grid": a.grid, "hidden": a.hidden, "epoch": -1, "source": str(a.npz), "parity": diff}, a.out)
    return 0


def export(a) -> int:
    """Checkpoint -> fp32 ONNX with the shipped interface (input images 1x3x320x800, output logits, opset 17, legacy exporter)."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ufldv2_student import IMG_H, IMG_W, UfldV2Student

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = UfldV2Student(grid=ck["grid"], hidden=ck["hidden"]).eval()
    model.load_state_dict(ck["model"])
    x = torch.zeros(1, 3, IMG_H, IMG_W)
    torch.onnx.export(model, x, str(a.onnx), input_names=["images"], output_names=["logits"], opset_version=17, dynamo=False)
    print(f"wrote {a.onnx}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--onnx", type=Path, required=True)
    e.add_argument("--npz", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--npz", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--grid", type=int, default=100)
    b.add_argument("--hidden", type=int, default=512)
    x = sub.add_parser("export")
    x.add_argument("--ckpt", type=Path, required=True)
    x.add_argument("--onnx", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"extract": extract, "build": build, "export": export}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
