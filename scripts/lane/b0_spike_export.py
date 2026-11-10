"""B0 spike: random-init UfldV2Student -> ONNX (opset 17) -> onnx2tf fp16 TFLite (NHWC), for the A73 GPU delegate check.

Run in the WSL export venv (torch CPU + onnx2tf 1.28.8):
  ~/e5_export_venv/bin/python scripts/lane/b0_spike_export.py --out /mnt/d/FA26AI71_lane_phone/b0_spike [--grid 100 --hidden 2048]
Prints model params, file sizes and sha256; checks ONNX vs PyTorch (CPU onnxruntime if present) and TFLite fp32 vs PyTorch.
Model files are not committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ufldv2_student import IMG_H, IMG_W, UfldV2Student  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--name", default="ufldv2s800_spike")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    m = UfldV2Student(grid=a.grid, hidden=a.hidden).eval()
    x = torch.rand(1, 3, IMG_H, IMG_W)
    with torch.no_grad():
        ref = m(x).numpy()
    onnx_p = a.out / f"{a.name}.onnx"
    torch.onnx.export(m, x, onnx_p, input_names=["images"], output_names=["logits"], opset_version=17, dynamo=False)
    rep = {"params": sum(p.numel() for p in m.parameters()), "grid": a.grid, "hidden": a.hidden,
           "onnx": str(onnx_p), "onnx_sha256": sha(onnx_p), "out_len": int(ref.shape[1])}
    try:
        import onnxruntime as ort
        o = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})[0]
        rep["onnx_vs_torch_maxdiff"] = float(np.abs(o - ref).max())
    except ImportError:
        rep["onnx_vs_torch_maxdiff"] = None
    tf_dir = a.out / f"{a.name}_tf"
    # onnx2tf 1.28.8 downloads a sample image set for image-like inputs (fails offline / blocked): feed a local random set
    import onnx2tf
    from onnx2tf.utils import common_functions as cf
    sample = np.random.default_rng(17).random((20, 128, 128, 3), dtype=np.float32)
    cf.download_test_image_data = lambda: sample
    onnx2tf.onnx2tf.download_test_image_data = lambda: sample
    onnx2tf.convert(input_onnx_file_path=str(onnx_p), output_folder_path=str(tf_dir), output_signaturedefs=True,
                    copy_onnx_input_output_names_to_tflite=True, not_use_onnxsim=True, non_verbose=True)
    for f in sorted(tf_dir.glob("*.tflite")):
        rep[f.name] = {"bytes": f.stat().st_size, "sha256": sha(f)}
    f32 = next(tf_dir.glob("*_float32.tflite"))
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(f32))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    it.set_tensor(inp["index"], np.transpose(x.numpy(), (0, 2, 3, 1)).astype(np.float32))  # NHWC
    it.invoke()
    t = it.get_tensor(it.get_output_details()[0]["index"])
    rep["tflite_f32_input_shape"] = [int(v) for v in inp["shape"]]
    rep["tflite_f32_vs_torch_maxdiff"] = float(np.abs(t.reshape(ref.shape) - ref).max())
    (a.out / f"{a.name}_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
