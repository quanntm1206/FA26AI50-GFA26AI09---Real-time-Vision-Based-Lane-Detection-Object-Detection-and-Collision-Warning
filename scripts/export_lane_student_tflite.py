"""phone_lane_ufld_student_protocol_v1 B4: trained UfldV2Student checkpoint -> ONNX (opset 17) -> onnx2tf fp16 TFLite (NHWC).

Run in the WSL export venv (torch CPU + onnx2tf 1.28.8, as b0_spike_export.py):
  ~/e5_export_venv/bin/python scripts/export_lane_student_tflite.py --results /mnt/d/FA26AI71_lane_student/results \
      --runs-root /mnt/d/FA26AI71_lane_student --stage stage2_l0.25 --culane /mnt/e/.../CULane --out <dir>
Candidate = per seed the saved epoch with the best VAL full F1 (protocol "selection"), deployed = best of the seeds.
Validation only; the CULane test list is never read. Parity: 5 VAL images (app crop: rows >= CUT, INTER_LINEAR, BGR/255),
PyTorch vs ONNX vs TFLite fp32 / fp16 logits (max abs diff) and decoded argmax agreement. Model files are not committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "lane"))
from ufldv2_student import IMG_H, IMG_W, UfldV2Student  # noqa: E402
from train_ufldv2_student import preprocess  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select(results: Path, stage: str) -> dict:
    per_seed = {}
    for f in results.glob(f"{stage}_seed*_ep*.json"):
        m = re.match(rf"{re.escape(stage)}_seed(\d+)_(ep\d+)\.json$", f.name)
        d = json.loads(f.read_text())
        s, e, f1 = int(m.group(1)), m.group(2), d["full"]["f1"]
        if s not in per_seed or f1 > per_seed[s]["val_full_f1"]:
            per_seed[s] = {"seed": s, "epoch": e, "val_full_f1": f1, "val_curve_f1": d["curve"]["f1"], "result": str(f)}
    best = max(per_seed.values(), key=lambda r: (r["val_full_f1"], -r["seed"]))
    return {"per_seed": sorted(per_seed.values(), key=lambda r: r["seed"]), "deployed": best}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--stage", default="stage2_l0.25")
    ap.add_argument("--culane", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="ufldv2s800_student")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sel = select(a.results, a.stage)
    d = sel["deployed"]
    ck_p = a.runs_root / f"{a.stage}_seed{d['seed']}" / f"{d['epoch']}.pth"
    ck = torch.load(ck_p, map_location="cpu", weights_only=True)
    m = UfldV2Student(grid=ck["grid"], hidden=ck["hidden"]).eval()
    m.load_state_dict(ck["model"])
    val = [l.split()[0] for l in (a.culane / "list/val.txt").read_text().splitlines() if l.strip()]
    fix = [val[i] for i in np.linspace(0, len(val) - 1, 5).astype(int)]
    xs = np.stack([preprocess(cv2.imread(str(a.culane / f.lstrip("/")))) for f in fix]).astype(np.float32)
    with torch.no_grad():
        ref = m(torch.from_numpy(xs)).numpy()
    onnx_p = a.out / f"{a.name}.onnx"
    torch.onnx.export(m, torch.from_numpy(xs[:1]), onnx_p, input_names=["images"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    rep = {"schema": "lane-student-tflite-export-v1", "selection": sel, "checkpoint": str(ck_p),
           "checkpoint_sha256": sha(ck_p), "grid": ck["grid"], "hidden": ck["hidden"], "input": [1, IMG_H, IMG_W, 3],
           "fixtures": fix, "onnx": {"file": onnx_p.name, "sha256": sha(onnx_p)}, "test_used": False}
    import onnxruntime as ort
    s = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    o = np.concatenate([s.run(None, {"images": xs[i:i + 1]})[0] for i in range(len(xs))])
    rep["onnx"]["maxdiff_vs_torch"] = float(np.abs(o - ref).max())
    import onnx2tf
    from onnx2tf.utils import common_functions as cf
    sample = np.transpose(xs, (0, 2, 3, 1))
    cf.download_test_image_data = lambda: sample
    onnx2tf.onnx2tf.download_test_image_data = lambda: sample
    tf_dir = a.out / f"{a.name}_tf"
    onnx2tf.convert(input_onnx_file_path=str(onnx_p), output_folder_path=str(tf_dir), output_signaturedefs=True,
                    copy_onnx_input_output_names_to_tflite=True, not_use_onnxsim=True, non_verbose=True)
    import tensorflow as tf
    G = ck["grid"]
    split = lambda z: z.reshape(len(z), -1)[:, : 4 * 72 * G].reshape(len(z), 4, 72, G)  # loc logits first (model.split)
    for kind in ("float32", "float16"):
        f = next(tf_dir.glob(f"*_{kind}.tflite"))
        it = tf.lite.Interpreter(model_path=str(f))
        it.allocate_tensors()
        inp, outd = it.get_input_details()[0], it.get_output_details()[0]
        outs = []
        for i in range(len(xs)):
            it.set_tensor(inp["index"], sample[i:i + 1])
            it.invoke()
            outs.append(it.get_tensor(outd["index"]).reshape(1, -1))
        t = np.concatenate(outs).reshape(ref.shape)
        agree = float((split(t).argmax(-1) == split(ref).argmax(-1)).mean())
        rep[kind] = {"file": f.name, "bytes": f.stat().st_size, "sha256": sha(f),
                     "maxdiff_vs_torch": float(np.abs(t - ref).max()), "loc_argmax_agreement": agree}
    ok = rep["onnx"]["maxdiff_vs_torch"] < 1e-3 and rep["float32"]["loc_argmax_agreement"] >= 0.999 \
        and rep["float16"]["loc_argmax_agreement"] >= 0.98
    rep["status"] = "success" if ok else "parity_failed"
    (a.out / f"{a.name}_export_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("status", "onnx", "float32", "float16")}, indent=1))
    print("DEPLOYED", d)


if __name__ == "__main__":
    main()
