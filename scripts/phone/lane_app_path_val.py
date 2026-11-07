"""phone_lane_fps_protocol_v1 gate G2 / int8 640: CULane VAL predictions through the app lane path, and int8 PTQ.

  # predictions (Windows venv, CPU EP), writes <out>/predictions/**/*.lines.txt + val_images.txt + meta.json + DONE
  python scripts/phone/lane_app_path_val.py predict --model clrnet-r18.onnx --input-wh 800 320 --culane-root <CULane> --out <dir>
  # official evaluator (WSL conda env adas-lane-baselines)
  python scripts/phone/lane_app_path_val.py evaluate --culane-root /mnt/e/.../CULane --out <dir>
  # int8 backbone_neck PTQ (same recipe as gc_int8_clrnet_20261015 quantize_clrnet_v3.py, input size as a parameter)
  python scripts/phone/lane_app_path_val.py quantize --model clrnet-r18-e5-640x256.onnx --input-wh 640 256 --culane-root <CULane> --out <dir>

App path = adas_baselines.app.phone_lane.clrnet_lanes: CULane frame is the full crop (top 0, ch H), skip the top CUT rows,
resize (INTER_LINEAR) to input_wh, /255, CHW; ClrnetDecoder-equivalent decode (conf 0.4, NMS, top-4) mapped back to 1640x590.
No CULane test list is ever read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adas_baselines.app.phone_lane import clrnet_lanes  # noqa: E402
from adas_baselines.lane.rv3 import clrnet_decode as CD  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def imread(p: Path) -> np.ndarray:
    """cv2.imread fails on non-ASCII Windows paths (E:\Đồ án): decode from bytes."""
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return img


def val_fields(root: Path) -> list[str]:
    return [l.split()[0] for l in (root / "list" / "val.txt").read_text().splitlines() if l.strip()]


def lines_txt(lanes: list[dict]) -> str:
    out = []
    for ln in lanes:
        pts = [p for p in np.asarray(ln["pts"], dtype=np.float64) if np.isfinite(p).all()]
        if len(pts) >= 2:
            out.append(" ".join(f"{x:.3f} {y:.3f}" for x, y in pts))
    return ("\n".join(out) + "\n") if out else ""


CUTS = [f"/neck/fpn_convs.{i}/conv/Conv_output_0" for i in range(3)]


class SplitSession:
    """sess.run(None, {"images": x}) for bn TFLite (NHWC, outputs = FPN cuts 0..2) + head ONNX session."""

    def __init__(self, tflite: Path, head):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
        self.it = Interpreter(model_path=str(tflite), num_threads=1)
        self.it.allocate_tensors()
        self.ind, self.outd = self.it.get_input_details(), self.it.get_output_details()
        self.head = head

    def run(self, _names, feeds):
        x = feeds["images"]
        self.it.set_tensor(self.ind[0]["index"], x.transpose(0, 2, 3, 1).copy())
        self.it.invoke()
        feats = [self.it.get_tensor(d["index"]).transpose(0, 3, 1, 2) for d in self.outd]
        return self.head.run(None, dict(zip(CUTS, feats)))


def predict(a) -> None:
    import onnxruntime as ort

    out: Path = a.out
    if a.list == "list/val.txt":
        fields = val_fields(a.culane_root)
    else:  # student distill teacher (phone_lane_ufld_student_protocol_v1 stage2): train_gt only, never test
        assert "test" not in a.list, a.list
        fields = [l.split()[0] for l in (a.culane_root / a.list).read_text().splitlines() if l.strip()]
    if a.max_images:
        fields = fields[: a.max_images]
    wh = (a.input_wh[0], a.input_wh[1])
    local = __import__("threading").local()

    def sess():
        s = getattr(local, "s", None)
        if s is None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            s = ort.InferenceSession(str(a.model), so, providers=["CPUExecutionProvider"])
            if a.split_bn:  # protocol v3: bn = fp16 TFLite (CPU interpreter), --model = head ONNX
                s = SplitSession(a.split_bn, s)
            local.s = s
        return s

    def one(f: str) -> None:
        img = imread(a.culane_root / f.lstrip("/"))
        lanes = clrnet_lanes(sess(), img, 0, img.shape[0], input_wh=wh)
        p = out / "predictions" / Path(f.lstrip("/")).with_suffix(".lines.txt")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(lines_txt(lanes), encoding="utf-8")

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(one, fields)):
            if i % 1000 == 0:
                print(f"{i}/{len(fields)} {time.time() - t0:.0f}s", flush=True)
    (out / "val_images.txt").write_text("\n".join(fields) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"model": a.model.name, "sha256": sha(a.model), "input_wh": wh,
                                               "n_images": len(fields), "split": a.list, "provider": "CPU"}, indent=1))
    (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    print("PREDICT DONE", len(fields), f"{time.time() - t0:.0f}s")


def evaluate(a) -> None:
    # official evaluator through this repo's scripts/lane/eval_subset.py (no import from another worktree)
    import os
    os.environ.setdefault("CULANE_ROOT", str(a.culane_root))
    sys.path.insert(0, str(ROOT / "scripts" / "lane"))
    import eval_subset

    out: Path = a.out
    assert (out / "DONE").exists()
    e = eval_subset.run_eval(out / "predictions", out / "val_images.txt")
    r = {"precision": e["precision"], "recall": e["recall"], "f_measure": e["f1"], "true_positives": e["tp"],
         "false_positives": e["fp"], "false_negatives": e["fn"]}
    (out / "val_f1.json").write_text(json.dumps(r, indent=1))
    print(out.name, r)


def quantize(a) -> None:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    train = [l.split()[0] for l in (a.culane_root / "list" / "train_gt.txt").read_text().splitlines() if l.strip()]
    calib = random.Random(17).sample(train, 500)
    (out / "calib_files.txt").write_text("\n".join(calib) + "\n", encoding="utf-8")
    files = [a.culane_root / f.lstrip("/") for f in calib]
    assert all(f.exists() for f in files)
    w, h = a.input_wh

    class Reader(CalibrationDataReader):
        def __init__(self, name):
            self.name, self.i = name, 0

        def get_next(self):
            if self.i >= len(files):
                return None
            img = imread(files[self.i])
            H = img.shape[0]
            c0 = int(round(CD.CUT * H / CD.ORI_H))
            x = cv2.resize(img[c0:H], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            self.i += 1
            return {self.name: x.transpose(2, 0, 1)[None]}

        def rewind(self):
            self.i = 0

    pre = out / "pre.onnx"
    quant_pre_process(str(a.model), str(pre), skip_symbolic_shape=True)
    g = onnx.load(str(pre), load_external_data=False).graph
    heads = [n.name for n in g.node if n.name.startswith("/heads/")]
    dst = out / f"{a.model.stem}.int8.backbone_neck.onnx"
    quantize_static(str(pre), str(dst), Reader(g.input[0].name), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8, calibrate_method=CalibrationMethod.MinMax,
                    extra_options={"ActivationSymmetric": False, "WeightSymmetric": True}, nodes_to_exclude=heads)
    meta = {"recipe": "backbone_neck MinMax QDQ per-channel (gc_int8_clrnet_20261015 v3)", "fp32": a.model.name,
            "fp32_sha256": sha(a.model), "input_wh": [w, h], "calib": "random.Random(17).sample(train_gt.txt, 500)",
            "calib_list_sha256": sha(out / "calib_files.txt"), "n_head_nodes_excluded": len(heads),
            "file": dst.name, "sha256": sha(dst), "size_mb": round(dst.stat().st_size / 1e6, 2)}
    (out / "quantize_meta.json").write_text(json.dumps(meta, indent=1))
    pre.unlink()
    print("QUANT DONE", meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("predict", "evaluate", "quantize"))
    ap.add_argument("--model", type=Path)
    ap.add_argument("--input-wh", type=int, nargs=2, default=(800, 320))
    ap.add_argument("--culane-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--list", default="list/val.txt", help="list relative to the CULane root (train_gt for the teacher)")
    ap.add_argument("--split-bn", type=Path, help="bn fp16 TFLite; --model is then the head ONNX")
    a = ap.parse_args()
    {"predict": predict, "evaluate": evaluate, "quantize": quantize}[a.cmd](a)


if __name__ == "__main__":
    main()
