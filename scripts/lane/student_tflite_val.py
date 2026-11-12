"""phone_lane_ufld_student_protocol_v1 G2prime: CULane VAL predictions from the exported fp16 TFLite student (the deployed file).

Same input path as training / the app (rows >= CUT, INTER_LINEAR 800x320, BGR/255, NHWC) and the same decode as
UfldV2Decoder.kt (train_ufldv2_student.decode_lanes). VAL only; the test list is rejected.
  ~/e5_export_venv/bin/python scripts/lane/student_tflite_val.py --tflite <x_float16.tflite> --culane <CULane> --out <dir>
Then score with scripts/lane/eval_subset.py (official evaluator).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ufldv2_student import decode_lanes, preprocess  # noqa: E402
from ufldv2_student import UfldV2Student  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", type=Path, required=True)
    ap.add_argument("--culane", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", default="list/val.txt")
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--allow-test-once", type=Path, help="lane_test_once_protocol_v1.json; only scripts/lane/test_once_lane.sh passes it")
    a = ap.parse_args()
    if "test" in a.list:  # CULane test only through the pre-registered one-shot run
        assert a.allow_test_once and a.allow_test_once.name == "lane_test_once_protocol_v1.json" and a.allow_test_once.exists(), a.list
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=a.threads)
    it.allocate_tensors()
    inp, outd = it.get_input_details()[0], it.get_output_details()[0]
    class Splitter:  # decode_lanes only needs .split(), which only reads .grid
        grid = a.grid
        split = UfldV2Student.split

    splitter = Splitter()
    names = [l.split()[0] for l in (a.culane / a.list).read_text().splitlines() if l.strip()][: a.max_images]
    pred = a.out / "predictions"
    t0 = time.time()
    for k, n in enumerate(names):
        x = preprocess(cv2.imread(str(a.culane / n.lstrip("/")))).transpose(1, 2, 0)[None].astype(np.float32)
        it.set_tensor(inp["index"], x)
        it.invoke()
        o = torch.from_numpy(it.get_tensor(outd["index"]).reshape(-1).copy())
        p = pred / (n.lstrip("/")[:-4] + ".lines.txt")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(" ".join(f"{u:.2f} {v:.0f}" for u, v in ln) + "\n" for ln in decode_lanes(o, splitter, a.grid)))
        if k % 1000 == 0:
            print(f"{k}/{len(names)} {time.time() - t0:.0f}s", flush=True)
    meta = {"tflite": a.tflite.name, "sha256": hashlib.sha256(a.tflite.read_bytes()).hexdigest(), "list": a.list,
            "n_images": len(names), "threads": a.threads}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("PREDICT DONE", meta)


if __name__ == "__main__":
    main()
