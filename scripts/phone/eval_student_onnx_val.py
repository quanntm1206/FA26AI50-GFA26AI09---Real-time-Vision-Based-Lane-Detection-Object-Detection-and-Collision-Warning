"""app_fps_protocol_v1 amendment 1, spike 7 go rule (VAL F1 >= 0.755368): CULane VAL F1 of a lane-student ONNX file (fp32 or the QNN
QDQ u8 / u16 file) through the training / app path of branch lane/exp-ufld-student-gpu: train_ufldv2_student.preprocess (crop, 800x320,
BGR/255, NCHW), ORT CPU, decode_lanes (UfldV2Decoder.kt rule), official evaluator via eval_subset.py. VAL only, test never used.
ORT CPU runs the QDQ graph with the same quantization parameters as the HTP but not bit-exact HTP kernels (reported as such).
  ~/e5_export_venv/bin/python scripts/phone/eval_student_onnx_val.py --onnx <model.onnx> --ref-dir /mnt/e/wt_lane_student/scripts/lane \
      --culane "/mnt/e/Đồ án/data/canonical/CULane" --out <dir> [--limit N]
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--culane", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--curve-list", type=Path, default=Path("/mnt/d/FA26AI71_lane_curve/c0/val_curve.txt"))
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N VAL images only (F1 not comparable)")
    ap.add_argument("--clean", action="store_true", help="apply lane_clean.clean (LaneCleaner.kt mirror, amendment 1d) after decode")
    a = ap.parse_args()
    sys.path.insert(0, str(a.ref_dir))
    import cv2
    import onnxruntime as ort
    import torch
    from train_ufldv2_student import decode_lanes, preprocess
    from ufldv2_student import UfldV2Student
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lane_clean

    model = UfldV2Student(grid=a.grid, hidden=a.hidden).eval()  # only .split() (reshape of the logits) is used, no weights
    names = [ln.split()[0] for ln in (a.culane / "list/val.txt").read_text().splitlines() if ln.strip()]
    if a.limit:
        names = names[: a.limit]
    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    pred = a.out / "predictions"

    def load(n: str) -> np.ndarray:
        img = cv2.imread(str(a.culane / n.lstrip("/")))
        assert img is not None, n
        return preprocess(img)[None].astype(np.float32)

    t0 = time.time()
    chunk = 64  # Executor.map submits every task at once: 9675 x 3 MB tensors would be ~29 GB (OOM kill), so load in bounded chunks
    with ThreadPoolExecutor(4) as ex:
        for c in range(0, len(names), chunk):
            part = names[c: c + chunk]
            for j, (n, x) in enumerate(zip(part, ex.map(load, part))):
                k = c + j
                o = torch.from_numpy(sess.run(None, {inp: x})[0][0])
                p = pred / (n.lstrip("/")[:-4] + ".lines.txt")
                p.parent.mkdir(parents=True, exist_ok=True)
                lanes = decode_lanes(o, model, a.grid)
                if a.clean:
                    lanes = lane_clean.clean(lanes)
                p.write_text("".join(" ".join(f"{u:.2f} {v:.0f}" for u, v in ln) + "\n" for ln in lanes))
                if k % 1000 == 0:
                    print(f"{k}/{len(names)} {time.time() - t0:.0f}s", flush=True)
    lists = [f"full={a.culane / 'list/val.txt'}"] + ([f"curve={a.curve_list}"] if a.curve_list.exists() and not a.limit else [])
    if a.limit:
        sub = a.out / "val_limit.txt"
        sub.write_text("\n".join(names) + "\n")
        lists = [f"full={sub}"]
    res = a.out / "eval.json"
    subprocess.run([sys.executable, str(a.ref_dir / "eval_subset.py"), "--pred", str(pred), "--lists", *lists, "--out", str(res)], check=True)
    rep = {"onnx": str(a.onnx), "onnx_sha256": sha256(a.onnx), "images": len(names), "limit": a.limit, "lane_clean": a.clean, "runtime": f"onnxruntime {ort.__version__} CPU",
           "note": "QDQ on ORT CPU: same quant params as the HTP, not bit-exact HTP kernels", "seconds": round(time.time() - t0),
           "eval": json.loads(res.read_text())}
    (a.out / "val_f1.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep["eval"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
