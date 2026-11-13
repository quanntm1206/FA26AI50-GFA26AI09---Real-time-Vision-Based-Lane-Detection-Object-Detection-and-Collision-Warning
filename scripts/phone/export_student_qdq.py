"""app_fps_protocol_v1 amendment 1, spike 7: the UFLDv2 lane student (ONNX fp32, NCHW 1x3x320x800) as a QDQ model for the Qualcomm
HTP through onnxruntime's QNN execution provider (onnxruntime.quantization.execution_providers.qnn.get_qnn_qdq_config).

Calibration: 300 CULane *train* images (list/train_gt.txt, random.Random(17).sample), the training / app input path of branch
lane/exp-ufld-student-gpu (train_ufldv2_student.preprocess: rows >= 270, INTER_LINEAR 800x320, BGR/255). VAL / test are not used.
Reports the max |diff| of the QDQ model vs the fp32 ONNX (ORT CPU) on 20 other train images and the loc-argmax agreement.
  ~/e5_export_venv/bin/python scripts/phone/export_student_qdq.py --onnx <ufldv2s800_student.onnx> --culane <CULane> \
      --ref-dir <dir with train_ufldv2_student.py + ufldv2_student.py of the branch> --out <dir> [--act u8|u16]
"""
import argparse
import hashlib
import json
import random
import sys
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
    ap.add_argument("--culane", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--act", choices=["u8", "u16"], default="u8")
    ap.add_argument("--name", default="ufldv2s800_student", help="output stem, e.g. ufldv2s640_student for the 640x256 student")
    ap.add_argument("--per-channel", action="store_true", help="per-channel weight scales (Conv / Gemm), file suffix _pc")
    a = ap.parse_args()
    sys.path.insert(0, str(a.ref_dir))
    import cv2
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model
    from train_ufldv2_student import preprocess

    lines = [ln.split()[0].lstrip("/") for ln in (a.culane / "list/train_gt.txt").read_text().splitlines() if ln.strip()]
    pick = random.Random(17).sample(lines, a.n_calib + 20)
    calib, check = pick[: a.n_calib], pick[a.n_calib:]
    inp_name = onnx.load(str(a.onnx), load_external_data=False).graph.input[0].name

    def tensor(rel: str) -> np.ndarray:
        img = cv2.imread(str(a.culane / rel))
        assert img is not None, rel
        return preprocess(img)[None].astype(np.float32)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            rel = next(self.it, None)
            return None if rel is None else {inp_name: tensor(rel)}

    a.out.mkdir(parents=True, exist_ok=True)
    pre = a.out / "student_preproc.onnx"
    changed = qnn_preprocess_model(str(a.onnx), str(pre))
    src = pre if changed else a.onnx
    act = QuantType.QUInt16 if a.act == "u16" else QuantType.QUInt8
    cfg = get_qnn_qdq_config(str(src), Reader(), activation_type=act, weight_type=QuantType.QUInt8, per_channel=a.per_channel)
    sfx = f"{a.act}_pc" if a.per_channel else a.act
    out = a.out / f"{a.name}_qdq_{sfx}.onnx"
    quantize(str(src), str(out), cfg)

    ref = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    maxd, agree = 0.0, []
    for rel in check:
        x = tensor(rel)
        r, y = ref.run(None, {inp_name: x})[0], q.run(None, {inp_name: x})[0]
        maxd = max(maxd, float(np.abs(r - y).max()))
        agree.append(float((r.reshape(r.shape[0], -1).argmax(-1) == y.reshape(y.shape[0], -1).argmax(-1)).mean()))
    rep = {"onnx_fp32": str(a.onnx), "onnx_fp32_sha256": sha256(a.onnx), "qdq": out.name, "qdq_sha256": sha256(out),
           "bytes": out.stat().st_size, "activation": a.act, "weights": "u8 per-channel" if a.per_channel else "u8","calibration": f"{a.n_calib} CULane train_gt images, seed 17",
           "check_images": len(check), "max_abs_diff_vs_fp32": maxd, "output_argmax_agreement": float(np.mean(agree)),
           "onnxruntime": ort.__version__}
    (a.out / f"export_qdq_{sfx}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
