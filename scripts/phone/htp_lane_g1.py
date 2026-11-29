"""app_fps_protocol_v1 amendment 1, spike 7: lane G1 tolerant of the student QDQ model run on the A73 Hexagon HTP (apps/android/qnnspike
mode=dump), against the PC replica of group D (replica_lane_ufldv2s800_gpu.json, fp16 TFLite on PC, same culane_val330 set).

The input tensors are made on the PC with the replica's own path (train_ufldv2_student.preprocess, NCHW float32), so this isolates the
HTP numerics (QDQ u8/u16 on HTP vs fp16 on PC); the Android bitmap path is checked again once QNN is in the app.
  prep : python scripts/phone/htp_lane_g1.py prep  --ref-dir <branch scripts/lane> --set <culane_val330> --out <bins dir>
  score: python scripts/phone/htp_lane_g1.py score --ref-dir ... --set ... --replica <replica json> --out <dir>
             (--dump <dir of output .bin from the phone> | --onnx <model> to run the same tensors on PC ORT CPU as a control)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def items(set_dir: Path) -> list:
    return json.loads((set_dir / "manifest.json").read_text())["items"]


def prep(a) -> None:
    import cv2
    from train_ufldv2_student import preprocess
    a.out.mkdir(parents=True, exist_ok=True)
    for x in items(a.set):
        t = preprocess(cv2.imread(str(a.set / x["file"])))[None].astype("<f4")
        (a.out / f"{x['id']}.bin").write_bytes(t.tobytes())
    print("bins", len(items(a.set)), "->", a.out)


def score(a) -> None:
    import torch
    from train_ufldv2_student import decode_lanes
    from ufldv2_student import UfldV2Student

    class Splitter:
        grid = a.grid
        split = UfldV2Student.split

    sess = None
    if a.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
    out = []
    for x in items(a.set):
        if sess is not None:
            t = np.fromfile(a.bins / f"{x['id']}.bin", dtype="<f4").reshape(1, 3, 320, 800)
            o = sess.run(None, {inp: t})[0].reshape(-1)
        else:
            o = np.fromfile(a.dump / f"{x['id']}.bin", dtype="<f4")
        lanes = decode_lanes(torch.from_numpy(o.copy()), Splitter(), a.grid)
        out.append({"id": x["id"], "lane_clrnet": {"lanes": [[[float(u), float(v)] for u, v in ln] for ln in lanes]}})
    a.out.mkdir(parents=True, exist_ok=True)
    phone = a.out / "lanes.json"
    phone.write_text(json.dumps({"set": a.set.name, "source": str(a.dump or a.onnx), "items": out}))
    subprocess.run([sys.executable, str(HERE / "lane_g1_tolerant.py"), "--phone", str(phone), "--replica", str(a.replica),
                    "--set", str(a.set), "--out", str(a.out / "g1_tolerant.json")], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "score"])
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replica", type=Path)
    ap.add_argument("--dump", type=Path)
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--bins", type=Path, help="score --onnx: the prep folder")
    ap.add_argument("--grid", type=int, default=100)
    a = ap.parse_args()
    sys.path.insert(0, str(a.ref_dir))
    prep(a) if a.cmd == "prep" else score(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
