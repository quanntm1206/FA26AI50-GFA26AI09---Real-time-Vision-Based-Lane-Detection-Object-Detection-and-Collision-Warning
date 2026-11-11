"""PC replica of the UFLDv2 student lane for phone parity G1 (app_test_protocol_v1 group D, student_G1).

Runs the deployed fp16 TFLite student on culane_val330 with the training / app input path and decode of branch
lane/exp-ufld-student-gpu (train_ufldv2_student.preprocess + decode_lanes, ufldv2_student.UfldV2Student.split, read with
`git show`, not copied). Output = the e5_phone_bench.py replica-lane format ({"items": [{"id", "lane_clrnet": {"lanes"}}]},
CULane 1640x590 pixel coordinates, the frame of the bench culane set), scored by `e5_phone_bench.py score`-style score_lane.

  ~/e5_export_venv/bin/python scripts/phone/student_replica_lane.py --repo <repo> --set <culane_val330> --tflite <student fp16> --out <json>
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

BRANCH = "origin/lane/exp-ufld-student-gpu"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", help="team repo for git show (or give --ref-dir with the two files already extracted)")
    ap.add_argument("--ref-dir", type=Path, help="folder with train_ufldv2_student.py + ufldv2_student.py of the branch")
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--tflite", type=Path, required=True)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tmp = a.ref_dir or Path(tempfile.mkdtemp(prefix="student_ref_"))
    for name in ([] if a.ref_dir else ["train_ufldv2_student.py", "ufldv2_student.py"]):
        src = subprocess.run(["git", "-C", a.repo, "show", f"{BRANCH}:scripts/lane/{name}"], check=True, capture_output=True,
                             text=True, encoding="utf-8").stdout
        (tmp / name).write_text(src, encoding="utf-8")
    sys.path.insert(0, str(tmp))
    import cv2  # noqa: E402
    import numpy as np  # noqa: E402
    import tensorflow as tf  # noqa: E402
    import torch  # noqa: E402
    from train_ufldv2_student import decode_lanes, preprocess  # noqa: E402
    from ufldv2_student import UfldV2Student  # noqa: E402

    class Splitter:
        grid = a.grid
        split = UfldV2Student.split

    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=8)
    it.allocate_tensors()
    inp, outd = it.get_input_details()[0], it.get_output_details()[0]
    items = []
    for x in json.loads((a.set / "manifest.json").read_text())["items"]:
        bgr = cv2.imread(str(a.set / x["file"]))
        it.set_tensor(inp["index"], preprocess(bgr).transpose(1, 2, 0)[None].astype(np.float32))
        it.invoke()
        o = torch.from_numpy(it.get_tensor(outd["index"]).reshape(-1).copy())
        lanes = decode_lanes(o, Splitter(), a.grid)
        items.append({"id": x["id"], "lane_clrnet": {"lanes": [[[float(u), float(v)] for u, v in ln] for ln in lanes]}})
    a.out.write_text(json.dumps({"set": a.set.name, "source": "pc_replica_student_tflite", "tflite": str(a.tflite), "items": items}),
                     encoding="utf-8")
    print("student replica", len(items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
