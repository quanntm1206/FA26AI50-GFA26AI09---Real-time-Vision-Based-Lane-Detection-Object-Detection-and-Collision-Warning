"""H3 v2 stage 1: CLRNet + ego geometry only (NO marking model), plus label renders (h3v2_protocol_v1.json).

Renders: raw road crop (top) and the same crop with the ego boundaries drawn (bottom; L = cyan, R = magenta).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "E:/wt_cursor_proto/src")
from adas_baselines.app.marking_ref import ego_geometry_indices  # noqa: E402
from adas_baselines.app.phone_lane import run_clrnet  # noqa: E402

OUT = Path(__file__).resolve().parent
A73 = Path("E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004")
CLR = Path("E:/FA26AI71_Quan/artifacts/lane/intrusion_next/ee_phone_screen_test_20261003/clrnet-r18.onnx")
REN = OUT / "renders"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


assert sha(CLR).startswith("a6f17c53")
assert sha(A73 / "eval_split.csv").startswith("e942f307")
rows = [r for r in csv.DictReader(open(A73 / "eval_split.csv", encoding="utf-8-sig")) if r["split"] == "eval"]
assert len(rows) == 597
REN.mkdir(exist_ok=True)
sess = ort.InferenceSession(str(CLR), providers=["CPUExecutionProvider"])
out = []
for n, r in enumerate(rows):
    p = A73 / r["frame_file"]
    bgr = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    lanes = run_clrnet(sess, bgr)
    geo = ego_geometry_indices(lanes, W, H) if lanes else None
    rec = {"uid": f"f{n:03d}", "frame_file": r["frame_file"], "image_sha256": sha(p), "source": r["source"], "lighting": r["lighting"],
           "block_id": r["block_id"], "W": W, "H": H, "n_lanes": len(lanes), "ego": None}
    if geo is not None:
        li, ri, y_vp, h = geo
        rec["ego"] = {"left": lanes[li]["pts"].round(1).tolist(), "right": lanes[ri]["pts"].round(1).tolist(), "y_vp": y_vp, "h": h}
        s = 1280 / W
        img = cv2.resize(bgr, (1280, int(round(H * s))), interpolation=cv2.INTER_AREA)
        y0 = max(0, int(y_vp * s) - 30)
        raw = img[y0:].copy()
        ov = raw.copy()
        for side, col in (("left", (255, 255, 0)), ("right", (255, 0, 255))):
            pts = (np.array(rec["ego"][side]) * s - [0, y0]).astype(np.int32)
            cv2.polylines(ov, [pts], False, col, 2, cv2.LINE_AA)
            b = pts[np.argmax(pts[:, 1])]
            cv2.putText(ov, "L" if side == "left" else "R", (int(np.clip(b[0], 10, 1250)), int(min(b[1], ov.shape[0] - 8))),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3, cv2.LINE_AA)
        sep = np.full((6, 1280, 3), 255, np.uint8)
        cv2.imencode(".jpg", np.vstack([raw, sep, ov]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(REN / f"{rec['uid']}.jpg"))
    out.append(rec)
    if n % 50 == 0:
        print(n, flush=True)
(OUT / "geometry_v1.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out), encoding="utf-8")
ok = [o for o in out if o["ego"]]
from collections import Counter  # noqa: E402
print("frames", len(out), "with ego geometry", len(ok), "units", 2 * len(ok))
print("by stratum", dict(Counter((o["source"], o["lighting"]) for o in ok)), "of", dict(Counter((o["source"], o["lighting"]) for o in out)))
