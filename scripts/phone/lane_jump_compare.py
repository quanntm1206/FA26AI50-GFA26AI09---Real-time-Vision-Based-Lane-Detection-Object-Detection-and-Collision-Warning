"""Lane student variants on the phone test clip, offline on the PC: fp32 ONNX (reference), fp16 TFLite (the GPU file) and the QNN QDQ
u16 per-channel ONNX on ORT CPU (stand-in for the HTP, lane G1 vs HTP app path ~0.94). Same input path as the HTP runtime (full frame
crop, rows >= CUT, cv2 INTER_LINEAR 800x320, BGR/255) and decode_lanes of branch lane/exp-ufld-student-gpu.

Per model: share of frames with a "lateral jump" (two consecutive points of one lane, adjacent row anchors, |dx| > --jump-px at the 1640
CULane scale: the horizontal bars seen on the phone), lane G1-tolerant agreement with fp32, and frame-to-frame jitter (mean |dx| of
matched lanes between consecutive frames of a 10 Hz segment). Writes metrics.json + side-by-side PNGs of --show-s seconds.
  ~/e5_export_venv/bin/python scripts/phone/lane_jump_compare.py --clip <a73_130656_20min.mp4> --ref-dir <branch scripts/lane> \
      --fp32 <onnx> --fp16 <tflite> --qdq <onnx> --out <dir> [--every-s 2] [--show-s 195 200]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--fp16", type=Path, required=True)
    ap.add_argument("--qdq", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every-s", type=float, default=2.0)
    ap.add_argument("--jitter-start-s", type=float, default=180.0)
    ap.add_argument("--jitter-n", type=int, default=100, help="consecutive 10 Hz frames for the jitter")
    ap.add_argument("--show-s", type=float, nargs="*", default=[195.0, 200.0])
    ap.add_argument("--jump-px", type=float, default=60.0)
    ap.add_argument("--grid", type=int, default=100)
    a = ap.parse_args()
    sys.path.insert(0, str(a.ref_dir))
    import cv2
    import onnxruntime as ort
    import tensorflow as tf
    import torch
    from train_ufldv2_student import decode_lanes, preprocess
    from ufldv2_student import UfldV2Student

    class Splitter:
        grid = a.grid
        split = UfldV2Student.split

    s32 = ort.InferenceSession(str(a.fp32), providers=["CPUExecutionProvider"])
    sq = ort.InferenceSession(str(a.qdq), providers=["CPUExecutionProvider"])
    it = tf.lite.Interpreter(model_path=str(a.fp16), num_threads=8)
    it.allocate_tensors()
    tin, tout = it.get_input_details()[0], it.get_output_details()[0]

    def lanes(frame) -> dict:
        x = preprocess(cv2.resize(frame, (1640, 590), interpolation=cv2.INTER_LINEAR))[None].astype(np.float32)
        out = {"fp32": s32.run(None, {s32.get_inputs()[0].name: x})[0].reshape(-1),
               "qdq": sq.run(None, {sq.get_inputs()[0].name: x})[0].reshape(-1)}
        it.set_tensor(tin["index"], x.transpose(0, 2, 3, 1)); it.invoke()
        out["fp16"] = it.get_tensor(tout["index"]).reshape(-1)
        return {k: [[(float(u), float(v)) for u, v in ln] for ln in decode_lanes(torch.from_numpy(o.copy()), Splitter(), a.grid)]
                for k, o in out.items()}

    def has_jump(ls) -> bool:  # neighbouring row anchors (dy <= 12 px) but a lateral step > jump_px: a horizontal bar
        return any(abs(ln[i + 1][1] - ln[i][1]) <= 12 and abs(ln[i + 1][0] - ln[i][0]) > a.jump_px for ln in ls for i in range(len(ln) - 1))

    def mean_dx(x, y) -> float:  # mean |dx| over the rows both lanes have (inf if < 2 shared rows)
        dy = {round(v): u for u, v in y}
        d = [abs(u - dy[round(v)]) for u, v in x if round(v) in dy]
        return float(np.mean(d)) if len(d) >= 2 else float("inf")

    def agree(p, r) -> bool:  # same lane count and every lane (ordered by bottom x) within 5 px mean |dx| (G1-tolerant style)
        if len(p) != len(r):
            return False
        key = lambda l: max(l, key=lambda q: q[1])[0]
        return all(mean_dx(x, y) <= 5.0 for x, y in zip(sorted(p, key=key), sorted(r, key=key)))

    cap = cv2.VideoCapture(str(a.clip))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keys = ["fp32", "fp16", "qdq"]
    jumps = {k: 0 for k in keys}
    agree32 = {k: 0 for k in keys}
    m = 0
    for fi in range(0, n, max(1, int(round(a.every_s * fps)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            break
        L = lanes(fr)
        m += 1
        for k in keys:
            jumps[k] += has_jump(L[k])
            agree32[k] += agree(L[k], L["fp32"])
    # jitter: consecutive 10 Hz frames, mean |dx| between matched lanes of frame t and t+1
    jit = {k: [] for k in keys}
    prev = None
    step = max(1, int(round(fps / 10)))
    for j in range(a.jitter_n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.jitter_start_s * fps) + j * step)
        ok, fr = cap.read()
        if not ok:
            break
        L = lanes(fr)
        if prev is not None:
            for k in keys:
                for ln in L[k]:
                    c = [mean_dx(ln, q) for q in prev[k]]
                    c = [x for x in c if np.isfinite(x)]
                    if c:
                        jit[k].append(min(c))
        prev = L
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"clip": a.clip.name, "frames": m, "every_s": a.every_s, "jump_px_1640": a.jump_px,
           "frames_with_lateral_jump": {k: round(jumps[k] / m, 4) for k in keys},
           "agree_with_fp32_tolerant": {k: round(agree32[k] / m, 4) for k in keys},
           "jitter_mean_dx_px_10hz": {k: round(float(np.mean(jit[k])), 2) if jit[k] else None for k in keys},
           "jitter_segment": [a.jitter_start_s, a.jitter_n], "models": {"fp32": str(a.fp32), "fp16": str(a.fp16), "qdq": str(a.qdq)}}
    (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    colors = {"fp32": (0, 255, 0), "fp16": (255, 200, 0), "qdq": (0, 0, 255)}
    for t in a.show_s:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            continue
        L = lanes(fr)
        tiles = []
        for k in keys:
            im = cv2.resize(fr, (1640, 590))
            for ln in L[k]:
                pts = np.array([[u, v] for u, v in ln], np.int32)
                cv2.polylines(im, [pts], False, colors[k], 4)
            cv2.putText(im, f"{k}  t={t:.0f}s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colors[k], 3)
            tiles.append(im)
        cv2.imwrite(str(a.out / f"compare_t{int(t)}.png"), np.vstack(tiles))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
