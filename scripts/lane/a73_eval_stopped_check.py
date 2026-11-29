"""amendment_13 test-only check: lanes at stopped scenes of the A73 eval split vs CLRNet-R18 (never trained or tuned on).

Frames: eval_split.csv rows with split == eval, a 2026* session and speed_kmh < --max-speed-kmh (default 3.6 = 1 m/s). Each frame is
the bitmap the lane model sees (as is, app crop --crop-top-frac); every --model NAME=ONNX runs through lane_replay.infer_frame (the app
decode), every --hybrid NAME=NEAR,FAR merges two of those models with lane_hybrid_merge.merge_lanes, and the per-frame G3 rule of
score_g3_frame.frame_agree compares the ego pair with the CLRNet lanes of the same frame. Output: per model the agreement rate, frames,
left / right rates and the per-frame result.

  PYTHONPATH=src python scripts/lane/a73_eval_stopped_check.py --split-csv <eval_split.csv> --frames-root <a73_drive_20261004> \
      --clrnet clrnet-r18.onnx --model v2=<ship onnx> --model d1=<d1 onnx> --hybrid d1h=v2,d1 --out stopped.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phone"))
from lane_hybrid_merge import merge_lanes  # noqa: E402
from score_g3_frame import app_crop, clrnet_lanes, frame_agree  # noqa: E402


def select_rows(split_csv: Path, max_kmh: float) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(split_csv, newline="", encoding="utf-8-sig")):
        if r["split"] != "eval" or not r["session"].startswith("2026") or r["speed_kmh"] in ("", None):
            continue
        if float(r["speed_kmh"]) < max_kmh:
            rows.append(r)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split-csv", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--clrnet", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=ONNX")
    ap.add_argument("--hybrid", action="append", default=[], help="NAME=NEAR,FAR (names of --model)")
    ap.add_argument("--crop-top-frac", type=float, default=0.17)
    ap.add_argument("--max-speed-kmh", type=float, default=3.6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import cv2
    import onnxruntime as ort
    import lane_replay as LR

    def runner(path: str):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        return lambda x: {o.name: v for o, v in zip(sess.get_outputs(), sess.run(None, {inp.name: x}))}

    models = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        models[name] = runner(path)
    hybrids = {}
    for spec in a.hybrid:
        name, pair = spec.split("=", 1)
        near, far = pair.split(",")
        if near not in models or far not in models:
            ap.error(f"--hybrid {spec}: unknown model name")
        hybrids[name] = (near, far)
    ref = ort.InferenceSession(str(a.clrnet), providers=["CPUExecutionProvider"])
    rows = select_rows(a.split_csv, a.max_speed_kmh)
    per = {n: [] for n in list(models) + list(hybrids)}
    frames = []
    for r in rows:
        img = cv2.imread(str(a.frames_root / r["frame_file"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        top, ch = app_crop(w, h, a.crop_top_frac)
        ref_lanes = clrnet_lanes(ref, img, top, ch)
        lanes = {n: [np.asarray(l, dtype=float) for l in LR.infer_frame(f, img, a.crop_top_frac)] for n, f in models.items()}
        for n, (near, far) in hybrids.items():
            lanes[n] = merge_lanes(lanes[near], lanes[far], w, h, a.crop_top_frac)
        fr = {"frame": r["frame_file"], "speed_kmh": float(r["speed_kmh"]), "clrnet_lanes": len(ref_lanes)}
        for n, ls in lanes.items():
            ag = frame_agree(ls, ref_lanes, w, h, top, ch)
            per[n].append(ag)
            fr[n] = ag["agree"]
        frames.append(fr)
    summary = {n: {"agree_rate": float(np.mean([g["agree"] for g in v])) if v else None,
                   "left_rate": float(np.mean([g["left"] for g in v])) if v else None,
                   "right_rate": float(np.mean([g["right"] for g in v])) if v else None, "frames": len(v)} for n, v in per.items()}
    out = {"params": {"split_csv": str(a.split_csv), "max_speed_kmh": a.max_speed_kmh, "crop_top_frac": a.crop_top_frac,
                      "models": a.model, "hybrids": a.hybrid, "clrnet": str(a.clrnet), "selected_rows": len(rows)},
           "summary": summary, "frames": frames}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
