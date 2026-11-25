"""amendment 69d: train the brake-light classifier (YOLO11n-cls, 96 px, seed 17) on the CARLA crops and score F1(on).

Data = brake_light_data.py output (<data>/{train,val,test}/{on,off}). Fixed recipe (registered in amendment 69d, no tuning on test):
epochs 30, imgsz 96, batch 128, seed 17, deterministic, pretrained yolo11n-cls.pt, fliplr 0.5, hsv defaults. Score on any folder of
crops with --score <dir> (layout {on,off}/*.jpg) or a labelled csv (--score-csv crop_id,label + --score-img <dir>; label 'unclear' and
empty rows are excluded). Prints and writes JSON: n, tp, fp, fn, tn, precision, recall, f1_on, threshold 0.5.

  python scripts/phone/brake_light_train.py train --data F:/a69_bl/data --project F:/a69_bl/runs
  python scripts/phone/brake_light_train.py score --weights F:/a69_bl/runs/bl_seed17/weights/best.pt --score F:/a69_bl/data/test --out x.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RECIPE = dict(epochs=30, imgsz=96, batch=128, seed=17, deterministic=True, fliplr=0.5, workers=4)


def f1_counts(pairs: list[tuple[str, str]]) -> dict:
    """pairs = (truth, pred) with labels 'on' / 'off'."""
    tp = sum(t == "on" and p == "on" for t, p in pairs)
    fp = sum(t == "off" and p == "on" for t, p in pairs)
    fn = sum(t == "on" and p == "off" for t, p in pairs)
    tn = sum(t == "off" and p == "off" for t, p in pairs)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 4), "recall": round(rec, 4), "f1_on": round(f1, 4)}


def predict(model, files: list[Path]) -> list[str]:
    out = []
    for i in range(0, len(files), 256):
        for r in model.predict([str(f) for f in files[i:i + 256]], imgsz=96, verbose=False):
            on_idx = [k for k, v in r.names.items() if v == "on"][0]
            out.append("on" if float(r.probs.data[on_idx]) >= 0.5 else "off")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--project", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--weights", type=Path, required=True)
    s.add_argument("--score", type=Path)
    s.add_argument("--score-csv", type=Path)
    s.add_argument("--score-img", type=Path)
    s.add_argument("--index", type=Path, help="crops_index.csv (crop_id, group) to restrict --score-csv rows")
    s.add_argument("--group", help="keep only this group of --index (addendum 69d-b gate: car)")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    if a.cmd == "train":
        YOLO("yolo11n-cls.pt").train(data=str(a.data), project=str(a.project), name="bl_seed17", exist_ok=False, **RECIPE)
        return 0
    model = YOLO(str(a.weights))
    if a.score:
        files = [(f, lab) for lab in ("on", "off") for f in sorted((a.score / lab).glob("*.jpg"))]
    else:
        import csv
        rows = [r for r in csv.DictReader(open(a.score_csv, encoding="utf-8")) if r["label"] in ("on", "off")]
        if a.group:
            keep = {r["crop_id"] for r in csv.DictReader(open(a.index, encoding="utf-8")) if r["group"] == a.group}
            rows = [r for r in rows if r["crop_id"] in keep]
        files = [(a.score_img / f"{r['crop_id']}.jpg", r["label"]) for r in rows]
    preds = predict(model, [f for f, _ in files])
    res = f1_counts([(lab, p) for (_, lab), p in zip(files, preds)])
    res["weights"] = str(a.weights)
    res["group"] = a.group
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
