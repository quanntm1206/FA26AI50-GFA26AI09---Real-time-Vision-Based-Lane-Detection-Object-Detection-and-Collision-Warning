"""Evaluate vehicle-type classifiers on the BDD100K val SILVER set (dataset/make_bdd_vehicle_silver_set.py + silver_labels.json,
AI-annotated, not human-verified) and choose the runtime thresholds of protocol/vehicle_type_inference_v1.json.

  v1  = superseded single 10-class classifier, its predictions mapped to the v2 groups (a truck type on a car box is wrong)
  v2  = car head on car boxes, truck head on truck boxes
Silver crops labelled null (annotator unsure) are excluded from accuracy and reported separately.

Threshold rule (fixed BEFORE looking at the numbers): per head, among min_box_height in {48, 64, 80, 100} px and
min_confidence in {0.0, 0.3, ..., 0.9}, keep the settings whose kept-set accuracy >= 0.85 and pick the one with the largest
coverage of labelled crops (ties -> lower height, lower confidence). If none reaches 0.85, pick the highest accuracy with
coverage >= 0.2 and flag it. Outputs <out>/silver_eval.json.

Usage (machine venv): python eval_vehicle_type_silver.py --silver <dir> --v1 <v1 best.pt> --car <car best.pt> --truck <truck best.pt> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

V1_TO_GROUP = {"sedan": "low", "hatchback": "low", "sports": "low", "suv": "tall", "mpv": "tall", "pickup": "pickup",
               "minibus": "minibus_van", "work_van": "work_van", "single_unit_truck": "single_unit_truck",
               "articulated_truck": "articulated_truck"}
HEIGHTS = (48, 64, 80, 100)
CONFS = tuple(round(0.1 * k, 1) for k in range(0, 10, 1))


def accuracy(rows: list[dict]) -> dict:
    lab = [r for r in rows if r["silver"] is not None]
    return {"n_labelled": len(lab), "n_unsure": len(rows) - len(lab),
            "accuracy": (sum(r["pred"] == r["silver"] for r in lab) / len(lab)) if lab else None}


def breakdown(rows: list[dict]) -> dict:
    out = {"all": accuracy(rows)}
    for key in ("tod", "hbin"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        out[key] = {k: accuracy(v) for k, v in sorted(groups.items())}
    return out


def choose_thresholds(rows: list[dict], target: float = 0.85) -> dict:
    lab = [r for r in rows if r["silver"] is not None]
    cands = []
    for h in HEIGHTS:
        for c in CONFS:
            kept = [r for r in lab if r["box_h"] >= h and r["conf"] >= c]
            if kept:
                acc = sum(r["pred"] == r["silver"] for r in kept) / len(kept)
                cands.append({"min_box_height_px": h, "min_confidence": c, "accuracy": acc, "coverage": len(kept) / len(lab), "n_kept": len(kept)})
    ok = [x for x in cands if x["accuracy"] >= target]
    if ok:
        best = max(ok, key=lambda x: (x["coverage"], -x["min_box_height_px"], -x["min_confidence"]))
        return {**best, "meets_target": True, "target": target}
    fallback = [x for x in cands if x["coverage"] >= 0.2] or cands
    return {**max(fallback, key=lambda x: (x["accuracy"], x["coverage"])), "meets_target": False, "target": target}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--silver", type=Path, required=True)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--car", type=Path, required=True)
    ap.add_argument("--truck", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="0")
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    labels = json.loads((a.silver / "silver_labels.json").read_text(encoding="utf-8"))["labels"]
    index = json.loads((a.silver / "index.json").read_text(encoding="utf-8"))
    models = {"v1": YOLO(str(a.v1)), "car": YOLO(str(a.car)), "truck": YOLO(str(a.truck))}

    def predict(model, path: Path):
        p = model.predict(str(path), imgsz=224, device=a.device, verbose=False)[0].probs
        return model.names[int(p.top1)], float(p.top1conf)

    res = {"v1": defaultdict(list), "v2": defaultdict(list)}
    for cid, lab in sorted(labels.items()):
        det = lab["detector_class"]
        b = index[cid]["box"]
        base = {"id": cid, "silver": lab["label"], "tod": lab["tod"], "hbin": lab["hbin"], "box_h": b["y2"] - b["y1"]}
        crop = a.silver / "crops" / f"{cid}.jpg"
        p1, c1 = predict(models["v1"], crop)
        res["v1"][det].append({**base, "pred": V1_TO_GROUP[p1], "raw": p1, "conf": c1})
        p2, c2 = predict(models[det], crop)
        res["v2"][det].append({**base, "pred": p2, "conf": c2})
    out = {"silver_note": "labels by an AI annotator (not human-verified); null = unsure, excluded",
           "results": {ver: {det: breakdown(rows) for det, rows in by.items()} for ver, by in res.items()},
           "v1_car_boxes_predicted_as_truck_types": sum(r["raw"] in ("work_van", "single_unit_truck", "articulated_truck")
                                                       for r in res["v1"]["car"]) / max(1, len(res["v1"]["car"])),
           "chosen_thresholds_v2": {det: choose_thresholds(rows) for det, rows in res["v2"].items()},
           "predictions": {ver: {det: [{k: v for k, v in r.items()} for r in rows] for det, rows in by.items()} for ver, by in res.items()}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "silver_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("results", "v1_car_boxes_predicted_as_truck_types", "chosen_thresholds_v2")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
