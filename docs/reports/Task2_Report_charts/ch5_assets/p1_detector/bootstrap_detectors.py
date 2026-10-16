"""Professor review M8: YOLOv8s was chosen over YOLOv10s / YOLO11s on single-seed BDD100K val mAP50-95 differences of 0.003-0.004.
Paired image-level bootstrap of those differences, with Ultralytics' own metric: run val once per model (same protocol as the
result JSONs: imgsz 640, BDD100K val 10,000 images), keep the per-image matching stats (tp, conf, pred_cls, target_cls),
resample IMAGE indices (same indices for every model), recompute ap_per_class -> mAP50-95. Val split only; no test data.

  python bootstrap_detectors.py --data ~/adas_object_work/datasets/bdd100k_det_yolo/data.yaml --out bootstrap_v1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils import metrics as UM

RES = Path.home() / "adas_object_work"
MODELS = {"yolov8s": RES / "results_machine_3_heavy/result_yolov8s_seed17.json",
          "yolov10s": RES / "results_machine_1_light/result_yolov10s_seed17.json",
          "yolo11s": RES / "results_machine_2_medium/result_yolo11s_seed17.json"}
CAPTURE = []
_orig = UM.DetMetrics.update_stats


def _hook(self, stat):
    CAPTURE.append({k: np.asarray(stat[k]) for k in ("tp", "conf", "pred_cls", "target_cls")})
    return _orig(self, stat)


UM.DetMetrics.update_stats = _hook


def map5095(per_img, idx):
    tp = np.concatenate([per_img[i]["tp"] for i in idx]); conf = np.concatenate([per_img[i]["conf"] for i in idx])
    pc = np.concatenate([per_img[i]["pred_cls"] for i in idx]); tc = np.concatenate([per_img[i]["target_cls"] for i in idx])
    r = UM.ap_per_class(tp, conf, pc, tc)
    ap = r[5]  # (n_cls, 10) AP over IoU 0.50:0.95
    return float(ap.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("exists")
    per, full, recorded = {}, {}, {}
    for m, rj in MODELS.items():
        r = json.loads(rj.read_text(encoding="utf-8"))
        recorded[m] = r["metrics_val"]["mAP50_95"]
        w = Path(r["best_pt"]["path"])
        CAPTURE.clear()
        v = YOLO(str(w)).val(data=a.data, imgsz=r.get("imgsz", 640), batch=32, half=True, plots=False, verbose=False, workers=4)
        per[m] = list(CAPTURE)
        full[m] = map5095(per[m], range(len(per[m])))
        print(m, "images", len(per[m]), "mAP50-95 recomputed", round(full[m], 4), "ultralytics", round(float(v.box.map), 4),
              "result json", recorded[m], flush=True)
    n = {len(p) for p in per.values()}
    assert len(n) == 1, f"image counts differ {n}"
    N = n.pop()
    rng = np.random.default_rng(17)
    boots = {m: [] for m in MODELS}
    for b in range(a.n_boot):
        idx = rng.integers(0, N, N)
        for m in MODELS:
            boots[m].append(map5095(per[m], idx))
        if b % 50 == 0:
            print("boot", b, flush=True)
    B = {m: np.array(v) for m, v in boots.items()}
    diffs = {}
    for o in ("yolov10s", "yolo11s"):
        d = B["yolov8s"] - B[o]
        diffs[f"yolov8s - {o}"] = {"point": full["yolov8s"] - full[o], "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                   "p_gt_0": float(np.mean(d > 0))}
    doc = {"schema": "detector-paired-bootstrap-v1", "split": "BDD100K val (10,000 images)", "n_boot": a.n_boot, "seed": 17,
           "recorded_result_json_mAP50_95": recorded, "recomputed_full_mAP50_95": full,
           "ci95_each": {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in B.items()}, "paired_diff": diffs,
           "note": "single training seed per model: CI covers image sampling only, not training-seed variance"}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc["paired_diff"], indent=1))


if __name__ == "__main__":
    main()
