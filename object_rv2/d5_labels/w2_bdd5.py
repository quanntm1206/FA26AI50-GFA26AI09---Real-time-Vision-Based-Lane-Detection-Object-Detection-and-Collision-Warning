"""R5 guard 3 (w2_w3_preregistration.md, addendum 2026-10-31): BDD val mAP50 on the 5 classes, R5 against D4-7c.
result.json keeps per-class mAP50-95 only, so all 12 runs are validated again with one call. Skip-if-done. Run in the WSL venv.
  python w2_bdd5.py --out /mnt/d/FA26AI71_d4/w4/bdd5_val_v1.json"""
import argparse, glob, json
from pathlib import Path

from ultralytics import YOLO

D = Path("/mnt/d/FA26AI71_d4")
BDD = Path.home() / "adas_object_work/datasets/bdd100k_det_yolo/data.yaml"
FIVE = [1, 2, 3, 4, 6]


def runs():
    r5 = sorted(glob.glob(str(D / "runs_w2/w2_r5_fold*_s*/weights/best.pt")))
    c7 = sorted(glob.glob(str(D / "runs_7c/d4_7c_fold*_s*_maskon/weights/best.pt")) +
                glob.glob(str(D / "results_7c/*/d4_7c_fold*_s*_maskon/weights/best.pt")))
    assert len(r5) == 6 and len(c7) == 6, (r5, c7)
    return r5 + c7


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for w in runs():
        name = Path(w).parents[1].name
        if name in res:
            continue
        m = YOLO(w).val(data=str(BDD), split="val", imgsz=960, rect=True, conf=0.001, iou=0.7, classes=FIVE, batch=16, workers=2,
                        plots=False, verbose=False)
        ap50 = {int(c): float(m.box.ap50[i]) for i, c in enumerate(m.box.ap_class_index)}
        res[name] = {"mAP50_5": sum(ap50.get(c, 0.0) for c in FIVE) / 5, "ap50": {m.names[c]: ap50.get(c) for c in FIVE}}
        a.out.write_text(json.dumps(res, indent=1))
        print(name, round(res[name]["mAP50_5"], 4), flush=True)
