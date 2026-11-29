"""Task C2: D1 (yolov8s_ft960rfs) with extra seeds. Exact copy of the seed-17 D1 run's args.yaml; only the parent
(baseline YOLOv8s of the SAME seed, from results_seeds) and the seed change. Resumes from last.pt; skips finished seeds.
Output: /mnt/d/FA26AI71_d4/runs_d1seeds/d1_rfs_s{S}/ (+ result_d1_rfs_s{S}.json with BDD val @960)."""
import json, sys, time
from pathlib import Path

import yaml
from ultralytics import YOLO

W = Path.home() / "adas_object_work"
REF = yaml.safe_load((W / "results_finetune/yolov8s_ft960rfs_seed17/args.yaml").read_text())
OUT = Path("/mnt/d/FA26AI71_d4/runs_d1seeds")
BDD = str(W / "datasets/bdd100k_det_yolo/data.yaml")
DROP = {"model", "seed", "name", "project", "save_dir", "exist_ok", "resume", "mode", "task"}
for seed in [int(s) for s in sys.argv[1:]] or [29, 43]:
    name = f"d1_rfs_s{seed}"; run = OUT / name; res = OUT / f"result_{name}.json"
    if res.exists():
        print("done already", res); continue
    parent = Path(f"/mnt/d/FA26AI71_d4/results_seeds/runs/yolov8s_seed{seed}/weights/best.pt")
    if not parent.exists():
        sys.exit(f"missing parent {parent}")
    last, best = run / "weights/last.pt", run / "weights/best.pt"
    t0 = time.time()
    done_epochs = len((run / "results.csv").read_text().splitlines()) - 1 if (run / "results.csv").exists() else 0
    if last.exists() and done_epochs < REF["epochs"]:
        YOLO(str(last)).train(resume=True)
    elif not best.exists():
        hp = {k: v for k, v in REF.items() if k not in DROP and v is not None}
        YOLO(str(parent)).train(seed=seed, project=str(OUT), name=name, exist_ok=True, **hp)
    m = YOLO(str(best)).val(data=BDD, imgsz=960, batch=16, split="val", plots=False, project=str(OUT), name=name + "_val")
    import hashlib
    out = {"model": "d1_rfs", "seed": seed, "parent": str(parent),
           "best_pt": {"path": str(best), "sha256": hashlib.sha256(best.read_bytes()).hexdigest()}, "recipe_from": "results_finetune/yolov8s_ft960rfs_seed17/args.yaml",
           "train_wall_s": time.time() - t0, "bdd_val_960": {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)},
           "per_class_mAP50_95": {m.names[i]: float(x) for i, x in enumerate(m.box.maps)}}
    res.write_text(json.dumps(out, indent=1)); print("RESULT", name, out["bdd_val_960"]["mAP50_95"])
