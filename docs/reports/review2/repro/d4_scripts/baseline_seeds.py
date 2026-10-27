"""R2: YOLOv8s baseline with extra seeds (29, 43) — identical hyperparameters to object_rv2/common/protocol.json `train`
(seed is the ONLY change) and the same protocol `val` settings. Output outside the protocol results:
~/adas_object_work/results_seeds/yolov8s_seed{S}/ + result json. Resumes from last.pt."""
import json, sys, time
from pathlib import Path

from ultralytics import YOLO

P = json.loads(Path("/mnt/e/wt_d4/object_rv2/common/protocol.json").read_text())
DATA = str(Path.home() / "adas_object_work/datasets/bdd100k_det_yolo/data.yaml")
OUT = Path("/mnt/d/FA26AI71_d4/results_seeds")  # D: (E: hosts the WSL vhdx and is nearly full)
ARGS = sys.argv[1:]
MODEL = ARGS.pop(ARGS.index("--model") + 1) if "--model" in ARGS else "yolov8s"   # task C3: yolov10n / yolov10s / yolo11s
ARGS = [a for a in ARGS if a != "--model"]
for seed in [int(s) for s in ARGS] or [29, 43]:
    name = f"{MODEL}_seed{seed}"; res = OUT / f"result_{name}.json"
    if res.exists():
        print("done already", res); continue
    hp = dict(P["train"]); hp.pop("pretrained"); hp["seed"] = seed
    last = OUT / "runs" / name / "weights" / "last.pt"; best = OUT / "runs" / name / "weights" / "best.pt"
    t0 = time.time()
    if last.exists() and not best.exists() or (last.exists() and (OUT / "runs" / name / "results.csv").exists()
                                                and len((OUT / "runs" / name / "results.csv").read_text().splitlines()) - 1 < hp["epochs"]):
        YOLO(str(last)).train(resume=True)
    elif not best.exists():
        YOLO(f"{MODEL}.pt").train(data=DATA, project=str(OUT / "runs"), name=name, exist_ok=False, workers=8,
                                 verbose=True, plots=True, val=True, **hp)
    v = P["val"]
    m = YOLO(str(best)).val(data=DATA, imgsz=v["imgsz"], batch=v["batch"], conf=v["conf"], iou=v["iou"], split=v["split"],
                            plots=False, project=str(OUT / "runs"), name=name + "_val")
    out = {"model": MODEL, "seed": seed, "train_hp": hp, "val": v, "train_wall_s": time.time() - t0,
           "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
           "per_class_mAP50_95": {m.names[i]: float(x) for i, x in enumerate(m.box.maps)},
           "note": "extra-seed run for mean±std; not a protocol result (protocol locks seed 17)"}
    res.write_text(json.dumps(out, indent=1)); print("RESULT", name, out["mAP50_95"])
