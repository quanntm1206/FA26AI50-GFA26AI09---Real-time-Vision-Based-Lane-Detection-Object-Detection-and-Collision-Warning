"""app_fps_protocol_v1 L5: fine-tune the E5 winner D-b at imgsz 800 (pilot 10 epochs), score at 448x800 on all BDD val.

Recipe = e5.RECIPE with only imgsz 960 -> 800 and epochs 30 -> 10 (pilot; 30 if the pilot reaches >= 0.560); start from D-b best.pt
(the E5 winner), same data list (RFS_YAML), train classes, workers, seed 17. No BDD test. Gate fps_G1: BDD val mAP50 (7 classes) >= 0.5673.
  train venv (ultralytics 8.4.171, GPU):  python e5_ft800.py train [--epochs 10]
                                          python e5_ft800.py val
Output: /mnt/d/FA26AI71_d4/out/E5_ft800/<tag>/ (train/, train_meta.json, result.json)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

OUT = e5.D / "out/E5_ft800"
HW = [448, 800]
IMGSZ = 800
PILOT_NEXT = 0.560


def base() -> Path:
    return Path("/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101") / "D-b" / "train/weights/best.pt"


def tag(epochs: int) -> str:
    return f"D-b_ft800_e{epochs}"


def train(epochs: int) -> None:
    from ultralytics import YOLO
    rd = OUT / tag(epochs)
    if (rd / "train.done").exists():
        print("done already", rd); return
    rd.mkdir(parents=True, exist_ok=True)
    last = rd / "train/weights/last.pt"
    t0 = time.time()
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        args = dict(e5.RECIPE, imgsz=IMGSZ, epochs=epochs, workers=e5.workers(), classes=e5.classes(), data=str(e5.data_yaml("D-b")),
                    seed=17, project=str(rd), name="train", exist_ok=True)
        e5.jdump(rd / "train_args.json", {k: (str(v) if isinstance(v, Path) else v) for k, v in args.items()})
        YOLO(str(base())).train(**args)
    best = rd / "train/weights/best.pt"
    assert best.exists(), best
    e5.jdump(rd / "train_meta.json", {"base": str(base()), "base_sha256": e5.sha256(base()), "imgsz": IMGSZ, "epochs": epochs, "seed": 17,
                                       "changes_vs_RECIPE": {"imgsz": [960, IMGSZ], "epochs": [30, epochs], "init": "D-b best.pt"},
                                       "train_wall_s_this_session": round(time.time() - t0, 1)})
    (rd / "train.done").write_text("ok")


def val(epochs: int) -> None:
    rd = OUT / tag(epochs)
    p = rd / "result.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    for w in ("best", "last"):
        f = rd / f"train/weights/{w}.pt"
        key = f"{w}_{HW[0]}x{HW[1]}_10000"
        if key in res or not f.exists():
            continue
        res[key] = {"sha256": e5.sha256(f), **e5.val_hw(f, e5.SEVEN, HW, 0, device="0")}
        e5.jdump(p, res)
        print(key, round(res[key]["mAP50"], 4))
    res["G1"] = e5.G1
    res["verdict"] = {k: (v["mAP50"] >= e5.G1) for k, v in res.items() if isinstance(v, dict) and "mAP50" in v}
    res["pilot_next_threshold"] = PILOT_NEXT
    e5.jdump(p, res)
    print(json.dumps(res["verdict"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "val"])
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    (train if a.cmd == "train" else val)(a.epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
