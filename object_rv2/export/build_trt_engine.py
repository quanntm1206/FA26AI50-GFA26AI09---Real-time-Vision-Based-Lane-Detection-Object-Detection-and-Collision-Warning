"""W4: build a TensorRT engine for a detector .pt and write the sidecar that Khang's runtime checks
(vehicle_type_infer.resolve_engine: <engine>.json with imgsz == 960, gpu_name, tensorrt_version).
  python build_trt_engine.py --pt yolov8s_best.pt --out /mnt/d/FA26AI71_d4/w4/d1_960_fp16.engine [--int8 --calib data.yaml]
The engine is GPU-specific: build it on the machine that runs it."""
import argparse, hashlib, json, shutil
from datetime import datetime, timezone
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib", default=None, help="data.yaml whose val images calibrate INT8")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of calib images (INT8)")
    a = ap.parse_args()
    import tensorrt, torch
    from ultralytics import YOLO

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".pt")
    shutil.copy2(a.pt, tmp)
    kw = dict(format="engine", imgsz=a.imgsz, device=0, batch=1, dynamic=False, simplify=True)
    kw.update(dict(int8=True, data=a.calib, fraction=a.fraction) if a.int8 else dict(half=True))
    eng = Path(YOLO(str(tmp)).export(**kw))
    if eng != a.out:
        shutil.move(str(eng), a.out)
    tmp.unlink()
    side = {"schema": "trt-engine-sidecar-v1", "imgsz": a.imgsz, "precision": "int8" if a.int8 else "fp16",
            "gpu_name": torch.cuda.get_device_name(0), "tensorrt_version": tensorrt.__version__,
            "source_pt_sha256": sha256(a.pt), "engine_sha256": sha256(a.out), "calib": a.calib,
            "created_utc": datetime.now(timezone.utc).isoformat()}
    Path(str(a.out) + ".json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(side))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
