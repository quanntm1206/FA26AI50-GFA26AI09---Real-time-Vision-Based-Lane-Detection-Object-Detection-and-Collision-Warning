"""Phone FPS variants of the E5 winner D-b (protocol docs/reports/e5/phone_fps_protocol_v1.json): the same best.pt exported at
4 input sizes as fp16 and int8 TFLite, and their BDD val mAP50 on the 7 E5 classes. No retraining.
  export venv (ultralytics 8.4.82, CPU):  python e5_phone_variants.py export [fp16|int8]
  train venv (ultralytics 8.4.171, GPU):  python e5_phone_variants.py val_pt
  export venv (CPU):                      python e5_phone_variants.py val_int8
Output: /mnt/d/FA26AI71_d4/phone_e5/variants/{yolo11n_e5_<H>x<W>_<fp16|int8>.tflite, variants.json, accuracy.json}"""
import json
import random
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402

RUN = "D-b"
HWS = [(544, 960), (448, 800), (384, 672), (320, 576)]
OUT = e5.D / "phone_e5/variants"
CALIB_N, CALIB_SEED = 300, 17   # 500 in the protocol; 300 after an OOM kill at 6.4 GB RSS (phone_fps_deviations.json)
INT8_IMAGES = 2000
G1 = 0.5673


def best() -> Path:
    return Path("/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101") / RUN / "train/weights/best.pt"


def name(hw, prec: str) -> str:
    return f"yolo11n_e5_{hw[0]}x{hw[1]}_{prec}.tflite"


def calib_yaml() -> Path:
    """500 BDD train images (seeded sample) as the 'val' split Ultralytics int8 export calibrates on; BDD val is never used."""
    import yaml
    imgs = sorted((e5.BDD / "images/train").glob("*.jpg"))
    pick = sorted(random.Random(CALIB_SEED).sample(imgs, CALIB_N))
    d = OUT / "calib"
    d.mkdir(parents=True, exist_ok=True)
    (d / "calib.txt").write_text("".join(f"{x}\n" for x in pick))
    names = yaml.safe_load(e5.BDD_YAML.read_text())["names"]
    (d / "calib.yaml").write_text(yaml.safe_dump({"path": str(e5.BDD), "train": str(d / "calib.txt"), "val": str(d / "calib.txt"), "names": names}))
    return d / "calib.yaml"


def tflite_io(f: Path) -> dict:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=str(f))
    return {"inputs": [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in it.get_input_details()],
            "outputs": [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in it.get_output_details()]}


def export(only: str = "") -> None:
    """only = fp16 | int8 | '' (both); int8 needs a few GB of free WSL RAM (calibration tensors in memory)."""
    import ultralytics
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    doc_p = OUT / "variants.json"
    doc = json.loads(doc_p.read_text()) if doc_p.exists() else {"weights": str(best()), "weights_sha256": e5.sha256(best()), "variants": {}}
    cy = calib_yaml()
    for prec, kw, pattern in (("fp16", {"half": True}, "*_float16.tflite"),      # every fp16 first, int8 (memory heavy) after
                              ("int8", {"int8": True, "data": str(cy)}, "*_int8.tflite")):
        if only and prec != only:
            continue
        for hw in HWS:
            n = name(hw, prec)
            if n in doc["variants"]:
                continue
            tmp = Path(tempfile.mkdtemp(dir=OUT))
            shutil.copy2(best(), tmp / "best.pt")
            YOLO(str(tmp / "best.pt")).export(format="tflite", imgsz=list(hw), **kw)
            found = sorted(tmp.rglob(pattern))
            if not found:
                raise SystemExit(f"{n}: no {pattern} produced in {tmp}")
            shutil.copy2(found[0], OUT / n)
            io = tflite_io(OUT / n)
            if io["inputs"][0][2] != "<class 'numpy.float32'>" or io["outputs"][0][2] != "<class 'numpy.float32'>":
                raise SystemExit(f"{n}: IO is not float32 ({io}); the app expects float IO")
            doc["variants"][n] = {"input_hw": list(hw), "precision": prec, "sha256": e5.sha256(OUT / n), "bytes": (OUT / n).stat().st_size,
                                  "io": io, "source_file": found[0].name, "ultralytics": ultralytics.__version__,
                                  "calibration": f"{CALIB_N} BDD train images, seed {CALIB_SEED}" if prec == "int8" else None}
            shutil.rmtree(tmp, ignore_errors=True)
            e5.jdump(doc_p, doc)
            print("exported", n)


def _acc() -> tuple[Path, dict]:
    p = OUT / "accuracy.json"
    return p, (json.loads(p.read_text()) if p.exists() else {"G1": G1, "classes": e5.SEVEN, "rows": {}})


def val_pt() -> None:
    """.pt at each HxW on the GPU: 10k images (stands for fp16) and the first 2,000 (reference for the int8 estimate)."""
    p, acc = _acc()
    for hw in HWS:
        for limit in (0, INT8_IMAGES):
            key = f"pt_{hw[0]}x{hw[1]}_{limit or 10000}"
            if key in acc["rows"]:
                continue
            acc["rows"][key] = e5.val_hw(best(), e5.SEVEN, hw, limit, device="0")
            e5.jdump(p, acc)
            print(key, round(acc["rows"][key]["mAP50"], 4))


def val_int8() -> None:
    """int8 TFLite on the CPU, first 2,000 val images; G1 estimate = int8(2000) - pt(2000) + pt(10000)."""
    p, acc = _acc()
    for hw in HWS:
        key = f"int8_{hw[0]}x{hw[1]}_{INT8_IMAGES}"
        if key not in acc["rows"]:
            acc["rows"][key] = e5.val_hw(OUT / name(hw, "int8"), e5.SEVEN, hw, INT8_IMAGES, device="cpu")
            e5.jdump(p, acc)
        r = acc["rows"]
        ref, full = r.get(f"pt_{hw[0]}x{hw[1]}_{INT8_IMAGES}"), r.get(f"pt_{hw[0]}x{hw[1]}_10000")
        if ref and full:
            est = r[key]["mAP50"] - ref["mAP50"] + full["mAP50"]
            r[key]["G1_estimate_10k"] = est
            r[key]["G1_pass_estimate"] = est >= G1
        e5.jdump(p, acc)
        print(key, round(r[key]["mAP50"], 4), r[key].get("G1_estimate_10k"))
    acc["utc"] = datetime.now(timezone.utc).isoformat()
    e5.jdump(p, acc)


if __name__ == "__main__":
    {"export": export, "val_pt": val_pt, "val_int8": val_int8}[sys.argv[1]](*sys.argv[2:])
