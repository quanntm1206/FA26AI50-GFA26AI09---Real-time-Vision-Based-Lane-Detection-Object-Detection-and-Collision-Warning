"""E4 detector variants: D1 re-exported at rectangular input sizes (+ int8), scored the way the phone runs them.

  python scripts/14_eval_det_variants.py [--sizes 544x960,448x800,384x640] [--skip-export] [--limit N]

1. Export D1 (.pt, sha f5d7772f) to static ONNX opset 18 at each HxW (ultralytics export), then static QDQ int8 with
   the 11_quantize_d1.py recipe (Conv only, per-channel, BDD *train* calibration 256 images, seed 17) at the same HxW.
2. Score every ONNX on the FULL BDD100K val with the phone's preprocessing: letterbox to HxW (scale min, centred
   pad 114, cv2 INTER_LINEAR), ONNX Runtime, then the ultralytics validator's NMS (multi-label, conf 0.001, IoU 0.7,
   max 300) and AP (10 IoU thresholds) on the 7 collision classes. fp32 runs on CUDA EP, int8 on CPU EP (real int8
   kernels, as on the phone).
Gate (protocol_e4_phone_fast.json): the 960x960 fp32 model (same as the app) must reproduce 0.629 +- 0.005 first.
Writes outputs/<utc>_det_variants/variants.json; ONNX files go to --model-dir.
"""

import argparse
import datetime
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import file_sha256, load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "perclass", HERE / "scripts" / "06_perclass_d1.py"
)
perclass = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perclass)
BDD10, SEVEN, match = perclass.BDD10, perclass.SEVEN, perclass.match

REF_MAP50_7C = 0.629  # 06_perclass_d1.py, BDD val, D1 .pt
TOL = 0.005
CALIB_N, CALIB_SEED = 256, 17


def letterbox(bgr, h, w):
    """Same as YoloD1.kt / ultralytics LetterBox(auto=False): returns NCHW float, scale, (left, top)."""
    ih, iw = bgr.shape[:2]
    r = min(h / ih, w / iw)
    nw, nh = round(iw * r), round(ih * r)
    x = np.full((h, w, 3), 114, np.uint8)
    top, left = round((h - nh) / 2 - 0.1), round((w - nw) / 2 - 0.1)
    x[top : top + nh, left : left + nw] = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    return (
        (x[:, :, ::-1].transpose(2, 0, 1)[None] / 255.0).astype(np.float32),
        r,
        (left, top),
    )


def export(pt: Path, h: int, w: int, model_dir: Path) -> Path:
    from ultralytics import YOLO

    dst = model_dir / f"d1_{w}x{h}.onnx"
    if dst.exists():
        return dst
    tmp = model_dir / "_export"
    tmp.mkdir(exist_ok=True)
    src = tmp / pt.name
    shutil.copy2(pt, src)
    out = YOLO(str(src)).export(
        format="onnx", imgsz=(h, w), opset=18, simplify=True, dynamic=False
    )
    Path(out).replace(dst)
    shutil.rmtree(tmp)
    return dst


def quantize(fp32: Path, h: int, w: int, bdd: Path) -> Path:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    int8 = fp32.with_name(fp32.stem + "_int8.onnx")
    if int8.exists():
        return int8
    train = sorted((bdd / "images" / "train").glob("*.jpg"))
    calib = [
        train[i]
        for i in np.random.default_rng(CALIB_SEED).choice(
            len(train), CALIB_N, replace=False
        )
    ]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            p = next(self.it, None)
            return (
                None
                if p is None
                else {"images": letterbox(cv2.imread(str(p)), h, w)[0]}
            )

    pre = fp32.with_name(fp32.stem + "_pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(
        str(pre),
        str(int8),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv"],
    )
    pre.unlink()
    return int8


def read_gt(label: Path, iw: int, ih: int):
    cls, box = [], []
    if label.exists():
        for line in label.read_text().split("\n"):
            v = line.split()
            if len(v) != 5 or BDD10[int(v[0])] not in SEVEN:
                continue
            cx, cy, bw, bh = (float(x) for x in v[1:])
            cls.append(SEVEN.index(BDD10[int(v[0])]))
            box.append(
                [
                    (cx - bw / 2) * iw,
                    (cy - bh / 2) * ih,
                    (cx + bw / 2) * iw,
                    (cy + bh / 2) * ih,
                ]
            )
    return np.array(cls, int), np.array(box, np.float32).reshape(-1, 4)


def score(onnx: Path, images: list, labels: Path, provider: str):
    import onnxruntime as ort
    from ultralytics.utils.metrics import ap_per_class
    from ultralytics.utils.nms import non_max_suppression

    sess = ort.InferenceSession(
        str(onnx), providers=list(dict.fromkeys([provider, "CPUExecutionProvider"]))
    )
    inp = sess.get_inputs()[0]
    h, w = inp.shape[2], inp.shape[3]
    iouv = np.linspace(0.5, 0.95, 10)
    tps, confs, pcs, gcs, ms = [], [], [], [], []
    for p in images:
        bgr = cv2.imread(str(p))
        x, r, (left, top) = letterbox(bgr, h, w)
        t0 = time.perf_counter()
        y = sess.run(None, {inp.name: x})[0]
        ms.append((time.perf_counter() - t0) * 1000)
        det = non_max_suppression(
            torch.from_numpy(y), 0.001, 0.7, multi_label=True, max_det=300
        )[0].numpy()
        keep = [i for i, c in enumerate(det[:, 5].astype(int)) if BDD10[c] in SEVEN]
        det = det[keep]
        box = det[:, :4].copy()
        box[:, [0, 2]] = (box[:, [0, 2]] - left) / r
        box[:, [1, 3]] = (box[:, [1, 3]] - top) / r
        pcls = np.array([SEVEN.index(BDD10[c]) for c in det[:, 5].astype(int)], int)
        gcls, gbox = read_gt(labels / (p.stem + ".txt"), bgr.shape[1], bgr.shape[0])
        tps.append(match(pcls, box, gcls, gbox, iouv))
        confs.append(det[:, 4])
        pcs.append(pcls)
        gcs.append(gcls)
    tp, conf, pc, gc = (np.concatenate(v) for v in (tps, confs, pcs, gcs))
    res = ap_per_class(tp, conf, pc, gc, names={i: n for i, n in enumerate(SEVEN)})
    ap, ucls = res[5], res[6].astype(int)
    return {
        "input_hw": [h, w],
        "provider": provider,
        "mAP50_7c": float(ap[:, 0].mean()),
        "mAP50_95_7c": float(ap.mean()),
        "AP50": {SEVEN[c]: float(ap[j, 0]) for j, c in enumerate(ucls)},
        "pc_infer_ms_p50": float(np.percentile(ms, 50)),
        "n_images": len(images),
        "sha256": file_sha256(onnx),
        "bytes": onnx.stat().st_size,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bdd-root",
        default=os.environ.get("BDD_DET_YOLO", "{drive}/d4_work/data/bdd100k_det_yolo"),
    )
    ap.add_argument(
        "--model-dir",
        default=os.environ.get("BENCH_MODELS", "{drive}/adas/bench_models"),
    )
    ap.add_argument(
        "--sizes", default="544x960,448x800,384x640", help="HxW list (stride 32)"
    )
    ap.add_argument(
        "--extra",
        default="{model_dir}/d1_640_int8.onnx",
        help="extra ONNX files to score as they are",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="first N val images only (smoke test; gates need the full set)",
    )
    a = ap.parse_args()
    drive = HERE.anchor.rstrip("\\/")
    bdd = Path(a.bdd_root.replace("{drive}", drive))
    model_dir = Path(a.model_dir.replace("{drive}", drive))
    cfg = load_config(HERE / "config.yaml")
    pt = Path(cfg["models"]["detector_pt"])
    assert file_sha256(pt).startswith(cfg["models"]["detector_sha256_prefix"])
    ref960 = Path(cfg["models"]["detector_onnx"])
    assert file_sha256(ref960).startswith(cfg["models"]["detector_onnx_sha256_prefix"])

    images = sorted((bdd / "images" / "val").glob("*.jpg"))
    if a.limit:
        images = images[: a.limit]
    labels = bdd / "labels" / "val"
    out = (
        HERE
        / "outputs"
        / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_det_variants"
        )
    )
    out.mkdir(parents=True)
    res = {
        "protocol": "protocols/protocol_e4_phone_fast.json",
        "pt_sha256": file_sha256(pt),
        "n_val": len(images),
        "nms": "ultralytics validator: multi-label, conf 0.001, IoU 0.7, max_det 300",
        "variants": {},
    }

    def save():
        (out / "variants.json").write_text(json.dumps(res, indent=1))

    import onnxruntime as ort

    ort.preload_dlls()
    gpu = (
        "CUDAExecutionProvider"
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else "CPUExecutionProvider"
    )
    res["variants"]["960x960_fp32"] = score(ref960, images, labels, gpu)
    base = res["variants"]["960x960_fp32"]["mAP50_7c"]
    print(f"960x960 fp32: mAP50 7c {base:.4f} (ref {REF_MAP50_7C})", flush=True)
    save()
    if not a.limit and abs(base - REF_MAP50_7C) > TOL:
        sys.exit(
            f"STOP: evaluator does not reproduce D1 ({base:.4f} vs {REF_MAP50_7C})"
        )

    todo = []
    for s in a.sizes.split(","):
        h, w = (int(v) for v in s.split("x"))
        fp32 = export(pt, h, w, model_dir)
        todo += [
            (f"{w}x{h}_fp32", fp32, gpu),
            (f"{w}x{h}_int8", quantize(fp32, h, w, bdd), "CPUExecutionProvider"),
        ]
    for e in filter(None, a.extra.split(",")):
        p = Path(e.replace("{model_dir}", str(model_dir)))
        todo.append((p.stem, p, "CPUExecutionProvider" if "int8" in p.stem else gpu))
    for name, path, prov in todo:
        v = score(path, images, labels, prov)
        v["path"] = str(path)
        v["drop_vs_960_fp32"] = base - v["mAP50_7c"]
        v["gate_map_pass"] = bool(v["drop_vs_960_fp32"] <= 0.06)
        res["variants"][name] = v
        save()
        print(
            f"{name}: mAP50 7c {v['mAP50_7c']:.4f} drop {v['drop_vs_960_fp32']:+.4f} "
            f"gate {'PASS' if v['gate_map_pass'] else 'FAIL'} | PC {v['pc_infer_ms_p50']:.1f} ms ({prov})",
            flush=True,
        )
    print("wrote", out / "variants.json")


if __name__ == "__main__":
    main()
