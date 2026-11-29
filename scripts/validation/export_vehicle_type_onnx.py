#!/usr/bin/env python3
"""Export car/truck YOLO-cls heads to ONNX + phone vehicle_type_manifest + agreement report.

Offline research tooling; not a safety system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PROTO_ROOT = HERE.parents[2]
NOTE = "offline research analysis; not a real-vehicle safety system"
DEFAULT_THRESHOLDS = PROTO_ROOT / "Phân chia/Integration_Triet_Khang/protocol/vehicle_type_inference_v1.json"
IMGSZ = 224


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_best_pt(result_json: Path, r: dict) -> Path:
    for w in (Path(r["best_pt"]["path"]), result_json.parent / f"{r['model']}_best.pt"):
        if w.is_file():
            if sha256_file(w) != r["best_pt"]["sha256"]:
                raise SystemExit(f"{w}: sha256 != {result_json} best_pt.sha256")
            return w
    raise SystemExit(f"best.pt for {r['model']} not found next to {result_json}")


def load_thresholds(path: Path) -> dict:
    t = json.loads(path.read_text(encoding="utf-8"))
    return {
        "min_box_height_px": int(t["min_box_height_px"]),
        "min_confidence": dict(t["min_confidence"]),
        "output_label_map": dict(t.get("output_label_map") or {}),
    }


def synthetic_crops(n: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        h = int(rng.integers(64, 180))
        w = int(rng.integers(64, 180))
        out.append(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))
    return out


def load_crop_dir(path: Path) -> list[np.ndarray]:
    import cv2

    crops = []
    for p in sorted(path.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        crops.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return crops


def export_head(result_json: Path, out_onnx: Path) -> tuple[dict, object]:
    from ultralytics import YOLO

    r = json.loads(result_json.read_text(encoding="utf-8"))
    weights = resolve_best_pt(result_json, r)
    model = YOLO(str(weights))
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    exported = model.export(format="onnx", imgsz=IMGSZ, opset=17, dynamic=False)
    exported_path = Path(str(exported))
    if exported_path.resolve() != out_onnx.resolve():
        out_onnx.write_bytes(exported_path.read_bytes())
    return r, model


def agreement_report(
    head: str,
    model,
    onnx_path: Path,
    classes: list[str],
    crops: list[np.ndarray],
) -> dict:
    from adas_baselines.app.vehicle_type import crop_v1, maybe_softmax, preprocess_crop_v1
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    n = 0
    top1_same = 0
    abs_diffs: list[float] = []
    for crop in crops:
        # wrap crop as a full image with a box covering it so crop_v1 margin still works
        img = crop
        h, w = img.shape[:2]
        box = [0.0, 0.0, float(w), float(h)]
        c = crop_v1(img, box)
        if c is None:
            continue
        tensor = preprocess_crop_v1(c)
        raw = sess.run(None, {iname: tensor})[0]
        probs = maybe_softmax(raw)
        oi = int(np.argmax(probs))
        oconf = float(probs[oi])
        pred = model.predict(crop, imgsz=IMGSZ, verbose=False)[0]
        ui = int(pred.probs.top1)
        uconf = float(pred.probs.top1conf)
        n += 1
        if oi == ui:
            top1_same += 1
        abs_diffs.append(abs(oconf - uconf))
    abs_arr = np.asarray(abs_diffs, float) if abs_diffs else np.asarray([0.0])
    return {
        "head": head,
        "n": n,
        "top1_identical_rate": float(top1_same / n) if n else None,
        "abs_prob_diff_p50": float(np.median(abs_arr)),
        "abs_prob_diff_max": float(np.max(abs_arr)),
        "classes": classes,
    }


def run(args) -> dict:
    thr_path = Path(args.thresholds)
    thr = load_thresholds(thr_path)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    heads_meta = {}
    reports = []
    crops = synthetic_crops(int(args.n_synthetic), int(args.seed))
    if args.crops_dir:
        crops = crops + load_crop_dir(Path(args.crops_dir))

    for head, result_arg, out_name in (
        ("car", args.car_result, "vt_car_224.onnx"),
        ("truck", args.truck_result, "vt_truck_224.onnx"),
    ):
        r, model = export_head(Path(result_arg), out_dir / out_name)
        names = [model.names[i] for i in sorted(model.names)]
        digest = sha256_file(out_dir / out_name)
        heads_meta[head] = {
            "file": out_name,
            "sha256": digest,
            "classes": names,
            "model_id": r.get("model", f"yolo11s-cls-{head}"),
            "best_pt_sha256": r["best_pt"]["sha256"],
        }
        reports.append(agreement_report(head, model, out_dir / out_name, names, crops))

    manifest = {
        "schema": "phone-vehicle-type-manifest-v1",
        "imgsz": IMGSZ,
        "heads": {
            "car": {k: heads_meta["car"][k] for k in ("file", "sha256", "classes")},
            "truck": {k: heads_meta["truck"][k] for k in ("file", "sha256", "classes")},
        },
        "min_box_height_px": thr["min_box_height_px"],
        "min_confidence": thr["min_confidence"],
        "output_label_map": thr["output_label_map"],
        "preprocess": "crop_v1",
        "thresholds_source": str(thr_path),
        "note": NOTE,
    }
    # keep model_id in a sidecar-friendly extension under heads for the replica
    for head in ("car", "truck"):
        manifest["heads"][head]["model_id"] = heads_meta[head]["model_id"]

    (out_dir / "vehicle_type_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    payload = {"schema": "vehicle-type-onnx-export-v1", "manifest": manifest, "agreement": reports, "note": NOTE}
    (out_dir / "agreement_report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# Vehicle type ONNX export agreement", ""]
    for r in reports:
        lines.append(
            f"- **{r['head']}**: n={r['n']}, top1_identical={r['top1_identical_rate']}, "
            f"|p| p50={r['abs_prob_diff_p50']:.4g}, max={r['abs_prob_diff_max']:.4g}"
        )
    lines += ["", f"_{NOTE}_", ""]
    (out_dir / "agreement_report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--car-result", required=True, help="vehicle-type-result-v2 JSON for car head")
    ap.add_argument("--truck-result", required=True, help="vehicle-type-result-v2 JSON for truck head")
    ap.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-synthetic", type=int, default=32)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--crops-dir", default=None, help="optional real crops dir (report only)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not Path(args.thresholds).is_file():
        # fall back to embedded defaults when Integration tree is absent
        print(f"warn: thresholds not found at {args.thresholds}; using embedded defaults", file=sys.stderr)
        tmp = Path(args.out)
        tmp.mkdir(parents=True, exist_ok=True)
        fallback = tmp / "_thresholds_fallback.json"
        from adas_baselines.app.vehicle_type import DEFAULT_THRESHOLDS

        fallback.write_text(
            json.dumps({"status": "chosen", **DEFAULT_THRESHOLDS}, indent=2),
            encoding="utf-8",
        )
        args.thresholds = str(fallback)
    payload = run(args)
    print(json.dumps({"agreement": payload["agreement"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
