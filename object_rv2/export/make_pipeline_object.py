"""Build the object part of Drive `ADAS/Pipeline-material/models/object/` (runtime detector = D1, chosen in the Task 2
report: YOLOv8s fine-tuned @960 + RFS, seed 17, parent of every D4 run).
Writes into --out:
  yolov8s_best.pt               D1 PyTorch weights (sha256 f5d7772f..., same file as every D4 run's parent). Named
                                after the architecture because the runtime output contract only accepts architecture
                                model ids (yolov8s, ...); D1 vs the baseline yolov8s is told apart by sha256 + "variant"
  d1_rfs_960.onnx (+ .json)     ONNX export, imgsz 960, fp32, static 1x3x960x960, no NMS (Ultralytics post-processing)
  result_d1_rfs_seed17.json     result json in the object-rv2-result-v1 schema that Khang's runtime reads via --det-result
                                (weights resolved as '<model>_best.pt' next to the json, sha-checked)
Checks: ONNX vs .pt on N BDD val images at imgsz 960, conf 0.25 (box count + matched IoU + class agreement).
Run in the WSL venv:  python make_pipeline_object.py --out /mnt/d/FA26AI71_d4/pipeline_material/object"""
import argparse, hashlib, json, shutil
from datetime import datetime, timezone
from pathlib import Path

SEVEN = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
D1_SHA = "f5d7772fcc0bdfa5478bab06559321322dd8b6ed3ffb192b44b8586499178f89"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt", type=Path, default=Path("/mnt/d/FA26AI71_d4/d1_rfs_best.pt"))
    ap.add_argument("--remeasure", type=Path, default=Path("/mnt/d/FA26AI71_d4/eval_d4/d1_bdd_val_same_settings.json"))
    ap.add_argument("--bdd-val", type=Path, default=Path.home() / "adas_object_work/datasets/bdd100k_det_yolo/images/val")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-check", type=int, default=20)
    a = ap.parse_args()
    from ultralytics import YOLO
    import onnx, onnxruntime, ultralytics

    if sha256(a.pt) != D1_SHA:
        raise SystemExit(f"{a.pt}: sha256 is not D1 ({D1_SHA[:8]})")
    a.out.mkdir(parents=True, exist_ok=True)
    pt = a.out / "yolov8s_best.pt"
    shutil.copy2(a.pt, pt)
    tmp = a.out / "_export"; tmp.mkdir(exist_ok=True)
    shutil.copy2(a.pt, tmp / "d1_rfs_960.pt")
    exported = Path(YOLO(str(tmp / "d1_rfs_960.pt")).export(format="onnx", imgsz=960, half=False, dynamic=False,
                                                            simplify=True, nms=False, batch=1))
    onx = a.out / "d1_rfs_960.onnx"
    shutil.move(str(exported), onx)
    m = onnx.load(str(onx)); onnx.checker.check_model(m)
    io = {"inputs": [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
          "outputs": [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}
    names = YOLO(str(pt)).names
    side = {"schema": "onnx-export-v1", "model": "d1_rfs", "source_pt_sha256": D1_SHA, "onnx_sha256": sha256(onx),
            "bytes": onx.stat().st_size, "imgsz": 960, "precision": "fp32", "dynamic": False, "nms_in_graph": False,
            "opset": m.opset_import[0].version, "io": io, "names": {int(k): v for k, v in names.items()},
            "collision_classes": SEVEN, "conf_threshold": 0.25,
            "postprocess": "Ultralytics: YOLO('d1_rfs_960.onnx', task='detect').predict(img, imgsz=960, conf=0.25) does "
                           "letterbox + decode + NMS; raw onnxruntime output is (1, 4+10, 18900) boxes cxcywh + class scores",
            "exported_with": {"ultralytics": ultralytics.__version__, "onnx": onnx.__version__,
                              "onnxruntime": onnxruntime.__version__},
            "created_utc": datetime.now(timezone.utc).isoformat()}
    # parity .pt vs .onnx on BDD val images (public data)
    imgs = sorted(a.bdd_val.glob("*.jpg"))[: a.n_check]
    m_pt, m_ox = YOLO(str(pt)), YOLO(str(onx), task="detect")
    n_pt = n_ox = n_match = n_same_cls = 0; ious = []
    for im in imgs:
        rp = m_pt.predict(str(im), imgsz=960, conf=0.25, half=False, verbose=False)[0].boxes
        ro = m_ox.predict(str(im), imgsz=960, conf=0.25, verbose=False)[0].boxes
        bp, bo = rp.xyxy.tolist(), ro.xyxy.tolist(); cp, co = rp.cls.tolist(), ro.cls.tolist()
        n_pt += len(bp); n_ox += len(bo); used = set()
        for b, c in zip(bp, cp):
            best, bi = 0.5, None
            for k, o in enumerate(bo):
                if k not in used and iou(b, o) >= best:
                    best, bi = iou(b, o), k
            if bi is not None:
                used.add(bi); n_match += 1; ious.append(best); n_same_cls += int(co[bi] == c)
    side["parity_vs_pt"] = {"images": len(imgs), "boxes_pt": n_pt, "boxes_onnx": n_ox, "matched_iou50": n_match,
                            "same_class": n_same_cls, "mean_iou": round(sum(ious) / max(len(ious), 1), 4)}
    (a.out / "d1_rfs_960.onnx.json").write_text(json.dumps(side, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.rmtree(tmp)
    rm = json.loads(a.remeasure.read_text())
    pc = rm["per_class"]
    res = {"schema": "object-rv2-result-v1", "model": "yolov8s", "variant": "d1_rfs", "smoke": False,
           "note": "Runtime detector chosen in the Task 2 object report (D1 = YOLOv8s COCO->BDD seed 17, fine-tuned @960 "
                   "12 epochs with Repeat-Factor Sampling). metrics_val = re-measure of this best.pt on BDD100K val @960 "
                   "(the original training result json carried a copied value). Collision warning uses the 7 classes in "
                   "collision_classes; traffic light/sign/train are ignored downstream.",
           "best_pt": {"path": "yolov8s_best.pt", "bytes": pt.stat().st_size, "sha256": D1_SHA},
           "onnx": {"path": "d1_rfs_960.onnx", "sha256": side["onnx_sha256"], "imgsz": 960},
           "params_fused": 11129454, "gflops_fused": 28.452096,
           "metrics_val": {"imgsz": 960, "mAP50": rm["mAP50"], "mAP50_95": rm["mAP50_95"],
                           "mAP50_95_7class": sum(pc[c] for c in SEVEN) / len(SEVEN), "per_class_mAP50_95": pc},
           "collision_classes": SEVEN,
           "inference": {"imgsz": 960, "conf": 0.25, "half": True, "tracker": "botsort", "vn_remap": "on"},
           "provenance": {"training_args": "docs/reports/review2/repro/run_configs/d1_rfs960/d1_rfs_s17/args.yaml",
                          "parent": "YOLOv8s seed 17 protocol run (result_yolov8s_seed17.json)",
                          "report": "Bao_cao_Object_Task2_FA26AI71_v2_7lop (section 3)"},
           "created_utc": datetime.now(timezone.utc).isoformat()}
    (a.out / "result_d1_rfs_seed17.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(a.out), "onnx_sha256": side["onnx_sha256"][:12], "onnx_mb": round(side["bytes"] / 1e6, 1),
                      "io": io, "parity": side["parity_vs_pt"], "bdd7": round(res["metrics_val"]["mAP50_95_7class"], 4)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
