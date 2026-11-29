"""Package the W2 winner R1 for the runtime, next to the D1 package (make_pipeline_object.py), which stays untouched.
W2 trains per fold, so no run saw every human frame. The package is the fixed run w2_r1_foldA_s17 (seed 17 is the KITTI no-harm run, fold A
is the first in order), not a selection on A73. Its held-out A73 fold is B. Verdicts stay provisional until the blind human check.
Writes into --out: yolov8s_best.pt, r1_1280.onnx (+ .json), result_r1_seed17.json. Runtime imgsz is 1280. Run on the CPU in the WSL venv:
  python make_pipeline_r1.py --out /mnt/d/FA26AI71_d4/pipeline_material/object_r1"""
import argparse, json, shutil
from datetime import datetime, timezone
from pathlib import Path

from make_pipeline_object import SEVEN, iou, sha256

RUN = Path("/mnt/d/FA26AI71_d4/runs_w2/w2_r1_foldA_s17")
IMGSZ = 1280


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bdd-val", type=Path, default=Path.home() / "adas_object_work/datasets/bdd100k_det_yolo/images/val")
    ap.add_argument("--decision", type=Path, default=Path("/mnt/d/FA26AI71_d4/w2_decision.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-check", type=int, default=20)
    a = ap.parse_args()
    from ultralytics import YOLO
    import onnx, onnxruntime, ultralytics

    if json.loads(a.decision.read_text())["w2"]["winner"] != "R1":
        raise SystemExit("R1 is not the W2 winner")
    src = RUN / "weights/best.pt"
    a.out.mkdir(parents=True, exist_ok=True)
    pt = a.out / "yolov8s_best.pt"
    shutil.copy2(src, pt)
    pt_sha = sha256(pt)
    tmp = a.out / "_export"; tmp.mkdir(exist_ok=True)
    shutil.copy2(src, tmp / "r1_1280.pt")
    exported = Path(YOLO(str(tmp / "r1_1280.pt")).export(format="onnx", imgsz=IMGSZ, half=False, dynamic=False, simplify=True, nms=False, batch=1, device="cpu"))
    onx = a.out / "r1_1280.onnx"
    shutil.move(str(exported), onx)
    m = onnx.load(str(onx)); onnx.checker.check_model(m)
    io = {"inputs": [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
          "outputs": [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}
    side = {"schema": "onnx-export-v1", "model": "r1", "source_pt_sha256": pt_sha, "onnx_sha256": sha256(onx), "bytes": onx.stat().st_size, "imgsz": IMGSZ,
            "precision": "fp32", "dynamic": False, "nms_in_graph": False, "opset": m.opset_import[0].version, "io": io,
            "names": {int(k): v for k, v in YOLO(str(pt)).names.items()}, "collision_classes": SEVEN, "conf_threshold": 0.25,
            "exported_with": {"ultralytics": ultralytics.__version__, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__},
            "created_utc": datetime.now(timezone.utc).isoformat()}
    imgs = sorted(a.bdd_val.glob("*.jpg"))[: a.n_check]
    m_pt, m_ox = YOLO(str(pt)), YOLO(str(onx), task="detect")
    n_pt = n_ox = n_match = n_same = 0; ious = []
    for im in imgs:
        rp = m_pt.predict(str(im), imgsz=IMGSZ, conf=0.25, half=False, device="cpu", verbose=False)[0].boxes
        ro = m_ox.predict(str(im), imgsz=IMGSZ, conf=0.25, device="cpu", verbose=False)[0].boxes
        bp, bo = rp.xyxy.tolist(), ro.xyxy.tolist(); cp, co = rp.cls.tolist(), ro.cls.tolist()
        n_pt += len(bp); n_ox += len(bo); used = set()
        for b, c in zip(bp, cp):
            best, bi = 0.5, None
            for k, o in enumerate(bo):
                if k not in used and iou(b, o) >= best:
                    best, bi = iou(b, o), k
            if bi is not None:
                used.add(bi); n_match += 1; ious.append(best); n_same += int(co[bi] == c)
    side["parity_vs_pt"] = {"images": len(imgs), "boxes_pt": n_pt, "boxes_onnx": n_ox, "matched_iou50": n_match, "same_class": n_same,
                            "mean_iou": round(sum(ious) / max(len(ious), 1), 4)}
    (a.out / "r1_1280.onnx.json").write_text(json.dumps(side, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.rmtree(tmp)
    rj = json.loads((RUN / "result.json").read_text())
    res = {"schema": "object-rv2-result-v1", "model": "yolov8s", "variant": "w2_r1", "smoke": False, "provisional": True,
           "note": "W2 winner R1 (D4-7c recipe at imgsz 1280), run w2_r1_foldA_s17. Verdict provisional until the blind human check.",
           "best_pt": {"path": "yolov8s_best.pt", "bytes": pt.stat().st_size, "sha256": pt_sha},
           "onnx": {"path": "r1_1280.onnx", "sha256": side["onnx_sha256"], "imgsz": IMGSZ},
           "metrics_val": {"imgsz": IMGSZ, **rj["metrics_val"]}, "collision_classes": SEVEN,
           "inference": {"imgsz": IMGSZ, "conf": 0.25, "half": True, "tracker": "botsort", "vn_remap": "on"},
           "provenance": {"decision": "w2_decision.json", "preregistration": "docs/reports/review2/w2_w3_preregistration.md", "parent_sha256": rj["parent_best_pt_sha256"]},
           "created_utc": datetime.now(timezone.utc).isoformat()}
    (a.out / "result_r1_seed17.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(a.out), "onnx_mb": round(side["bytes"] / 1e6, 1), "io": io, "parity": side["parity_vs_pt"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
