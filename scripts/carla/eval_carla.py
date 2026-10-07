"""FUS-03: distance ablation on the CARLA capture (test only, nothing tuned here) -> distance_eval_v1 JSON.

Pipeline = the submitted runtime chain: YOLOv10s (imgsz 640, conf 0.25) -> vehicle type (runtime rule, >= 48 px)
-> Depth Anything V2 metric -> geodepth FusionEngine (size + type prior + residual B + ground contact).
Rows: mask_median (CARLA instance mask = oracle mask, the detector has no seg head), box_core_median,
box_full_median, fused. GT = forward distance to the nearest bottom-face point of the actor box.
Usage (handoff venv): python scripts/carla/eval_carla.py --capture outputs/<stamp>_carla_capture
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.data.kitti_tracking import match_frame
from geodepth.depth.dense import box_depth_median
from geodepth.eval.metrics import distance_metrics
from geodepth.integration.handoff_hook import FusionEngine
from geodepth.io import new_run_dir, read_jsonl, run_path, sha256_file, update_runs, write_json
from geodepth.perception.dense_depth import DepthAnythingV2
from geodepth.perception.vehicle_type import HEADS, VehicleTypeClassifier, runtime_vehicle_type

DET_IMGSZ, DET_CONF = 640, 0.25  # handoff runtime defaults (parallel_perception.py)
MATCH_IOU = 0.5
VEHICLE_BROAD = {"car", "truck", "bus", "motorcycle", "bicycle"}
METHODS = ("mask_median", "box_core_median", "box_full_median", "fused")


def camera_profile(cam: dict, path: Path) -> Path:
    doc = {
        "schema": "camera-profile-v1",
        "camera_id": f"carla_{cam['town']}",
        "image_width": cam["image_wh"][0],
        "image_height": cam["image_wh"][1],
        "fx": cam["fx"],
        "fy": cam["fy"],
        "cx": cam["cx"],
        "cy": cam["cy"],
        "distortion_coefficients": [0.0] * 5,
        "camera_height_m": cam["camera_height_m"],
        "camera_pitch_deg": 0.0,
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "CARLA sensor FOV + mount (exact)",
        "calibration_error": 0.0,
        "calibration_valid": True,
    }
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


def mask_median(depth: np.ndarray, inst_bgr: np.ndarray, actor_id: int) -> float:
    b, g = inst_bgr[..., 0].astype(np.int32), inst_bgr[..., 1].astype(np.int32)
    t = actor_id & 0xFFFF
    mask = ((g | (b << 8)) == t) | ((b | (g << 8)) == t)
    if not mask.any():
        return float("nan")
    small = cv2.resize(mask.astype(np.uint8), (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST).astype(
        bool
    )
    vals = depth[small]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    return float(np.median(vals)) if vals.size else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--residual-key", default="export_b_shape_ens_48")
    args = ap.parse_args()
    cap = Path(args.capture)
    cam = json.loads((cap / "camera.json").read_text(encoding="utf-8"))
    gts = defaultdict(list)
    for r in read_jsonl(cap / "gt.jsonl"):
        gts[r["frame"]].append(r)
    p = paths()
    from ultralytics import YOLO

    det = YOLO(str(p["handoff_models"] / "yolov10s_best.pt"))
    cmap = json.loads(
        (p["handoff_root"] / "Phân chia" / "Integration_Triet_Khang" / "contracts" / "class_mapping_v1.json").read_text(
            encoding="utf-8"
        )
    )["bdd_to_broad"]
    clf = VehicleTypeClassifier({h: p["handoff_models"] / f"yolo11s-cls-{h}_best.pt" for h in HEADS})
    dcfg = load_yaml(PROJECT_ROOT / "configs" / "method" / "dav2.yaml")
    dav2 = DepthAnythingV2(dcfg["model_id"], dcfg["input_wh"])
    out = new_run_dir(p["outputs"], "carla_eval")
    prior_path = run_path("size_prior_v1") / "size_prior_v1.json"
    engine = FusionEngine.from_files(
        size_prior=prior_path,
        camera=camera_profile(cam, out / "camera_profile.json"),
        residual=run_path(args.residual_key) / "b_residual.json",
    )
    rows = []
    frames = sorted((cap / "frames").glob("*.png"))
    for k, fpath in enumerate(frames):
        idx = int(fpath.stem)
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        inst = cv2.imread(str(cap / "inst" / fpath.name), cv2.IMREAD_COLOR)
        res = det.predict(bgr, imgsz=DET_IMGSZ, conf=DET_CONF, verbose=False)[0]
        dets = []
        for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.cls.cpu().numpy().astype(int)):
            broad = cmap.get(det.names[int(c)])
            if broad in VEHICLE_BROAD:
                dets.append(
                    {"broad_class": broad, "bbox_xyxy_px": [x1, y1, x2, y2], "contact_point_px": [(x1 + x2) / 2, y2]}
                )
        heads = [d["broad_class"] if d["broad_class"] in HEADS else None for d in dets]
        probs = clf.classify(bgr, [d["bbox_xyxy_px"] for d in dets], heads)
        for d, h, pr in zip(dets, heads, probs):
            d["vehicle_type"] = runtime_vehicle_type(pr, h, d["bbox_xyxy_px"][3] - d["bbox_xyxy_px"][1])
        depth = dav2(bgr)
        g = [x for x in gts.get(idx, []) if not x["truncated"]]  # same subset rule as KITTI (no truncated objects)
        matched = dict((j, i) for i, j in match_frame(dets, g, min_iou=MATCH_IOU))
        ts = (idx + 1) * 1_000_000_000  # frames are 0.5 s apart; unique track ids -> single-frame fusion
        for j, gt in enumerate(g):
            row = {"frame": idx, "broad_class": gt["broad_class"], "gt_m": gt["gt_nearest_m"], "detected": j in matched}
            if j in matched:
                d = dict(dets[matched[j]], track_id=f"{idx}_{j}")
                box = d["bbox_xyxy_px"]
                row["box_core_median"] = box_depth_median(depth, box, cam["image_wh"], 0.5)
                row["box_full_median"] = box_depth_median(depth, box, cam["image_wh"], 1.0)
                row["mask_median"] = mask_median(depth, inst, gt["actor_id"])
                fr = {"frame_id": f"carla_{idx:06d}", "timestamp_ns": ts, "image_wh": cam["image_wh"]}
                r = engine(fr, {"detections": [d]}, None, None, None, {"depth": None, "lane": None})[0]
                row["fused"] = r["fused"]["range_longitudinal_m"]
            rows.append(row)
        if k % 50 == 0:
            print(k, len(frames), flush=True)

    def block(rr):
        gt = np.array([r["gt_m"] for r in rr], float)
        outm = {}
        for m in METHODS:
            pred = np.array([r.get(m) if r.get(m) is not None else np.nan for r in rr], float)
            mm = distance_metrics(pred, gt)
            if mm["n"] >= 1:
                outm[m] = {
                    "n": mm["n"],
                    "coverage": round(mm["coverage"], 4),
                    "MAE_m": round(mm["mae"], 4),
                    "AbsRel": round(mm["abs_rel"], 4),
                    "p90_abs_err_m": round(mm["p90_abs_err"], 4),
                }
        return outm

    report = {
        "schema": "handoff-distance-eval-v1",
        "dataset": f"CARLA 0.9.16 {cam['town']} seed {cam['seed']}, {len(frames)} frames, capture {cap.name}; "
        "mask_median uses CARLA instance masks (oracle mask: yolov10s has no segmentation head)",
        "gt_source": "carla_actor_geometry",
        "frames": len(frames),
        "objects": len(rows),
        "detector_model_id": "yolov10s",
        "depth_model_id": "depth-anything-v2-metric-outdoor-small",
        "methods": block(rows),
        "per_class": {
            c: block([r for r in rows if r["broad_class"] == c]) for c in sorted({r["broad_class"] for r in rows})
        },
        "size_prior_sha256": sha256_file(prior_path),
        "tuned_on_this_set": False,
    }
    write_json(out / "distance_eval.json", report)
    write_json(
        out / "object_rows.json",
        {"detector_recall": float(np.mean([r["detected"] for r in rows])) if rows else 0.0, "rows": rows},
    )
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", "carla_eval", out)
    print(out)
    print(json.dumps(report["methods"], indent=1))


if __name__ == "__main__":
    main()
