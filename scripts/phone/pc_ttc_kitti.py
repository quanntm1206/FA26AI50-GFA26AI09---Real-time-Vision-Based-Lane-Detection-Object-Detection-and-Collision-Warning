"""PC reference run of distance + TTC on KITTI Tracking sequences, written in the phone tracks.csv format so that
kitti_replay_score.py scores PC and phone runs identically (amendment 6c night task N2, descriptive comparison, no gate).

Pipeline (PC, newest Distance_TTC_v2 TTC):
  detector  D1 teacher (d1_rfs_best.pt, 7 BDD classes, imgsz 960, conf 0.25) + Ultralytics ByteTrack (persist per sequence);
  range     z = f_y * H_prior / h_px with the Distance_TTC_v2 config priors (prior_fixed_h, yolo_to_kitti class map);
  TTC       dtt.ttc_kf.ScaleEKF (protocol_v8_ttc_kf.json, locked 2026-11-09; EKF-h = height-only measurement), sigma_e 1.5,
            sigma_a 10 (the protocol's chosen values) and the config kf block; TTC = 1 / r when r > 0 and age >= min_age;
  lead      nearest vehicle / person whose ground point is inside the 1.75 m corridor, X = (u - cx) * camH / (y2 - cy)
            (GeoCorridor of the app, KITTI calibration fy 721.5377, cx 609.5593, cy 172.854, camH 1.65);
  level     2 when TTC <= 1.5 s, 1 when TTC <= 2.7 s (the app's TTC levels), else 0.

  E:/venvs/dtt/Scripts/python.exe scripts/phone/pc_ttc_kitti.py --dtt "E:/Đồ án/Distance_TTC_v2" \
      --weights D:/FA26AI71_d4/d1_rfs_best.pt --seqs 0000,0001,0002,0003,0005,0006,0007,0008 --out D:/FA26AI71_d4/out/amend6/pc_kitti
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

FY, CX, CY, CAM_H, HALF_W = 721.5377, 609.5593, 172.854, 1.65, 1.75
WARN_S, CRIT_S = 2.7, 1.5
FPS = 10.0
D1_TO_KITTI = {"car": "Car", "truck": "Truck", "bus": "Truck", "pedestrian": "Pedestrian", "rider": "Cyclist",
               "motorcycle": "Cyclist", "bicycle": "Cyclist"}
APP_CLS = {"car": "car", "truck": "truck", "bus": "bus", "pedestrian": "pedestrian", "rider": "rider",
           "motorcycle": "motorcycle", "bicycle": "bicycle"}
HEADER = ["t_ns", "frame_id", "video_ms", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "range_m", "v2m_m", "ttc_s", "level",
          "is_lead", "fuc_status", "predicted"]


def level_of(ttc):
    if ttc is None:
        return 0
    return 2 if ttc <= CRIT_S else (1 if ttc <= WARN_S else 0)


def lateral_m(u, y2, cx, cam_h, horizon_y):
    """Corridor lateral of the lead selection: (u - cx) * cam_h / (y2 - horizon_y); None when y2 <= horizon_y + 1."""
    return (u - cx) * cam_h / (y2 - horizon_y) if y2 > horizon_y + 1 else None


def main(argv=None) -> int:
    global FY, CX, CY, CAM_H, FPS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dtt", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    # video mode (VN clip): frames sampled at --sample-fps between --from-min and --to-min; calibration overrides
    ap.add_argument("--video", default="")
    ap.add_argument("--sample-fps", type=float, default=10.0)
    ap.add_argument("--from-min", type=float, default=0.0)
    ap.add_argument("--to-min", type=float, default=1e9)
    ap.add_argument("--fy", type=float, default=FY)
    ap.add_argument("--cx", type=float, default=CX)
    ap.add_argument("--cy", type=float, default=CY)
    ap.add_argument("--cam-h", type=float, default=CAM_H)
    ap.add_argument("--horizon-y", type=float, default=None,
                    help="amendment 66b: horizon row of the corridor lateral (default None = --cy)")
    ap.add_argument("--name-map", default=None,
                    help="amendment 75: JSON {model class name: app class} for non-BDD detectors (e.g. COCO person -> pedestrian); unmapped names dropped")
    ap.add_argument("--run-prefix", default="pcD1ekfh_", help="amendment 75: run folder prefix (default unchanged)")
    ap.add_argument("--nms-iou", type=float, default=0.7, help="amendment 75: NMS IoU of the detector (Ultralytics default 0.7)")
    a = ap.parse_args(argv)
    name_map = json.loads(a.name_map) if a.name_map else None
    FY, CX, CY, CAM_H = a.fy, a.cx, a.cy, a.cam_h
    HY = a.horizon_y if a.horizon_y is not None else CY
    sys.path.insert(0, str(Path(a.dtt) / "src"))
    from dtt import tracking_io as tio
    from dtt.ttc_kf import HEIGHT_ONLY_CLASSES, ScaleEKF
    import torch
    from ultralytics import YOLO

    cfg = tio.load_config(Path(a.dtt) / "config.yaml")
    priors = cfg["prior_fixed_h"]
    kf = dict(cfg["ttc"]["kf"]) if "kf" in cfg.get("ttc", {}) else None
    if kf is None:  # the kf block sits under another key in some config versions: search it
        def find(d):
            if isinstance(d, dict):
                if "sigma_e_grid" in d:
                    return d
                for v in d.values():
                    r = find(v)
                    if r is not None:
                        return r
            return None
        kf = dict(find(cfg))
    kf.update({"sigma_e": 1.5, "sigma_a": 10.0})
    if a.weights.endswith(".onnx") and "yolox" in Path(a.weights).name:      # amendment 75: self-driving-ish YOLOX-nano
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ext75"))
        from yolox_track import YoloxTrackModel
        model = YoloxTrackModel(a.weights)
    else:
        model = YOLO(a.weights)
    device = 0 if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    summary = {}
    def video_frames():
        import cv2
        cap = cv2.VideoCapture(a.video)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(vfps / a.sample_fps)))
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = i / vfps
            if t > a.to_min * 60:
                break
            if t >= a.from_min * 60 and i % step == 0:
                ok, img = cap.retrieve()
                if ok:
                    yield t, img.copy()
            i += 1
    for seq in a.seqs.split(","):
        if a.video:
            FPS = a.sample_fps
            frames = video_frames()  # streamed: 1080p frames are not held in memory
        else:
            frames = sorted((tio.tracking_dir(cfg) / "image_02" / seq).glob("*.png"))
        run = out / f"{a.run_prefix}{seq}"
        run.mkdir(parents=True, exist_ok=True)
        rc = {"range": "pc_prior", "ttc": "pc_ekf_h", "lead": "pc_geo", "fy": FY, "cx": CX, "cy": CY, "cam_h": CAM_H}
        if a.horizon_y is not None:
            rc["horizon_y"] = a.horizon_y
        (run / "headless.json").write_text(json.dumps({"video": Path(a.video).name if a.video else f"kitti_{seq}.mp4", "run_config": rc}), encoding="utf-8")
        (run / "run.json").write_text(json.dumps({"mode": "pc", "settings": {"run_config": rc, "detector": Path(a.weights).name}}),
                                      encoding="utf-8")
        filters: dict[int, ScaleEKF] = {}
        model.predictor = None  # reset the tracker state per sequence
        rows = []
        for fi, p in enumerate(frames):
            vt = None
            if a.video:
                vt, p = p
            r = model.track(p if a.video else str(p), persist=True, tracker="bytetrack.yaml", imgsz=a.imgsz, conf=a.conf, iou=a.nms_iou,
                            device=device, verbose=False)[0]
            t = vt if vt is not None else fi / FPS
            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                for box, tid, c, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                           r.boxes.cls.cpu().numpy()):
                    name = model.names[int(cl)]
                    if name_map is not None:
                        name = name_map.get(name)
                    if name not in D1_TO_KITTI:
                        continue
                    x1, y1, x2, y2 = (float(v) for v in box)
                    w, h = x2 - x1, y2 - y1
                    if h <= 1:
                        continue
                    kc = D1_TO_KITTI[name]
                    z = FY * priors[kc] / h
                    f = filters.setdefault(int(tid), ScaleEKF(kf))
                    o = f.step(t, w, h, z, kc in HEIGHT_ONLY_CLASSES or name in HEIGHT_ONLY_CLASSES)
                    ttc = 1.0 / o["r"] if o["r"] > 1e-6 and o["age"] >= kf.get("min_age", 5) else None
                    if ttc is not None and ttc > 100:
                        ttc = None
                    u = 0.5 * (x1 + x2)
                    lat = lateral_m(u, y2, CX, CAM_H, HY)
                    dets.append(dict(tid=int(tid), cls=APP_CLS[name], conf=float(c), box=(x1, y1, x2, y2), z=z, ttc=ttc, lat=lat))
            lead = min((d for d in dets if d["lat"] is not None and abs(d["lat"]) <= HALF_W), key=lambda d: d["z"], default=None)
            for d in dets:
                is_lead = d is lead
                rows.append([int(round(t * 1e9)), fi + 1, int(round(t * 1000)), d["tid"], d["cls"], f"{d['conf']:.4f}",
                             *(f"{v:.2f}" for v in d["box"]), f"{d['z']:.3f}", "", "" if d["ttc"] is None else f"{d['ttc']:.4f}",
                             level_of(d["ttc"]) if is_lead else 0, int(is_lead), "", 0])
        with open(run / "tracks.csv", "w", newline="", encoding="utf-8") as fo:
            wr = csv.writer(fo)
            wr.writerow(HEADER)
            wr.writerows(rows)
        summary[seq] = {"frames": fi + 1 if rows or fi else 0, "rows": len(rows)}
        print(json.dumps({"seq": seq, **summary[seq]}), flush=True)
    (out / "pc_run.json").write_text(json.dumps({"params": {"weights": a.weights, "imgsz": a.imgsz, "conf": a.conf, "kf": kf,
                                                            "warn_s": WARN_S, "crit_s": CRIT_S}, "seqs": summary}, indent=1),
                                     encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
