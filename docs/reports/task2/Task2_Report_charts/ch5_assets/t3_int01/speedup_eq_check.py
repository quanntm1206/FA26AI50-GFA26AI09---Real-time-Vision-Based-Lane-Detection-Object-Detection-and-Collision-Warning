"""speedup_protocol_v1.json PC equivalence checks for S1/S2/S3 (cursor/int01-speedup code).

  python speedup_eq_check.py <repo> <a73 clip> <yolov8s best.pt> <engine> <bdd data.yaml> <out.json>
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

repo, clip, pt, eng, data_yaml, out = (Path(a) for a in sys.argv[1:7])
PC = repo / "Phân chia" / "Integration_Triet_Khang"
sys.path[:0] = [str(PC / "runtime"), str(PC / "machine")]
import speedups as S  # noqa: E402
import track_tools as T  # noqa: E402
import parallel_perception as PP  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import metrics as UM  # noqa: E402

res = {}
N = 300
cap = cv2.VideoCapture(str(clip)); frames = []
while len(frames) < N:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
tyaml = T.frozen_tracker_yaml(out.parent / "eq_tracker", "botsort")
meta = {"task": "detect", "model_id": "yolov8s", "weights_sha256": "eq-check", "engine_sha256": None}


def track_run(weights, prefetch=False, gpu=False):
    m = YOLO(str(weights), task="detect")
    pf = S.GmcPrefetcher() if prefetch else None
    rows, ms = [], []
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        if pf is not None:
            pf.try_install(m)
            pf.submit(f)
        r = T.object_frame_record(m, tyaml, f, f"a73_{i:06d}", i, "a73", i, meta, None, 0.25, "0", imgsz=960, tracker="botsort", half=True)
        if gpu and not getattr(m, "_gpu_inst", False) and getattr(m, "predictor", None) is not None:
            S.install_gpu_preprocess(m); m._gpu_inst = True
        ms.append((time.perf_counter() - t0) * 1000)
        rows.append([(d.get("track_id"), [round(v, 2) for v in d["bbox_xyxy_px"]]) for d in r["detections"]])
    if pf is not None:
        pf.close()
    return rows, float(np.median(ms[30:]))


# S1: exact equivalence of GMC prefetch, both with the .pt model and the TRT engine
for name, w in (("pt", pt), ("engine", eng)):
    base, t_base = track_run(w)
    pref, t_pref = track_run(w, prefetch=True)
    diff = [i for i, (a, b) in enumerate(zip(base, pref)) if a != b]
    res[f"S1_{name}"] = {"frames": len(base), "identical": not diff, "first_diff_frames": diff[:5],
                         "median_ms_base": t_base, "median_ms_prefetch": t_pref}
    print("S1", name, res[f"S1_{name}"], flush=True)

# S2 tracking effect (informative): engine with GPU preprocess vs CPU preprocess
base, _ = track_run(eng)
gpu, t_gpu = track_run(eng, gpu=True)
same = sum(a == b for a, b in zip(base, gpu))
res["S2_tracks_engine"] = {"frames_identical": same, "frames": len(base), "median_ms_gpu": t_gpu}
print("S2 tracks", res["S2_tracks_engine"], flush=True)

# S2 mAP parity on BDD val first 1000 images
c = yaml.safe_load(data_yaml.read_text())
root = Path(c["path"]); imgs = sorted((root / c["val"]).glob("*.jpg"))[:1000]
iouv = torch.linspace(0.5, 0.95, 10)


def gt_of(p):
    lab = root / "labels" / "val" / (p.stem + ".txt")
    a = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
    return a


def map_run(weights, gpu):
    m = YOLO(str(weights), task="detect")
    stats = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
    for k, p in enumerate(imgs):
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        r = m.predict([im], imgsz=960, half=True, conf=0.001, max_det=300, verbose=False)[0]
        if gpu and k == 0:
            S.install_gpu_preprocess(m)
            r = m.predict([im], imgsz=960, half=True, conf=0.001, max_det=300, verbose=False)[0]
        g = gt_of(p)
        gb = torch.tensor(g[:, 1:5], dtype=torch.float32)
        if len(gb):
            gb = torch.stack([(gb[:, 0] - gb[:, 2] / 2) * w, (gb[:, 1] - gb[:, 3] / 2) * h, (gb[:, 0] + gb[:, 2] / 2) * w, (gb[:, 1] + gb[:, 3] / 2) * h], 1)
        gc = torch.tensor(g[:, 0], dtype=torch.float32)
        pb, pc, pconf = r.boxes.xyxy.cpu().float(), r.boxes.cls.cpu().float(), r.boxes.conf.cpu().float()
        correct = np.zeros((len(pb), 10), bool)
        if len(pb) and len(gb):
            iou = UM.box_iou(gb, pb)
            for j, t in enumerate(iouv):
                x = torch.nonzero((iou >= t) & (gc[:, None] == pc[None]))
                if x.shape[0]:
                    mt = torch.cat((x, iou[x[:, 0], x[:, 1]][:, None]), 1).numpy()
                    mt = mt[mt[:, 2].argsort()[::-1]]
                    mt = mt[np.unique(mt[:, 1], return_index=True)[1]]
                    mt = mt[np.unique(mt[:, 0], return_index=True)[1]]
                    correct[mt[:, 1].astype(int), j] = True
        stats["tp"].append(correct); stats["conf"].append(pconf.numpy()); stats["pred_cls"].append(pc.numpy()); stats["target_cls"].append(gc.numpy())
    s = {k: np.concatenate(v, 0) for k, v in stats.items()}
    ap = UM.ap_per_class(s["tp"], s["conf"], s["pred_cls"], s["target_cls"])[5]
    return float(ap.mean()), float(ap[:, 0].mean())


for name, w in (("engine", eng), ("pt", pt)):
    cpu = map_run(w, False); gpu_ = map_run(w, True)
    res[f"S2_map_{name}"] = {"cpu_mAP50_95": cpu[0], "gpu_mAP50_95": gpu_[0], "delta": gpu_[0] - cpu[0], "pass_0.002": abs(gpu_[0] - cpu[0]) <= 0.002,
                             "cpu_mAP50": cpu[1], "gpu_mAP50": gpu_[1]}
    print("S2 map", name, res[f"S2_map_{name}"], flush=True)

# S3: decode equality on the real clip
def frames_of(**kw):
    idm = {}
    return [fr.image for fr in PP._frame_iter_video(clip, N, "a73", idm, **kw)]


a = frames_of(); b = frames_of(decode_thread=True)
res["S3_decode_thread"] = {"frames": len(a), "identical": len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))}
act = []; c_ = [fr.image for fr in PP._frame_iter_video(clip, N, "a73", {}, hw_decode=True, hw_decode_active_out=act)]
res["S3_hw_decode"] = {"active": bool(act and act[0]), "frames": len(c_),
                       "max_abs_diff": int(max(np.abs(x.astype(int) - y.astype(int)).max() for x, y in zip(a, c_))) if len(c_) == len(a) else None}
print("S3", res["S3_decode_thread"], res["S3_hw_decode"], flush=True)
out.write_text(json.dumps(res, indent=1, default=str))
print("EQ DONE")
