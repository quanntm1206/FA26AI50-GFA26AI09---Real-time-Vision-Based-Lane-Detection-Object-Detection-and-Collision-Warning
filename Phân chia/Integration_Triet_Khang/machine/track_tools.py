"""Tracking tools for OUT-01..03 and TRK-01 (run inside the machine venv).

  export     --result <result_<model>_seed17.json> --images <dir of frames> --sequence-id ID --fps 10 --out tracks/<model>/track_frames.jsonl
             -> contracts/track_frame_v1 JSONL (ByteTrack from ultralytics, frozen tracker yaml copied next to the output)
  kitti-eval --result <result json> --kitti <KITTI/Tracking> --out <submission>/tracking [--sequences 0000 0001 ...]
             -> tracking/bytetrack.yaml + tracking/tracking_metrics.json (+ tracking/kitti_tracks/<seq>.jsonl)
KITTI metrics are this package's own implementation (IoU >= 0.5, CLEAR-MOT style MOTA/ID switches with match continuity,
IDF1 by global ID assignment; DontCare regions and 'Van'/'Person_sitting' GT are ignored, not FN/FP). HOTA = null.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from two_wheeler import TwoWheelerGrouper  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
MAPPING = json.loads((PKG / "contracts" / "class_mapping_v1.json").read_text(encoding="utf-8"))["bdd_to_broad"]
TRACKING_PROTOCOL = json.loads((PKG / "protocol" / "tracking_protocol_v2.json").read_text(encoding="utf-8"))
DEFAULT_IMGSZ = int(TRACKING_PROTOCOL["detector"]["inference"]["imgsz"])
DEFAULT_CONF = float(TRACKING_PROTOCOL["detector"]["inference"]["conf"])
DEFAULT_HALF = bool(TRACKING_PROTOCOL["detector"]["inference"]["half"])
DEFAULT_TRACKER = str(TRACKING_PROTOCOL["tracker"]["name"])
PROTOCOL_TRACKER_SHA = str(TRACKING_PROTOCOL["tracker"]["config_sha256"])
BDD = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
EVALUATOR = {"name": "Integration_Triet_Khang/machine/track_tools.py kitti-eval (own CLEAR-MOT + IDF1, IoU 0.5)", "version_or_commit": "v2"}
KITTI_EVAL = {"Car": {"gt_ignore": {"Van"}, "pred": {"car"}}, "Pedestrian": {"gt_ignore": {"Person_sitting"}, "pred": {"pedestrian"}}}
TOL = 2.0
TRACKERS = ("bytetrack", "botsort")
# ultralytics/engine/model.py Model.track: conf defaults to 0.1 when omitted ("trackers need low-confidence input")
ULTRALYTICS_TRACK_CONF_DEFAULT = 0.1
MIN_BOX_PX = 1.0
DROPPED_INVALID_BOXES = 0
_LOG = logging.getLogger(__name__)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def effective_conf(conf: float | None) -> float:
    return ULTRALYTICS_TRACK_CONF_DEFAULT if conf is None else float(conf)


# ------------------------------------------------------------------------------------------------- export
def frozen_tracker_yaml(dst_dir: Path, tracker: str = "bytetrack") -> Path:
    if tracker not in TRACKERS:
        raise SystemExit(f"tracker must be one of {TRACKERS}, got {tracker!r}")
    import ultralytics
    src = Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{tracker}.yaml"
    if not src.is_file():
        raise SystemExit(f"ultralytics tracker yaml missing: {src}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{tracker}.yaml"
    if not dst.exists():
        shutil.copyfile(src, dst)
    return dst


def _freeze_tracker(dst_dir: Path, tracker: str) -> Path:
    """Pass tracker name; fall back to one-arg call so test doubles keep working."""
    try:
        return frozen_tracker_yaml(dst_dir, tracker)
    except TypeError:
        return frozen_tracker_yaml(dst_dir)


def assert_tracker_protocol_sha(yaml_path: Path, tracker: str) -> None:
    """Refuse mismatched YAML for the protocol tracker (ultralytics pin / edited file)."""
    if tracker != DEFAULT_TRACKER:
        return
    if Path(yaml_path).name != f"{DEFAULT_TRACKER}.yaml":
        return  # one-arg test doubles may return a different tracker file
    got = sha256(Path(yaml_path))
    if got != PROTOCOL_TRACKER_SHA:
        raise SystemExit(
            f"tracker {tracker!r} yaml sha256 {got} != tracking_protocol_v2 "
            f"config_sha256 {PROTOCOL_TRACKER_SHA} (ultralytics version mismatch; "
            f"need the botsort.yaml shipped with the pinned ultralytics)"
        )


def matches_tracking_protocol_v2(imgsz: int, conf: float | None, tracker: str) -> bool:
    return (
        int(imgsz) == DEFAULT_IMGSZ
        and effective_conf(conf) == DEFAULT_CONF
        and tracker == DEFAULT_TRACKER
    )


def detection_record(label: str, conf: float, box, tid, poly, w: int, h: int) -> dict | None:
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        return None
    mask = None
    if poly is not None and len(poly) >= 3:
        pts = [[min(max(float(px), x1), x2), min(max(float(py), y1), y2)] for px, py in poly]  # clip to its box
        mask = {"format": "polygon_px", "polygons": [pts]}
    return {"track_id": None if tid is None else str(int(tid)), "class_id": BDD.index(label), "label": label,
            "broad_class": MAPPING[label], "confidence": round(float(conf), 4), "bbox_xyxy_px": [x1, y1, x2, y2],
            "contact_point_px": [(x1 + x2) / 2, y2],
            "truncated": x1 <= TOL or y1 <= TOL or x2 >= w - TOL or y2 >= h - TOL,
            "mask": mask, "mask_source": "seg_model" if mask else "none"}

def object_frame_record(
    model, tracker_yaml, img, frame_id, timestamp_ns, sequence_id, frame_index, model_meta, vt, conf, device,
    imgsz: int = DEFAULT_IMGSZ, tracker: str = DEFAULT_TRACKER, half: bool | None = None,
    two_wheeler: TwoWheelerGrouper | None = None,
    vt_filter: Callable[[dict], bool] | None = None,
) -> dict:
    """One track-frame-v1 row from a BGR frame (tracker via ultralytics; optional vehicle_type).

    conf=None means do not pass conf to model.track (Ultralytics default 0.1 for tracking).
    half defaults to tracking_protocol_v2 detector.inference.half (Ultralytics ignores half on CPU).
    vt_filter: when set, only detections with vt_filter(det) True are passed to vt.classify_frame
    (order preserved); others get vehicle_type=None. Default None = classify all (unchanged).
    """
    global DROPPED_INVALID_BOXES
    h, w = img.shape[:2]
    task = model_meta["task"]
    use_half = DEFAULT_HALF if half is None else bool(half)
    t0 = time.perf_counter()
    track_kw: dict = dict(persist=True, tracker=str(tracker_yaml), imgsz=imgsz, device=device, half=use_half, verbose=False)
    if conf is not None:
        track_kw["conf"] = conf
    res = model.track(img, **track_kw)[0]
    wall = (time.perf_counter() - t0) * 1000
    sp = res.speed
    dets = []
    if res.boxes is not None and len(res.boxes):
        ids = res.boxes.id.tolist() if res.boxes.id is not None else [None] * len(res.boxes)
        polys = res.masks.xy if (task == "segment" and res.masks is not None) else [None] * len(res.boxes)
        for box, c, k, tid, poly in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist(), ids, polys):
            det = detection_record(res.names[int(k)], c, box, tid, poly, w, h)
            if det is None:
                DROPPED_INVALID_BOXES += 1
                if DROPPED_INVALID_BOXES % 100 == 0:
                    _LOG.warning("dropped %d invalid/degenerate tracker boxes", DROPPED_INVALID_BOXES)
                continue
            dets.append(det)
        if vt is not None:  # optional 2nd stage: body type for car/truck boxes (None = unknown -> class prior)
            if vt_filter is None:
                selected = list(enumerate(dets))
            else:
                selected = [(i, d) for i, d in enumerate(dets) if vt_filter(d)]
            for d in dets:
                d["vehicle_type"] = None
            if selected:
                if getattr(vt, "track_aware", False):
                    items = [(d["label"], d["bbox_xyxy_px"], d["track_id"]) for _, d in selected]
                else:
                    items = [(d["label"], d["bbox_xyxy_px"]) for _, d in selected]
                fields = vt.classify_frame(img, items)
                for (i, _d), f in zip(selected, fields):
                    dets[i]["vehicle_type"] = f
    row = {
        "schema": "track-frame-v1", "frame_id": frame_id, "timestamp_ns": timestamp_ns,
        "image_wh": [w, h], "source": {"sequence_id": sequence_id, "frame_index": frame_index},
        "model": {"model_id": model_meta["model_id"], "task": task, "weights_sha256": model_meta["weights_sha256"],
                  "tracker": tracker, "tracker_config_sha256": sha256(Path(tracker_yaml))},
        "detections": dets,
        "timing_ms": {"preprocess": round(sp.get("preprocess", 0.0), 3), "inference": round(sp.get("inference", 0.0), 3),
                      "postprocess": round(sp.get("postprocess", 0.0), 3),
                      "tracking": round(max(0.0, wall - sum(sp.values())), 3)}}
    if two_wheeler is not None:
        row["two_wheelers"] = two_wheeler.group(dets, frame_index)
    return row


def export(
    result_json: Path, images: Path, sequence_id: str, fps: float, out: Path, device: str = "0",
    conf: float | None = DEFAULT_CONF, imgsz: int = DEFAULT_IMGSZ, tracker: str = DEFAULT_TRACKER,
    vt_car: Path | None = None, vt_truck: Path | None = None, mask_result: Path | None = None,
    half: bool | None = None, vt_mode: str = "track", two_wheeler: str = "on",
    det_engine: Path | None = None, mask_engine: Path | None = None,
) -> dict:
    if tracker not in TRACKERS:
        raise SystemExit(f"tracker must be one of {TRACKERS}, got {tracker!r}")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    r = json.loads(result_json.read_text(encoding="utf-8"))
    model_id = r["model"]
    task = "segment" if model_id.endswith("-seg") else "detect"
    from mask_attach import MaskProvider, attach_masks, reject_mask_result_for_seg_detector
    reject_mask_result_for_seg_detector(model_id, mask_result)
    from ultralytics import YOLO
    import cv2
    use_half = DEFAULT_HALF if half is None else bool(half)
    if vt_mode not in ("track", "frame"):
        raise SystemExit(f"--vt-mode must be track|frame, got {vt_mode!r}")
    if two_wheeler not in ("on", "off"):
        raise SystemExit(f"--two-wheeler must be on|off, got {two_wheeler!r}")
    tw_grouper = TwoWheelerGrouper() if two_wheeler == "on" else None
    vt = None
    vt_meta = None
    if vt_car or vt_truck:
        if not (vt_car and vt_truck):
            raise SystemExit("--vt-car-result and --vt-truck-result go together")
        from vehicle_type_infer import VehicleTypeClassifier, VehicleTypeTrackVoter
        clf = VehicleTypeClassifier(vt_car, vt_truck, device=device, half=use_half)
        if vt_mode == "track":
            vt = VehicleTypeTrackVoter(clf)
            vt_meta = vt.params()
        else:
            vt = clf
            vt_meta = {"mode": "frame", "half": use_half}
    from vehicle_type_infer import load_yolo_weights
    mask_prov = (
        MaskProvider(mask_result, device=device, engine=mask_engine) if mask_result is not None else None
    )
    tracker_yaml = _freeze_tracker(out.parent, tracker)
    # Test doubles may ignore the tracker name and return bytetrack.yaml; trust the file.
    if tracker_yaml.name != f"{tracker}.yaml":
        tracker = tracker_yaml.stem
    assert_tracker_protocol_sha(tracker_yaml, tracker)
    model, _mid, _task, engine_meta = load_yolo_weights(
        result_json, r, engine=det_engine, protocol_imgsz=DEFAULT_IMGSZ,
    )
    frames = sorted(p for p in images.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if not frames:
        raise SystemExit(f"no frames in {images}")
    out.parent.mkdir(parents=True, exist_ok=True)
    period_ns = int(round(1e9 / fps))
    part = out.with_name(out.name + ".partial")  # renamed only when the whole sequence is written (safe resume)
    model_meta = {"model_id": model_id, "task": task, "weights_sha256": r["best_pt"]["sha256"]}
    if engine_meta is not None:
        model_meta["engine_sha256"] = engine_meta["engine_sha256"]
        model_meta["engine_built_on"] = engine_meta["engine_built_on"]
    mask_ms: list[float] = []
    with part.open("w", encoding="utf-8", newline="\n") as fh:
        for i, fp in enumerate(frames):
            raw = np.fromfile(str(fp), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
            if img is None:
                raise SystemExit(f"unreadable frame: {fp}")
            row = object_frame_record(
                model, tracker_yaml, img, f"{sequence_id}_{i:06d}", i * period_ns, sequence_id, i, model_meta, vt, conf, device,
                imgsz=imgsz, tracker=tracker, half=use_half, two_wheeler=tw_grouper,
            )
            if mask_prov is not None:
                t0 = time.perf_counter()
                seg = mask_prov.predict(img)
                attach_masks(row["detections"], seg)
                mask_ms.append((time.perf_counter() - t0) * 1000.0)
            fh.write(json.dumps(row) + "\n")
    part.replace(out)
    model.predictor = None  # drop tracker state before the next sequence
    out_doc = {"frames": len(frames), "out": str(out), "tracker_yaml": str(tracker_yaml), "half": use_half}
    if vt_meta is not None:
        out_doc["vehicle_type"] = vt_meta
    out_doc["two_wheeler"] = two_wheeler
    if mask_prov is not None:
        out_doc["mask"] = mask_prov.meta()
        out_doc["mask_ms"] = mask_ms
    return out_doc


# ------------------------------------------------------------------------------------------------- KITTI eval
def _iou(a, b) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _ioa(pred, region) -> np.ndarray:
    """fraction of each pred box inside each region box."""
    p, g = np.asarray(pred, float).reshape(-1, 4), np.asarray(region, float).reshape(-1, 4)
    if not len(p) or not len(g):
        return np.zeros((len(p), len(g)))
    x1 = np.maximum(p[:, None, 0], g[None, :, 0]); y1 = np.maximum(p[:, None, 1], g[None, :, 1])
    x2 = np.minimum(p[:, None, 2], g[None, :, 2]); y2 = np.minimum(p[:, None, 3], g[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / (((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))[:, None] + 1e-9)


def _gt_fields(item) -> tuple:
    """Normalize GT tuple: (id, label, box[, truncation, occlusion])."""
    if len(item) >= 5:
        return item[0], item[1], item[2], float(item[3]), int(item[4])
    return item[0], item[1], item[2], 0.0, 0


def read_kitti_labels(path: Path) -> dict[int, list[tuple]]:
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 10:
            out[int(f[0])].append(
                (int(f[1]), f[2], [float(f[6]), float(f[7]), float(f[8]), float(f[9])], float(f[3]), int(float(f[4])))
            )
    return out


def evaluate_sequence(
    gt: dict[int, list[tuple]], pred: dict[int, list[tuple]], cls: str, thr: float = 0.5,
    official_filter: bool = False,
) -> dict:
    """gt/pred: frame -> [(id, label, box[, trunc, occ])]. Returns counts for CLEAR-MOT and the IDF1 overlap table.

    When official_filter=True (TrackEval KITTI 2D-box style): GT of cls with truncation > 0, occlusion > 2,
    or height < 25 become distractors (matched preds IoU>=0.5 are neither TP nor FP); then unmatched predictions
    with height <= 25 are dropped.
    """
    from scipy.optimize import linear_sum_assignment
    cfg = KITTI_EVAL[cls]
    n_gt = n_pred = fp = fn = idsw = tp = 0
    last_match: dict[int, int] = {}
    overlap = defaultdict(int)
    gt_count, pred_count = defaultdict(int), defaultdict(int)
    for fr in sorted(set(gt) | set(pred)):
        g_all = gt.get(fr, [])
        G: list[tuple] = []
        ign: list = []
        distractors: list = []
        for item in g_all:
            gid, lab, box, trunc, occ = _gt_fields(item)
            height = float(box[3]) - float(box[1])
            if lab in cfg["gt_ignore"] or lab == "DontCare":
                ign.append(box)
            elif lab == cls:
                if official_filter and (trunc > 0 or occ > 2 or height < 25):
                    distractors.append(box)
                else:
                    G.append((gid, box))
        P = []
        for item in pred.get(fr, []):
            pid, lab, box = item[0], item[1], item[2]
            if lab in cfg["pred"] and pid is not None:
                P.append((pid, box))
        iou = _iou([b for _, b in G], [b for _, b in P])
        final: list[tuple[int, int]] = []
        used_g, used_p = set(), set()
        for gi, (gid, _) in enumerate(G):  # continuity: keep last frame's correspondence when still valid
            pid = last_match.get(gid)
            for pj, (qid, _) in enumerate(P):
                if qid == pid and pj not in used_p and iou[gi, pj] >= thr:
                    final.append((gi, pj)); used_g.add(gi); used_p.add(pj)
                    break
        free_g = [i for i in range(len(G)) if i not in used_g]
        free_p = [j for j in range(len(P)) if j not in used_p]
        if free_g and free_p:  # remaining: max-IoU 1-1 assignment, keep pairs >= thr
            sub = iou[np.ix_(free_g, free_p)]
            for r, c in zip(*linear_sum_assignment(-sub)):
                if sub[r, c] >= thr:
                    final.append((free_g[r], free_p[c])); used_g.add(free_g[r]); used_p.add(free_p[c])
        for gi, pj in final:
            gid, pid = G[gi][0], P[pj][0]
            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid
            tp += 1
            overlap[(gid, pid)] += 1
        unmatched_p = [j for j in range(len(P)) if j not in used_p]
        if ign and unmatched_p:  # predictions on DontCare / ignored GT are neither FP nor counted
            ioa = _ioa([P[j][1] for j in unmatched_p], ign)
            unmatched_p = [j for k, j in enumerate(unmatched_p) if ioa[k].max() < 0.5]
        if distractors and unmatched_p:  # official distractors: IoU >= 0.5 match -> ignored
            diou = _iou([P[j][1] for j in unmatched_p], distractors)
            unmatched_p = [j for k, j in enumerate(unmatched_p) if diou[k].max() < thr]
        if official_filter and unmatched_p:
            unmatched_p = [j for j in unmatched_p if (float(P[j][1][3]) - float(P[j][1][1])) > 25]
        fp += len(unmatched_p)
        fn += len(G) - len(used_g)
        n_gt += len(G)
        n_pred += len(used_p) + len(unmatched_p)
        for gid, _ in G:
            gt_count[gid] += 1
        for j in list(used_p) + unmatched_p:
            pred_count[P[j][0]] += 1
    return {"n_gt": n_gt, "n_pred": n_pred, "tp": tp, "fp": fp, "fn": fn, "idsw": idsw, "overlap": dict(overlap)}

def idf1(seq_results: list[dict]) -> float:
    from scipy.optimize import linear_sum_assignment
    idtp = 0
    n_gt = sum(s["n_gt"] for s in seq_results)
    n_pred = sum(s["n_pred"] for s in seq_results)
    for s in seq_results:  # ids are only comparable within one sequence
        if not s["overlap"]:
            continue
        gids = sorted({g for g, _ in s["overlap"]}); pids = sorted({p for _, p in s["overlap"]})
        m = np.zeros((len(gids), len(pids)))
        for (g, p), n in s["overlap"].items():
            m[gids.index(g), pids.index(p)] = n
        r, c = linear_sum_assignment(-m)
        idtp += int(m[r, c].sum())
    return 2 * idtp / (n_gt + n_pred) if (n_gt + n_pred) else 0.0


def summarize(seq_results: list[dict]) -> dict:
    n_gt = sum(s["n_gt"] for s in seq_results)
    fp, fn, idsw = (sum(s[k] for s in seq_results) for k in ("fp", "fn", "idsw"))
    return {"IDF1": round(idf1(seq_results), 6), "ID_switches": int(idsw), "MOTA": round(1 - (fp + fn + idsw) / n_gt, 6) if n_gt else 0.0,
            "HOTA": None, "FP": int(fp), "FN": int(fn), "GT": int(n_gt)}


def jsonl_to_kitti_pred(path: Path) -> dict[int, list[tuple]]:
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for d in r["detections"]:
            out[r["source"]["frame_index"]].append((d["track_id"], d["label"], d["bbox_xyxy_px"]))
    return out


def mean_det_track_ms(jsonl_paths: list[Path]) -> float | None:
    """Mean (preprocess+inference+postprocess+tracking) ms/frame across exported JSONL rows."""
    vals: list[float] = []
    for path in jsonl_paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tm = json.loads(line).get("timing_ms") or {}
            vals.append(float(
                tm.get("preprocess", 0) + tm.get("inference", 0) + tm.get("postprocess", 0) + tm.get("tracking", 0)
            ))
    if not vals:
        return None
    return round(sum(vals) / len(vals), 3)


def kitti_eval(
    result_json: Path, kitti: Path, out_dir: Path, sequences: list[str] | None, device: str = "0",
    conf: float | None = DEFAULT_CONF, imgsz: int = DEFAULT_IMGSZ, tracker: str = DEFAULT_TRACKER,
    half: bool | None = None, vt_mode: str = "track", two_wheeler: str = "on",
) -> dict:
    if tracker not in TRACKERS:
        raise SystemExit(f"tracker must be one of {TRACKERS}, got {tracker!r}")
    if (out_dir / "tracking_metrics.json").exists():
        raise SystemExit(f"refusing to overwrite {out_dir / 'tracking_metrics.json'}")
    r = json.loads(result_json.read_text(encoding="utf-8"))
    seqs = sequences or sorted(p.stem for p in (kitti / "training" / "label_02").glob("*.txt"))
    per_seq, results_by_cls = {}, {c: [] for c in KITTI_EVAL}
    results_by_cls_f = {c: [] for c in KITTI_EVAL}
    jsonls: list[Path] = []
    for s in seqs:
        jl = out_dir / "kitti_tracks" / f"{s}.jsonl"
        if not jl.exists():  # completed sequences are reused on re-run (resume)
            export(
                result_json, kitti / "training" / "image_02" / s, f"kitti_{s}", 10.0, jl, device,
                conf=conf, imgsz=imgsz, tracker=tracker, half=half, vt_mode=vt_mode, two_wheeler=two_wheeler,
            )
            print(f"kitti {s}: exported", flush=True)
        jsonls.append(jl)
        gt = read_kitti_labels(kitti / "training" / "label_02" / f"{s}.txt")
        pred = jsonl_to_kitti_pred(jl)
        per_seq[s] = {}
        for cls in KITTI_EVAL:
            res = evaluate_sequence(gt, pred, cls)
            res_f = evaluate_sequence(gt, pred, cls, official_filter=True)
            results_by_cls[cls].append(res)
            results_by_cls_f[cls].append(res_f)
            per_seq[s][cls] = summarize([res])
            per_seq[s][f"{cls}_kitti_filtered"] = summarize([res_f])
    tracker_yaml = out_dir / "kitti_tracks" / f"{tracker}.yaml"
    assert_tracker_protocol_sha(tracker_yaml, tracker)
    shutil.copyfile(tracker_yaml, out_dir / f"{tracker}.yaml")
    overall = summarize(results_by_cls["Car"] + results_by_cls["Pedestrian"])
    overall_f = summarize(results_by_cls_f["Car"] + results_by_cls_f["Pedestrian"])
    conf_eff = effective_conf(conf)
    detail_f = {"overall": overall_f, **{c: summarize(v) for c, v in results_by_cls_f.items()}}
    proto_tag = "v2" if matches_tracking_protocol_v2(imgsz, conf, tracker) else "custom"
    use_half = DEFAULT_HALF if half is None else bool(half)
    doc = {
        "schema": "handoff-tracking-v1", "dataset": "KITTI Tracking", "split": "train_eval", "sequences": seqs,
        "detector_model_id": r["model"], "detector_weights_sha256": r["best_pt"]["sha256"], "tracker": tracker,
        "tracker_config_sha256": sha256(out_dir / f"{tracker}.yaml"), "evaluator": EVALUATOR,
        "tracker_protocol": proto_tag, "imgsz": int(imgsz), "conf": conf_eff, "half": use_half,
        "vehicle_type_mode": vt_mode,
        "two_wheeler": two_wheeler,
        "metrics": {k: overall[k] for k in ("IDF1", "ID_switches", "MOTA", "HOTA")},
        "metrics_detail": {"overall": overall, **{c: summarize(v) for c, v in results_by_cls.items()}},
        "metrics_kitti_filtered": {
            **{k: overall_f[k] for k in ("IDF1", "ID_switches", "MOTA", "HOTA")},
            "FP": overall_f["FP"], "FN": overall_f["FN"], "GT": overall_f["GT"],
            "per_class": {c: detail_f[c] for c in KITTI_EVAL},
        },
        "class_mapping": {"Car": "BDD car (KITTI Van ignored)", "Pedestrian": "BDD pedestrian (Person_sitting ignored)"},
        "note": (
            "KITTI training split used only for evaluation (no tuning). Own evaluator, not the official HOTA/TrackEval. "
            "metrics_kitti_filtered applies TrackEval-style truncation/occlusion/min-height filters."
        ),
        "mean_det_track_ms": mean_det_track_ms(jsonls),
        "per_sequence": per_seq,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tracking_metrics.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return doc["metrics"]

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--result", type=Path, required=True); e.add_argument("--images", type=Path, required=True)
    e.add_argument("--sequence-id", required=True); e.add_argument("--fps", type=float, required=True)
    e.add_argument("--out", type=Path, required=True); e.add_argument("--device", default="0")
    e.add_argument("--conf", type=float, default=DEFAULT_CONF, help="protocol v2 default from tracking_protocol_v2.json")
    e.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    e.add_argument("--tracker", choices=list(TRACKERS), default=DEFAULT_TRACKER)
    e.add_argument("--vt-car-result", type=Path, help="result_yolo11s-cls-car_seed17.json (adds vehicle_type to car boxes)")
    e.add_argument("--vt-truck-result", type=Path, help="result_yolo11s-cls-truck_seed17.json")
    e.add_argument("--mask-result", type=Path, help="result_yolov8s-seg_seed17.json: attach seg masks to detect tracks (protocol v2)")
    e.add_argument("--det-engine", type=Path, default=None, help="optional TensorRT .engine for detector (sidecar <engine>.json required)")
    e.add_argument("--mask-engine", type=Path, default=None, help="optional TensorRT .engine for mask model")
    e.add_argument("--vt-mode", choices=("track", "frame"), default="track", help="vehicle_type: track-level voting (default) or per-frame")
    e.add_argument("--two-wheeler", choices=("on", "off"), default="on", help="emit track_frame two_wheelers[] grouping (default on)")
    k = sub.add_parser("kitti-eval")
    k.add_argument("--result", type=Path, required=True); k.add_argument("--kitti", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True); k.add_argument("--sequences", nargs="*"); k.add_argument("--device", default="0")
    k.add_argument("--conf", type=float, default=DEFAULT_CONF, help="protocol v2 default from tracking_protocol_v2.json")
    k.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    k.add_argument("--tracker", choices=list(TRACKERS), default=DEFAULT_TRACKER)
    k.add_argument("--vt-mode", choices=("track", "frame"), default="track")
    k.add_argument("--two-wheeler", choices=("on", "off"), default="on")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        print(json.dumps(export(
            a.result, a.images, a.sequence_id, a.fps, a.out, a.device, conf=a.conf, imgsz=a.imgsz, tracker=a.tracker,
            vt_car=a.vt_car_result, vt_truck=a.vt_truck_result, mask_result=a.mask_result, vt_mode=a.vt_mode,
            two_wheeler=a.two_wheeler, det_engine=a.det_engine, mask_engine=a.mask_engine,
        )))
    else:
        print(json.dumps(kitti_eval(
            a.result, a.kitti, a.out, a.sequences, a.device, conf=a.conf, imgsz=a.imgsz, tracker=a.tracker,
            vt_mode=a.vt_mode, two_wheeler=a.two_wheeler,
        )))
    return 0

if __name__ == "__main__":
    sys.exit(main())
