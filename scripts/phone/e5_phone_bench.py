"""E5 phone bench on the Samsung A73 (protocol docs/reports/e5/phone_bench_protocol_v1.json): sets, PC replicas, scoring.

  prepare      --bdd-images DIR --bdd-labels DIR --culane-root DIR --out SETS   (bdd_val330, culane_val330 + manifest.json)
  replica-det  --set SETS/bdd_val330 --tflite FILE --out FILE   (LiteRT/TFLite interpreter + numpy port of the Kotlin path)
  replica-lane --set SETS/culane_val330 --onnx FILE --input-wh 640x256 --out FILE
  score        --sets SETS --runs DIR --replica-det FILE --replica-lane FILE --out FILE
  score-fps    --grid DIR --stream DIR --accuracy accuracy.json --parity score.json --out FILE   (phone_fps_protocol_v1)

The replicas use cv2 INTER_LINEAR resizes, so they are compared with phone runs made with `--es resize cv2`.
Offline research measurement, not a safety validation."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "validation"))

N_SET, WARMUP = 330, 30
SEVEN = [0, 1, 2, 3, 4, 6, 7]
BDD_NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
CONF_CURVE, CONF_OP, IOU_NMS, MAX_BOXES = 0.001, 0.30, 0.50, 300
DET_IN_W, DET_IN_H = 960, 544
GATES = {"A_map": 0.01, "C_pr": 0.02, "D_match": 0.95, "L_lane": 0.95}


def jdump(p, o):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(o, indent=1), encoding="utf-8")


def flat_id(rel):
    return rel.strip("/").replace("/", "__").rsplit(".", 1)[0]


# ------------------------------------------------------------------ prepare
def prepare(a):
    out = Path(a.out)
    bdd = sorted(Path(a.bdd_images).glob("*.jpg"))[:N_SET]
    culane = [l.strip().lstrip("/") for l in (Path(a.culane_root) / "list/val.txt").read_text().splitlines() if l.strip()][:N_SET]
    for name, rels, src_root, task in (("bdd_val330", [p.name for p in bdd], Path(a.bdd_images), "object"),
                                       ("culane_val330", culane, Path(a.culane_root), "lane_clrnet")):
        d = out / name
        (d / "img").mkdir(parents=True, exist_ok=True)
        items, ids = [], {}
        for rel in rels:
            fid = flat_id(rel)
            dst = f"img/{fid}{Path(rel).suffix}"
            shutil.copy2(src_root / rel, d / dst)
            ids[fid] = rel
            items.append({"id": fid, "file": dst, "tasks": [task]})
        jdump(d / "manifest.json", {"set": name, "items": items})
        jdump(d / "sample_ids.json", ids)
        if task == "object":   # GT for the scored items, YOLO txt copied next to the set (not pushed to the phone)
            (d / "labels").mkdir(exist_ok=True)
            for rel in rels:
                lab = Path(a.bdd_labels) / (Path(rel).stem + ".txt")
                if lab.exists():
                    shutil.copy2(lab, d / "labels" / lab.name)
        print(name, len(items))


# ------------------------------------------------------------------ replicas
def letterbox_nhwc(rgb, meta, in_h=DET_IN_H, in_w=DET_IN_W):
    """Kotlin TfliteYoloDetector.letterboxNhwc with the cv2 resize path."""
    import cv2
    h, w = rgb.shape[:2]
    nw, nh = max(1, int(w * meta.scale)), max(1, int(h * meta.scale))
    x = np.full((in_h, in_w, 3), 114 / 255.0, np.float32)
    px, py = int(meta.pad_x), int(meta.pad_y)
    r = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x[py:py + nh, px:px + nw] = r[:in_h - py, :in_w - px]
    return x[None]


def letterbox_meta_rect(w, h, in_h=DET_IN_H, in_w=DET_IN_W):
    """Kotlin YoloDecode.letterboxMeta(srcW, srcH, dstW, dstH)."""
    from adas_baselines.app.phone_yolo import LetterboxMeta
    s = min(in_w / w, in_h / h)
    nw, nh = int(w * s), int(h * s)
    return LetterboxMeta(max(in_w, in_h), float(s), (in_w - nw) / 2.0, (in_h - nh) / 2.0, int(w), int(h))


def replica_det(a):
    import cv2
    from adas_baselines.app.phone_yolo import decode_and_nms
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=a.tflite, num_threads=4)
    it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    in_h, in_w = (int(v) for v in it.get_input_details()[0]["shape"][1:3])
    d = Path(a.set)
    items = []
    for x in json.loads((d / "manifest.json").read_text())["items"]:
        rgb = cv2.imread(str(d / x["file"]))[:, :, ::-1]
        meta = letterbox_meta_rect(rgb.shape[1], rgb.shape[0], in_h, in_w)
        it.set_tensor(i_in, letterbox_nhwc(rgb, meta, in_h, in_w))
        it.invoke()
        o = it.get_tensor(i_out)[0].copy()          # [14, N], boxes normalised by input W/H
        o[[0, 2]] *= in_w
        o[[1, 3]] *= in_h
        dets = decode_and_nms(o, len(BDD_NAMES), BDD_NAMES, meta, conf_thresh=CONF_CURVE, iou_thresh=IOU_NMS)
        dets = sorted(dets, key=lambda b: b.score, reverse=True)[:MAX_BOXES]
        items.append({"id": x["id"], "object": {"boxes": [{"cls": b.class_name, "score": b.score, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2}
                                                           for b in dets]}})
    jdump(a.out, {"set": d.name, "source": "pc_replica_tflite", "tflite": a.tflite, "input_hw": [in_h, in_w], "items": items})
    print("replica-det", len(items))


def replica_lane(a):
    import cv2
    import onnxruntime as ort
    from adas_baselines.app.phone_lane import clrnet_lanes
    w, h = (int(v) for v in a.input_wh.lower().split("x"))
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    d = Path(a.set)
    items = []
    for x in json.loads((d / "manifest.json").read_text())["items"]:
        bgr = cv2.imread(str(d / x["file"]))
        lanes = clrnet_lanes(sess, bgr, 0, bgr.shape[0], input_wh=(w, h))
        items.append({"id": x["id"], "lane_clrnet": {"lanes": [ln["pts"].tolist() for ln in lanes]}})
    jdump(a.out, {"set": d.name, "source": "pc_replica_ort", "onnx": a.onnx, "input_wh": [w, h], "items": items})
    print("replica-lane", len(items))


# ------------------------------------------------------------------ score
def scored(items):
    return items[WARMUP:N_SET]


def latency(doc, task):
    from adas_baselines.app.phone_yolo import percentile
    rows = [x[task] for x in scored(doc["items"]) if task in x and not x.get("error")]
    out = {"n": len(rows), "thermal_max": max((x.get("thermal_status") or 0) for x in scored(doc["items"]))}
    for k in ("infer_ms", "total_ms"):
        v = [float(r[k]) for r in rows]
        out[k] = {"p50": percentile(v, 0.50), "p95": percentile(v, 0.95)}
    return out


def det_arrays(items, ids):
    by = {x["id"]: x for x in items}
    name_to_id = {n: i for i, n in enumerate(BDD_NAMES)}
    B, S, C = [], [], []
    for i in ids:
        bx = (by[i].get("object") or {}).get("boxes") or []
        B.append(np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in bx], float).reshape(-1, 4))
        S.append(np.array([b["score"] for b in bx], float))
        C.append(np.array([name_to_id[b["cls"]] for b in bx], np.int64))
    return B, S, C


def gt_arrays(set_dir, ids, sample_ids):
    import cv2
    B, C = [], []
    for i in ids:
        rel = sample_ids[i]
        h, w = cv2.imread(str(set_dir / "img" / (i + Path(rel).suffix))).shape[:2]
        lab = set_dir / "labels" / (Path(rel).stem + ".txt")
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        bx = [[(float(r[1]) - float(r[3]) / 2) * w, (float(r[2]) - float(r[4]) / 2) * h, (float(r[1]) + float(r[3]) / 2) * w,
               (float(r[2]) + float(r[4]) / 2) * h] for r in rows]
        B.append(np.array(bx, float).reshape(-1, 4))
        C.append(np.array([int(r[0]) for r in rows], np.int64))
    return B, C


def score_det(phone, replica, set_dir):
    from adas_baselines.app.phone_yolo import ap_per_class_coco, precision_recall_at_conf
    from phone_parity import match_object_boxes
    sample_ids = json.loads((set_dir / "sample_ids.json").read_text())
    ids = [x["id"] for x in scored(json.loads((set_dir / "manifest.json").read_text())["items"])]
    gb, gc = gt_arrays(set_dir, ids, sample_ids)
    res = {}
    for name, doc in (("phone", phone), ("pc_replica", replica)):
        b, s, c = det_arrays(doc["items"], ids)
        m = ap_per_class_coco(b, s, c, gb, gc, SEVEN)
        res[name] = {"mAP50": m["mAP50"] if "mAP50" in m else m.get("map50"), "operating_point": precision_recall_at_conf(b, s, c, gb, gc, conf=CONF_OP)}
    pb, rb = {x["id"]: x for x in phone["items"]}, {x["id"]: x for x in replica["items"]}
    matched = total = 0
    for i in ids:
        r = [x for x in rb[i]["object"]["boxes"] if x["score"] >= CONF_OP]
        p = [x for x in pb[i]["object"]["boxes"] if x["score"] >= CONF_OP]
        m = match_object_boxes(r, p, iou_thresh=0.5)
        matched += m["matched"]; total += m["replica_boxes"]
    op_p, op_r = res["phone"]["operating_point"], res["pc_replica"]["operating_point"]
    res["gates"] = {
        "A_map_abs_diff": abs(res["phone"]["mAP50"] - res["pc_replica"]["mAP50"]),
        "C_precision_abs_diff": abs(op_p["precision"] - op_r["precision"]),
        "C_recall_abs_diff": abs(op_p["recall"] - op_r["recall"]),
        "D_box_match": matched / total if total else 1.0, "D_boxes": total}
    g = res["gates"]
    g["pass"] = {"A": g["A_map_abs_diff"] <= GATES["A_map"], "C": max(g["C_precision_abs_diff"], g["C_recall_abs_diff"]) <= GATES["C_pr"],
                 "D": g["D_box_match"] >= GATES["D_match"]}
    return res


def score_lane(phone, replica, set_dir):
    from phone_parity import match_lanes
    ids = [x["id"] for x in scored(json.loads((set_dir / "manifest.json").read_text())["items"])]
    pb, rb = {x["id"]: x for x in phone["items"]}, {x["id"]: x for x in replica["items"]}
    ok = 0
    for i in ids:
        p, r = pb[i]["lane_clrnet"]["lanes"], rb[i]["lane_clrnet"]["lanes"]
        m = match_lanes(p, r)
        ok += len(p) == len(r) and m["matched"] == len(r)
    rate = ok / len(ids)
    return {"images": len(ids), "all_lanes_match_rate": rate, "pass": rate >= GATES["L_lane"]}


def score(a):
    runs = Path(a.runs)
    docs = {p.parent.name: json.loads(p.read_text()) for p in sorted(runs.glob("*/results.json"))}
    out = {"protocol": "docs/reports/e5/phone_bench_protocol_v1.json", "runs": {}, "latency": {}}
    for name, doc in docs.items():
        h = doc.get("header", doc)
        task = "object" if name.startswith("bdd") else "lane_clrnet"
        out["runs"][name] = {k: h.get(k) for k in ("device_model", "detector_precision", "lane_precision", "det_backend_used", "extras", "error_count")}
        out["latency"][name] = latency(doc, task)
    sets = Path(a.sets)
    rd, rl = json.loads(Path(a.replica_det).read_text()), json.loads(Path(a.replica_lane).read_text())
    out["detector_parity"] = {n: score_det(d, rd, sets / "bdd_val330") for n, d in docs.items() if n.startswith("bdd") and "yolo11n" in n and "acc" in n}
    out["lane_parity"] = {n: score_lane(d, rl, sets / "culane_val330") for n, d in docs.items() if n.startswith("culane") and "clrnet640" in n and "acc" in n}
    jdump(a.out, out)
    print(json.dumps({"detector_parity": {k: v["gates"] for k, v in out["detector_parity"].items()}, "lane_parity": out["lane_parity"]}, indent=1))


def stream_stats(d):
    """AdasProto metrics.csv (one row per processed frame) -> fps_out per minute, det/total ms, thermal max, battery temp."""
    import csv
    rows = list(csv.DictReader(open(d / "metrics.csv", encoding="utf-8")))
    if len(rows) < 2:
        return {"frames": len(rows)}
    t = np.array([int(r["t_ns"]) for r in rows], float) / 1e9
    t -= t[0]
    per_min = [int(((t >= m * 60) & (t < (m + 1) * 60)).sum()) / 60.0 for m in range(int(t[-1] // 60))]
    det = np.array([float(r["det_ms"]) for r in rows if r["det_ms"]], float)
    tot = np.array([float(r["total_ms"]) for r in rows if r["total_ms"]], float)
    th = list(csv.DictReader(open(d / "thermal.csv", encoding="utf-8"))) if (d / "thermal.csv").exists() else []
    temps = [float(r["battery_temp_c"]) for r in th if r.get("battery_temp_c")]
    hl = json.loads((d / "headless.json").read_text()) if (d / "headless.json").exists() else {}
    return {"frames": len(rows), "seconds": float(t[-1]), "fps_out_mean": len(rows) / float(t[-1]),
            "fps_out_per_min": per_min, "fps_out_p50_min": float(np.median(per_min)) if per_min else None,
            "fps_out_p10_min": float(np.percentile(per_min, 10)) if per_min else None,
            "det_ms_p50": float(np.median(det)) if len(det) else None, "det_ms_p95": float(np.percentile(det, 95)) if len(det) else None,
            "total_ms_p50": float(np.median(tot)) if len(tot) else None,
            "thermal_status_max": max((r["thermal_status"] for r in th), default=None),
            "battery_temp_first_last": [temps[0], temps[-1]] if temps else None, "headless": hl, "done": (d / "DONE").exists()}


def score_fps(a):
    out = {"protocol": "docs/reports/e5/phone_fps_protocol_v1.json", "grid": {}, "stream": {}}
    for p in sorted(Path(a.grid).glob("*/results.json")):
        out["grid"][p.parent.name] = latency(json.loads(p.read_text()), "object")
    acc = json.loads(Path(a.accuracy).read_text())["rows"] if a.accuracy and Path(a.accuracy).exists() else {}
    out["accuracy"] = acc
    rows = []
    for name, lat in out["grid"].items():
        m = name.replace("bdd_grid_", "")
        hw_prec = "_".join(m.split("_")[:2])                      # e.g. 384x672_int8
        hw, prec = (hw_prec.split("_") + [None])[:2]
        if prec == "fp16":
            a10 = (acc.get(f"pt_{hw}_10000") or {}).get("mAP50")
        elif prec == "int8":
            a10 = (acc.get(f"int8_{hw}_2000") or {}).get("G1_estimate_10k")
        else:
            a10 = None
        p50 = lat["total_ms"]["p50"]
        rows.append({"config": m, "total_ms_p50": p50, "fps_bench": 1000.0 / p50 if p50 else None, "mAP50_7_10k": a10,
                     "G1_pass": None if a10 is None else a10 >= 0.5673})
    out["pareto"] = sorted(rows, key=lambda r: r["total_ms_p50"] or 1e9)
    if a.stream and Path(a.stream).exists():
        for d in sorted(p for p in Path(a.stream).iterdir() if p.is_dir()):
            out["stream"][d.name] = stream_stats(d)
    jdump(a.out, out)
    for r in out["pareto"]:
        print(f"{r['config']:34s} {r['total_ms_p50'] or 0:7.1f} ms  {r['fps_bench'] or 0:5.1f} fps  mAP50 {r['mAP50_7_10k']}  G1 {r['G1_pass']}")
    for k, v in out["stream"].items():
        print(k, {x: v.get(x) for x in ("fps_out_p50_min", "fps_out_p10_min", "det_ms_p50", "thermal_status_max", "done")})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--bdd-images", required=True); p.add_argument("--bdd-labels", required=True)
    p.add_argument("--culane-root", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("replica-det"); p.add_argument("--set", required=True); p.add_argument("--tflite", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("replica-lane"); p.add_argument("--set", required=True); p.add_argument("--onnx", required=True)
    p.add_argument("--input-wh", default="640x256"); p.add_argument("--out", required=True)
    p = sp.add_parser("score"); p.add_argument("--sets", required=True); p.add_argument("--runs", required=True)
    p.add_argument("--replica-det", required=True); p.add_argument("--replica-lane", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("score-fps"); p.add_argument("--grid", required=True); p.add_argument("--stream"); p.add_argument("--accuracy")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prepare": prepare, "replica-det": replica_det, "replica-lane": replica_lane, "score": score, "score-fps": score_fps}[a.cmd](a)


if __name__ == "__main__":
    main()
