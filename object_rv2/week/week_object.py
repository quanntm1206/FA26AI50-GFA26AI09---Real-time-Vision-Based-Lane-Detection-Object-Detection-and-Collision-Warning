"""Week 13-20/11 object jobs O2 / O3 (protocol docs/reports/week/object_week_protocol_v1.json). WSL only.

  train venv (ultralytics 8.4.171, GPU):  python week_object.py train  <job>      # O2_s17 O2_s29 O2_s43 O3 O3c
                                          python week_object.py val_pt <job>
  export venv (ultralytics 8.4.82, CPU):  python week_object.py export <job>      # O2 only: 448x800 fp16 TFLite
                                          python week_object.py parity <job>      # O2 only: A (mAP50, 2000 img) + C (P/R conf 0.30, 300 img)
  any python:                             python week_object.py gate <job>        # prints one JSON with "pass"
Output: /mnt/d/FA26AI71_d4/week/<job>/ (train/, result.json, DONE). No BDD test, no sealed sets. Checkpoints: Ultralytics best + last only.
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
E5_DIR = Path(__file__).resolve().parents[1] / "e5"
sys.path.insert(0, str(E5_DIR))
import e5  # noqa: E402

OUT = Path(os.environ.get("WEEK_OUT", "/mnt/d/FA26AI71_d4/week"))
DB = Path("/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-b/train/weights/best.pt")
DB_SHA = "b2c23cfdbb960baa8d9d24853d54056e9bc5f26afb52393bda832e049d21be9e"
SEVEN = e5.SEVEN
G1 = 0.5673
D1_PED = 0.6910276028283626           # d1_sanity.json AP50 pedestrian (960 rect, 10k val)
PED_TOL = 0.03
A_TOL, C_TOL = 0.01, 0.02
A_IMAGES, C_IMAGES, C_CONF = int(os.environ.get("WEEK_A_IMAGES", 2000)), int(os.environ.get("WEEK_C_IMAGES", 300)), 0.30   # env only for the smoke test

JOBS = {
    "O2p":    {"imgsz": 800, "epochs": 10, "seed": 17, "data": "distill", "score_hw": [448, 800], "export": False, "pilot": 0.560},
    "O2_s17": {"imgsz": 800, "epochs": 30, "seed": 17, "data": "distill", "score_hw": [448, 800], "export": True},
    "O2_s29": {"imgsz": 800, "epochs": 30, "seed": 29, "data": "distill", "score_hw": [448, 800], "export": True},
    "O2_s43": {"imgsz": 800, "epochs": 30, "seed": 43, "data": "distill", "score_hw": [448, 800], "export": True},
    "O3":     {"imgsz": 960, "epochs": 10, "seed": 17, "data": "rfs_ped2", "score_hw": [544, 960], "export": False},
    "O3c":    {"imgsz": 960, "epochs": 10, "seed": 17, "data": "rfs", "score_hw": [544, 960], "export": False},
}


def jd(job: str) -> Path:
    return OUT / job


def load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def ped_lines(rfs_lines: list[str]) -> list[str]:
    """RFS list + one extra copy of every line whose image has >= 1 pedestrian (class 0) box (O3 oversampling, the only change)."""
    out = list(rfs_lines)
    for x in rfs_lines:
        lab = Path(x.replace("/images/", "/labels/")).with_suffix(".txt")
        if lab.exists() and any(r.split()[:1] == ["0"] for r in lab.read_text().splitlines()):
            out.append(x)
    return out


TEACHER_IMGSZ, TEACHER_CONF, MERGE_IOU = 960, 0.5, 0.5
DIST = Path.home() / "week_distill"       # images/train -> symlink to BDD images/train; labels/train = GT + teacher boxes


def merge_labels(gt_rows: list[str], teacher: list[list]) -> list[str]:
    """GT rows (YOLO txt) kept as is; add teacher boxes [cls, conf, cx, cy, w, h] (normalised) with conf >= TEACHER_CONF, class in the
    7 E5 classes, and IoU < MERGE_IOU with every GT box of the same class (boxes the annotation missed / the 800 student should learn)."""
    def xyxy(cx, cy, w, h):
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    gts = [[int(r.split()[0]), *xyxy(*map(float, r.split()[1:5]))] for r in gt_rows if r.strip()]
    out = [r for r in gt_rows if r.strip()]
    for c, conf, cx, cy, w, h in teacher:
        if conf < TEACHER_CONF or int(c) not in SEVEN:
            continue
        b = xyxy(cx, cy, w, h)
        if all(g[0] != int(c) or iou(b, g[1:]) < MERGE_IOU for g in gts):
            out.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def teacher_labels() -> Path:
    """Offline pseudo-label distillation: teacher = D-b best.pt at imgsz 960 (rect) on every BDD train image, once for all O2 jobs."""
    from ultralytics import YOLO
    done = DIST / "labels.done"
    if done.exists():
        return DIST
    src = e5.BDD / "images/train"
    (DIST / "images").mkdir(parents=True, exist_ok=True)
    if not (DIST / "images/train").exists():
        (DIST / "images/train").symlink_to(src, target_is_directory=True)
    lab = DIST / "labels/train"
    lab.mkdir(parents=True, exist_ok=True)
    m = YOLO(str(DB))
    imgs = sorted(src.glob("*.jpg"))
    added = 0
    for i in range(0, len(imgs), 64):
        batch = [f for f in imgs[i:i + 64] if not (lab / (f.stem + ".txt")).exists()]
        if not batch:
            continue
        for f, r in zip(batch, m.predict([str(x) for x in batch], imgsz=TEACHER_IMGSZ, conf=TEACHER_CONF, iou=0.7, classes=SEVEN,
                                          device="0", half=True, verbose=False, stream=False)):
            t = [[int(c), float(s), *map(float, b)] for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xywhn)]
            g = e5.BDD / "labels/train" / (f.stem + ".txt")
            gt = g.read_text().splitlines() if g.exists() else []
            rows = merge_labels(gt, t)
            added += len(rows) - len([x for x in gt if x.strip()])
            (lab / (f.stem + ".txt")).write_text("".join(x + "\n" for x in rows))
    e5.jdump(DIST / "labels_meta.json", {"teacher": str(DB), "teacher_sha256": DB_SHA, "imgsz": TEACHER_IMGSZ, "conf": TEACHER_CONF,
                                       "merge_iou": MERGE_IOU, "images": len(imgs), "teacher_boxes_added_this_session": added})
    done.write_text("ok")
    return DIST


def data_yaml(job: str) -> Path:
    if JOBS[job]["data"] == "rfs":
        return e5.RFS_YAML
    if JOBS[job]["data"] == "distill":
        import yaml
        p = jd(job) / "data.yaml"
        if p.exists():
            return p
        d = teacher_labels()
        rfs = yaml.safe_load(e5.RFS_YAML.read_text())
        src = str(e5.BDD / "images/train")
        lines = [x.replace(src, str(d / "images/train")) for x in Path(rfs["train"]).read_text().splitlines() if x.strip()]
        (jd(job) / "train_list.txt").write_text("".join(x + "\n" for x in lines), newline="\n")
        p.write_text(yaml.safe_dump({"path": rfs["path"], "train": str(jd(job) / "train_list.txt"), "val": rfs["val"], "names": rfs["names"]}))
        return p
    import yaml
    p = jd(job) / "data.yaml"
    if p.exists():
        return p
    rfs = yaml.safe_load(e5.RFS_YAML.read_text())
    lines = [x for x in Path(rfs["train"]).read_text().splitlines() if x.strip()]
    new = ped_lines(lines)
    (jd(job) / "train_list.txt").write_text("".join(x + "\n" for x in new), newline="\n")
    e5.jdump(jd(job) / "train_list_meta.json", {"rfs_lines": len(lines), "lines": len(new), "added_ped_copies": len(new) - len(lines),
                                               "rule": "RFS + 1 extra copy of each line whose image has a pedestrian box"})
    p.write_text(yaml.safe_dump({"path": rfs["path"], "train": str(jd(job) / "train_list.txt"), "val": rfs["val"], "names": rfs["names"]}))
    return p


def train(job: str) -> None:
    from ultralytics import YOLO
    cfg, rd = JOBS[job], jd(job)
    if (rd / "train.done").exists():
        print("train done already", rd); return
    rd.mkdir(parents=True, exist_ok=True)
    assert e5.sha256(DB) == DB_SHA, "D-b best.pt sha changed"
    last = rd / "train/weights/last.pt"
    t0 = time.time()
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        args = dict(e5.RECIPE, imgsz=cfg["imgsz"], epochs=cfg["epochs"], workers=2, classes=SEVEN, data=str(data_yaml(job)),
                    seed=cfg["seed"], project=str(rd), name="train", exist_ok=True)
        e5.jdump(rd / "train_args.json", {k: (str(v) if isinstance(v, Path) else v) for k, v in args.items()})
        YOLO(str(DB)).train(**args)
    assert (rd / "train/weights/best.pt").exists()
    e5.jdump(rd / "train_meta.json", {"init": str(DB), "init_sha256": DB_SHA, **cfg, "wall_s_this_session": round(time.time() - t0, 1)})
    (rd / "train.done").write_text("ok")


def val_pt(job: str) -> None:
    cfg, rd = JOBS[job], jd(job)
    p = rd / "result.json"
    res = load(p)
    hw = cfg["score_hw"]
    f = rd / "train/weights/last.pt"            # primary = last epoch (fixed length, no selection on val); best reported too
    for w in ("last", "best"):
        key = f"pt_{w}_{hw[0]}x{hw[1]}_10000"
        if key not in res:
            g = rd / f"train/weights/{w}.pt"
            res[key] = {"sha256": e5.sha256(g), **e5.val_hw(g, SEVEN, hw, 0, device="0")}
            e5.jdump(p, res)
        print(key, round(res[key]["mAP50"], 4))
    if cfg["export"] and f"pt_last_{hw[0]}x{hw[1]}_{A_IMAGES}" not in res:
        res[f"pt_last_{hw[0]}x{hw[1]}_{A_IMAGES}"] = e5.val_hw(f, SEVEN, hw, A_IMAGES, device="0")
        e5.jdump(p, res)


def tflite_path(job: str) -> Path:
    hw = JOBS[job]["score_hw"]
    return jd(job) / f"yolo11n_{job}_{hw[0]}x{hw[1]}_fp16.tflite"


def export(job: str) -> None:
    import ultralytics
    from ultralytics import YOLO
    out = tflite_path(job)
    if out.exists():
        print("exported already", out); return
    tmp = Path(tempfile.mkdtemp(dir=jd(job)))
    shutil.copy2(jd(job) / "train/weights/last.pt", tmp / "last.pt")
    YOLO(str(tmp / "last.pt")).export(format="tflite", imgsz=JOBS[job]["score_hw"], half=True)
    found = sorted(tmp.rglob("*_float16.tflite"))
    if not found:
        raise SystemExit(f"no *_float16.tflite in {tmp}")
    shutil.copy2(found[0], out)
    shutil.rmtree(tmp, ignore_errors=True)
    res = load(jd(job) / "result.json")
    res["tflite"] = {"file": out.name, "sha256": e5.sha256(out), "bytes": out.stat().st_size, "ultralytics": ultralytics.__version__}
    e5.jdump(jd(job) / "result.json", res)


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def pr_at(preds: list[list], gts: list[list], thr: float = 0.5) -> tuple[int, int, int]:
    """preds [cls, conf, x1, y1, x2, y2], gts [cls, x1, y1, x2, y2] for one image -> (tp, n_pred, n_gt); greedy by conf, same class."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda r: -r[1]):
        best, bi = thr, -1
        for i, g in enumerate(gts):
            if i in used or g[0] != p[0]:
                continue
            v = iou(p[2:], g[1:])
            if v >= best:
                best, bi = v, i
        if bi >= 0:
            used.add(bi); tp += 1
    return tp, len(preds), len(gts)


def gt_boxes(img: Path, w: int, h: int) -> list[list]:
    lab = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
    out = []
    for r in (lab.read_text().splitlines() if lab.exists() else []):
        c, cx, cy, bw, bh = r.split()[:5]
        if int(c) in SEVEN:
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            out.append([int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    return out


def op_point(weights: Path, imgs: list[Path], hw: list) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(weights), task="detect")
    tp = npred = ngt = 0
    for f in imgs:
        r = m.predict(str(f), imgsz=hw, conf=C_CONF, iou=0.7, classes=SEVEN, device="cpu", verbose=False)[0]
        h, w = r.orig_shape
        preds = [[int(c), float(s), *map(float, b)] for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        a, b, c = pr_at(preds, gt_boxes(f, w, h))
        tp, npred, ngt = tp + a, npred + b, ngt + c
    return {"tp": tp, "preds": npred, "gt": ngt, "P": tp / max(npred, 1), "R": tp / max(ngt, 1)}


def parity(job: str) -> None:
    hw, rd = JOBS[job]["score_hw"], jd(job)
    p = rd / "result.json"
    res = load(p)
    t = tflite_path(job)
    if f"tflite_{hw[0]}x{hw[1]}_{A_IMAGES}" not in res:
        res[f"tflite_{hw[0]}x{hw[1]}_{A_IMAGES}"] = e5.val_hw(t, SEVEN, hw, A_IMAGES, device="cpu")
        e5.jdump(p, res)
    if "C" not in res:
        imgs = sorted((e5.BDD / "images/val").glob("*.jpg"))[:C_IMAGES]
        res["C"] = {"pt_last": op_point(rd / "train/weights/last.pt", imgs, hw), "tflite": op_point(t, imgs, hw),
                    "images": C_IMAGES, "conf": C_CONF, "match": "IoU >= 0.5, same class, greedy by conf, 7 classes pooled"}
        e5.jdump(p, res)
    (rd / "parity.done").write_text("ok")


def verdict(job: str) -> dict:
    cfg, res = JOBS[job], load(jd(job) / "result.json")
    hw = cfg["score_hw"]
    k = f"pt_last_{hw[0]}x{hw[1]}_10000"
    if k not in res:
        return {"pass": False, "note": f"{k} missing in result.json"}
    m = res[k]["mAP50"]
    out = {"metric": f"BDD val mAP50 7 classes, last.pt, val_hw {hw[0]}x{hw[1]}, 10000 images", "value": round(m, 4), "threshold": G1,
           "G1": m >= G1, "best_pt_mAP50": round(res.get(f"pt_best_{hw[0]}x{hw[1]}_10000", {}).get("mAP50", float("nan")), 4)}
    ok = out["G1"]
    if cfg.get("pilot"):
        out.update({"threshold": cfg["pilot"], "pilot": m >= cfg["pilot"], "metric": out["metric"] + " (pilot rule)"})
        out["pass"] = bool(out["pilot"])
        return out
    if cfg["export"]:
        ta, pa, c = res.get(f"tflite_{hw[0]}x{hw[1]}_{A_IMAGES}"), res.get(f"pt_last_{hw[0]}x{hw[1]}_{A_IMAGES}"), res.get("C")
        if not (ta and pa and c):
            return {**out, "pass": False, "note": "parity A/C results missing"}
        dA = abs(ta["mAP50"] - pa["mAP50"])
        dP, dR = abs(c["tflite"]["P"] - c["pt_last"]["P"]), abs(c["tflite"]["R"] - c["pt_last"]["R"])
        out.update({"A_abs_diff": round(dA, 4), "A": dA <= A_TOL, "C_dP": round(dP, 4), "C_dR": round(dR, 4), "C": dP <= C_TOL and dR <= C_TOL})
        ok = ok and out["A"] and out["C"]
    else:
        ped = res[k]["AP50_per_class"]["pedestrian"]
        out.update({"pedestrian_AP50": round(ped, 4), "pedestrian_threshold": round(D1_PED - PED_TOL, 4), "PED": ped >= D1_PED - PED_TOL})
        ok = ok and out["PED"]
    out["pass"] = bool(ok)
    return out


def gate(job: str) -> None:
    v = verdict(job)
    if v.get("metric"):
        e5.jdump(jd(job) / "gate.json", v) if jd(job).exists() else None
    print(json.dumps(v))


if __name__ == "__main__":
    cmd, job = sys.argv[1], sys.argv[2]
    assert job in JOBS, job
    {"train": train, "val_pt": val_pt, "export": export, "parity": parity, "gate": gate}[cmd](job)
