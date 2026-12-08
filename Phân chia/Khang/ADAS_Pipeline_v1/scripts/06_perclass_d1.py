"""Per-class metrics of D1 (7 collision classes) on BDD100K val and on the A73 human-labelled frames.

  python scripts/06_perclass_d1.py [--boot 2000]

Both sets go through ultralytics `model.val` at 960 (multi-label NMS, conf 0.001, 10 IoU thresholds), the same
call as the Object report's BDD re-measure. A validator subclass keeps each image's predictions so the 7-class
subset and the VN remap can be scored on exactly those predictions.
Checks (script stops if either fails, tolerance 0.005):
  1. BDD 7-class mean mAP50-95 from `model.val` == result_d1_rfs_seed17.json (0.3797);
  2. own re-scoring of the stashed BDD predictions (remap off) == `model.val` per-class mean.
A73: the 299 fold-B human-labelled frames available locally (`d4_pack/labels/h`); D1 never trained on A73,
so all are test frames for D1. This is NOT the review-based GT3 scorer of the Object report (conf >= 0.25,
union review), so A73 totals are not comparable to the report's 0.604. CI: cluster bootstrap over sessions.
"""

import argparse
import datetime
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import file_sha256, load_config  # noqa: E402
from adas.detect import vn_remap  # noqa: E402

BDD10 = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]
SEVEN = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
REF_BDD_7C = 0.3797460235686952  # result_d1_rfs_seed17.json metrics_val.mAP50_95_7class
TOL = 0.005
STASH: list = []


class StashValidator(DetectionValidator):
    """DetectionValidator that also keeps every image's predictions and targets (letterbox coordinates)."""

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            pb = self._prepare_batch(si, batch)
            STASH.append(
                {
                    "name": Path(pb["im_file"]).stem,
                    "pbox": pred["bboxes"].float().cpu().numpy(),
                    "pconf": pred["conf"].float().cpu().numpy(),
                    "pcls": pred["cls"].cpu().numpy().astype(int),
                    "gbox": pb["bboxes"].float().cpu().numpy(),
                    "gcls": pb["cls"].cpu().numpy().astype(int),
                    "gain": float(pb["ratio_pad"][0][0]),
                }
            )
        super().update_metrics(preds, batch)


def run_val(model, img_dir: Path, out: Path, name: str):
    STASH.clear()
    yml = out / f"{name}.yaml"
    yml.write_text(
        f"path: {img_dir.parent.parent.as_posix()}\ntrain: {img_dir.relative_to(img_dir.parent.parent).as_posix()}\n"
        f"val: {img_dir.relative_to(img_dir.parent.parent).as_posix()}\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(BDD10))
    )
    m = model.val(
        data=str(yml),
        imgsz=960,
        batch=16,
        half=True,
        plots=False,
        verbose=False,
        project=str(out),
        name=name,
        validator=StashValidator,
    )
    per = {}
    for j, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap5095 = m.box.class_result(j)
        per[BDD10[int(c)]] = {
            "P": float(p),
            "R": float(r),
            "AP50": float(ap50),
            "AP50_95": float(ap5095),
        }
    return per, list(STASH)


def match(pcls, pbox, gcls, gbox, iouv):
    """Same rule as ultralytics BaseValidator.match_predictions (non-scipy branch)."""
    correct = np.zeros((len(pcls), len(iouv)), bool)
    if not len(gcls) or not len(pcls):
        return correct
    iou = box_iou(torch.tensor(gbox), torch.tensor(pbox)).numpy() * (
        gcls[:, None] == pcls[None, :]
    )
    for i, t in enumerate(iouv):
        mm = np.array(np.nonzero(iou >= t)).T
        if mm.shape[0]:
            if mm.shape[0] > 1:
                mm = mm[iou[mm[:, 0], mm[:, 1]].argsort()[::-1]]
                mm = mm[np.unique(mm[:, 1], return_index=True)[1]]
                mm = mm[np.unique(mm[:, 0], return_index=True)[1]]
            correct[mm[:, 1].astype(int), i] = True
    return correct


def frames_from(records, remap: bool):
    """Per-frame (tp, conf, pred_cls7, gt_cls7) restricted to the 7 collision classes, VN remap optional."""
    iouv = np.linspace(0.5, 0.95, 10)
    fr = {}
    for r in records:
        objs = [
            {
                "cls": BDD10[c],
                "box": [float(v) / r["gain"] for v in b],
                "lb": b,
                "conf": float(s),
            }
            for b, c, s in zip(r["pbox"], r["pcls"], r["pconf"])
        ]
        if remap:  # remap reads original-pixel boxes (bicycle height >= 40 px)
            objs = vn_remap(objs)
        objs = [o for o in objs if o["cls"] in SEVEN]
        gk = [i for i, c in enumerate(r["gcls"]) if BDD10[c] in SEVEN]
        gcls = np.array([SEVEN.index(BDD10[r["gcls"][i]]) for i in gk], int)
        gbox = r["gbox"][gk] if gk else np.zeros((0, 4), np.float32)
        pcls = np.array([SEVEN.index(o["cls"]) for o in objs], int)
        pbox = np.array([o["lb"] for o in objs], np.float32).reshape(-1, 4)
        fr[r["name"]] = (
            match(pcls, pbox, gcls, gbox, iouv),
            np.array([o["conf"] for o in objs]),
            pcls,
            gcls,
        )
    return fr


def summarize(frames: dict, keys=None):
    keys = list(frames) if keys is None else keys
    tp = np.concatenate([frames[k][0] for k in keys])
    conf = np.concatenate([frames[k][1] for k in keys])
    pc = np.concatenate([frames[k][2] for k in keys])
    gc = np.concatenate([frames[k][3] for k in keys])
    r = ap_per_class(tp, conf, pc, gc, names={i: n for i, n in enumerate(SEVEN)})
    p, rec, ap, ucls = (
        r[2],
        r[3],
        r[5],
        r[6].astype(int),
    )  # tp, fp, p, r, f1, ap, unique_classes, ...
    per = {
        SEVEN[c]: {
            "P": float(p[j]),
            "R": float(rec[j]),
            "AP50": float(ap[j, 0]),
            "AP50_95": float(ap[j].mean()),
            "n_gt": int((gc == c).sum()),
        }
        for j, c in enumerate(ucls)
    }
    return {
        "per_class": per,
        "mAP50": float(ap[:, 0].mean()),
        "mAP50_95": float(ap.mean()),
        "n_frames": len(keys),
        "n_gt": int(len(gc)),
    }


def cluster_boot(frames: dict, groups: dict, n: int, seed: int):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for k in frames:
        by[groups[k]].append(k)
    gl = sorted(by)
    vals = defaultdict(list)
    for _ in range(n):
        s = summarize(
            frames, [k for g in rng.choice(gl, len(gl), replace=True) for k in by[g]]
        )
        for c, v in s["per_class"].items():
            vals[c].append((v["AP50"], v["AP50_95"]))
        vals["_all"].append((s["mAP50"], s["mAP50_95"]))
    return {
        c: {
            "AP50": np.percentile(np.array(v)[:, 0], [2.5, 97.5]).tolist(),
            "AP50_95": np.percentile(np.array(v)[:, 1], [2.5, 97.5]).tolist(),
            "n_boot_with_class": len(v),
        }
        for c, v in vals.items()
    }, len(gl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bdd-root",
        default=os.environ.get("BDD_DET_YOLO", "{drive}/d4_work/data/bdd100k_det_yolo"),
    )
    ap.add_argument(
        "--a73-pack",
        default=os.environ.get("A73_D4_PACK", "{drive}/d4_work/data/d4_pack"),
    )
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    drive = HERE.anchor.rstrip("\\/")
    bdd, pack = (
        Path(a.bdd_root.replace("{drive}", drive)),
        Path(a.a73_pack.replace("{drive}", drive)),
    )

    cfg = load_config(HERE / "config.yaml")
    wpt = Path(cfg["models"]["detector_pt"])
    sha = file_sha256(wpt)
    assert sha.startswith("f5d7772f"), sha
    model = YOLO(str(wpt))
    out = (
        HERE
        / "outputs"
        / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_perclass"
        )
    )
    out.mkdir(parents=True)
    res = {
        "weights": str(wpt),
        "sha256": sha,
        "imgsz": 960,
        "nms": "ultralytics val (multi_label, conf 0.001, iou 0.7)",
    }

    def stop(msg):
        (out / "perclass.json").write_text(json.dumps(res, indent=1))
        sys.exit("STOP: " + msg)

    # 1) BDD val: reference call + own re-scoring of the same predictions
    per, rec = run_val(model, bdd / "images" / "val", out, "bdd_val")
    m7 = float(np.mean([per[c]["AP50_95"] for c in SEVEN]))
    own = summarize(frames_from(rec, remap=False))
    res["bdd_val"] = {
        "per_class": per,
        "mAP50_95_7c": m7,
        "mAP50_7c": float(np.mean([per[c]["AP50"] for c in SEVEN])),
        "ref_7c": REF_BDD_7C,
        "own_rescore_7c": own["mAP50_95"],
        "n_frames": len(rec),
        "n_gt_7c": own["n_gt"],
        "n_gt_per_class": {c: v["n_gt"] for c, v in own["per_class"].items()},
    }
    print(
        f"BDD 7c mAP50-95 val {m7:.4f} | ref {REF_BDD_7C:.4f} | own re-score {own['mAP50_95']:.4f}"
    )
    if abs(m7 - REF_BDD_7C) > TOL:
        stop(
            f"BDD 7-class mAP50-95 differs from reference by {abs(m7 - REF_BDD_7C):.4f}"
        )
    if abs(own["mAP50_95"] - m7) > TOL:
        stop(f"own re-score differs from model.val by {abs(own['mAP50_95'] - m7):.4f}")

    # 2) A73 fold-B human frames (hard-linked copy so no cache file lands in the data pack)
    idx = json.loads((pack / "pack_index.json").read_text())
    groups = {h["stem"]: h["group"] for h in idx["human"]}
    dst = out / "a73_h"
    (dst / "images" / "h").mkdir(parents=True)
    (dst / "labels" / "h").mkdir(parents=True)
    for p in sorted((pack / "images" / "h").glob("*.jpg")):
        (dst / "images" / "h" / p.name).hardlink_to(p)
        lb = pack / "labels" / "h" / (p.stem + ".txt")
        if lb.exists():
            (dst / "labels" / "h" / lb.name).hardlink_to(lb)
    per_a, rec_a = run_val(model, dst / "images" / "h", out, "a73_val")
    res["a73"] = {
        "frames": len(rec_a),
        "label_set": "d4_pack labels/h (fold B human labels)",
        "scorer": "ultralytics val re-scored, 7 classes",
        "val_per_class_10c": per_a,
    }
    for remap in (False, True):
        fr = frames_from(rec_a, remap=remap)
        s = summarize(fr)
        s["ci"], s["n_sessions"] = cluster_boot(fr, groups, a.boot, a.seed)
        res["a73"]["remap_on" if remap else "remap_off"] = s
        print(
            f"A73 remap={remap}: mAP50 {s['mAP50']:.3f} mAP50-95 {s['mAP50_95']:.3f} ({s['n_sessions']} sessions)"
        )
    (out / "perclass.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "perclass.json")


if __name__ == "__main__":
    main()
