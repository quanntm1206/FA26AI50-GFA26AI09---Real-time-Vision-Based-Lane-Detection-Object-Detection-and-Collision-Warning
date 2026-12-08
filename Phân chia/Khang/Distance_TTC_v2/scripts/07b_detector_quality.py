"""Detector precision / recall / AP50 per class on the val frames, from the cached detections (all detections per frame).

Rules
- Positives: filtered GT objects (same filter as the distance evaluation) of the class under test.
- A detection of class c is a TP if it matches (IoU >= match_iou, one-to-one, highest confidence first) a positive of class c.
- Otherwise it is IGNORED (neither TP nor FP) if it overlaps a non-evaluated region: DontCare (intersection / detection area >= 0.5),
  an object removed by the cleaning filter, Misc / Person_sitting, or (for Car and Truck) a filtered Van / Tram (the detector has no such class).
- Otherwise it is a FP. A detection on a filtered GT object of ANOTHER class (e.g. Car on a Pedestrian) is a FP.
- AP50 = all-point interpolated area under the precision-recall curve (VOC2010+ style). The cache only holds detections with conf >= 0.25,
  so AP is a lower bound on the AP of the full curve.
Usage: python scripts/07b_detector_quality.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import latest_run, load_config, out_dir, path_of, write_json
from dtt.kitti_io import apply_filter, load_all_objects
from dtt.split import load_split

import json


def iou_matrix(a, b):
    """a (N,4), b (M,4) -> IoU (N,M) and intersection / area(a) (N,M)."""
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter), inter / area_a[:, None]


def all_point_ap(tp_flags, n_pos):
    """tp_flags: 1/0 per non-ignored detection sorted by confidence (descending)."""
    if n_pos == 0 or len(tp_flags) == 0:
        return float("nan")
    tp = np.cumsum(tp_flags)
    fp = np.cumsum(1 - np.asarray(tp_flags))
    rec, prec = tp / n_pos, tp / (tp + fp)
    rec = np.concatenate([[0], rec, [1]])
    prec = np.concatenate([[0], prec, [0]])
    prec = np.maximum.accumulate(prec[::-1])[
        ::-1
    ]  # make precision monotonically decreasing
    idx = np.nonzero(rec[1:] != rec[:-1])[0]
    return float(np.sum((rec[idx + 1] - rec[idx]) * prec[idx + 1]))


def main():
    cfg = load_config()
    iou_min, mapping = cfg["yolo"]["match_iou"], cfg["yolo_to_kitti"]
    split = load_split(latest_run(cfg, "split") / "split.json")
    df = load_all_objects(cfg)
    df["split"] = df.frame.map(lambda f: split[f]["split"])
    df = df[df.split == "val"]
    kept_idx = set(apply_filter(df, cfg).index)
    df = df.assign(kept=df.index.isin(kept_idx))
    dets = {}
    for line in open(
        path_of(cfg, "detections_cache") / "raw_dets.jsonl", encoding="utf-8"
    ):
        r = json.loads(line)
        dets[r["sample_id"]] = [x for x in r["dets"] if x["broad_class"] in mapping]

    det_classes = sorted(set(mapping.values()))
    rows = {
        c: dict(scores=[], flags=[], n_pos=0, n_tp=0, n_fp=0, n_ign=0)
        for c in det_classes
    }
    other_recall = {
        c: [0, 0] for c in cfg["filter"]["classes"]
    }  # recall of ANY detector class per KITTI class
    for fr, g in df.groupby("frame"):
        d = dets.get(fr, [])
        db = np.array([x["bbox_xyxy_px"] for x in d], float).reshape(-1, 4)
        dc = np.array([mapping[x["broad_class"]] for x in d])
        dconf = np.array([x["conf"] for x in d])
        gb = g[["x1", "y1", "x2", "y2"]].to_numpy()
        iou, cover = (
            iou_matrix(db, gb)
            if len(db) and len(gb)
            else (np.zeros((len(db), len(gb))),) * 2
        )
        kept = g.kept.to_numpy()
        gtype = g.type.to_numpy()
        for k in np.nonzero(kept)[0]:  # class-agnostic recall for every kept class
            other_recall[gtype[k]][1] += 1
            other_recall[gtype[k]][0] += int(len(db) > 0 and iou[:, k].max() >= iou_min)
        for c in det_classes:
            pos = np.nonzero(kept & (gtype == c))[0]
            rows[c]["n_pos"] += len(pos)
            used = set()
            for i in np.argsort(-dconf):
                if dc[i] != c:
                    continue
                cand = [
                    (iou[i, k], k)
                    for k in pos
                    if k not in used and iou[i, k] >= iou_min
                ]
                if cand:
                    used.add(max(cand)[1])
                    rows[c]["flags"].append(1)
                    rows[c]["scores"].append(dconf[i])
                    rows[c]["n_tp"] += 1
                    continue
                ignore = False
                for k in range(len(gb)):
                    if gtype[k] == "DontCare":
                        ignore |= cover[i, k] >= 0.5
                    else:
                        not_eval = (not kept[k]) or (
                            c in ("Car", "Truck") and gtype[k] in ("Van", "Tram")
                        )
                        ignore |= bool(not_eval and iou[i, k] >= iou_min)
                if ignore:
                    rows[c]["n_ign"] += 1
                else:
                    rows[c]["flags"].append(0)
                    rows[c]["scores"].append(dconf[i])
                    rows[c]["n_fp"] += 1
    out = {}
    for c, r in rows.items():
        order = np.argsort(-np.array(r["scores"]), kind="stable")
        flags = np.array(r["flags"])[order] if len(order) else np.array([])
        tp, fp = r["n_tp"], r["n_fp"]
        out[c] = dict(
            n_gt=r["n_pos"],
            tp=tp,
            fp=fp,
            ignored=r["n_ign"],
            precision=tp / (tp + fp) if tp + fp else float("nan"),
            recall=tp / r["n_pos"] if r["n_pos"] else float("nan"),
            ap50_all_point=all_point_ap(flags, r["n_pos"]),
        )
    recall_any = {
        c: dict(n_gt=n, recall_any_class=h / n if n else float("nan"))
        for c, (h, n) in other_recall.items()
    }
    run = out_dir(cfg, "detector_quality_val")
    write_json(
        run / "detector_quality.json",
        dict(
            iou=iou_min,
            conf_threshold_of_cache=cfg["yolo"]["conf"],
            ap_definition="all-point interpolation (VOC2010+), lower bound because conf>=0.25 only",
            per_detector_class=out,
            recall_any_detector_class_per_kitti_class=recall_any,
        ),
        cfg,
        n_samples=int(df.frame.nunique()),
    )
    lines = [
        "| class | GT | TP | FP | ignored | precision | recall | AP50 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, r in out.items():
        lines.append(
            f"| {c} | {r['n_gt']} | {r['tp']} | {r['fp']} | {r['ignored']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['ap50_all_point']:.3f} |"
        )
    (run / "detector_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written to", run)
    print("\n".join(lines))
    print(
        "recall by any detector class (IoU>=0.5):",
        {
            c: f"{v['recall_any_class']:.3f} (n={v['n_gt']})"
            for c, v in recall_any.items()
        },
    )


if __name__ == "__main__":
    main()
