"""R5 safety cost (w2_w3_preregistration.md, addenda 2026-10-31 and 2026-11-02): how many A73 pedestrian and bicycle truths R5 still boxes
under any class, at IoU >= 0.5 and conf >= 0.25, the class of those boxes, and the boxes its pedestrian and bicycle head channels still emit.
Truth boxes are the true positives of all models, from the remap-off scores, so a truth no model found has no box: `coverage` reports that,
and `share_of_all_truths` counts such truths as missed. Run in the WSL venv.
  python r5_cost.py --gt gt4w2 --out /mnt/d/FA26AI71_d4/d5/r5_cost_v1.json"""
import argparse, glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/mnt/e/wt_research/object_rv2/small_box")
import size_table as T  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
TR = {"A": "B", "B": "A"}
DROPPED = ("pedestrian", "bicycle")


def pool(gt, f):
    root = D / f"eval_w2_{gt}_{f}"
    docs, boxes = [], defaultdict(dict)
    for p in glob.glob(str(root / "preds/*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            for model, items in r["models"].items():
                boxes[model].setdefault(r["frame_file"], []).extend(items)
    by_conf = T.pred_boxes(f"w2_{gt}", f)
    for p in sorted(glob.glob(str(root / "scores/*_remapoff.json"))):
        doc = json.loads(Path(p).read_text())
        if doc["model"] in boxes:
            T.attach(doc, by_conf)
            docs.append(doc)
    return T.truth_pool(docs), boxes, docs


def seed_row(items_by_frame, truth):
    hit, classes, residual = Counter(), Counter(), Counter()
    for ff, items in items_by_frame.items():
        keep = [b for b in items if b["confidence"] >= 0.25]
        residual.update(b["label"] for b in keep if b["label"] in DROPPED)
        for lab, box in truth.get(ff, []):
            if lab not in DROPPED:
                continue
            best = max(keep, key=lambda b: T.iou(b["xyxy"], box), default=None)
            if best is not None and T.iou(best["xyxy"], box) >= 0.5:
                hit[lab] += 1
                classes[f"{lab}->{best['label']}"] += 1
    return hit, classes, residual


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="gt4w2")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = {"note": __doc__, "gt": a.gt, "folds": {}}
    for f in "AB":
        truth, boxes, docs = pool(a.gt, f)
        n_truth = {c: docs[0]["per_class"][c]["n_truth"] for c in DROPPED}
        pooled = Counter(l for v in truth.values() for l, _ in v if l in DROPPED)
        row = {"n_truth": n_truth, "pooled_truth_boxes": dict(pooled), "coverage": {c: pooled[c] / n_truth[c] for c in DROPPED}, "seeds": {}}
        for model in sorted(m for m in boxes if m.startswith(f"w2r5_{TR[f]}s")):
            hit, classes, residual = seed_row(boxes[model], truth)
            row["seeds"][model] = {"boxed": dict(hit), "share_of_all_truths": {c: hit[c] / n_truth[c] for c in DROPPED},
                                   "as_class": dict(classes), "residual_boxes_conf25": dict(residual)}
        assert len(row["seeds"]) == 3, sorted(boxes)
        out["folds"][f] = row
        print(f, json.dumps(row, indent=0))
    a.out.write_text(json.dumps(out, indent=1))
