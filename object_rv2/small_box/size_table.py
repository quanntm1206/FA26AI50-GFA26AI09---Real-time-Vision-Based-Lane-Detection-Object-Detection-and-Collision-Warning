"""Small-box study, measurements 1-2 (docs/reports/review2/small_box_preregistration.md). Run in the WSL venv.
Score files hold conf/tp/label per prediction but no box, so each prediction is joined to its box in preds/*.jsonl by frame and
confidence. The scorer exposes no truth boxes: heights of truths come from the pool of true-positive boxes of all models on that
fold (same label, IoU >= 0.5 merged). A truth no model matched has no height and stays in the denominator at every cut;
`coverage` reports how much of the denominator the pool explains.
Cut C: predictions under C are dropped; pooled truths under C leave the denominator. Sensitivity only, never replaces AP7.
  python size_table.py --out /mnt/d/FA26AI71_d4/small_box/size_table_v1.json"""
import argparse, copy, glob, json, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/mnt/e/wt_research/docs/reports/review2/charts")
import seven_class_lib as SC  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
TR = {"A": "B", "B": "A"}
CUTS = [0, 16, 20, 25, 32, 48]
BINS = [(0, 16), (16, 20), (20, 25), (25, 32), (32, 48), (48, 64), (64, 1e9)]


def bin_of(h):
    return next(f"{a}-{b if b < 1e9 else 'inf'}" for a, b in BINS if a <= h < b)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def height(box):
    return box[3] - box[1]


def pred_boxes(g, f):
    """{model: {frame: {conf: [xyxy, ...]}}} for every prediction file of the fold"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for p in glob.glob(str(D / f"eval_{g}_{f}/preds/*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                for m, boxes in row["models"].items():
                    for b in boxes:
                        out[m][row["frame_file"]][b["confidence"]].append(b["xyxy"])
    return out


def attach(doc, boxes):
    """add a `box` list to each frame of a score doc; returns the number of predictions without a box"""
    missing = 0
    table = boxes[doc["model"]]
    for fr in doc["per_frame"]:
        left = copy.deepcopy(table.get(fr["frame_file"], {}))
        fr["box"] = []
        for c in fr["conf"]:
            hit = left.get(c)
            fr["box"].append(hit.pop(0) if hit else None)
            missing += not hit and fr["box"][-1] is None
    return missing


def truth_pool(docs):
    """{frame: [(label, xyxy)]} true-positive boxes of all models, merged per label at IoU >= 0.5"""
    pool = defaultdict(list)
    for doc in docs:
        for fr in doc["per_frame"]:
            for lab, tp, box in zip(fr["label"], fr["tp"], fr["box"]):
                if tp and box is not None and not any(l == lab and iou(b, box) >= 0.5 for l, b in pool[fr["frame_file"]]):
                    pool[fr["frame_file"]].append((lab, box))
    return pool


def cut_frames(per_frame, pool, c):
    out = []
    for fr in per_frame:
        keep = [i for i, b in enumerate(fr["box"]) if b is None or height(b) >= c]
        gone = Counter(l for l, b in pool[fr["frame_file"]] if height(b) < c)
        n = {k: max(0, v - gone[k]) for k, v in (fr["n_obj_by_class"] or {}).items()}
        out.append({**fr, "conf": [fr["conf"][i] for i in keep], "tp": [fr["tp"][i] for i in keep], "fp": [fr["fp"][i] for i in keep],
                    "label": [fr["label"][i] for i in keep], "box": [fr["box"][i] for i in keep], "n_obj_by_class": n})
    return out


def load(g, f):
    docs = {}
    boxes = pred_boxes(g, f)
    miss = 0
    for p in sorted(glob.glob(str(D / f"eval_{g}_{f}/scores/*_remapon.json"))):
        doc = json.loads(Path(p).read_text())
        if doc["model"] not in boxes:
            continue
        miss += attach(doc, boxes)
        docs[Path(p).stem] = doc
    return docs, miss


def bin_table(docs, names):
    rows = defaultdict(lambda: Counter())
    for n in names:
        for fr in docs[n]["per_frame"]:
            for lab, tp, box in zip(fr["label"], fr["tp"], fr["box"]):
                if box is not None and lab in SC.SEVEN:
                    rows[(bin_of(height(box)), lab)]["tp" if tp else "fp"] += 1
    return {f"{b}|{l}": {**v, "precision": v["tp"] / (v["tp"] + v["fp"])} for (b, l), v in sorted(rows.items())}


def truth_bins(pool):
    c = Counter(bin_of(height(b)) for v in pool.values() for l, b in v if l in SC.SEVEN)
    return dict(sorted(c.items()))


def seven_truth(frames):
    return sum(SC.FA.ER.class_truth_count(fr.get("n_obj_by_class"), c) for fr in frames for c in SC.SEVEN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = json.loads((D / "d5/gt4_table_v1.json").read_text())["gt"]
    out = {"note": __doc__, "cuts": CUTS, "folds": {}, "git": subprocess.run(["git", "-C", "/mnt/e/wt_research", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    for f in "AB":
        row = {}
        for g in ("gt3c", "gt4"):
            docs, miss = load(g, f)
            fam = {"D1": sorted(k for k in docs if k.startswith("d1")), "D4_7c": sorted(k for k in docs if k.startswith(f"d47c_{TR[f]}s"))}
            assert all(len(v) == 3 for v in fam.values()), fam
            pool = truth_pool(docs.values())
            one = docs[fam["D1"][0]]["per_frame"]
            n_truth = seven_truth(one)
            n_pool = sum(l in SC.SEVEN for v in pool.values() for l, _ in v)
            row[g] = {"models": len(docs), "unjoined_predictions": miss, "truths": n_truth, "pooled_with_height": n_pool, "coverage": n_pool / n_truth,
                      "truth_height_bins": truth_bins(pool)}
            if g != "gt4":
                continue
            row["bins"] = {k: bin_table(docs, v) for k, v in fam.items()}
            row["cuts"] = {}
            for c in CUTS:
                L = [cut_frames(docs[n]["per_frame"], pool, c) for n in fam["D4_7c"]]
                R = [cut_frames(docs[n]["per_frame"], pool, c) for n in fam["D1"]]
                ap_l, ap_r = [SC.ap7(x) for x in L], [SC.ap7(x) for x in R]
                row["cuts"][str(c)] = {"truths": seven_truth(R[0]), "D4_7c": sum(ap_l) / 3, "D1": sum(ap_r) / 3, "D4_7c_minus_D1": SC.boot(L, R, "session")}
                if c == 0:
                    for k, v in (("D4_7c", ap_l), ("D1", ap_r)):
                        d = abs(sum(v) / 3 - ref["gt4"][f][k]["mean"])
                        print(f"check fold {f} {k} C=0 diff {d:.2e}", "OK" if d < 1e-9 else "MISMATCH")
                        if d >= 1e-9:
                            raise SystemExit("C = 0 does not reproduce gt4_table_v1.json")
        out["folds"][f] = row
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
