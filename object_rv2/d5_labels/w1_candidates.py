"""W1 / D5 step 1: never-reviewed candidate boxes on the 597 A73/dashcam eval frames.
Judged boxes (any verdict, any earlier page) = eval_union.jsonl clusters + merged unjudged unions of every review round
(GT3c: eval_7c_<fold>/merged_gt3c/union.jsonl). Candidates = predictions (7 collision classes, conf >= --min-conf) of every
scored model on the frame's test fold (D1 x3, Control x3, D4 mask-on/off x3, D4-7c x3, V1, YOLOv10-N, + optional extra jsonl),
minus those with IoU >= 0.5 to any judged box, clustered class-agnostically (IoU >= 0.5). Output: candidates jsonl
(frame -> clusters with members, support = number of distinct models, max_conf) + stats json.
  python w1_candidates.py --out D:/FA26AI71_d4/d5/candidates_v1.jsonl [--extra name=preds.jsonl ...]
W2 round: --judged-root D:/FA26AI71_d4/d5/gt4 also counts every GT4 cluster as judged, --only-extra mines the --extra models alone."""
import argparse, glob, json
from collections import defaultdict
from pathlib import Path

D = Path(r"D:\FA26AI71_d4")
UNION = Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004\eval_review_v1\eval_union.jsonl")
SEVEN = {"pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-conf", type=float, default=0.15)
    ap.add_argument("--extra", action="append", default=[], help="name=preds.jsonl (same schema as eval preds)")
    ap.add_argument("--judged-root", type=Path, help="dir with <fold>/union.jsonl of an earlier ground truth")
    ap.add_argument("--only-extra", action="store_true")
    a = ap.parse_args()
    fold = {}
    for f in "AB":
        for ff in (D / f"eval_taskC/frames_test_{f}.txt").read_text().split():
            fold[ff] = f
    judged = defaultdict(list)
    for r in jl(UNION):
        judged[r["frame_file"]] += [c["rep_xyxy"] for c in r["clusters"]]
    for f in "AB":
        for r in jl(D / f"eval_7c_{f}/merged_gt3c/union.jsonl"):
            judged[r["frame_file"]] += [c["xyxy"] for c in r["clusters"]]
        if a.judged_root:
            for r in jl(a.judged_root / f / "union.jsonl"):
                judged[r["frame_file"]] += [c["xyxy"] for c in r["clusters"]]
    srcs = []
    for f in "AB" if not a.only_extra else "":
        srcs += [(Path(p).stem.replace(f"_test{f}", ""), p, f) for p in glob.glob(str(D / f"eval_gt3c_{f}/preds/*.jsonl"))]
        srcs += [(Path(p).stem.replace(f"_test{f}", ""), p, f) for p in glob.glob(str(D / f"eval_base/preds/*_test{f}.jsonl"))]
    for e in a.extra:
        name, p = e.split("=", 1); srcs.append((name, p, None))
    cand = defaultdict(list)
    for name, p, f in srcs:
        for r in jl(p):
            ff = r["frame_file"]
            if ff not in fold or (f is not None and fold[ff] != f):
                continue
            for ms in r["models"].values():
                for q in ms:
                    if q["label"] in SEVEN and q["confidence"] >= a.min_conf and \
                            max([iou(q["xyxy"], b) for b in judged[ff]] or [0.0]) < 0.5:
                        cand[ff].append((name, q))
    out, n_cl = [], 0
    stats = defaultdict(int)
    for ff in sorted(fold):
        cl = []
        for name, q in sorted(cand.get(ff, []), key=lambda x: -x[1]["confidence"]):
            for c in cl:
                if iou(c["xyxy"], q["xyxy"]) >= 0.5:
                    c["members"].setdefault(name, q); break
            else:
                cl.append({"xyxy": q["xyxy"], "label": q["label"], "max_conf": q["confidence"], "members": {name: q}})
        for c in cl:
            c["support"] = len(c["members"])
            stats[f"support_{min(c['support'], 5)}"] += 1
            stats["conf>=0.25" if c["max_conf"] >= 0.25 else "conf<0.25"] += 1
        n_cl += len(cl)
        out.append({"frame_file": ff, "fold": fold[ff], "clusters": cl})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    s = {"frames": len(out), "frames_with_candidates": sum(1 for r in out if r["clusters"]), "clusters": n_cl,
         "sources": sorted({n for n, _, _ in srcs}), "min_conf": a.min_conf, **dict(stats)}
    a.out.with_suffix(".stats.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
