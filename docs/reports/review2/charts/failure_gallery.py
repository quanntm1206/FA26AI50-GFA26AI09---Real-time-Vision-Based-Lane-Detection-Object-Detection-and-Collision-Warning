"""Review 2 (object): concrete failure cases on A73/dashcam fold A (test set of the fold-B-trained runs), D1 vs D4 s17.
Same truth + matching as object_failures.py (pooled human review, dedup, class-agnostic greedy IoU >= 0.5, conf >= 0.25).
Selection is NOT hand-picked: every error instance of a category is listed, one is drawn with random.Random(17).
Images are the EgoBlur-anonymised copies (F:/d4/anon_h_v2, faces + plates blurred); crops 640x360 around the error.
Outputs failure_gallery.png + failure_gallery.json (all instance counts + the drawn instances)."""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, r"E:\wt_d4\Phân chia\Integration_Triet_Khang\dataset\a73")
import a73_eval_review as ER  # noqa: E402

HERE = Path(__file__).resolve().parent
R = Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004\eval_review_v1")
P = Path(r"D:\FA26AI71_d4\eval_d4_foldA\preds")
TEST = set(Path(r"D:\FA26AI71_d4\eval_d4_foldA\frames_test_A.txt").read_text().split())
IMG = Path(r"F:\d4\anon_h_v2\images")
MODELS = {"D1": "d1_rfs_testA", "D4 s17": "d4_foldB_s17_maskon"}
SEVEN = "--seven" in sys.argv   # post-hoc 7 collision classes: truth + predictions of traffic light/sign dropped
KEEP = {"pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"}
TAG = "_7c" if SEVEN else ""
reviews = ER._merge_reviews([R / "exports" / "a73_eval_review_p01_partial51.json"]
                            + sorted((R / "exports" / "drive_20261020").glob("a73_eval_review_p*.json")))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


truth = defaultdict(list)
for line in open(R / "eval_union.jsonl", encoding="utf-8"):
    row = json.loads(line); ff = row["frame_file"]; e = reviews.get(ff)
    if ff not in TEST or not e or not e.get("done"):
        continue
    cl, b, van = row["clusters"], e["boxes"], e.get("van") or []
    demoted = {i for i, _ in ER._dedup_objects(cl, b, van, 0.5)[0]}
    for i, c in enumerate(cl):
        ok, tc = ER._truth_from_verdict(b[i], c["label"])
        if ok and i not in demoted and (not SEVEN or tc in KEEP):
            truth[ff].append((tc, c["rep_xyxy"]))

inst = defaultdict(list)      # category -> list of instances
allpreds = {}
for name, stem in MODELS.items():
    allpreds[name] = {}
    for line in open(P / f"{stem}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["frame_file"] in TEST:
            allpreds[name][r["frame_file"]] = [p for ms in r["models"].values() for p in ms
                                               if not SEVEN or p["label"] in KEEP]
    for ff, objs in truth.items():
        ps = sorted([p for p in allpreds[name].get(ff, []) if p["confidence"] >= 0.25], key=lambda p: -p["confidence"])
        objs = sorted(objs, key=lambda o: -(o[1][2] - o[1][0]) * (o[1][3] - o[1][1]))
        used = set()
        for tc, tb in objs:
            best, bi = 0.5, None
            for k, p in enumerate(ps):
                if k not in used and iou(tb, p["xyxy"]) >= best:
                    best, bi = iou(tb, p["xyxy"]), k
            if bi is None:
                h = tb[3] - tb[1]
                cat = f"FN {tc}" + (" <25px" if h < 25 else "")
                inst[(name, cat)].append({"frame": ff, "box": tb, "truth": tc, "h_px": round(h, 1)})
            else:
                used.add(bi)
                if ps[bi]["label"] != tc:
                    inst[(name, f"wrong class {tc}->{ps[bi]['label']}")].append(
                        {"frame": ff, "box": ps[bi]["xyxy"], "truth": tc, "pred": ps[bi]["label"],
                         "conf": round(ps[bi]["confidence"], 3)})
        for k, p in enumerate(ps):
            if k in used:
                continue
            m = max([iou(tb, p["xyxy"]) for _, tb in objs] or [0.0])
            if m < 0.5:
                inst[(name, "FP mislocalized" if m >= 0.1 else "FP background")].append(
                    {"frame": ff, "box": p["xyxy"], "pred": p["label"], "conf": round(p["confidence"], 3),
                     "max_iou": round(m, 2)})

PANELS = [("D1", "wrong class rider->pedestrian"), ("D1", "wrong class motorcycle->bicycle"),
          ("D4 s17", "FN car <25px"), ("D4 s17", "FN traffic sign <25px"),
          ("D4 s17", "FP background"), ("D4 s17", "FP mislocalized")]
if SEVEN:   # the traffic-sign panel is replaced by D4's largest remaining FN category (by count, not hand-picked)
    fn_other = sorted(((len(v), k[1]) for k, v in inst.items()
                       if k[0] == "D4 s17" and k[1].startswith("FN ") and k[1] != "FN car <25px"), reverse=True)
    PANELS[3] = ("D4 s17", fn_other[0][1])
rng = random.Random(17)
chosen = []
for key in PANELS:
    pool = inst[key]
    pick = dict(rng.choice(pool)); pick.update(model=key[0], category=key[1], n_in_category=len(pool))
    chosen.append(pick)

fig, axes = plt.subplots(3, 2, figsize=(13, 11.5))
for ax, c in zip(axes.flat, chosen):
    im = Image.open(IMG / c["frame"]).convert("RGB")
    x0, y0, x1, y1 = c["box"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    W, H = im.size; L = int(min(max(cx - 320, 0), W - 640)); T = int(min(max(cy - 180, 0), H - 360))
    ax.imshow(im.crop((L, T, L + 640, T + 360)))
    rect = lambda b, **kw: ax.add_patch(mpatches.Rectangle((b[0] - L, b[1] - T), b[2] - b[0], b[3] - b[1],
                                                             fill=False, **kw))
    for tc, tb in truth[c["frame"]]:
        rect(tb, ec="lime", lw=1.2)
    for p in allpreds[c["model"]].get(c["frame"], []):
        if p["confidence"] >= 0.25:
            rect(p["xyxy"], ec="deepskyblue", lw=1.0)
        elif p["confidence"] >= 0.10:
            rect(p["xyxy"], ec="deepskyblue", lw=1.0, ls=":")
    rect(c["box"], ec="red", lw=2.4)
    extra = (f"pred {c.get('pred')} {c.get('conf')}" if "pred" in c else f"h = {c['h_px']} px")
    ax.set_title(f"{c['model']} — {c['category']} (1 of {c['n_in_category']})\n{c['frame']} · {extra}", fontsize=9)
    ax.axis("off")
fig.legend(handles=[mpatches.Patch(ec="lime", fill=False, label="human-reviewed truth"),
                    mpatches.Patch(ec="deepskyblue", fill=False, label="model box conf ≥ 0.25 (dotted 0.10–0.25)"),
                    mpatches.Patch(ec="red", fill=False, lw=2, label="the error drawn (random, seed 17)")],
           loc="lower center", ncol=3)
fig.suptitle("A73 fold A failure cases, 1 random instance per error type (faces/plates blurred)" + (" - 7 collision classes" if SEVEN else ""))
fig.tight_layout(rect=(0, 0.03, 1, 0.97)); fig.savefig(HERE / f"failure_gallery{TAG}.png", dpi=130); plt.close(fig)
counts = {f"{m} | {k}": len(v) for (m, k), v in sorted(inst.items())}
(HERE / f"failure_gallery{TAG}.json").write_text(json.dumps({"note": __doc__, "counts": counts, "chosen": chosen},
                                                      indent=1, ensure_ascii=False), encoding="utf-8")
for c in chosen:
    print(c["model"], "|", c["category"], "| n =", c["n_in_category"], "|", c["frame"], c.get("pred", ""), c.get("conf", ""),
          c.get("h_px", ""), c.get("max_iou", ""))
