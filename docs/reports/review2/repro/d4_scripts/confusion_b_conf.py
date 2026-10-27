"""Fold-B confusion: for each reviewed truth object (bicycle / car / motorcycle) what does each model predict
(class-agnostic greedy match, IoU >= 0.5, conf >= 0.25)? Reviewed pool objects only (unjudged additions excluded)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, r"E:\wt_d4\Phân chia\Integration_Triet_Khang\dataset\a73")
import a73_eval_review as ER  # noqa: E402

R = Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004\eval_review_v1")
P = Path(r"D:\FA26AI71_d4\eval_d41\preds")
test_b = set(Path(r"D:\FA26AI71_d4\eval_d41\frames_test_B.txt").read_text().split())
reviews = ER._merge_reviews([R / "exports" / "a73_eval_review_p01_partial51.json"]
                            + sorted((R / "exports" / "drive_20261020").glob("a73_eval_review_p*.json")))
MODELS = {"D1": "d1_rfs_testB", "D4_s17": "d4_foldA_s17_maskon", "D41_s17": "d41_foldA_s17_maskon",
          "D41_s29": "d41_foldA_s29_maskon", "D41_s43": "d41_foldA_s43_maskon"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


truth = defaultdict(list)  # frame -> [(class, xyxy, van)]
for line in open(R / "eval_union.jsonl", encoding="utf-8"):
    row = json.loads(line); ff = row["frame_file"]
    if ff not in test_b:
        continue
    e = reviews.get(ff)
    if not e or not e.get("done"):
        continue
    cl, b, van = row["clusters"], e["boxes"], e.get("van") or []
    demoted, _ = ER._dedup_objects(cl, b, van, 0.5)
    demoted_idx = {i for i, _m in demoted}
    for i, c in enumerate(cl):
        is_obj, tc = ER._truth_from_verdict(b[i], c["label"])
        if is_obj and i not in demoted_idx:
            truth[ff].append((tc, c["rep_xyxy"], bool(van[i]) if i < len(van) else False))

for name, stem in MODELS.items():
    preds = {}
    for line in open(P / f"{stem}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["frame_file"] in test_b:
            preds[r["frame_file"]] = [p for ms in r["models"].values() for p in ms if p["confidence"] >= float(__import__("os").environ.get("MINCONF","0.25"))]
    conf = defaultdict(Counter)
    for ff, objs in truth.items():
        ps = sorted(preds.get(ff, []), key=lambda p: -p["confidence"]); used = set()
        for tc, box, van in sorted(objs, key=lambda o: -(o[1][2] - o[1][0]) * (o[1][3] - o[1][1])):
            if tc not in ("bicycle", "car", "motorcycle"):
                continue
            best, bi = 0.5, None
            for k, p in enumerate(ps):
                if k not in used and iou(box, p["xyxy"]) >= best:
                    best, bi = iou(box, p["xyxy"]), k
            key = tc + ("(van)" if tc == "car" and van else "")
            if tc == "car" and not van:
                h = box[3] - box[1]; key = "car h" + ("<25" if h < 25 else "25-64" if h < 64 else ">=64")
            if bi is None:
                conf[key]["MISSED"] += 1
            else:
                used.add(bi); conf[key][ps[bi]["label"]] += 1
    print(f"== {name}")
    for k in sorted(conf):
        tot = sum(conf[k].values())
        print(f"  {k:12s} n={tot:4d} ", ", ".join(f"{lab}:{n}" for lab, n in conf[k].most_common(5)))
