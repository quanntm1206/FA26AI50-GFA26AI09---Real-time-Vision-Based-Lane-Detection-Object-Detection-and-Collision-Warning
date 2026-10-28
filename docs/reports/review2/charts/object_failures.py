"""Review 2 (object): A73 fold-B confusion matrices + failure-case categories, D1 vs D4.1 (conf >= 0.25).
Truth = pooled human review objects (dedup groups collapsed; the 167 objects added by the unjudged review are NOT
included here, so D1 has a small advantage). Predictions class-agnostic greedy match IoU >= 0.5 (largest truth first).
FP categories (prediction with no IoU>=0.5 truth): duplicate (IoU>=0.5 with an already-matched truth), mislocalized
(0.1 <= IoU < 0.5 with some truth), background (IoU < 0.1 with every truth). Wrong-class = matched with another label.
FN by box height bin, class, source. Outputs json + PNG next to this script (charts as code; data in the json)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, r"E:\wt_d4\Phân chia\Integration_Triet_Khang\dataset\a73")
import a73_eval_review as ER  # noqa: E402

HERE = Path(__file__).resolve().parent
R = Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004\eval_review_v1")
FOLD = (sys.argv[sys.argv.index("--fold") + 1] if "--fold" in sys.argv else "B").upper()
if FOLD == "B":   # runs trained on fold A (this PC), tested on fold B
    P = Path(r"D:\FA26AI71_d4\eval_d41\preds"); TEST_FILE = Path(r"D:\FA26AI71_d4\eval_d41\frames_test_B.txt")
    MODELS = {"D1": "d1_rfs_testB", "D4.1 s17": "d41_foldA_s17_maskon", "D4.1 s29": "d41_foldA_s29_maskon",
              "D4.1 s43": "d41_foldA_s43_maskon"}
else:             # runs trained on fold B (second machine), tested on fold A
    P = Path(r"D:\FA26AI71_d4\eval_d4_foldA\preds"); TEST_FILE = Path(r"D:\FA26AI71_d4\eval_d4_foldA\frames_test_A.txt")
    MODELS = {"D1": "d1_rfs_testA", "D4 s17": "d4_foldB_s17_maskon", "D4 s29": "d4_foldB_s29_maskon",
              "D4 s43": "d4_foldB_s43_maskon"}
TEST_B = set(TEST_FILE.read_text().split())
SUFFIX = "" if FOLD == "B" else "_A"
CLS = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign"]
SEVEN = "--seven" in sys.argv   # post-hoc 7 collision classes: truth + predictions of traffic light/sign dropped
PATHS = {name: P / f"{stem}.jsonl" for name, stem in MODELS.items()}
if SEVEN:
    CLS = CLS[:7]
    SUFFIX += "_7c"
    tr = "B" if FOLD == "A" else "A"   # D4-7c run trained on the other fold
    PATHS[f"D4-7c s17"] = Path(rf"D:\FA26AI71_d4\eval_7c\preds\d47c_{tr}s17_test{FOLD}.jsonl")
    MODELS = {k: None for k in PATHS}
reviews = ER._merge_reviews([R / "exports" / "a73_eval_review_p01_partial51.json"]
                            + sorted((R / "exports" / "drive_20261020").glob("a73_eval_review_p*.json")))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


truth = defaultdict(list)
for line in open(R / "eval_union.jsonl", encoding="utf-8"):
    row = json.loads(line); ff = row["frame_file"]
    e = reviews.get(ff)
    if ff not in TEST_B or not e or not e.get("done"):
        continue
    cl, b, van = row["clusters"], e["boxes"], e.get("van") or []
    demoted = {i for i, _ in ER._dedup_objects(cl, b, van, 0.5)[0]}
    for i, c in enumerate(cl):
        ok, tc = ER._truth_from_verdict(b[i], c["label"])
        if ok and i not in demoted and tc in CLS:
            truth[ff].append((tc, c["rep_xyxy"]))

src_of = lambda ff: "dashcam" if ff.startswith("dashcam") else "A73"
hbin = lambda bx: "<25" if bx[3] - bx[1] < 25 else "25-64" if bx[3] - bx[1] < 64 else ">=64"
out = {"note": __doc__, "n_frames": len(truth), "n_truth": sum(len(v) for v in truth.values()), "models": {}}
for name in MODELS:
    preds = {}
    for line in open(PATHS[name], encoding="utf-8"):
        r = json.loads(line)
        if r["frame_file"] in TEST_B:
            preds[r["frame_file"]] = [p for ms in r["models"].values() for p in ms
                                      if p["confidence"] >= 0.25 and (not SEVEN or p["label"] in CLS)]
    cm = Counter(); fp = Counter(); fn = defaultdict(Counter); n_pred = 0
    for ff, objs in truth.items():
        ps = sorted(preds.get(ff, []), key=lambda p: -p["confidence"]); n_pred += len(ps)
        objs = sorted(objs, key=lambda o: -(o[1][2] - o[1][0]) * (o[1][3] - o[1][1]))
        matched_t, used = {}, set()
        for ti, (tc, tb) in enumerate(objs):
            best, bi = 0.5, None
            for k, p in enumerate(ps):
                if k not in used and iou(tb, p["xyxy"]) >= best:
                    best, bi = iou(tb, p["xyxy"]), k
            if bi is None:
                cm[(tc, "MISSED")] += 1
                fn["size"][hbin(tb)] += 1; fn["class"][tc] += 1; fn["source"][src_of(ff)] += 1
            else:
                used.add(bi); matched_t[ti] = bi; cm[(tc, ps[bi]["label"])] += 1
                if ps[bi]["label"] != tc:
                    fp["wrong_class"] += 1
        for k, p in enumerate(ps):
            if k in used:
                continue
            ious = [iou(tb, p["xyxy"]) for _, tb in objs] or [0.0]
            m = max(ious)
            fp["duplicate" if m >= 0.5 else "mislocalized" if m >= 0.1 else "background"] += 1
    tot_fp = sum(fp.values()); tot_fn = sum(fn["class"].values())
    out["models"][name] = {
        "n_pred": n_pred, "confusion": {f"{a}->{b}": v for (a, b), v in sorted(cm.items())},
        "fp_categories": {k: [v, round(v / tot_fp, 3)] for k, v in fp.most_common()},
        "fn_total": tot_fn, "fn_by": {g: {k: [v, round(v / tot_fn, 3)] for k, v in c.most_common()} for g, c in fn.items()}}
    # confusion matrix figure (row-normalised, truth rows x predicted cols + MISSED)
    cols = CLS + ["MISSED"]
    M = np.array([[cm[(t, c)] for c in cols] for t in CLS], dtype=float)
    Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    im = ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right"); ax.set_yticks(range(len(CLS)), CLS)
    for i in range(len(CLS)):
        for j in range(len(cols)):
            if M[i, j]:
                ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=8,
                        color="white" if Mn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted label (conf ≥ 0.25)"); ax.set_ylabel("Human-reviewed truth class")
    ax.set_title(f"A73 fold-{FOLD} confusion matrix — {name} (counts; colour = row share)")
    fig.colorbar(im, ax=ax, fraction=0.04); fig.tight_layout()
    fig.savefig(HERE / f"cm_{name.replace(' ', '_').replace('.', '')}{SUFFIX}.png", dpi=150); plt.close(fig)

(HERE / f"object_failures{SUFFIX}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for name, m in out["models"].items():
    print(f"== {name}: preds {m['n_pred']}, FN {m['fn_total']}")
    print("   FP:", m["fp_categories"])
    print("   FN size:", m["fn_by"]["size"], " source:", m["fn_by"]["source"])
    print("   FN class:", dict(list(m["fn_by"]["class"].items())[:6]))
