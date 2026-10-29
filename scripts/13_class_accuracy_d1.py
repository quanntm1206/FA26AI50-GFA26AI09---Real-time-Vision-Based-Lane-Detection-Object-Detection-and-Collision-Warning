"""Class recognition of D1: once an object is found, is its class right? (BDD100K val + A73 fold-B human frames)

  python scripts/13_class_accuracy_d1.py [--boot 2000] [--limit N]

Unlike 06_perclass_d1.py (AP over all thresholds, multi-label NMS), this runs D1 exactly as the pipeline does:
`predict` with config.yaml detector.imgsz / conf / half (single-label NMS), keep the 7 collision classes, VN remap
optional. Predicted and GT boxes are matched one-to-one by IoU >= 0.5 IGNORING the class; on the matched pairs
we count right vs wrong class (confusion matrix). Class accuracy is conditional on being found, so the match rate
is always reported next to it. CI: bootstrap over sessions (A73) / images (BDD).
Checks (script stops if one fails): matched + missed == GT boxes and matched + background == predictions, per set.
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.cls_eval import frame_confusion, summarize, top_confusions  # noqa: E402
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
IOU_THR = 0.5
BOOT_CHUNK = 250  # bootstrap replicates per matrix product (memory bound)
PRED_BATCH = 16  # images per predict call (GPU memory bound)


def read_gt(label: Path, w: int, h: int):
    """YOLO txt (BDD10 ids, normalised cx cy w h) -> 7-class ids + xyxy pixel boxes."""
    cls, box = [], []
    if label.exists():
        for line in label.read_text().split("\n"):
            v = line.split()
            if len(v) != 5 or BDD10[int(v[0])] not in SEVEN:
                continue
            cx, cy, bw, bh = (float(x) for x in v[1:])
            cls.append(SEVEN.index(BDD10[int(v[0])]))
            box.append(
                [
                    (cx - bw / 2) * w,
                    (cy - bh / 2) * h,
                    (cx + bw / 2) * w,
                    (cy + bh / 2) * h,
                ]
            )
    return np.array(cls, int), np.array(box, float).reshape(-1, 4)


def run_set(model, det: dict, images: list, labels: Path, device):
    """Per-image confusion matrices, remap off and on."""
    out = {False: {}, True: {}}
    results = (
        r
        for i in range(
            0, len(images), PRED_BATCH
        )  # a list source is one batch in ultralytics -> chunk it
        for r in model.predict(
            source=[str(p) for p in images[i : i + PRED_BATCH]],
            stream=True,
            imgsz=det["imgsz"],
            conf=det["conf"],
            half=det["half"] and device != "cpu",
            device=device,
            verbose=False,
        )
    )
    for r in results:
        p = Path(r.path)
        h, w = r.orig_shape
        gcls, gbox = read_gt(labels / (p.stem + ".txt"), w, h)
        objs = [
            {"cls": model.names[int(k)], "box": [float(v) for v in b]}
            for b, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())
        ]
        objs = [o for o in objs if o["cls"] in det["keep_classes"]]
        for remap in (False, True):
            oo = vn_remap([dict(o) for o in objs]) if remap else objs
            out[remap][p.stem] = frame_confusion(
                gcls,
                gbox,
                [SEVEN.index(o["cls"]) for o in oo],
                [o["box"] for o in oo],
                len(SEVEN),
                IOU_THR,
            )
    return out


def boot_ci(cms: dict, groups: dict, n: int, seed: int):
    """95 % CI of micro / macro / per-class class accuracy and match rate, resampling groups."""
    keys = sorted(cms)
    gl = sorted({groups[k] for k in keys})
    gidx = np.array([gl.index(groups[k]) for k in keys])
    per_group = np.zeros((len(gl), (len(SEVEN) + 1) ** 2))
    np.add.at(per_group, gidx, np.stack([cms[k].ravel() for k in keys]).astype(float))
    rng = np.random.default_rng(seed)
    stats = {"class_acc_micro": [], "class_acc_macro": [], "match_rate": []}
    stats.update({f"{c}.class_acc": [] for c in SEVEN})
    for start in range(0, n, BOOT_CHUNK):
        m = min(BOOT_CHUNK, n - start)
        w = np.stack(
            [
                np.bincount(rng.integers(0, len(gl), len(gl)), minlength=len(gl))
                for _ in range(m)
            ]
        )
        for cm in (w @ per_group).reshape(m, len(SEVEN) + 1, len(SEVEN) + 1):
            s = summarize(cm, SEVEN)
            for k in ("class_acc_micro", "class_acc_macro", "match_rate"):
                stats[k].append(s[k])
            for c in SEVEN:
                stats[f"{c}.class_acc"].append(s["per_class"][c]["class_acc"])
    ci = {}
    for k, v in stats.items():
        v = np.array([x for x in v if x is not None], float)
        ci[k] = np.percentile(v, [2.5, 97.5]).tolist() if len(v) else None
    return ci, len(gl)


def plot(cm: np.ndarray, title: str, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    core = cm[: len(SEVEN), : len(SEVEN)].astype(float)
    rows = core.sum(1, keepdims=True)
    pct = np.divide(core, rows, out=np.zeros_like(core), where=rows > 0) * 100
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=200)
    ax.imshow(pct, cmap="Oranges", vmin=0, vmax=100)
    for i in range(len(SEVEN)):
        for j in range(len(SEVEN)):
            if core[i, j]:
                ax.text(
                    j,
                    i,
                    f"{pct[i, j]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if pct[i, j] > 55 else "#1F2428",
                )
    ax.set_xticks(range(len(SEVEN)), SEVEN, rotation=40, ha="right")
    ax.set_yticks(
        range(len(SEVEN)), [f"{c} ({int(r)})" for c, r in zip(SEVEN, rows[:, 0])]
    )
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class (matched boxes)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def check(cms: dict, name: str, res: dict, out: Path):
    tot = sum(cms.values())
    n_gt = tot[: len(SEVEN), :].sum()
    matched = tot[: len(SEVEN), : len(SEVEN)].sum()
    if (
        matched + tot[: len(SEVEN), len(SEVEN)].sum() != n_gt
        or matched + tot[len(SEVEN), :].sum() != tot[:, : len(SEVEN)].sum()
    ):
        (out / "classacc.json").write_text(json.dumps(res, indent=1))
        sys.exit(f"STOP: count check failed on {name}")
    return tot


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
    ap.add_argument(
        "--limit", type=int, default=0, help="first N BDD images only (smoke test)"
    )
    ap.add_argument("--weights", help="E4: score this ONNX variant instead of the .pt (static input HxW read from it)")
    ap.add_argument("--a73-only", action="store_true", help="skip BDD val (E4 gate is on A73)")
    a = ap.parse_args()
    drive = HERE.anchor.rstrip("\\/")
    bdd, pack = (
        Path(a.bdd_root.replace("{drive}", drive)),
        Path(a.a73_pack.replace("{drive}", drive)),
    )

    cfg_path = HERE / "config.yaml"
    cfg = load_config(cfg_path)
    det = cfg["detector"]
    wpt = Path(a.weights or cfg["models"]["detector_pt"])
    sha = file_sha256(wpt)
    device = 0 if torch.cuda.is_available() else "cpu"
    if a.weights:  # ONNX variant: its own static HxW; int8 on CPU (real int8 kernels, as on the phone)
        import onnx

        dims = onnx.load(str(wpt), load_external_data=False).graph.input[0].type.tensor_type.shape.dim
        det = {**det, "imgsz": [dims[2].dim_value, dims[3].dim_value], "half": False}
        device = "cpu" if "int8" in wpt.name else device
        global PRED_BATCH
        PRED_BATCH = 1  # static batch-1 export
    else:
        assert sha.startswith(cfg["models"]["detector_sha256_prefix"]), sha
    model = YOLO(str(wpt), task="detect")
    out = (
        HERE
        / "outputs"
        / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_classacc"
        )
    )
    out.mkdir(parents=True)
    res = {
        "_meta": {
            "weights": str(wpt),
            "sha256": sha,
            "config_sha256": file_sha256(cfg_path),
            "imgsz": det["imgsz"],
            "conf": det["conf"],
            "half": det["half"],
            "iou_match": IOU_THR,
            "matching": "one-to-one greedy by IoU, class ignored",
            "nms": "ultralytics predict (single-label)",
            "boot": a.boot,
            "seed": a.seed,
            "classes": SEVEN,
        }
    }

    idx = json.loads((pack / "pack_index.json").read_text())
    a73_groups = {h["stem"]: h["group"] for h in idx["human"]}
    bdd_imgs = sorted((bdd / "images" / "val").glob("*.jpg"))
    if a.limit:
        bdd_imgs = bdd_imgs[: a.limit]
    sets = {
        "bdd_val": (bdd_imgs, bdd / "labels" / "val", None),
        "a73_foldB": (
            sorted((pack / "images" / "h").glob("*.jpg")),
            pack / "labels" / "h",
            a73_groups,
        ),
    }
    if a.a73_only:
        sets.pop("bdd_val")
    for name, (imgs, labels, groups) in sets.items():
        cms = run_set(model, det, imgs, labels, device)
        res[name] = {"n_frames": len(imgs)}
        for remap, by in cms.items():
            tag = "remap_on" if remap else "remap_off"
            tot = check(by, f"{name}/{tag}", res, out)
            s = summarize(tot, SEVEN)
            s["confusion"] = {
                "rows_gt_cols_pred": SEVEN + ["none"],
                "matrix": tot.tolist(),
            }
            s["top_confusions"] = top_confusions(tot, SEVEN)
            s["ci95"], s["n_clusters"] = boot_ci(
                by, groups or {k: k for k in by}, a.boot, a.seed
            )
            s["cluster"] = "session" if groups else "image"
            res[name][tag] = s
            plot(
                tot,
                f"D1 {name} ({tag.replace('_', ' ')}): % of matched boxes per true class",
                out / f"confusion_{name}_{tag}.png",
            )
            print(
                f"{name} {tag}: class acc micro {s['class_acc_micro']:.3f} {s['ci95']['class_acc_micro']} | "
                f"macro {s['class_acc_macro']:.3f} | match rate {s['match_rate']:.3f} | n_gt {s['n_gt']}"
            )
    print("check OK (matched + missed == GT, matched + background == predictions)")
    (out / "classacc.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "classacc.json")


if __name__ == "__main__":
    main()
