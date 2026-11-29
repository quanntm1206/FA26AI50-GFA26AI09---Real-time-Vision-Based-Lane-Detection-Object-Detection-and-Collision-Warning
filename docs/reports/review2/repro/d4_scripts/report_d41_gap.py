"""D4.1 vs D4 mask-on vs D1 comparison -> eval_d41/d41_compare_v1.json. Counts only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

if Path("/mnt/e/wt_d4").is_dir():
    PKG = Path("/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang")
    SCORES = Path("/mnt/d/FA26AI71_d4/eval_d41/scores")
    OUT = Path("/mnt/d/FA26AI71_d4/eval_d41/d41_compare_v1.json")
    RUNS_D41 = Path("/mnt/d/FA26AI71_d4/runs_foldA_d41")
    D1_BDD = Path("/mnt/d/FA26AI71_d4/eval_d4/d1_bdd_val_same_settings.json")
else:
    PKG = Path(r"E:\wt_d4\Phân chia\Integration_Triet_Khang")
    SCORES = Path(r"D:\FA26AI71_d4\eval_d41\scores")
    OUT = Path(r"D:\FA26AI71_d4\eval_d41\d41_compare_v1.json")
    RUNS_D41 = Path(r"D:\FA26AI71_d4\runs_foldA_d41")
    D1_BDD = Path(r"D:\FA26AI71_d4\eval_d4\d1_bdd_val_same_settings.json")
sys.path[:0] = [str(PKG / "dataset" / "a73"), str(PKG / "machine" / "exp")]

import a73_fold_ap as FA  # noqa: E402

TAGS = (
    ("d41", "d41_foldA_s{seed}_maskon"),
    ("d4", "d4_foldA_s{seed}_maskon"),
    ("d1", "d1_rfs_testB"),
)
SEEDS = (17, 29, 43)
CLASSES = ("bicycle", "motorcycle", "pedestrian", "rider", "car", "truck")
D1_BDD_MAP = 0.3332
BDD_GUARD_DELTA = 0.005
BOOTSTRAP = 2000
BOOT_SEED = 17


def load(stem: str, remap: str, tag: str, seed: int) -> dict:
    path = SCORES / ("%s_remap%s.json" % (stem, remap))
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["tag"] = tag
    doc["seed"] = seed
    doc["_stem"] = stem
    doc["_remap"] = remap
    return doc


def series(remap: str) -> list[dict]:
    docs = []
    for tag, pattern in TAGS:
        if "{seed}" in pattern:
            for seed in SEEDS:
                docs.append(load(pattern.format(seed=seed), remap, tag, seed))
        else:
            docs.append(load(pattern, remap, tag, 0))
    return docs


def _fn(doc: dict) -> int | None:
    tp = doc.get("tp")
    n = doc.get("object_count")
    if tp is None or n is None:
        return None
    return max(0, int(n) - int(tp))


def run_row(doc: dict) -> dict:
    return {
        "stem": doc["_stem"],
        "tag": doc["tag"],
        "seed": doc["seed"],
        "remap": doc["_remap"],
        "tp": doc.get("tp"),
        "fp": doc.get("fp"),
        "fn": _fn(doc),
        "precision": doc.get("precision"),
        "recall": doc.get("recall"),
        "ap": doc.get("ap"),
        "per_source": {
            src: {
                "ap": (doc.get("per_source") or {}).get(src, {}).get("ap"),
                "tp": (doc.get("per_source") or {}).get(src, {}).get("tp"),
                "fp": (doc.get("per_source") or {}).get(src, {}).get("fp"),
                "recall": (doc.get("per_source") or {}).get(src, {}).get("recall"),
            }
            for src in ("A73", "dashcam")
        },
        "per_class": {
            cls: {
                "ap": (doc.get("per_class") or {}).get(cls, {}).get("ap"),
                "tp": (doc.get("per_class") or {}).get(cls, {}).get("tp"),
                "fp": (doc.get("per_class") or {}).get(cls, {}).get("fp"),
                "fn": (doc.get("per_class") or {}).get(cls, {}).get("fn"),
                "n_truth": (doc.get("per_class") or {}).get(cls, {}).get("n_truth"),
            }
            for cls in CLASSES
        },
    }


def variant_mean_std(docs: list[dict], tag: str, remap: str) -> dict:
    aps = [float(d["ap"]) for d in docs if d["tag"] == tag and d["_remap"] == remap and d.get("ap") is not None]
    if not aps:
        return {"tag": tag, "remap": remap, "n": 0, "ap_mean": None, "ap_seed_std": None}
    return {
        "tag": tag,
        "remap": remap,
        "n": len(aps),
        "ap_mean": float(np.mean(aps)),
        "ap_seed_std": float(np.std(np.asarray(aps, dtype=float))),
    }


def frames_by_tag(docs: list[dict]) -> dict[str, list[list[dict]]]:
    buckets: dict[str, list] = {}
    for doc in docs:
        buckets.setdefault(doc["tag"], []).append((int(doc.get("seed") or 0), list(doc.get("per_frame") or [])))
    out: dict[str, list[list[dict]]] = {}
    for tag, items in buckets.items():
        items.sort(key=lambda item: item[0])
        out[tag] = [frames for _seed, frames in items]
    return out


def class_ap_table(docs: list[dict], tag: str) -> dict:
    matched = [d for d in docs if d["tag"] == tag]
    if not matched:
        return {}
    # Mean across seeds when multiple; D1 has one.
    per_class = {}
    for cls in CLASSES:
        aps = []
        tps = []
        fns = []
        for d in matched:
            pc = (d.get("per_class") or {}).get(cls) or {}
            if pc.get("ap") is not None:
                aps.append(float(pc["ap"]))
            if pc.get("tp") is not None:
                tps.append(int(pc["tp"]))
            if pc.get("fn") is not None:
                fns.append(int(pc["fn"]))
        per_class[cls] = {
            "ap": float(np.mean(aps)) if aps else None,
            "tp_mean": float(np.mean(tps)) if tps else None,
            "fn_mean": float(np.mean(fns)) if fns else None,
        }
    by_source = {}
    for src in ("A73", "dashcam"):
        aps = []
        for d in matched:
            ap = ((d.get("per_source") or {}).get(src) or {}).get("ap")
            if ap is not None:
                aps.append(float(ap))
        by_source[src] = float(np.mean(aps)) if aps else None
    return {"per_class": per_class, "ap_by_source": by_source}


def bdd_block() -> dict:
    d1_doc = json.loads(D1_BDD.read_text(encoding="utf-8"))
    d1_map = float(d1_doc.get("mAP50_95") if d1_doc.get("mAP50_95") is not None else D1_BDD_MAP)
    runs = []
    for seed in SEEDS:
        path = RUNS_D41 / ("d41_foldA_s%s_maskon" % seed) / "result.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        value = float((doc.get("metrics_val") or {})["mAP50_95"])
        runs.append({"job": "d41_foldA_s%s_maskon" % seed, "seed": seed, "mAP50_95": value})
    guard = all(item["mAP50_95"] >= d1_map - BDD_GUARD_DELTA for item in runs)
    return {
        "d1_mAP50_95": d1_map,
        "d1_reference": D1_BDD_MAP,
        "guard_floor": d1_map - BDD_GUARD_DELTA,
        "d41_runs": runs,
        "bdd_guard": guard,
    }


def main() -> int:
    all_docs: list[dict] = []
    for remap in ("off", "on", "rider-only"):
        all_docs.extend(series(remap))

    per_run = [run_row(d) for d in all_docs]
    variants = [
        variant_mean_std(all_docs, tag, remap)
        for tag in ("d41", "d4", "d1")
        for remap in ("off", "on", "rider-only")
    ]

    rider = series("rider-only")
    d1_on = series("on")
    # Build tagged docs for the three requested paired diffs.
    d41_rider = [d for d in rider if d["tag"] == "d41"]
    d4_rider = [d for d in rider if d["tag"] == "d4"]
    d1_remap_on = [d for d in d1_on if d["tag"] == "d1"]

    def boot(left_docs: list[dict], right_docs: list[dict], seed: int) -> dict:
        left_frames = [list(d.get("per_frame") or []) for d in sorted(left_docs, key=lambda x: int(x.get("seed") or 0))]
        right_frames = [list(d.get("per_frame") or []) for d in sorted(right_docs, key=lambda x: int(x.get("seed") or 0))]
        rng = np.random.default_rng(seed)
        return FA._boot_diff(left_frames, right_frames, rng, BOOTSTRAP)

    paired = {
        "d41_minus_d4_rider_only": boot(d41_rider, d4_rider, BOOT_SEED),
        "d41_rider_only_minus_d1_remap_on": boot(d41_rider, d1_remap_on, BOOT_SEED + 1),
        "d4_rider_only_minus_d1_remap_on": boot(d4_rider, d1_remap_on, BOOT_SEED + 2),
    }

    # Corrected per-class (score-model already writes truth-denominator AP) + bicycle TP/FN.
    per_class_compare = {
        "d1_remap_on": class_ap_table(d1_on, "d1"),
        "d4_rider_only": class_ap_table(rider, "d4"),
        "d41_rider_only": class_ap_table(rider, "d41"),
    }
    bicycle = {
        tag: {
            "tp": per_class_compare[key]["per_class"]["bicycle"]["tp_mean"],
            "fn": per_class_compare[key]["per_class"]["bicycle"]["fn_mean"],
            "ap": per_class_compare[key]["per_class"]["bicycle"]["ap"],
        }
        for tag, key in (("d1_remap_on", "d1_remap_on"), ("d4_rider_only", "d4_rider_only"), ("d41_rider_only", "d41_rider_only"))
    }

    # Also keep paired_series_report for remap off / rider-only (overall + classes).
    series_reports = {}
    for remap in ("off", "rider-only"):
        series_reports[remap] = FA.paired_series_report(
            series(remap),
            left="d41",
            rights=["d4", "d1"],
            bootstrap=BOOTSTRAP,
            seed=BOOT_SEED,
            classes=CLASSES,
        )

    doc = {
        "schema": "d41-compare-v1",
        "bootstrap": BOOTSTRAP,
        "seed": BOOT_SEED,
        "note": "With D4/D4.1 weights use rider-only (pedestrian->rider kept, bicycle->motorcycle off).",
        "per_run": per_run,
        "per_variant_mean_seed_std": variants,
        "paired_bootstrap": paired,
        "per_class_corrected": per_class_compare,
        "bicycle_tp_fn": bicycle,
        "a73_vs_dashcam": {
            key: block["ap_by_source"] for key, block in per_class_compare.items()
        },
        "bdd_map50_95": bdd_block(),
        "paired_series_reports": series_reports,
    }
    OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    # Print tables + CIs only.
    print("PER_RUN")
    print(json.dumps(per_run, ensure_ascii=False))
    print("PER_VARIANT_MEAN_SEED_STD")
    print(json.dumps(variants, ensure_ascii=False))
    print("PAIRED_BOOTSTRAP")
    print(json.dumps(paired, ensure_ascii=False))
    print("PER_CLASS_CORRECTED")
    print(json.dumps(per_class_compare, ensure_ascii=False))
    print("BICYCLE_TP_FN")
    print(json.dumps(bicycle, ensure_ascii=False))
    print("A73_VS_DASHCAM")
    print(json.dumps(doc["a73_vs_dashcam"], ensure_ascii=False))
    print("BDD_MAP50_95")
    print(json.dumps(doc["bdd_map50_95"], ensure_ascii=False))
    print("WROTE", str(OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
