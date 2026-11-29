"""7-class AP + paired bootstrap helpers, identical to the functions in seven_class.py (import-safe: no work at import)."""
import json, statistics as st, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/machine/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a73_fold_ap as FA  # noqa: E402

SEVEN = ("pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle")
_DASH = None


def cluster_of(frame: str) -> str:
    """Same 23 fold-split groups as cluster_boot.cluster_of (A73 session folder or dashcam VID-range group)."""
    global _DASH
    if _DASH is None:
        folds = json.loads(Path("/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/d4/human_pack_v1/folds.json").read_text())
        _DASH = [(g, *map(int, g[5:].split("-"))) for k in ("A", "B") for g in folds[k] if g.startswith("dash:")]
    if frame.startswith("dashcam_frames/VID_"):
        vid = int(frame.split("VID_")[1].split("_")[0])
        hit = [g for g, lo, hi in _DASH if lo <= vid <= hi]
        if len(hit) != 1:
            raise SystemExit(f"no unique dashcam group for {frame}: {hit}")
        return hit[0]
    return frame.split("/")[0]


def ap7(frames):
    pairs, denom = [], 0
    for fr in frames:
        labels = list(fr.get("label") or []); tps = list(fr.get("tp") or [])
        for i, conf in enumerate(fr.get("conf") or []):
            if i < len(labels) and labels[i] in SEVEN:
                pairs.append((float(conf), bool(tps[i]) if i < len(tps) else False))
        denom += sum(FA.ER.class_truth_count(fr.get("n_obj_by_class"), c) for c in SEVEN)
    return float(FA.ER._average_precision(pairs, denom)[0])


def frames(paths):
    return [json.loads(Path(p).read_text())["per_frame"] for p in sorted(paths)]


def boot(left, right, by, draws=2000, seed=17):
    al = FA._align(left + right); L, R = al[:len(left)], al[len(left):]
    ff = [x["frame_file"] for x in L[0]]
    cl = sorted({cluster_of(f) for f in ff}); mem = {c: [i for i, f in enumerate(ff) if cluster_of(f) == c] for c in cl}
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(draws):
        if by == "session":
            idx = [i for c in rng.choice(len(cl), size=len(cl), replace=True) for i in mem[cl[c]]]
        else:
            idx = rng.choice(len(ff), size=len(ff), replace=True)
        diffs.append(np.mean([ap7([s[i] for i in idx]) for s in L]) - np.mean([ap7([s[i] for i in idx]) for s in R]))
    pt = float(np.mean([ap7(s) for s in L]) - np.mean([ap7(s) for s in R]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean": pt, "ci95": [float(lo), float(hi)], "ci_above_zero": bool(lo > 0), "n_frames": len(ff)}


def fam(paths):
    v = [ap7(f) for f in frames(paths)]
    return {"runs": [Path(p).stem for p in sorted(paths)], "ap7": v, "mean": st.mean(v), "std": st.stdev(v) if len(v) > 1 else 0.0}
