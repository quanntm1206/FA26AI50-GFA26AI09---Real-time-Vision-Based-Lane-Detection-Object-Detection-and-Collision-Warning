"""Task B4: paired bootstrap that resamples SESSION clusters (not frames). Same AP (a73_fold_ap._ap, corrected),
same score files as the 2-fold decision; cluster = fold group from human_pack_v1/folds.json when it lists frames/sessions,
else the frame's top folder (A73 session / dashcam video). Writes /mnt/d/FA26AI71_d4/taskC/cluster_boot.json"""
import glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/machine/exp")
from a73_fold_ap import _ap, _align  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
FOLDS = json.loads(Path("/mnt/e/FA26AI71_Quan/artifacts/lane/a73_drive_20261004/d4/human_pack_v1/folds.json").read_text())


DASH = [(g, *map(int, g[5:].split("-"))) for k in ("A", "B") for g in FOLDS[k] if g.startswith("dash:")]


def cluster_of(frame: str) -> str:
    """The fold-split group (23 in total): A73 20-min session folder, or the dashcam VID range group."""
    if frame.startswith("dashcam_frames/VID_"):
        vid = int(frame.split("VID_")[1].split("_")[0])
        hit = [g for g, lo, hi in DASH if lo <= vid <= hi]
        if len(hit) != 1:
            raise SystemExit(f"no unique dashcam group for {frame}: {hit}")
        return hit[0]
    return frame.split("/")[0]


def load(paths):
    return [json.loads(Path(p).read_text())["per_frame"] for p in sorted(paths)]


def boot(left, right, draws=2000, seed=17):
    al = _align(left + right); L, R = al[:len(left)], al[len(left):]
    frames = [fr["frame_file"] for fr in L[0]]
    clusters = sorted({cluster_of(f) for f in frames})
    members = {c: [i for i, f in enumerate(frames) if cluster_of(f) == c] for c in clusters}
    point = np.mean([_ap(s) for s in L]) - np.mean([_ap(s) for s in R])
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(draws):
        pick = rng.choice(len(clusters), size=len(clusters), replace=True)
        idx = [i for c in pick for i in members[clusters[c]]]
        diffs.append(np.mean([_ap([s[i] for i in idx]) for s in L]) - np.mean([_ap([s[i] for i in idx]) for s in R]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean": float(point), "ci95": [float(lo), float(hi)], "ci_above_zero": bool(lo > 0),
            "n_frames": len(frames), "n_clusters": len(clusters), "draws": draws, "seed": seed,
            "left_seed_aps": [float(_ap(s)) for s in L], "right_seed_aps": [float(_ap(s)) for s in R]}


S = {"A": D / "eval_d4_final_A/scores", "B": D / "eval_d4_final_B2/scores"}
TR = {"A": "B", "B": "A"}   # test fold A <- runs trained on fold B
out = {"cluster": "fold-split group from folds.json (A73 session folder or dashcam VID-range group)", "folds_json_keys": list(FOLDS.keys()), "tests": {}}
for f in ("A", "B"):
    d4on = glob.glob(f"{S[f]}/d4_fold{TR[f]}_s*_maskon_remapon.json")
    d4off = glob.glob(f"{S[f]}/d4_fold{TR[f]}_s*_maskoff_remapon.json")
    d1 = [f"{S[f]}/d1_rfs_test{f}_remapon.json"]
    out["tests"][f"fold{f}_d4on_minus_d1remap"] = boot(load(d4on), load(d1))
    out["tests"][f"fold{f}_maskon_minus_maskoff"] = boot(load(d4on), load(d4off))
    out["tests"][f"fold{f}_d4on_minus_d1remap"]["files"] = {"left": sorted(d4on), "right": d1}
Path(D / "taskC/cluster_boot.json").write_text(json.dumps(out, indent=1))
for k, v in out["tests"].items():
    print(k, "%+.4f CI [%+.4f, %+.4f] clusters %d frames %d" % (v["mean"], *v["ci95"], v["n_clusters"], v["n_frames"]))
