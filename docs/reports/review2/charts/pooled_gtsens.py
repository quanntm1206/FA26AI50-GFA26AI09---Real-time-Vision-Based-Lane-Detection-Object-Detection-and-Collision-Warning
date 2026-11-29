"""Round-2 fixes F045 + F044.
F045: pooled 2-fold estimate of D4 mask-on - (D1 + remap) and a heterogeneity estimate (fold B effect - fold A effect),
      session-cluster bootstrap per fold (independent folds), 2000 draws, seed 17.
F044: GT sensitivity - the same D4 - D1 difference with the ground truth BEFORE the unjudged-review additions
      (eval_d4_c025_auto = fold B, eval_d4_foldA = fold A) vs AFTER (final). Writes taskC/pooled_gtsens.json"""
import glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/d/FA26AI71_d4/taskC")
import cluster_boot as cb  # noqa: E402  (reuses cluster_of, load, _ap, _align)

D = Path("/mnt/d/FA26AI71_d4"); TR = {"A": "B", "B": "A"}


def draws(d4, d1, n=2000, seed=17):
    L, R = cb.load(d4), cb.load(d1)
    al = cb._align(L + R); L, R = al[:len(L)], al[len(L):]
    frames = [fr["frame_file"] for fr in L[0]]
    cl = sorted({cb.cluster_of(f) for f in frames}); mem = {c: [i for i, f in enumerate(frames) if cb.cluster_of(f) == c] for c in cl}
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        idx = [i for c in rng.choice(len(cl), size=len(cl), replace=True) for i in mem[cl[c]]]
        out.append(np.mean([cb._ap([s[i] for i in idx]) for s in L]) - np.mean([cb._ap([s[i] for i in idx]) for s in R]))
    point = np.mean([cb._ap(s) for s in L]) - np.mean([cb._ap(s) for s in R])
    return float(point), np.asarray(out)


ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
final = {"A": D / "eval_d4_final_A/scores", "B": D / "eval_d4_final_B2/scores"}
pre = {"A": D / "eval_d4_foldA/scores", "B": D / "eval_d4_c025_auto/scores"}
res = {}
eff = {}
for f in ("A", "B"):
    p, dr = draws(glob.glob(f"{final[f]}/d4_fold{TR[f]}_s*_maskon_remapon.json"), [f"{final[f]}/d1_rfs_test{f}_remapon.json"], seed=17 + (f == "B"))
    eff[f] = (p, dr)
    pp, pdr = draws(glob.glob(f"{pre[f]}/d4_fold{TR[f]}_s*_maskon_remapon.json"), [f"{pre[f]}/d1_rfs_test{f}_remapon.json"], seed=17 + (f == "B"))
    d1_final = json.loads(Path(f"{final[f]}/d1_rfs_test{f}_remapon.json").read_text())["ap"]
    d1_pre = json.loads(Path(f"{pre[f]}/d1_rfs_test{f}_remapon.json").read_text())["ap"]
    res[f"fold{f}_gt_sensitivity"] = {"d4_minus_d1_final_gt": p, "ci_final": ci(dr), "d4_minus_d1_pre_unjudged_gt": pp, "ci_pre": ci(pdr),
                                      "d1_ap_final_gt": d1_final, "d1_ap_pre_unjudged_gt": d1_pre}
pooled = (eff["A"][1] + eff["B"][1]) / 2
het = eff["B"][1] - eff["A"][1]
res["pooled_2fold"] = {"mean": (eff["A"][0] + eff["B"][0]) / 2, "ci95": ci(pooled), "ci_above_zero": bool(ci(pooled)[0] > 0)}
res["heterogeneity_B_minus_A"] = {"mean": eff["B"][0] - eff["A"][0], "ci95": ci(het), "ci_excludes_zero": bool(ci(het)[0] > 0 or ci(het)[1] < 0)}
res["method"] = "session-cluster bootstrap per fold (folds independent), 2000 draws; pooled = mean of fold effects"
(D / "taskC/pooled_gtsens.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
