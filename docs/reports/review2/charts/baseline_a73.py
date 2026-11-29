"""Review 2 (object), section 3.3: the two BDD baselines on A73 (GT3 = merged ground truth of eval_all_{A,B}), seed 17
checkpoints, A73 protocol (@960 FP16, conf >= 0.25, IoU 0.5), scored by taskC/eval_base.sh. AP remap off/on, unjudged
boxes (excluded from scoring until reviewed), and session-cluster paired bootstrap D1 s17 - baseline (cluster_boot.boot).
Writes /mnt/d/FA26AI71_d4/taskC/baseline_a73.json (copy next to this script)."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_boot as cb  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
out = {"note": __doc__, "folds": {}}
for f in ("A", "B"):
    S = D / f"eval_base_{f}/scores"
    fo = out["folds"][f] = {}
    for m in ("v1", "v10n", "d1_rfs"):
        for r in ("off", "on"):
            s = json.loads((S / f"{m}_test{f}_remap{r}.json").read_text())
            fo[f"{m}_remap{r}"] = {k: s[k] for k in ("ap", "precision", "recall", "tp", "fp", "unjudged")}
    for m in ("v1", "v10n"):
        fo[f"d1s17_minus_{m}_remapon"] = cb.boot(cb.load([S / f"d1_rfs_test{f}_remapon.json"]),
                                                 cb.load([S / f"{m}_test{f}_remapon.json"]))
(D / "taskC/baseline_a73.json").write_text(json.dumps(out, indent=1))
(Path(__file__).resolve().parent / "baseline_a73.json").write_text(json.dumps(out, indent=1))
for f, fo in out["folds"].items():
    for k, v in fo.items():
        if "minus" in k:
            print(f, k, "%+.4f CI [%+.4f, %+.4f]" % (v["mean"], *v["ci95"]))
        else:
            print(f, k, "AP %.4f P %.3f R %.3f unjudged %d" % (v["ap"], v["precision"], v["recall"], v["unjudged"]))
