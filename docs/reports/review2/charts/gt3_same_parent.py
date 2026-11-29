"""Review 2 (object), section 3.2b: same-parent comparisons on the merged ground truth GT3 (eval_all_{A,B}, remap on),
session-cluster paired bootstrap (same code as cluster_boot.py: 2000 draws, seed 17).
D4 mask-on (3 seeds) - D1 seed 17, and D4 mask-on - Control (3 seeds); D4, control and D1 s17 share the D1 s17 parent.
Writes /mnt/d/FA26AI71_d4/taskC/gt3_same_parent.json (copy next to this script)."""
import glob, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster_boot as cb  # noqa: E402  (reuses load, boot, cluster_of)

D = Path("/mnt/d/FA26AI71_d4")
S = {"A": D / "eval_all_A/scores", "B": D / "eval_all_B/scores"}
TR = {"A": "B", "B": "A"}   # test fold A <- runs trained on fold B
out = {"note": __doc__, "tests": {}}
for f in ("A", "B"):
    d4on = sorted(glob.glob(f"{S[f]}/d4_fold{TR[f]}_s*_maskon_remapon.json"))
    ctl = sorted(glob.glob(f"{S[f]}/ctl*_test{f}_remapon.json"))
    d1 = [f"{S[f]}/d1_rfs_test{f}_remapon.json"]
    assert len(d4on) == 3 and len(ctl) == 3, (d4on, ctl)
    for name, right in ((f"fold{f}_d4on_minus_d1s17", d1), (f"fold{f}_d4on_minus_control", ctl),
                        (f"fold{f}_control_minus_d1s17", None)):
        left = ctl if right is None else d4on
        right = d1 if right is None else right
        out["tests"][name] = cb.boot(cb.load(left), cb.load(right))
        out["tests"][name]["files"] = {"left": left, "right": right}
(D / "taskC/gt3_same_parent.json").write_text(json.dumps(out, indent=1))
(Path(__file__).resolve().parent / "gt3_same_parent.json").write_text(json.dumps(out, indent=1))
for k, v in out["tests"].items():
    print(k, "%+.4f CI [%+.4f, %+.4f] clusters %d frames %d" % (v["mean"], *v["ci95"], v["n_clusters"], v["n_frames"]))
