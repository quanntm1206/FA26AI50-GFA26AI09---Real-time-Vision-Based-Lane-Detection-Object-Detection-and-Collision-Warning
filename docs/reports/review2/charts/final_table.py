"""Final A73 table on the merged ground truth (eval_all_{A,B}, remap on): AP over all 9 classes and over the 7
collision-relevant classes (no traffic light / traffic sign), per model family (mean ± std over seeds), plus paired
session-cluster bootstrap D4 - D1 (3 seeds each). The 7-class view is a POST-HOC analysis (not pre-registered).
Writes taskC/final_table.json"""
import glob, json, re, statistics as st, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/machine/exp")
sys.path.insert(0, "/mnt/d/FA26AI71_d4/taskC")
import a73_fold_ap as FA  # noqa: E402
import cluster_boot as cb  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
SAFETY = ("pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle")


def ap_subset(frames, classes):
    pairs, denom = [], 0
    for fr in frames:
        labels = list(fr.get("label") or []); tps = list(fr.get("tp") or [])
        for i, conf in enumerate(fr.get("conf") or []):
            if i < len(labels) and labels[i] in classes:
                pairs.append((float(conf), bool(tps[i]) if i < len(tps) else False))
        denom += sum(FA.ER.class_truth_count(fr.get("n_obj_by_class"), c) for c in classes)
    return float(FA.ER._average_precision(pairs, denom)[0])


def fam(name):
    if name.startswith("d1_rfs") or name.startswith("d1s"):
        return "D1"
    if name.startswith("ctl"):
        return "Control"
    m = re.match(r"d4_fold[AB]_s\d+_(mask\w+)", name)
    return "D4 " + m.group(1) if m else name


out = {"note": __doc__, "folds": {}}
for f in ("A", "B"):
    fams = {}
    for p in sorted(glob.glob(f"{D}/eval_all_{f}/scores/*_remapon.json")):
        s = json.loads(Path(p).read_text()); fr = s["per_frame"]; name = Path(p).stem.replace("_remapon", "")
        fams.setdefault(fam(name), []).append({"run": name, "ap_all": s["ap"], "ap_safety": ap_subset(fr, SAFETY), "frames": fr})
    tab = {}
    for k, v in fams.items():
        a = [x["ap_all"] for x in v]; b = [x["ap_safety"] for x in v]
        tab[k] = {"n": len(v), "runs": [x["run"] for x in v], "ap_all": [st.mean(a), st.stdev(a) if len(a) > 1 else 0.0],
                  "ap_safety7": [st.mean(b), st.stdev(b) if len(b) > 1 else 0.0]}
    # paired session-cluster bootstrap, D4 mask-on (3 seeds) vs D1 (3 seeds) and vs Control (3 seeds)
    for other in ("D1", "Control"):
        for metric, fn in (("all", lambda fr: FA._ap(fr)), ("safety7", lambda fr: ap_subset(fr, SAFETY))):
            L = [x["frames"] for x in fams["D4 maskon"]]; R = [x["frames"] for x in fams[other]]
            al = cb._align(L + R); L, R = al[:len(L)], al[len(L):]
            frames = [x["frame_file"] for x in L[0]]; cl = sorted({cb.cluster_of(x) for x in frames})
            mem = {c: [i for i, x in enumerate(frames) if cb.cluster_of(x) == c] for c in cl}
            rng = np.random.default_rng(17); diffs = []
            for _ in range(1000):
                idx = [i for c in rng.choice(len(cl), size=len(cl), replace=True) for i in mem[cl[c]]]
                diffs.append(np.mean([fn([s[i] for i in idx]) for s in L]) - np.mean([fn([s[i] for i in idx]) for s in R]))
            pt = np.mean([fn(s) for s in L]) - np.mean([fn(s) for s in R])
            tab[f"D4on_minus_{other}_{metric}"] = [float(pt), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    out["folds"][f] = tab
Path(D / "taskC/final_table.json").write_text(json.dumps(out, indent=1))
for f, tab in out["folds"].items():
    print("== test fold", f)
    for k, v in tab.items():
        if isinstance(v, dict):
            print("  %-12s n=%d  AP9 %.4f ± %.4f   AP7 %.4f ± %.4f" % (k, v["n"], *v["ap_all"], *v["ap_safety7"]))
        else:
            print("  %-30s %+.4f  CI [%+.4f, %+.4f]" % (k, *v))
