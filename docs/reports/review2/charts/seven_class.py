"""Review 2 (object): POST-HOC re-analysis on the 7 collision classes (pedestrian, rider, car, truck, bus, motorcycle,
bicycle; traffic light / traffic sign / train dropped). Decided 2026-10-27 AFTER all 9/10-class results were seen, so
every number here is post-hoc; the pre-registered 9-class decision stays in the report next to it.
BDD: mean of the 7 per-class mAP50-95 values of each checkpoint (Ultralytics per-class AP; V2/V3 re-measured here
because fine-tune result files once carried copied metrics). A73: same score files and AP code as the report
(a73_fold_ap / a73_eval_review, conf >= 0.25, IoU 0.5, remap on), AP restricted to the 7 classes; paired bootstrap
2000 draws seed 17, by frame (as the pre-registered rule) and by session cluster (cluster_boot.cluster_of).
Writes /mnt/d/FA26AI71_d4/taskC/seven_class.json (copy next to this script). Run in the WSL venv."""
import glob, json, statistics as st, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/e/wt_d4/Phân chia/Integration_Triet_Khang/machine/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a73_fold_ap as FA  # noqa: E402
import cluster_boot as cb  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4"); W = Path.home() / "adas_object_work"
SEVEN = ("pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle")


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
    if by == "session":
        cl = sorted({cb.cluster_of(f) for f in ff}); mem = {c: [i for i, f in enumerate(ff) if cb.cluster_of(f) == c] for c in cl}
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


out = {"note": __doc__, "classes": SEVEN, "bdd": {}, "a73": {}}

# ---------------- BDD val mAP50-95 over 7 classes
def pc(path, *keys):
    d = json.loads(Path(path).read_text())
    for k in keys:
        d = d[k]
    return d


def m7(per_class):
    return st.mean(float(per_class[c]) for c in SEVEN)


Q = Path("/mnt/e/FA26AI71_Quan/transfer/results_all"); RS = D / "results_seeds"
bdd = {
    "Baseline 1 YOLOv10-N": [m7(pc(RS / "yolov10n_c3_rtx4060/result_yolov10n_seed17.json", "metrics_val", "per_class_mAP50_95"))]
    + [m7(pc(RS / f"yolov10n_c3_rtx4060/result_yolov10n_seed{s}.json", "per_class_mAP50_95")) for s in (29, 43)],
    "Baseline 2 YOLOv8s (V1)": [m7(pc(Q / "result_yolov8s_seed17.json", "metrics_val", "per_class_mAP50_95"))]
    + [m7(pc(RS / f"result_yolov8s_seed{s}.json", "per_class_mAP50_95")) for s in (29, 43)],
    "YOLOv10s": [m7(pc(Q / "result_yolov10s_seed17.json", "metrics_val", "per_class_mAP50_95"))],
    "YOLO11s": [m7(pc(Q / "result_yolo11s_seed17.json", "metrics_val", "per_class_mAP50_95"))],
    "D1": [m7(pc(D / "eval_d4/d1_bdd_val_same_settings.json", "per_class"))]
    + [m7(pc(D / f"runs_d1seeds/result_d1_rfs_s{s}.json", "per_class_mAP50_95")) for s in (29, 43)],
}
for name, pat in (("Control", "runs_d4c/d4c_foldA_s*_maskoff"), ("D4 mask-on fold A", "runs_foldA/d4_foldA_s*_maskon"),
                  ("D4 mask-on fold B", "runs_foldB_friend/d4_foldB_s*_maskon"), ("D4 mask-off fold A", "runs_foldA/d4_foldA_s*_maskoff"),
                  ("D4.1", "runs_foldA_d41/d41_foldA_s*_maskon"), ("R9 human-only", "runs_foldA_d4h/d4h_foldA_s*_honly")):
    bdd[name] = [m7(pc(Path(r) / "result.json", "metrics_val", "per_class_mAP50_95")) for r in sorted(glob.glob(str(D / pat)))]
# V2 = YOLOv8s V1 weights evaluated @960, V3 = fine-tune @960 (no RFS): re-measured on BDD val now
from ultralytics import YOLO  # noqa: E402
data = str(W / "datasets/bdd100k_det_yolo/data.yaml")
for name, wpt in (("V2 (V1 @960)", W / "results_machine_3_heavy/runs/yolov8s_seed17/weights/best.pt"),
                  ("V3 ft960", W / "results_finetune/yolov8s_ft960_seed17/weights/best.pt")):
    r = YOLO(str(wpt)).val(data=data, split="val", imgsz=960, batch=16, workers=4, plots=False, verbose=False)
    per = {r.names[int(c)]: float(r.box.maps[int(c)]) for c in r.box.ap_class_index}
    bdd[name] = [m7(per)]
    out["bdd"].setdefault("_remeasured_all_class", {})[name] = float(r.box.map)
for k, v in bdd.items():
    out["bdd"][k] = {"seeds": v, "mean": st.mean(v), "std": st.stdev(v) if len(v) > 1 else 0.0}

# ---------------- A73 AP over 7 classes
TR = {"A": "B", "B": "A"}
GT2 = {"A": D / "eval_d4_final_A/scores", "B": D / "eval_d4_final_B2/scores"}
# GT1 fold B re-scored by taskC/gt1_B_rescore.sh (old files lack n_obj_by_class; 9-class AP reproduced exactly)
GT1 = {"A": D / "eval_d4_foldA/scores", "B": D / "eval_gt1_B/scores"}
GT3 = {"A": D / "eval_all_A/scores", "B": D / "eval_all_B/scores"}
for f in ("A", "B"):
    o = out["a73"][f] = {}
    g2, g1, g3 = GT2[f], GT1[f], GT3[f]
    on2 = glob.glob(f"{g2}/d4_fold{TR[f]}_s*_maskon_remapon.json"); off2 = glob.glob(f"{g2}/d4_fold{TR[f]}_s*_maskoff_remapon.json")
    d1on2 = [f"{g2}/d1_rfs_test{f}_remapon.json"]; d1off2 = [f"{g2}/d1_rfs_test{f}_remapoff.json"]
    o["GT2"] = {"D1": fam(d1off2), "D1+remap": fam(d1on2), "D4 mask-on": fam(on2), "D4 mask-off": fam(off2),
                "rule_D4on_minus_D1remap_frame": boot(frames(on2), frames(d1on2), "frame"),
                "rule_D4on_minus_D1remap_session": boot(frames(on2), frames(d1on2), "session"),
                "D4on_minus_D1raw_frame": boot(frames(on2), frames(d1off2), "frame"),
                "maskon_minus_maskoff_frame": boot(frames(on2), frames(off2), "frame"),
                "maskon_minus_maskoff_session": boot(frames(on2), frames(off2), "session"),
                "maskoff_minus_D1remap_frame": boot(frames(off2), frames(d1on2), "frame")}
    on1 = glob.glob(f"{g1}/d4_fold{TR[f]}_s*_maskon_remapon.json")
    o["GT1_D4on_minus_D1remap_session"] = boot(frames(on1), frames([f"{g1}/d1_rfs_test{f}_remapon.json"]), "session")
    on3 = glob.glob(f"{g3}/d4_fold{TR[f]}_s*_maskon_remapon.json"); off3 = glob.glob(f"{g3}/d4_fold{TR[f]}_s*_maskoff_remapon.json")
    d1s = glob.glob(f"{g3}/d1_rfs_test{f}_remapon.json") + glob.glob(f"{g3}/d1s*_test{f}_remapon.json")
    ctl = glob.glob(f"{g3}/ctl*_test{f}_remapon.json"); d1s17 = [f"{g3}/d1_rfs_test{f}_remapon.json"]
    o["GT3"] = {"D1 (3 seeds)": fam(d1s), "Control": fam(ctl), "D4 mask-off": fam(off3), "D4 mask-on": fam(on3),
                "D4on_minus_D1_3seeds_session": boot(frames(on3), frames(d1s), "session"),
                "D4on_minus_Control_session": boot(frames(on3), frames(ctl), "session"),
                "D4on_minus_D1s17_session": boot(frames(on3), frames(d1s17), "session"),
                "Control_minus_D1s17_session": boot(frames(ctl), frames(d1s17), "session")}
    base = D / f"eval_base_{f}/scores"
    o["baselines_GT3"] = {"V1 YOLOv8s": fam([base / f"v1_test{f}_remapon.json"]),
                          "YOLOv10-N (provisional)": fam([base / f"v10n_test{f}_remapon.json"]),
                          "D1s17_minus_V1_session": boot(frames([base / f"d1_rfs_test{f}_remapon.json"]),
                                                         frames([base / f"v1_test{f}_remapon.json"]), "session")}
# fold-B-only ablations (GT2 dirs used in the report)
e41 = D / "eval_d41/scores"
out["a73"]["B"]["D4.1_minus_D4_frame"] = boot(frames(glob.glob(f"{e41}/d41_foldA_s*_maskon_remapon.json")),
                                              frames(glob.glob(f"{e41}/d4_foldA_s*_maskon_remapon.json")), "frame")
out["a73"]["B"]["D4.1"] = fam(glob.glob(f"{e41}/d41_foldA_s*_maskon_remapon.json"))
h = glob.glob(f"{D}/eval_d4h_B/scores/d4h_foldA_s*_honly_remapon.json")
out["a73"]["B"]["R9 human-only"] = fam(h)
out["a73"]["B"]["R9_minus_D4_frame"] = boot(frames(h), frames(glob.glob(f"{GT2['B']}/d4_foldA_s*_maskon_remapon.json")), "frame")
e42 = D / "eval_d42_A_final/scores"
out["a73"]["A"]["D4.2_minus_D1.2_frame"] = boot(frames(glob.glob(f"{e42}/d4_foldB_s*_maskon_remapon.json")),
                                                frames([e42 / "d1_rfs_testA_remapon.json"]), "frame")

(D / "taskC/seven_class.json").write_text(json.dumps(out, indent=1))
(Path(__file__).resolve().parent / "seven_class.json").write_text(json.dumps(out, indent=1))
for k, v in out["bdd"].items():
    if not k.startswith("_"):
        print("BDD7 %-22s %.4f ± %.4f  %s" % (k, v["mean"], v["std"], [round(x, 4) for x in v["seeds"]]))
print("BDD all-class re-measured:", out["bdd"]["_remeasured_all_class"])


def show(prefix, o):
    for k, v in o.items():
        if isinstance(v, dict) and "ci95" in v:
            print("%s %-38s %+.4f CI [%+.4f, %+.4f] n=%d" % (prefix, k, v["mean"], *v["ci95"], v["n_frames"]))
        elif isinstance(v, dict) and "ap7" in v:
            print("%s %-38s AP7 %.4f ± %.4f" % (prefix, k, v["mean"], v["std"]))
        elif isinstance(v, dict):
            show(prefix + " " + k, v)


for f in ("A", "B"):
    show("test" + f, out["a73"][f])
