"""Post-hoc: C16U (natural sampling, imbalance ablation) on the locked A73 H3 v2 set, paired with C16 / C16b.

Same frames, same CLRNet ONNX, same strips and C4 rule as fg_rv3_h3v2_a73_20261015/stage2_score.py (labels and
predictions_v1.jsonl are read, never written). Validation gate before scoring C16U: the .pt ensemble of C16 (c15_run1,
paths from imbalance_ablation_v1.json) must reproduce the stored C16 and C16b predictions exactly; otherwise abort.
BDD test is not touched. Writes c16u_h3v2_posthoc_v1.json next to this script.
"""
import hashlib
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, "E:/wt_cursor_proto/src")
from adas_baselines.app.marking_ref import C4_PARAMS, ego_geometry_indices, frame_decision  # noqa: E402
from adas_baselines.app.phone_lane import run_clrnet  # noqa: E402
from adas_baselines.lane.rv2 import bdd_marking as B  # noqa: E402
from adas_baselines.lane.rv2 import marking_cnn_v5 as C  # noqa: E402
from adas_baselines.lane.rv3 import fast_marking as F  # noqa: E402

D = Path(__file__).resolve().parent
NX = Path("E:/FA26AI71_Quan/artifacts/lane/intrusion_next")
H3 = NX / "fg_rv3_h3v2_a73_20261015"
A73 = Path("E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004")
CLR = NX / "ee_phone_screen_test_20261003/clrnet-r18.onnx"
MK = NX / "ed_phone_marking_20261003/marking_c16_ensemble.onnx"
ABL = json.loads((NX / "dz_rv3_h3_bdd_20261003/imbalance_ablation_v1/imbalance_ablation_v1.json").read_text(encoding="utf-8"))
TAUS = {"C16": 0.5, "C16b": json.loads((NX / "gb_rv3_h3b_tau_20261015/h3b_selection_v1.json").read_text(encoding="utf-8"))["params"]["tau"]}
TYPE = {"solid_single": "solid", "solid_double": "solid", "broken_single": "broken", "broken_double": "broken", "mixed": "mixed"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ens(key):
    ms = []
    for m in ABL["results"][key]["params"]["models"]:
        p = "E:/" + m["model"][len("/mnt/e/"):] if m["model"].startswith("/mnt/e/") else m["model"]
        assert sha(p) == m["model_sha256"], p
        ms.append(C.load_model(p))
    return ms


def probs_pt(models, x):
    with torch.no_grad():
        t = torch.from_numpy(x[None])
        return np.mean([torch.softmax(m(t), 1).numpy()[0] for m in models], 0)


assert sha(CLR).startswith("a6f17c53") and sha(MK).startswith("eecaadc6")
L = {x["uid"]: x for x in json.loads((H3 / "labels_final_v1.json").read_text(encoding="utf-8"))["labels"]}
assert sha(H3 / "labels_final_v1.json") == (H3 / "labels_lock_sha256.txt").read_text().split()[0]
geo = [json.loads(l) for l in (H3 / "geometry_v1.jsonl").read_text(encoding="utf-8").splitlines()]
stored = {(r["uid"], r["side"]): r for r in map(json.loads, (H3 / "predictions_v1.jsonl").read_text(encoding="utf-8").splitlines())}
units = [g for g in geo if g["ego"]]
clr = ort.InferenceSession(str(CLR), providers=["CPUExecutionProvider"])
mk = ort.InferenceSession(str(MK), providers=["CPUExecutionProvider"])
c16, c16u = ens("C16_oversampled"), ens("C16U_uniform")
recs, maxdiff = [], 0.0
for g in units:
    bgr = cv2.imdecode(np.fromfile(str(A73 / g["frame_file"]), np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    lanes = run_clrnet(clr, bgr)
    li, ri, y_vp, h = ego_geometry_indices(lanes, W, H)
    assert abs(y_vp - g["ego"]["y_vp"]) < 1e-6, g["uid"]
    gray, hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    f = 800.0 * W / 1280.0
    for side, idx in (("left", li), ("right", ri)):
        g_strip, yl, xo, *_ = B.strip(gray, hsv, np.asarray(lanes[idx]["pts"]), y_vp, h, f)
        x_max = float(xo[1]) if np.isfinite(xo[1]) else float("nan")
        c4, _ = F.decide_and_paint(g_strip, yl, "ok", x_max, C4_PARAMS)
        pred = {}
        if np.isfinite(x_max):
            x = C.normalise(g_strip, x_max)
            p_onnx = mk.run(None, {"strips": x[None]})[0][0]
            p16, p16u = probs_pt(c16, x), probs_pt(c16u, x)
            maxdiff = max(maxdiff, float(np.abs(p_onnx - p16).max()))
            for m, t in TAUS.items():
                pred[m] = frame_decision(p_onnx, c4, t).type
                pred[m + "_pt"] = frame_decision(p16, c4, t).type
                pred[m.replace("C16", "C16U")] = frame_decision(p16u, c4, t).type
        else:
            pred = {k: None for k in ("C16", "C16b", "C16_pt", "C16b_pt", "C16U", "C16Ub")}
        recs.append({"uid": g["uid"], "side": side, "stratum": f"{g['source']} {g['lighting']}",
                     "gt": TYPE.get(L[g["uid"]][side]), "pred": pred})

# validation gate: ONNX path and .pt path both reproduce the stored predictions
mism = {m2: sum(r["pred"][m2] != stored[(r["uid"], r["side"])]["pred"][m] for r in recs)
        for m in TAUS for m2 in (m, m + "_pt")}
print("max |p_onnx - p_pt(C16)| =", maxdiff, "mismatches vs stored", mism, flush=True)
if any(mism.values()):
    raise SystemExit("validation failed: pipeline does not reproduce stored C16/C16b predictions")


def score(rs, m):
    rs = [r for r in rs if r["gt"]]
    cov = [r for r in rs if r["pred"][m] is not None]
    ok = sum(r["pred"][m] == r["gt"] for r in cov)
    return {"n": len(rs), "covered": len(cov), "coverage": len(cov) / len(rs), "type_accuracy": ok / len(cov) if cov else None,
            "acc_unknown_wrong": ok / len(rs)}


def boot(rs, m):
    fr = sorted({r["uid"] for r in rs if r["gt"]})
    by = {u: [r for r in rs if r["uid"] == u and r["gt"]] for u in fr}
    rng = np.random.default_rng(17)
    a = [score([r for u in rng.choice(fr, len(fr)) for r in by[u]], m)["type_accuracy"] for _ in range(2000)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def mcnemar(rs, a, b):
    """Exact two-sided McNemar on 'correct' (UNKNOWN counted wrong), boundary-level."""
    rs = [r for r in rs if r["gt"]]
    n01 = sum(r["pred"][a] == r["gt"] and r["pred"][b] != r["gt"] for r in rs)
    n10 = sum(r["pred"][a] != r["gt"] and r["pred"][b] == r["gt"] for r in rs)
    n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"only_" + a + "_correct": n01, "only_" + b + "_correct": n10, "p_exact": p}


out = {"schema": "quan-lane-h3v2-c16u-posthoc-v1",
       "note": "post-hoc: C16U was trained after C16 was locked; H3 v2 labels were already used to report C16b. Not a gate decision.",
       "validation": {"max_abs_prob_diff_onnx_vs_pt_C16": maxdiff, "mismatches_vs_stored": mism},
       "results": {m: {"all": score(recs, m), "ci95_type_accuracy_by_frame": boot(recs, m),
                       "strata": {s: score([r for r in recs if r["stratum"] == s], m) for s in sorted({r["stratum"] for r in recs})},
                       "confusion": dict(Counter(f"{r['gt']} -> {r['pred'][m]}" for r in recs if r["gt"]))}
                   for m in ("C16", "C16b", "C16U", "C16Ub")},
       "paired": {"C16U_vs_C16": mcnemar(recs, "C16U", "C16"), "C16Ub_vs_C16b": mcnemar(recs, "C16Ub", "C16b"),
                  "C16U_vs_C16b": mcnemar(recs, "C16U", "C16b")},
       "models": {k: ABL["results"][k]["params"]["models"] for k in ("C16_oversampled", "C16U_uniform")},
       "files": {"labels_final_v1.json": sha(H3 / "labels_final_v1.json"), "script": sha(__file__)}}
(D / "c16u_h3v2_posthoc_v1.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(json.dumps({m: {**v["all"], "ci": v["ci95_type_accuracy_by_frame"]} for m, v in out["results"].items()}, indent=1))
print(json.dumps(out["paired"], indent=1))
