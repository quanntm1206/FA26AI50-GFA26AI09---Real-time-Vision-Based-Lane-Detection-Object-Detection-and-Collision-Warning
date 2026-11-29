"""H3 v2 stage 2 (one shot): freeze human labels, run C16 frame-level on the ego boundaries, score (h3v2_protocol_v1.json).

  python stage2_score.py <path to labels_review_v1.json exported from review_h3v2.html>
"""
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "E:/wt_cursor_proto/src")
from adas_baselines.app.marking_ref import C4_PARAMS, ego_geometry_indices, frame_decision  # noqa: E402
from adas_baselines.app.phone_lane import run_clrnet  # noqa: E402
from adas_baselines.lane.rv2 import bdd_marking as B  # noqa: E402
from adas_baselines.lane.rv2 import marking_cnn_v5 as C  # noqa: E402
from adas_baselines.lane.rv3 import fast_marking as F  # noqa: E402

D = Path(__file__).resolve().parent
A73 = Path("E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004")
NX = Path("E:/FA26AI71_Quan/artifacts/lane/intrusion_next")
CLR = NX / "ee_phone_screen_test_20261003/clrnet-r18.onnx"
MK = NX / "ed_phone_marking_20261003/marking_c16_ensemble.onnx"
TAUS = {"C16b": json.loads((NX / "gb_rv3_h3b_tau_20261015/h3b_selection_v1.json").read_text(encoding="utf-8"))["params"]["tau"], "C16": 0.5}
TYPE = {"solid_single": "solid", "solid_double": "solid", "broken_single": "broken", "broken_double": "broken", "mixed": "mixed"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


out = D / "decision_h3v2_v1.json"
if out.exists():
    raise SystemExit("already scored: one shot")
src = Path(sys.argv[1])
lab = json.loads(src.read_text(encoding="utf-8"))
assert lab["schema"] == "h3v2-human-review-v1"
L = {x["uid"]: x for x in lab["labels"]}
geo = [json.loads(l) for l in (D / "geometry_v1.jsonl").read_text(encoding="utf-8").splitlines()]
units = [g for g in geo if g["ego"]]
assert set(L) == {g["uid"] for g in units}, "label set != ego frames"
assert all(x["confirmed"] for x in L.values()), "not every frame confirmed"
final = D / "labels_final_v1.json"
shutil.copyfile(src, final)
(D / "labels_lock_sha256.txt").write_text(f"{sha(final)}  labels_final_v1.json\n", encoding="utf-8")
assert sha(CLR).startswith("a6f17c53") and sha(MK).startswith("eecaadc6")

# anchoring check (no model involved)
pre = {r.split(",")[0]: r.split(",")[1:3] for r in (D / "claude_prelabels.csv").read_text(encoding="utf-8").splitlines()[1:]}
agree = {"blind": [0, 0], "shown": [0, 0]}
for uid, x in L.items():
    k = "blind" if x["blind"] else "shown"
    for i, s in enumerate(("left", "right")):
        agree[k][0] += x[s] == pre[uid][i]
        agree[k][1] += 1

clr = ort.InferenceSession(str(CLR), providers=["CPUExecutionProvider"])
mk = ort.InferenceSession(str(MK), providers=["CPUExecutionProvider"])
recs = []
for g in units:
    bgr = cv2.imdecode(np.fromfile(str(A73 / g["frame_file"]), np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    lanes = run_clrnet(clr, bgr)
    li, ri, y_vp, h = ego_geometry_indices(lanes, W, H)
    assert abs(y_vp - g["ego"]["y_vp"]) < 1e-6, g["uid"]                     # same lanes as the labelled renders
    gray, hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    f = 800.0 * W / 1280.0
    for side, idx in (("left", li), ("right", ri)):
        g_strip, yl, xo, *_ = B.strip(gray, hsv, np.asarray(lanes[idx]["pts"]), y_vp, h, f)
        x_max = float(xo[1]) if np.isfinite(xo[1]) else float("nan")
        c4, _ = F.decide_and_paint(g_strip, yl, "ok", x_max, C4_PARAMS)
        probs = mk.run(None, {"strips": C.normalise(g_strip, x_max)[None]})[0][0] if np.isfinite(x_max) else None
        pred = {m: (frame_decision(probs, c4, t).type if probs is not None else None) for m, t in TAUS.items()}
        recs.append({"uid": g["uid"], "side": side, "stratum": f"{g['source']} {g['lighting']}", "label": L[g["uid"]][side],
                     "gt": TYPE.get(L[g["uid"]][side]), "pred": pred})
(D / "predictions_v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def score(rs, m):
    rs = [r for r in rs if r["gt"]]
    cov = [r for r in rs if r["pred"][m] is not None]
    ok = sum(r["pred"][m] == r["gt"] for r in cov)
    return {"n": len(rs), "coverage": len(cov) / len(rs) if rs else None, "type_accuracy": ok / len(cov) if cov else None}


def boot(rs, m):
    fr = sorted({r["uid"] for r in rs if r["gt"]})
    by = {u: [r for r in rs if r["uid"] == u and r["gt"]] for u in fr}
    rng = np.random.default_rng(17)
    acc = []
    for _ in range(2000):
        s = [r for u in rng.choice(fr, len(fr)) for r in by[u]]
        a = score(s, m)["type_accuracy"]
        acc.append(a if a is not None else np.nan)
    return [float(np.nanpercentile(acc, 2.5)), float(np.nanpercentile(acc, 97.5))], float(np.nanmean(np.array(acc) >= 0.95))


res = {}
for m in TAUS:
    al = score(recs, m)
    ci, p = boot(recs, m)
    res[m] = {"tau": TAUS[m], "all": al, "ci95_type_accuracy": ci, "p_acc_ge_0.95": p,
              "strata": {s: score([r for r in recs if r["stratum"] == s], m) for s in sorted({r["stratum"] for r in recs})},
              "by_label": {t: score([r for r in recs if r["gt"] == t], m) for t in ("solid", "broken", "mixed")},
              "confusion": dict(Counter(f"{r['gt']} -> {r['pred'][m]}" for r in recs if r["gt"]))}
p = res["C16b"]["all"]
go = p["n"] >= 600 and p["type_accuracy"] >= 0.95 and p["coverage"] >= 0.90
dec = {"schema": "quan-lane-rv3-decision-v1", "item": "H3 v2: C16 marking type on fresh A73/VN frames, human-reviewed labels",
       "status": ("GO" if go else "NO-GO") + ("" if p["n"] >= 600 else " (under-powered: < 600 scored units)"),
       "primary": "C16b", "results": res,
       "label_counts": dict(Counter(r["label"] for r in recs)),
       "anchoring_check": {k: {"agree": v[0], "n": v[1], "rate": v[0] / v[1] if v[1] else None} for k, v in agree.items()},
       "lane_path_coverage": {"frames": len(geo), "with_ego_geometry": len(units)},
       "files": {"labels_final_v1.json": sha(final), "geometry_v1.jsonl": sha(D / "geometry_v1.jsonl"),
                 "h3v2_protocol_v1.json": sha(D / "h3v2_protocol_v1.json"), "stage2_score.py": sha(__file__)}}
out.write_text(json.dumps(dec, indent=1) + "\n", encoding="utf-8")
print(dec["status"], json.dumps({m: {**res[m]["all"], "ci": res[m]["ci95_type_accuracy"]} for m in res}), "anchoring", dec["anchoring_check"])
