"""Post-hoc paired comparison C14 vs C16 / C16b on the locked A73 H3 v2 set (649 human-labelled boundaries).

C14 = frozen bdd_c14_selection_v1.json: 3-seed CNN ensemble (mean softmax), tau 0.5, C4 multiplicity gate, plus the
low-paint solid veto (CNN says solid and C4 paint fraction < f_min=0.2 -> C4 rule decision, or UNKNOWN if the rule has none).
Step 1 (validation, BDD *val* split, never the locked BDD test): the per-strip implementation used here must reproduce
the original engine (rv2.c12.EnsEngine.run) on every val record and its stored metric (val_f800_C14_metrics.json);
otherwise abort. Step 2: same CLRNet ONNX, frames, strips and C4 rule as fg_rv3_h3v2_a73_20261015/stage2_score.py; C16 /
C16b predictions are read from that run's predictions_v1.jsonl (never rewritten). Writes c14_h3v2_posthoc_v1.json here.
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
from adas_baselines.lane.rv2 import c12, c14  # noqa: E402
from adas_baselines.lane.rv2 import marking_cnn_v5 as C  # noqa: E402
from adas_baselines.lane.rv2.c10 import V  # noqa: E402
from adas_baselines.lane.rv3 import fast_marking as F  # noqa: E402

D = Path(__file__).resolve().parent
NX = Path("E:/FA26AI71_Quan/artifacts/lane/intrusion_next")
DV = NX / "dv_bdd_marking_20261003"
H3 = NX / "fg_rv3_h3v2_a73_20261015"
A73 = Path("E:/FA26AI71_Quan/artifacts/lane/a73_drive_20261004")
CLR = NX / "ee_phone_screen_test_20261003/clrnet-r18.onnx"
SEL = json.loads((DV / "bdd_c14_selection_v1.json").read_text(encoding="utf-8"))["params"]
TYPE = {"solid_single": "solid", "solid_double": "solid", "broken_single": "broken", "broken_double": "broken", "mixed": "mixed"}
assert SEL["c4"] == {k: C4_PARAMS[k] for k in SEL["c4"]}, "C14 c4 params differ from the app C4_PARAMS"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


MODELS = []
for m in SEL["models"]:
    assert sha(m["model"]) == m["model_sha256"], m["model"]
    MODELS.append(C.load_model(m["model"]))


def c14_decide(g, yl, st, x_max, require_finite):
    """One strip -> type ('solid'/'broken'/'mixed') or None, exactly as EnsEngine.run(prm, veto=True) before voting.
    require_finite: the A73 H3 v2 path (stage2_score.py) runs the CNN only when x_max is finite; the BDD engine does not."""
    if st != "ok" or (require_finite and not np.isfinite(x_max)):
        return None
    with torch.no_grad():
        x = torch.from_numpy(C.normalise(g, x_max)[None])
        probs = np.mean([torch.softmax(m(x), 1).numpy()[0] for m in MODELS], 0)
    rule, paint = F.decide_and_paint(g, yl, st, x_max, SEL["c4"])
    t = frame_decision(probs, rule, SEL["tau"]).type
    if t == "solid" and paint is not None and paint < SEL["f_min"]:
        t = rule.get("type") or None
    return t


# ---- step 1: validation on BDD val (not the locked test) ----
part, eps = c14.bdd_part(DV / "val_f800.npz", "bddval")
ref, _ = c12.EnsEngine([part]).run(SEL, True)
tag, d = part
mine = {f"{tag}::{k}": c14_decide(g, yl, str(s), float(xo[1]), False)
        for k, g, yl, s, xo in zip(d["keys1"], d["gray1"], d["yellow1"], d["status1"], d["xobs1"])}
mism = sum((ref[k]["type"] or None) != mine[k] for k in mine)
m_ref = V.M4.score(ref, {"episodes": eps})
m_mine = V.M4.score({k: {"type": v, "multiplicity": ref[k].get("multiplicity"), "color": ref[k].get("color"), "reason": None if v else "X"}
                     for k, v in mine.items()}, {"episodes": eps})
stored = json.loads((DV / "val_f800_C14_metrics.json").read_text(encoding="utf-8"))["strata"]["all"]
val = {"n_records": len(mine), "type_mismatches_vs_engine": mism, "engine_type_accuracy": m_ref["type_accuracy"],
       "engine_coverage": m_ref["coverage"], "this_type_accuracy": m_mine["type_accuracy"], "this_coverage": m_mine["coverage"],
       "stored_type_accuracy": stored["type_accuracy"], "stored_coverage": stored["coverage"]}
print("validation", val, flush=True)
if mism or abs(m_ref["type_accuracy"] - stored["type_accuracy"]) > 1e-9:
    raise SystemExit("validation failed: per-strip C14 does not reproduce the engine / stored BDD val metric")

# ---- step 2: A73 H3 v2 ----
L = {x["uid"]: x for x in json.loads((H3 / "labels_final_v1.json").read_text(encoding="utf-8"))["labels"]}
assert sha(H3 / "labels_final_v1.json") == (H3 / "labels_lock_sha256.txt").read_text().split()[0]
stored_pred = {(r["uid"], r["side"]): r for r in map(json.loads, (H3 / "predictions_v1.jsonl").read_text(encoding="utf-8").splitlines())}
geo = [json.loads(l) for l in (H3 / "geometry_v1.jsonl").read_text(encoding="utf-8").splitlines()]
clr = ort.InferenceSession(str(CLR), providers=["CPUExecutionProvider"])
recs = []
for g in (g for g in geo if g["ego"]):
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
        sp = stored_pred[(g["uid"], side)]["pred"]
        recs.append({"uid": g["uid"], "side": side, "stratum": f"{g['source']} {g['lighting']}", "gt": TYPE.get(L[g["uid"]][side]),
                     "pred": {"C14": c14_decide(g_strip, yl, "ok", x_max, True), "C16": sp["C16"], "C16b": sp["C16b"]}})


def score(rs, m):
    rs = [r for r in rs if r["gt"]]
    cov = [r for r in rs if r["pred"][m] is not None]
    ok = sum(r["pred"][m] == r["gt"] for r in cov)
    return {"n": len(rs), "covered": len(cov), "coverage": len(cov) / len(rs), "type_accuracy": ok / len(cov) if cov else None,
            "acc_unknown_wrong": ok / len(rs), "solid_recall_unknown_wrong": (sum(r["pred"][m] == "solid" for r in rs if r["gt"] == "solid")
                                                                            / max(1, sum(r["gt"] == "solid" for r in rs)))}


def mcnemar(rs, a, b):
    rs = [r for r in rs if r["gt"]]
    n01 = sum(r["pred"][a] == r["gt"] and r["pred"][b] != r["gt"] for r in rs)
    n10 = sum(r["pred"][a] != r["gt"] and r["pred"][b] == r["gt"] for r in rs)
    n = n01 + n10
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {f"only_{a}_correct": n01, f"only_{b}_correct": n10, "p_exact": p}


def boot_diff(rs, a, b):
    """Frame-cluster bootstrap CI of acc_unknown_wrong(a) - acc_unknown_wrong(b)."""
    fr = sorted({r["uid"] for r in rs if r["gt"]})
    by = {u: [r for r in rs if r["uid"] == u and r["gt"]] for u in fr}
    rng = np.random.default_rng(17)
    ds = []
    for _ in range(2000):
        s = [r for u in rng.choice(fr, len(fr)) for r in by[u]]
        ds.append(score(s, a)["acc_unknown_wrong"] - score(s, b)["acc_unknown_wrong"])
    return [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]


out = {"schema": "quan-lane-h3v2-c14-posthoc-v1",
       "note": "post-hoc paired comparison on the locked A73 H3 v2 labels; BDD test not reopened; not a gate decision",
       "validation_bdd_val": val,
       "results": {m: {"all": score(recs, m), "strata": {s: score([r for r in recs if r["stratum"] == s], m) for s in sorted({r["stratum"] for r in recs})},
                       "confusion": dict(Counter(f"{r['gt']} -> {r['pred'][m]}" for r in recs if r["gt"]))} for m in ("C14", "C16", "C16b")},
       "paired": {"C16_vs_C14": mcnemar(recs, "C16", "C14"), "C16b_vs_C14": mcnemar(recs, "C16b", "C14"),
                  "ci95_diff_acc_unknown_wrong_C16_minus_C14": boot_diff(recs, "C16", "C14")},
       "c14_params": SEL, "files": {"labels_final_v1.json": sha(H3 / "labels_final_v1.json"), "script": sha(__file__)}}
(D / "c14_h3v2_posthoc_v1.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(json.dumps({m: v["all"] for m, v in out["results"].items()}, indent=1))
print(json.dumps(out["paired"], indent=1))
