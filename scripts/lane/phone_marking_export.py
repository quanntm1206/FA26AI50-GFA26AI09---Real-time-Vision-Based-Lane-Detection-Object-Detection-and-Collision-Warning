"""Export the frozen C16 marking classifier for the phone (LaneMarking app) + golden fixtures for the Kotlin port.

  python scripts/lane/phone_marking_export.py --out-dir DIR [--n-golden 40]

Writes:
  marking_c16_ensemble.onnx  input "strips" [N,2,101,51] (normalised strip + validity mask), output "probs" [N,5] =
                             mean of the 3 C15 seed models' softmax (the C16 selection: tau 0.5, C4 gate, no veto)
  export_report.json         sha256 of every input model / output, max |onnx - torch| on BDD dev strips
  golden_marking.json        BDD dev strips -> normalised channels, C4 multiplicity/colour, ensemble probs, final decision
  golden_geometry.json       synthetic image + polylines -> ego geometry and S1 strip (bdd_marking.strip), for the sampler port

CNN maths are the frozen modules (rv2.marking_cnn_v5.Net / normalise, rv3.fast_marking.decide_and_paint == C4 rule);
nothing is retrained or re-selected. The phone variant differs from the BDD evaluation only in where lane polylines come
from (UFLD on the phone instead of labelled polylines) - that difference is NOT covered by any metric here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from adas_baselines.lane.rv2 import bdd_marking as B
from adas_baselines.lane.rv2 import marking_cnn_v5 as C
from adas_baselines.lane.rv2.paths import art
from adas_baselines.lane.rv3 import fast_marking as F

SEL = art("dz_rv3_h3_bdd_20261003") / "h3_selection_v1.json"
DEV = art("dv_bdd_marking_20261003") / "dev1500_f800.npz"


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def local(p: str) -> Path:
    """Selection paths are Windows 'E:/...'; map to /mnt/e when running under WSL."""
    q = Path(p)
    if not q.exists() and p[1:3] == ":/":
        q = Path("/mnt/" + p[0].lower() + p[2:])
    return q


class Ensemble(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([torch.softmax(n(x), 1) for n in self.nets]).mean(0)


def decision(p, c4dec, tau):
    """frame_decisions() for one strip: C4 multiplicity gate, tau, colour from C4 (default white)."""
    if c4dec.get("multiplicity"):
        keep = np.array([c[1] == c4dec["multiplicity"] for c in C.CLASSES])
        p = np.where(keep, p, 0.0)
        p = p / max(p.sum(), 1e-9)
    j = int(np.argmax(p))
    if p[j] < tau:
        return {"type": None, "reason": "LOW_CONFIDENCE"}
    t, m = C.CLASSES[j]
    return {"type": t, "multiplicity": m, "color": c4dec.get("color") or "white"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-golden", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel = json.loads(SEL.read_text(encoding="utf-8"))
    if sel.get("status") != "frozen" or sel.get("selected") != "C16":
        raise SystemExit("expected frozen C16 selection")
    prm = sel["params"]
    nets = []
    for m in prm["models"]:
        p = local(m["model"])
        if sha(p) != m["model_sha256"]:
            raise SystemExit(f"model hash mismatch {p}")
        nets.append(C.load_model(p))
    ens = Ensemble(nets).eval()

    d = np.load(local(str(DEV)))
    ok = [i for i in range(len(d["keys"])) if str(d["status"][i]) == "ok"]
    xs = np.stack([C.normalise(d["gray"][i], float(d["xobs"][i][1])) for i in ok]).astype(np.float32)
    onnx_path = out / "marking_c16_ensemble.onnx"
    torch.onnx.export(ens, (torch.from_numpy(xs[:2]),), str(onnx_path), input_names=["strips"], output_names=["probs"],
                      dynamic_axes={"strips": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    p_onnx = sess.run(["probs"], {"strips": xs})[0]
    with torch.no_grad():
        p_torch = ens(torch.from_numpy(xs)).numpy()
    diff = float(np.abs(p_onnx - p_torch).max())
    # mean-of-softmax must equal what c12.EnsEngine computes (sum of per-model predict_probs / n)
    acc = sum(C.predict_probs(n, list(xs)) for n in nets) / len(nets)
    diff_engine = float(np.abs(p_torch - acc).max())

    rng = np.random.default_rng(17)
    pick = sorted(rng.choice(len(ok), size=min(a.n_golden, len(ok)), replace=False).tolist())
    gold = []
    for j in pick:
        i = ok[j]
        g, yl, xo = d["gray"][i], d["yellow"][i], float(d["xobs"][i][1])
        c4, frac = F.decide_and_paint(g, yl, "ok", xo, prm["c4"])
        gold.append({"key": str(d["keys"][i]), "gray": np.where(np.isnan(g), None, g).tolist(), "yellow": yl.astype(int).tolist(),
                     "x_max": xo, "normalised_sum": float(xs[j].sum()), "normalised_abs_sum": float(np.abs(xs[j]).sum()),
                     "normalised_row50": xs[j][0][50].tolist(), "c4": {k: c4.get(k) for k in ("type", "multiplicity", "color", "reason")},
                     "paint_fraction": frac, "probs": p_onnx[j].tolist(), "decision": decision(p_onnx[j], c4, prm["tau"])})
    (out / "golden_marking.json").write_text(json.dumps({"schema": "quan-phone-marking-golden-v1", "tau": prm["tau"], "c4": prm["c4"],
                                                         "classes": [list(c) for c in C.CLASSES], "samples": gold}) + "\n", encoding="utf-8")

    # geometry/strip golden on a deterministic synthetic 1280x720 image with two ego lines and paint dashes
    H, W = 720, 1280
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.stack([(xx * 7 + yy * 3) % 200 + 20, (xx * 5 + yy * 11) % 180 + 30, (xx * 13 + yy * 2) % 160 + 40], -1).astype(np.uint8)
    lanes = [{"pts": np.stack([np.linspace(560, 120, 30), np.linspace(380, 719, 30)], 1)},
             {"pts": np.stack([np.linspace(700, 1180, 30), np.linspace(380, 719, 30)], 1)},
             {"pts": np.stack([np.linspace(600, 640, 10), np.linspace(380, 450, 10)], 1)}]
    import cv2
    for ln in lanes[:2]:
        for k in range(0, 29, 2):
            p0, p1 = ln["pts"][k].astype(int), ln["pts"][k + 1].astype(int)
            cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (240, 240, 240), 6)
    geo = B.ego_geometry(lanes, W, H)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f = 800.0
    gs = {}
    for side in ("left", "right"):
        g, yl, xob, U, V, okm = B.strip(gray, hsv, geo[side]["pts"], geo["y_vp"], geo["h"], f)
        gs[side] = {"gray": np.where(np.isnan(g), None, g).tolist(), "yellow": yl.astype(int).tolist(), "xobs": list(xob)}
    np.save(out / "golden_geometry_image_bgr.npy", img)
    (out / "golden_geometry_gray.u8").write_bytes(gray.astype(np.uint8).tobytes())
    yl_img = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 10)).astype(np.uint8)
    (out / "golden_geometry_yellow.u8").write_bytes(yl_img.tobytes())
    # colour conversion golden: random BGR -> OpenCV gray, H (0..180), S (0..255)
    px = rng.integers(0, 256, (2000, 1, 3)).astype(np.uint8)
    cg, ch = cv2.cvtColor(px, cv2.COLOR_BGR2GRAY)[:, 0], cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[:, 0]
    (out / "golden_colour.json").write_text(json.dumps({"bgr": px[:, 0].tolist(), "gray": cg.tolist(), "h": ch[:, 0].tolist(), "s": ch[:, 1].tolist()}) + "\n", encoding="utf-8")
    (out / "golden_geometry.json").write_text(json.dumps({
        "schema": "quan-phone-geometry-golden-v1", "width": W, "height": H, "f": f,
        "image_formula": "B=(x*7+y*3)%200+20, G=(x*5+y*11)%180+30, R=(x*13+y*2)%160+40, then cv2.line dashes (240,240,240) width 6",
        "lanes": [ln["pts"].tolist() for ln in lanes], "y_vp": geo["y_vp"], "h": geo["h"],
        "left_index": next(i for i, ln in enumerate(lanes) if ln is geo["left"]), "right_index": next(i for i, ln in enumerate(lanes) if ln is geo["right"]),
        "strips": gs}) + "\n", encoding="utf-8")

    rep = {"schema": "quan-phone-marking-export-v1", "selection": str(SEL), "selection_sha256": sha(local(str(SEL))), "selected": sel["selected"],
           "models": prm["models"], "onnx_sha256": sha(onnx_path), "onnx_bytes": onnx_path.stat().st_size, "dev_strips": len(ok),
           "max_abs_onnx_minus_torch": diff, "max_abs_torch_minus_engine_mean": diff_engine, "golden_samples": len(gold),
           "golden_decisions": {str(k): v for k, v in __import__("collections").Counter(str(g["decision"].get("type")) + "/" + str(g["decision"].get("multiplicity")) for g in gold).items()},
           "script_sha256": sha(__file__)}
    (out / "export_report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("onnx_bytes", "dev_strips", "max_abs_onnx_minus_torch", "max_abs_torch_minus_engine_mean", "golden_decisions")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
