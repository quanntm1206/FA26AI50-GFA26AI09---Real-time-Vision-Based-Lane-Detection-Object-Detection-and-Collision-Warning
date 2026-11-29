"""Lane RV3 H3 (dz_rv3_h3_bdd_20261003/h3_protocol_v1.json): C15 / C16 / C17 real-image marking candidates.

C15 = frozen C14 recipe (rv2.c14 + rv2.marking_cnn_v5) on BDD100K train records 1,501..60,000 + C13 CARLA training routes;
C16 = C15 models with the paint-fraction veto disabled; C17 = C15 + photometric rain/night augmentation.
Training may run on CUDA (identical maths, device only); selection runs the frozen ensemble engine (rv2.c12.EnsEngine).

  python -m adas_baselines.lane.rv3.c15 train --variant C15|C17 --seed S [--device cuda]
  python -m adas_baselines.lane.rv3.c15 select
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from adas_baselines.lane.rv2 import c12, c13, c14
from adas_baselines.lane.rv2.c10 import C, V
from adas_baselines.lane.rv2.paths import art

OUT = art("dz_rv3_h3_bdd_20261003")
DV = art("dv_bdd_marking_20261003")
PROTO = OUT / "h3_protocol_v1.json"


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def win_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "E:/" + s[len("/mnt/e/"):] if s.startswith("/mnt/e/") else s


def load_all():
    data, gt, meta = V.load_pairs(c13.PAIRS)
    cal_side = json.loads((DV / "dev1500_f800.npz.meta.json").read_text(encoding="utf-8"))
    cal_images = {m["image"] for m in cal_side["meta"]}
    t1, e1 = c14.bdd_part(DV / "train20000_f800.npz", "bddtr", drop_images=cal_images)
    t2, e2 = c14.bdd_part(OUT / "train_20001_60000_f800.npz", "bddtr2")
    ca, ec = c14.bdd_part(DV / "dev1500_f800.npz", "bddcal")
    return data + [t1, t2, ca], {"episodes": gt["episodes"] + e1 + e2 + ec}


def augment_rain_night(xb: torch.Tensor, gen: np.random.Generator) -> torch.Tensor:
    """C17 extra augmentation on the normalised channel (p = 0.5 each, per sample): noise, lateral blur, contrast."""
    xb = xb.clone()
    n = xb.shape[0]
    mask = xb[:, 1]
    for i in range(n):
        if gen.random() < 0.5:
            xb[i, 0] += 0.8 * torch.randn_like(xb[i, 0]) * mask[i]
        if gen.random() < 0.5:
            v = xb[i, 0]
            xb[i, 0] = (0.25 * torch.roll(v, 1, dims=1) + 0.5 * v + 0.25 * torch.roll(v, -1, dims=1)) * mask[i]
        if gen.random() < 0.5:
            xb[i, 0] *= float(gen.uniform(0.5, 1.0))
    return xb


def cmd_train(a):
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.set_num_threads(12)
    rng = np.random.default_rng(a.seed)
    data, gt = load_all()
    frames = []                                      # normalise source by source, keep only train + calibration frames (RAM)
    for d in data:
        for f in C.frames_of([d], gt):
            if f[0] == "bddcal" or (f[2] is not None and f[3] is not None and f[4] and f[4] not in c12.VAL and f[4] not in c12.CALIB):
                frames.append(f)
        d[1].clear()
    tr = [f for f in frames if f[0] != "bddcal"]
    X = torch.from_numpy(np.stack([f[2] for f in tr]))
    Y = torch.tensor([f[3] for f in tr])
    counts = np.bincount(Y.numpy(), minlength=len(C.CLASSES))
    w = 1.0 / np.maximum(counts[Y.numpy()], 1)
    n_bdd = sum(str(f[4]).startswith("bddtr") for f in tr)
    print(a.variant, "seed", a.seed, "train frames", len(tr), "BDD", n_bdd, "classes", counts.tolist(), "device", dev, flush=True)
    c4 = json.loads((art("dl_marking_v5_20261003") / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    cal_data, _ = c14.bdd_part(DV / "dev1500_f800.npz", "bddcal")
    col, mult = C.c4_frames([cal_data], c4)
    cal = {"episodes": [e for e in gt["episodes"] if e["route"] == "bddcal"]}
    cal_frames = [f for f in frames if f[0] == "bddcal"]
    ok_frames = [f for f in cal_frames if f[2] is not None]
    model = C.Net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    out = OUT / f"{a.variant.lower()}_run1" / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=False)
    hist = []
    for ep in range(1, C.EPOCHS + 1):
        model.train()
        order = rng.choice(len(tr), size=len(tr), replace=True, p=w / w.sum())
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            xb = C.augment(X[b], rng)
            if a.variant == "C17":
                xb = augment_rain_night(xb, rng)
            opt.zero_grad()
            loss = lossf(model(xb.to(dev)), Y[b].to(dev))
            loss.backward()
            opt.step()
        model.eval()
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / f"epoch{ep}.pt")
        cpu_model = C.Net(); cpu_model.load_state_dict(torch.load(out / f"epoch{ep}.pt", map_location="cpu", weights_only=True)); cpu_model.eval()
        probs = C.predict_probs(cpu_model, [f[2] for f in ok_frames])
        pk = {f"{f[0]}::{f[1]}": probs[n] for n, f in enumerate(ok_frames)}
        m = V.M4.score(C.vote(cal_frames, C.frame_decisions(cal_frames, pk, 0.5, col, mult)), cal)
        hist.append({"epoch": ep, "calib": m})
        print(f"{a.variant} seed {a.seed} epoch {ep} bddcal cov {m['coverage']:.3f} mr {m['macro_recall_type']:.3f} acc {m['type_accuracy']:.3f}", flush=True)
    okh = [h for h in hist if h["calib"]["coverage"] >= 0.90]
    best = max(okh or hist, key=lambda h: (h["calib"]["macro_recall_type"], h["calib"]["coverage"]))
    mp = out / f"epoch{best['epoch']}.pt"
    (out / "fit.json").write_text(json.dumps({"variant": a.variant, "seed": a.seed, "epoch": best["epoch"], "model": win_path(mp), "model_sha256": sha(mp),
                                              "calib": best["calib"], "history": hist, "train_frames": len(tr), "bdd_train_frames": n_bdd,
                                              "class_counts": counts.tolist(), "device": str(dev), "protocol_sha256": sha(PROTO),
                                              "script_sha256": sha(__file__)}, indent=1) + "\n", encoding="utf-8")
    print("BEST", a.variant, "seed", a.seed, "epoch", best["epoch"], {k: round(v, 3) for k, v in best["calib"].items() if isinstance(v, float)}, flush=True)


def _ensemble_candidates(eng, cal, variant, c4, fmins):
    fits = [json.loads((OUT / f"{variant.lower()}_run1" / f"seed{s}" / "fit.json").read_text(encoding="utf-8")) for s in (0, 1, 2)]
    models = [{"model": f["model"], "model_sha256": f["model_sha256"]} for f in fits]
    taus = []
    for tau in C.TAUS:
        p, _ = eng.run({"models": models, "tau": tau, "c4": c4, "f_min": 0.0}, veto=False)
        taus.append((tau, V.M4.score(p, cal)))
    okt = [t for t in taus if t[1]["coverage"] >= 0.90]
    tau = max(okt or taus, key=lambda t: (t[1]["macro_recall_type"] if okt else t[1]["coverage"], t[1]["coverage"]))[0]
    res = []
    for fm in fmins:
        prm = {"models": models, "tau": tau, "c4": c4, "f_min": fm}
        p, n = eng.run(prm, True)
        res.append({"params": prm, "calibration": V.M4.score(p, cal), "vetoed": n})
    return res, taus


def cmd_select(a):
    o = OUT / "h3_selection_v1.json"
    if o.exists():
        raise SystemExit("exists")
    tag_cal, eps = c14.bdd_part(DV / "dev1500_f800.npz", "bddcal")
    eng = c12.EnsEngine([tag_cal])
    cal = {"episodes": eps}
    c4 = json.loads((art("dl_marking_v5_20261003") / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    cands = {}
    for variant, fmins in (("C15", (0.2, 0.3, 0.4)), ("C17", (0.2, 0.3, 0.4))):
        res, taus = _ensemble_candidates(eng, cal, variant, c4, fmins)
        okf = [r for r in res if r["calibration"]["coverage"] >= 0.90]
        cands[variant] = max(okf or res, key=lambda r: (r["calibration"]["macro_recall_type"] if okf else r["calibration"]["coverage"], r["calibration"]["coverage"]))
        cands[variant]["tau_calibration"] = taus
        if variant == "C15":
            prm16 = dict(cands["C15"]["params"], f_min=0.0)
            p, n = eng.run(prm16, True)
            cands["C16"] = {"params": prm16, "calibration": V.M4.score(p, cal), "vetoed": n}
    for c, v in cands.items():
        print(c, "f_min", v["params"]["f_min"], "tau", v["params"]["tau"], {k: round(x, 3) for k, x in v["calibration"].items() if isinstance(x, float)})
    elig = [c for c in cands if cands[c]["calibration"]["coverage"] >= 0.90]
    pool = elig or list(cands)
    top = max(cands[c]["calibration"]["macro_recall_type"] for c in pool)
    tied = sorted([c for c in pool if top - cands[c]["calibration"]["macro_recall_type"] <= 0.01],
                  key=lambda c: (-(cands[c]["calibration"]["multiplicity_accuracy"] or 0), -cands[c]["calibration"]["coverage"]))
    sel = {"schema": "quan-lane-rv3-h3-selection-v1", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
           "selected": tied[0], "params": cands[tied[0]]["params"], "per_candidate": cands, "test_records_sampled_before": False,
           "protocol_sha256": sha(PROTO), "script_sha256": sha(__file__)}
    o.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
    print("SELECTED", tied[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", choices=["C15", "C17"], required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    sub.add_parser("select")
    a = ap.parse_args()
    {"train": cmd_train, "select": cmd_select}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
