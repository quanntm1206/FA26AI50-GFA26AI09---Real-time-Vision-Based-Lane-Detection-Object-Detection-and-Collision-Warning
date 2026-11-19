"""Checklist 1.4 ablation: C15 recipe with vs without class-balanced oversampling (BDD marking type).

C15 draws every epoch with p ~ 1/count(class) (inverse-frequency oversampling). C15U is the same recipe with
uniform sampling (natural class frequencies). Both are scored ONLY on the calibration split (BDD train images
1-1500); the locked test split (records 60,001-69,863) was opened once for H3 and is not touched here.

  python -m adas_baselines.lane.rv3.imbalance_ablation train --seed S [--device cuda]
  python -m adas_baselines.lane.rv3.imbalance_ablation compare      -> imbalance_ablation_v1.json
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn

from adas_baselines.lane.rv3 import c15 as B

OUT = B.OUT / "imbalance_ablation_v1"


def cmd_train(a):
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.set_num_threads(12)
    rng = np.random.default_rng(a.seed)
    data, gt = B.load_all()
    frames = []
    for d in data:
        for f in B.C.frames_of([d], gt):
            if f[0] == "bddcal" or (f[2] is not None and f[3] is not None and f[4] and f[4] not in B.c12.VAL and f[4] not in B.c12.CALIB):
                frames.append(f)
        d[1].clear()
    tr = [f for f in frames if f[0] != "bddcal"]
    X = torch.from_numpy(np.stack([f[2] for f in tr]))
    Y = torch.tensor([f[3] for f in tr])
    counts = np.bincount(Y.numpy(), minlength=len(B.C.CLASSES))
    print("C15U seed", a.seed, "train frames", len(tr), "classes", counts.tolist(), "device", dev, flush=True)
    c4 = json.loads((B.art("dl_marking_v5_20261003") / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    cal_data, _ = B.c14.bdd_part(B.DV / "dev1500_f800.npz", "bddcal")
    col, mult = B.C.c4_frames([cal_data], c4)
    cal = {"episodes": [e for e in gt["episodes"] if e["route"] == "bddcal"]}
    cal_frames = [f for f in frames if f[0] == "bddcal"]
    ok_frames = [f for f in cal_frames if f[2] is not None]
    model = B.C.Net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    out = OUT / "c15u_run1" / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=False)
    hist = []
    for ep in range(1, B.C.EPOCHS + 1):
        model.train()
        order = rng.choice(len(tr), size=len(tr), replace=True)          # uniform = natural class frequencies
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            opt.zero_grad()
            loss = lossf(model(B.C.augment(X[b], rng).to(dev)), Y[b].to(dev))
            loss.backward()
            opt.step()
        model.eval()
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / f"epoch{ep}.pt")
        cpu_model = B.C.Net(); cpu_model.load_state_dict(torch.load(out / f"epoch{ep}.pt", map_location="cpu", weights_only=True)); cpu_model.eval()
        probs = B.C.predict_probs(cpu_model, [f[2] for f in ok_frames])
        pk = {f"{f[0]}::{f[1]}": probs[n] for n, f in enumerate(ok_frames)}
        m = B.V.M4.score(B.C.vote(cal_frames, B.C.frame_decisions(cal_frames, pk, 0.5, col, mult)), cal)
        hist.append({"epoch": ep, "calib": m})
        print(f"C15U seed {a.seed} epoch {ep} bddcal cov {m['coverage']:.3f} mr {m['macro_recall_type']:.3f} acc {m['type_accuracy']:.3f}", flush=True)
    okh = [h for h in hist if h["calib"]["coverage"] >= 0.90]
    best = max(okh or hist, key=lambda h: (h["calib"]["macro_recall_type"], h["calib"]["coverage"]))
    mp = out / f"epoch{best['epoch']}.pt"
    (out / "fit.json").write_text(json.dumps({"variant": "C15U", "seed": a.seed, "epoch": best["epoch"], "model": B.win_path(mp),
                                              "model_sha256": B.sha(mp), "calib": best["calib"], "history": hist, "train_frames": len(tr),
                                              "class_counts": counts.tolist(), "sampling": "uniform", "script_sha256": B.sha(__file__)},
                                             indent=1) + "\n", encoding="utf-8")
    print("BEST C15U seed", a.seed, "epoch", best["epoch"], {k: round(v, 3) for k, v in best["calib"].items() if isinstance(v, float)}, flush=True)


def _ensemble(eng, cal, run_dir, tau, c4):
    fits = [json.loads((run_dir / f"seed{s}" / "fit.json").read_text(encoding="utf-8")) for s in (0, 1, 2)]
    def local(p: str) -> str:                       # fit.json stores Windows paths; WSL sees E: as /mnt/e
        return "/mnt/e/" + p[3:] if os.name != "nt" and p[:3].upper() == "E:/" else p
    prm = {"models": [{"model": local(f["model"]), "model_sha256": f["model_sha256"]} for f in fits], "tau": tau, "c4": c4, "f_min": 0.0}
    p, _ = eng.run(prm, True)
    return {"params": prm, "calibration": B.V.M4.score(p, cal), "per_seed": [f["calib"] for f in fits], "class_counts": fits[0]["class_counts"]}


def cmd_compare(a):
    o = OUT / "imbalance_ablation_v1.json"
    if o.exists():
        raise SystemExit("exists")
    sel = json.loads((B.OUT / "h3_selection_v1.json").read_text(encoding="utf-8"))
    tau, c4 = sel["params"]["tau"], sel["params"]["c4"]                    # C16 operating point, reused unchanged
    tag_cal, eps = B.c14.bdd_part(B.DV / "dev1500_f800.npz", "bddcal")
    eng = B.c12.EnsEngine([tag_cal])
    cal = {"episodes": eps}
    res = {"C16_oversampled": _ensemble(eng, cal, B.OUT / "c15_run1", tau, c4),
           "C16U_uniform": _ensemble(eng, cal, OUT / "c15u_run1", tau, c4)}
    out = {"schema": "quan-lane-imbalance-ablation-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
           "split": "calibration (BDD train images 1-1500); locked test not used", "classes": [list(c) for c in B.C.CLASSES],
           "results": res, "script_sha256": B.sha(__file__)}
    o.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for k, v in res.items():
        print(k, {m: (round(x, 4) if isinstance(x, float) else x) for m, x in v["calibration"].items()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    sub.add_parser("compare")
    a = ap.parse_args()
    {"train": cmd_train, "compare": cmd_compare}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
