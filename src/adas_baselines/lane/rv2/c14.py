"""C14 (bdd_c14_protocol_v1.json): C13 recipe + BDD100K train strips (f = 800). Calibration = BDD train images 1-1500.
  python c14.py train --seed S
  python c14.py select --out bdd_c14_selection_v1.json
  python c14.py carla_val            (C14 on the amend6 CARLA validation routes, report only)"""
# Vendored by scripts/lane/vendor_rv2.py from dv_bdd_marking_20261003/c14.py (sha256 90d005a74ac4c2e9f4e5d6bf97325fddc420002fea2d042fcf95d70d37024d6d).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("dv_bdd_marking_20261003")  # rv2 vendoring: original artifact location
NX = HERE.parent / "do_marking_v6_20261003"
# rv2 vendoring: sys.path hack removed (package-relative imports)
# rv2 vendoring: sys.path hack removed (package-relative imports)
from . import c12  # noqa: E402
from . import c13  # noqa: E402
from .c10 import C, V, sha  # noqa: E402

PROTO = json.loads((HERE / "bdd_c14_protocol_v1.json").read_text(encoding="utf-8"))
OUT = HERE / "c14_run1"
CAL_IMAGES = 1500


def bdd_part(npz, tag, drop_images=None):
    """-> (tag, data dict), episodes. drop_images: set of image names to exclude."""
    d = np.load(npz)
    side = json.loads(Path(str(npz) + ".meta.json").read_text(encoding="utf-8"))
    keep = [i for i, m in enumerate(side["meta"]) if not drop_images or m["image"] not in drop_images]
    dd = {k: d[k][keep] for k in ("keys", "gray", "yellow", "status", "xobs")}
    dd.update({k + "1": dd[k] for k in ("keys", "gray", "yellow", "status", "xobs")})
    eps = []
    for i in keep:
        k, gt, m = str(d["keys"][i]), side["gt"][i], side["meta"][i]
        eps.append({"episode_id": f"{tag}::{k.rsplit('#', 1)[0]}", "route": tag, "side": m["side"], "frames": [{"index": 0, "gt": gt}]})
    return (tag, dd), eps


def load_all():
    data, gt, meta = V.load_pairs(c13.PAIRS)
    cal_side = json.loads((HERE / "dev1500_f800.npz.meta.json").read_text(encoding="utf-8"))
    cal_images = {m["image"] for m in cal_side["meta"]}
    tr, tr_eps = bdd_part(HERE / "train20000_f800.npz", "bddtr", drop_images=cal_images)
    ca, ca_eps = bdd_part(HERE / "dev1500_f800.npz", "bddcal")
    data = data + [tr, ca]
    gt = {"episodes": gt["episodes"] + tr_eps + ca_eps}
    meta = meta + [{"tag": "bddtr", "samples_sha256": sha(HERE / "train20000_f800.npz")}, {"tag": "bddcal", "samples_sha256": sha(HERE / "dev1500_f800.npz")}]
    return data, gt, meta


def cmd_train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(12)
    rng = np.random.default_rng(a.seed)
    data, gt, meta = load_all()
    frames = C.frames_of(data, gt)
    tr = [f for f in frames if f[2] is not None and f[3] is not None and f[4] and f[4] not in c12.VAL and f[4] not in c12.CALIB and f[4] != "bddcal"]
    X = torch.from_numpy(np.stack([f[2] for f in tr]))
    Y = torch.tensor([f[3] for f in tr])
    counts = np.bincount(Y.numpy(), minlength=len(C.CLASSES))
    w = 1.0 / np.maximum(counts[Y.numpy()], 1)
    n_bdd = sum(f[4] == "bddtr" for f in tr)
    print("seed", a.seed, "train frames", len(tr), "of which BDD", n_bdd, "class counts", counts.tolist(), flush=True)
    c4 = json.loads((HERE.parent / "dl_marking_v5_20261003" / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    col, mult = C.c4_frames(data, c4)
    cal = {"episodes": [e for e in gt["episodes"] if e["route"] == "bddcal"]}
    cal_frames = [f for f in frames if f[4] == "bddcal" or f[0] == "bddcal"]
    ok_frames = [f for f in frames if f[2] is not None and f[0] == "bddcal"]
    model = C.Net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    out = OUT / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=False)
    hist = []
    for ep in range(1, C.EPOCHS + 1):
        model.train()
        order = rng.choice(len(tr), size=len(tr), replace=True, p=w / w.sum())
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            opt.zero_grad()
            loss = lossf(model(C.augment(X[b], rng)), Y[b])
            loss.backward()
            opt.step()
        torch.save(model.state_dict(), out / f"epoch{ep}.pt")
        probs = C.predict_probs(model, [f[2] for f in ok_frames])
        pk = {f"{f[0]}::{f[1]}": probs[n] for n, f in enumerate(ok_frames)}
        m = V.M4.score(C.vote(cal_frames, C.frame_decisions(cal_frames, pk, 0.5, col, mult)), cal)
        hist.append({"epoch": ep, "calib": m})
        print(f"seed {a.seed} epoch {ep} bddcal cov {m['coverage']:.3f} mr {m['macro_recall_type']:.3f} acc {m['type_accuracy']:.3f}", flush=True)
    ok = [h for h in hist if h["calib"]["coverage"] >= 0.90]
    best = max(ok or hist, key=lambda h: (h["calib"]["macro_recall_type"], h["calib"]["coverage"]))
    mp = out / f"epoch{best['epoch']}.pt"
    (out / "fit.json").write_text(json.dumps({"seed": a.seed, "epoch": best["epoch"], "model": str(mp.resolve()).replace("\\", "/"), "model_sha256": sha(mp),
                                              "calib": best["calib"], "history": hist, "train_frames": len(tr), "bdd_train_frames": n_bdd,
                                              "class_counts": counts.tolist(), "protocol_sha256": sha(HERE / "bdd_c14_protocol_v1.json"),
                                              "script_sha256": sha(__file__)}, indent=1) + "\n", encoding="utf-8")
    print("BEST seed", a.seed, "epoch", best["epoch"], {k: round(v, 3) for k, v in best["calib"].items() if isinstance(v, float)})


def cmd_select(a):
    o = HERE / a.out
    if o.exists():
        raise SystemExit("exists")
    tag_cal, eps = bdd_part(HERE / "dev1500_f800.npz", "bddcal")
    data = [tag_cal]
    cal = {"episodes": eps}
    eng = c12.EnsEngine(data)
    fits = [json.loads((OUT / f"seed{s}" / "fit.json").read_text(encoding="utf-8")) for s in (0, 1, 2)]
    c4 = json.loads((HERE.parent / "dl_marking_v5_20261003" / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    models = [{"model": f["model"], "model_sha256": f["model_sha256"]} for f in fits]
    taus = []
    for tau in C.TAUS:
        p, _ = eng.run({"models": models, "tau": tau, "c4": c4, "f_min": 0.0}, veto=False)
        taus.append((tau, V.M4.score(p, cal)))
    okt = [t for t in taus if t[1]["coverage"] >= 0.90]
    tau = max(okt or taus, key=lambda t: (t[1]["macro_recall_type"] if okt else t[1]["coverage"], t[1]["coverage"]))[0]
    fm_res = []
    for fm in (0.2, 0.3, 0.4):
        prm = {"models": models, "tau": tau, "c4": c4, "f_min": fm}
        p, n = eng.run(prm, True)
        fm_res.append((prm, V.M4.score(p, cal), n))
        print("f_min", fm, {k: round(x, 3) for k, x in fm_res[-1][1].items() if isinstance(x, float)}, flush=True)
    okf = [r for r in fm_res if r[1]["coverage"] >= 0.90]
    best = max(okf or fm_res, key=lambda r: (r[1]["macro_recall_type"] if okf else r[1]["coverage"], r[1]["coverage"]))
    sel = {"schema": "quan-bdd-c14-selection-v1", "status": "frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(), "selected": "C14",
           "params": best[0], "calibration": best[1], "tau_calibration": taus, "vetoed_calibration": best[2],
           "file_sha256": {p: sha(HERE / p) for p in ("bdd_c14_protocol_v1.json", "c14.py", "bdd_marking.py")}, "bdd_val_scored_before": False}
    o.write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
    print("tau", tau, "f_min", best[0]["f_min"], "calib", {k: round(x, 3) for k, x in best[1].items() if isinstance(x, float)})


def cmd_carla_val(a):
    data, gt, meta = V.load_pairs(c13.PAIRS)
    sel = json.loads((HERE / "bdd_c14_selection_v1.json").read_text(encoding="utf-8"))
    p, _ = c12.EnsEngine(data).run(sel["params"], True)
    va = {"episodes": [e for e in gt["episodes"] if e["route"] in c12.VAL]}
    m = V.M4.score(p, va)
    print("C14 on CARLA validation routes", {k: round(x, 3) for k, x in m.items() if isinstance(x, float)})
    (HERE / "c14_carla_val_v1.json").write_text(json.dumps({"carla_validation": m}, indent=1) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--seed", type=int, required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    sub.add_parser("carla_val")
    a = ap.parse_args()
    {"train": cmd_train, "select": cmd_select, "carla_val": cmd_carla_val}[a.cmd](a)


if __name__ == "__main__":
    main()
