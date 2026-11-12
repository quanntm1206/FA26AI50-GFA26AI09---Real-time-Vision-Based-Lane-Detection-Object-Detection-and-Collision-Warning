# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/marking_cnn_v5.py
"""C6 (marking_v5_protocol_v1_amend2.json): small CNN marking-type classifier on the S1 wide strip. Camera-only, per frame;
the causal 5-frame vote and the colour rule come from marking_v5 (C4). Development data only for fitting.

  train --pairs TAG=S0.npz=S1.npz=GT.json ... --out-dir DIR      (train routes minus calibration routes; epoch/tau on calibration)
"""
# Vendored by scripts/lane/vendor_rv2.py from dl_marking_v5_20261003/marking_cnn_v5.py (sha256 eb0635d0c1c247a3e0fed5f6f096135bd5d1fc1bca7d826457bc5d10506003b0).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import marking_v5 as V

from .paths import art  # noqa: E402  (rv2 vendoring)
HERE = art("dl_marking_v5_20261003")  # rv2 vendoring: original artifact location
AMEND2 = json.loads((HERE / "marking_v5_protocol_v1_amend2.json").read_text(encoding="utf-8"))
CALIB = set(AMEND2["c6_fitting"]["calibration_routes"])
CLASSES = [("solid", "single"), ("solid", "double"), ("broken", "single"), ("broken", "double"), ("mixed", "double")]
CIDX = {c: i for i, c in enumerate(CLASSES)}
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9]
EPOCHS = 12


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def normalise(g, x_max):
    """g: (101, W) gray with NaN -> (2, 101, W) float32: robust per-row normalised intensity + validity mask."""
    g = np.array(g, np.float32, copy=True)
    if np.isfinite(x_max):
        g[V.XS > x_max] = np.nan
    else:
        g[:] = np.nan
    valid = ~np.isnan(g)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(g, axis=1, keepdims=True)
            mad = np.nanmedian(np.abs(g - med), axis=1, keepdims=True)
    scale = np.maximum(1.4826 * np.nan_to_num(mad, nan=1.0), 2.0)
    z = np.clip((g - np.nan_to_num(med)) / scale, -5, 10)
    z[~valid] = 0.0
    return np.stack([z, valid.astype(np.float32)]).astype(np.float32)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(2, 16), blk(16, 32), blk(32, 64), nn.AdaptiveAvgPool2d((12, 1)))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(64 * 12, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CLASSES)))

    def forward(self, x):
        return self.h(self.f(x))


def frames_of(data, gt):
    """-> list of (tag, key, x(2,101,W) or None, label idx or None, route) in file order."""
    G = {}
    for e in gt["episodes"]:
        for f in e["frames"]:
            G[f"{e['episode_id']}#{f['index']}"] = (f.get("gt"), e["route"])
    out = []
    for tag, d in data:
        for key, g, st, xo in zip(d["keys1"], d["gray1"], d["status1"], d["xobs1"]):
            q = G.get(f"{tag}::{key}", (None, None))
            lab = None
            if q[0] and q[0].get("type"):
                lab = CIDX.get((q[0]["type"], q[0]["multiplicity"]))
            x = normalise(g, float(xo[1])) if str(st) == "ok" else None
            out.append((tag, str(key), x, lab, q[1]))
    return out


def augment(xb, rng):
    xb = xb.clone()
    n = xb.shape[0]
    shifts = rng.integers(-3, 4, n)
    for i in range(n):
        if shifts[i]:
            xb[i] = torch.roll(xb[i], int(shifts[i]), dims=2)
        if rng.random() < 0.5:
            xb[i] = torch.flip(xb[i], dims=[2])
    xb[:, 0] += 0.3 * torch.randn_like(xb[:, 0]) * xb[:, 1]
    drop = torch.from_numpy(rng.random((n, 1, xb.shape[2], 1)) < 0.10)
    xb[:, :1] = xb[:, :1].masked_fill(drop, 0.0)
    xb[:, 1:] = xb[:, 1:].masked_fill(drop, 0.0)
    return xb


def predict_probs(model, xs, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(xs), bs):
            out.append(torch.softmax(model(torch.from_numpy(np.stack(xs[i:i + bs]))), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))


def frame_decisions(frames, probs_by_key, tau, colour_by_key, mult_by_key=None):
    """mult_by_key (amend3, C7): the C4 rule's per-frame multiplicity; when present the CNN chooses only among the classes
    with that multiplicity (probabilities renormalised); frames where C4 has no decision use all classes."""
    fd = {}
    for tag, key, x, lab, route in frames:
        k = f"{tag}::{key}"
        if x is None:
            fd[k] = {"type": None, "reason": "IDENTITY_LOST"}
            continue
        p = probs_by_key[k]
        if mult_by_key is not None and mult_by_key.get(k):
            keep = np.array([c[1] == mult_by_key[k] for c in CLASSES])
            p = np.where(keep, p, 0.0)
            p = p / max(p.sum(), 1e-9)
        j = int(np.argmax(p))
        if p[j] < tau:
            fd[k] = {"type": None, "reason": "LOW_CONFIDENCE"}
            continue
        t, m = CLASSES[j]
        fd[k] = {"type": t, "multiplicity": m, "color": colour_by_key.get(k, "white"), "reason": None}
    return fd


def vote(frames, fd):
    """Same causal 5-frame majority vote as marking_v5.run_all."""
    from collections import Counter, deque
    hist, out = {}, {}
    for tag, key, *_ in frames:
        k = f"{tag}::{key}"
        ep = k.rsplit("#", 1)[0]
        h = hist.setdefault(ep, deque(maxlen=5))
        h.append(fd[k])
        votes = Counter(x["type"] for x in h if x["type"])
        if not votes:
            out[k] = {"type": None, "reason": fd[k]["reason"]}
            continue
        top = votes.most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            out[k] = {"type": None, "reason": "TYPE_CONFLICT"}
        else:
            last = next(x for x in reversed(h) if x["type"] == top[0][0])
            out[k] = {"type": top[0][0], "multiplicity": last["multiplicity"], "color": last["color"], "reason": None}
    return out


def c4_frames(data, prm_c4):
    """C4 rule per frame -> (colour, multiplicity) dicts (colour = yellow fraction of the main stripe)."""
    col, mult = {}, {}
    for tag, d in data:
        for key, g, yl, st, xo in zip(d["keys1"], d["gray1"], d["yellow1"], d["status1"], d["xobs1"]):
            r = V.frame_decision_c2(g, yl, str(st), float(xo[1]), prm_c4, track=True)
            if r.get("color"):
                col[f"{tag}::{key}"] = r["color"]
            if r.get("multiplicity"):
                mult[f"{tag}::{key}"] = r["multiplicity"]
    return col, mult


def colours(data, prm_c4):
    return c4_frames(data, prm_c4)[0]


def load_model(path):
    m = Net()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval()
    return m


def run_c6(data, prm):
    """Voted predictions for marking_v5.run_all(cand='C6'). prm: model, model_sha256, tau, c4 (colour params)."""
    if sha(prm["model"]) != prm["model_sha256"]:
        raise ValueError("C6 model hash mismatch")
    frames = frames_of(data, {"episodes": []})
    model = load_model(prm["model"])
    idx = [i for i, f in enumerate(frames) if f[2] is not None]
    probs = predict_probs(model, [frames[i][2] for i in idx])
    pk = {f"{frames[i][0]}::{frames[i][1]}": probs[n] for n, i in enumerate(idx)}
    col, mult = c4_frames(data, prm["c4"])
    fd = frame_decisions(frames, pk, prm["tau"], col, mult if prm.get("gate_multiplicity") else None)
    return vote(frames, fd)


def cmd_train(a):
    torch.manual_seed(0)
    torch.set_num_threads(12)
    rng = np.random.default_rng(0)
    data, gt, meta = V.load_pairs(a.pairs)
    if any(m["gt_map"] and m["gt_map"].startswith(V.UNSEEN_MAPS) for m in meta):
        raise SystemExit("unseen candidate maps are never used for fit")
    frames = frames_of(data, gt)
    tr = [f for f in frames if f[2] is not None and f[3] is not None and f[4] and f[4] not in V.VAL_ROUTES and f[4] not in CALIB]
    X = torch.from_numpy(np.stack([f[2] for f in tr]))
    Y = torch.tensor([f[3] for f in tr])
    counts = np.bincount(Y.numpy(), minlength=len(CLASSES))
    w = 1.0 / np.maximum(counts[Y.numpy()], 1)
    print("train frames", len(tr), "class counts", counts.tolist(), flush=True)
    sel_c4 = json.loads((HERE / "marking_v5_selection_v2.json").read_text(encoding="utf-8"))["params"]
    col = colours(data, sel_c4)
    cal_eps = {"episodes": [e for e in gt["episodes"] if e["route"] in CALIB]}
    ok_frames = [f for f in frames if f[2] is not None]
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    hist = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = rng.choice(len(tr), size=len(tr), replace=True, p=w / w.sum())
        tot = 0.0
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            xb = augment(X[b], rng)
            opt.zero_grad()
            loss = lossf(model(xb), Y[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        torch.save(model.state_dict(), out / f"c6_epoch{ep}.pt")
        probs = predict_probs(model, [f[2] for f in ok_frames])
        pk = {f"{f[0]}::{f[1]}": probs[n] for n, f in enumerate(ok_frames)}
        for tau in TAUS:
            pred = vote(frames, frame_decisions(frames, pk, tau, col))
            m = V.M4.score(pred, cal_eps)
            hist.append({"epoch": ep, "tau": tau, "calib": m})
        best_ep = max((h for h in hist if h["epoch"] == ep), key=lambda h: (h["calib"]["coverage"] >= 0.9, h["calib"]["macro_recall_type"]))
        print(f"epoch {ep} loss {tot / len(order):.4f} calib best tau {best_ep['tau']} cov {best_ep['calib']['coverage']:.3f} "
              f"mr {best_ep['calib']['macro_recall_type']:.3f} acc {best_ep['calib']['type_accuracy']:.3f}", flush=True)
    ok = [h for h in hist if h["calib"]["coverage"] >= 0.90]
    best = max(ok, key=lambda h: (h["calib"]["macro_recall_type"], h["calib"]["coverage"])) if ok else max(hist, key=lambda h: h["calib"]["coverage"])
    mp = out / f"c6_epoch{best['epoch']}.pt"
    rec = {"schema": "quan-marking-v5-c6-fit-v1", "epoch": best["epoch"], "tau": best["tau"], "calib": best["calib"],
           "calib_coverage_gate_met": bool(ok), "model": str(mp), "model_sha256": sha(mp), "c4": sel_c4,
           "amend2_sha256": sha(HERE / "marking_v5_protocol_v1_amend2.json"), "script_sha256": sha(Path(__file__)),
           "inputs": meta, "train_frames": len(tr), "class_counts": counts.tolist(), "history": hist}
    (out / "c6_fit_v1.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print("BEST epoch", best["epoch"], "tau", best["tau"], {k: v for k, v in best["calib"].items() if isinstance(v, float)})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--pairs", nargs="+", required=True)
    t.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    {"train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
