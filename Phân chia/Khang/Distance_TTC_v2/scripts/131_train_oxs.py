"""v13: train OX-S (scale-matching Siamese TTC net, src/dtt/v13/oxs.py).

  /d/adas_work/.venv/Scripts/python.exe scripts/131_train_oxs.py --seed 17 [--smoke] [--workers 8]

Stage 1: synthetic zoom pairs from KITTI Object (same item list as OX-M: day D1 'train', not holdout, minus Object frames that are
near-duplicates of Tracking eval frames). Stage 2: real pairs = KITTI Tracking DEV sequences minus v10.holdout_sequences (k in
v13.gaps) + nuScenes TRAIN-split keyframe pairs (v12 GT run), plus a share of synthetic pairs.
Dev (checkpoint choice): KITTI holdout sequences 0005/0008 and nuScenes VAL keyframe pairs (nuScenes val was opened once in v12;
it is a dev set from now on), both with fixed detector-like box noise. Score = mean over the two sets of MiD_net / MiD_box-ratio.
Never read: KITTI Tracking eval sequences, Argoverse 2. Output: outputs/<utc>_oxs_s<seed>/{best.pt, run.json}."""

import argparse
import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, write_json  # noqa: E402
from dtt.v13 import oxs  # noqa: E402
from dtt.v13 import pairs as PR  # noqa: E402


def _t77():
    sp = importlib.util.spec_from_file_location(
        "t77", Path(__file__).resolve().parent / "77_train_ttcnet.py"
    )
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def nusc_root(gt_run):
    return Path(json.loads((gt_run / "summary.json").read_text())["root"])


def load_data(cfg, smoke=False):
    T77 = _t77()
    v13, n = cfg["v13"], cfg["v13"]["net"]
    c10 = copy.deepcopy(cfg)
    c10["v10"]["gaps"] = v13["gaps"]
    c10["v10"]["net"] = dict(cfg["v10"]["net"], min_box_px=n["min_box_px"])
    hold = cfg["v10"]["holdout_sequences"]
    tr_seqs = [s for s in cfg["v8"]["kf"]["dev_sequences"] if s not in hold]
    k_tr, k_ho = T77.real_pairs(c10, tr_seqs), T77.real_pairs(c10, hold)
    k_tr["src"], k_ho["src"] = "kitti", "kitti"
    gt = PROJECT_DIR / v13["nusc_gt_run"]
    obj, trk = pd.read_csv(gt / "objects.csv"), pd.read_csv(gt / "tracks.csv")
    root = nusc_root(gt)
    n_tr = PR.nusc_pairs(obj, trk, root, "train", n["min_box_px"])
    n_va = PR.nusc_pairs(obj, trk, root, "val", n["min_box_px"])
    items, n_excl = T77.stage1_items(cfg)
    if smoke:
        k_tr, k_ho = (
            k_tr.sample(min(400, len(k_tr)), random_state=0),
            k_ho.sample(min(200, len(k_ho)), random_state=0),
        )
        n_tr, n_va = (
            n_tr.sample(min(400, len(n_tr)), random_state=0),
            n_va.sample(min(200, len(n_va)), random_state=0),
        )
    return dict(
        k_tr=k_tr,
        k_ho=k_ho,
        n_tr=n_tr,
        n_va=n_va,
        items=items,
        n_excl=n_excl,
        tr_seqs=tr_seqs,
        hold=hold,
    )


class CachedLoader:
    """Batches of pre-cropped uint8 pairs -> float in [0, 1] (same tensors as RealPairsS without augmentation)."""

    def __init__(self, A, B, bs):
        self.A, self.B, self.bs = A, B, bs

    def __iter__(self):
        for s in range(0, len(self.A), self.bs):
            yield (
                self.A[s : s + self.bs].float() / 255.0,
                self.B[s : s + self.bs].float() / 255.0,
                None,
            )


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = []
    for a, b, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(model(a.to(dev), b.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arch", default="", help="OX-S size override proj,shift,n_bins (v13 latency gate <= 3 ms/pair), e.g. 64,0,31")
    a = ap.parse_args()
    cfg = load_config()
    n = cfg["v13"]["net"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = load_data(cfg, a.smoke)
    print(
        {
            k: len(v)
            for k, v in D.items()
            if hasattr(v, "__len__") and not isinstance(v, str)
        },
        flush=True,
    )
    dl = dict(
        num_workers=a.workers,
        pin_memory=dev == "cuda",
        persistent_workers=a.workers > 0,
    )
    dev_sets = {}
    for name, rows in (("kitti_holdout", D["k_ho"]), ("nusc_val", D["n_va"])):
        r = PR.noisy_boxes(rows, n["size_jitter"], cfg["v13"]["net"]["dev_noise_seed"])
        y = r.logtau.to_numpy()
        # fixed dev crops, built once (uint8 in RAM): no persistent workers for the dev sets
        A, B = [], []
        for a_, b_, _ in DataLoader(
            PR.RealPairsS(r, n), batch_size=256, shuffle=False, num_workers=a.workers
        ):
            A.append((a_ * 255).round().to(torch.uint8))
            B.append((b_ * 255).round().to(torch.uint8))
        dev_sets[name] = dict(
            loader=CachedLoader(torch.cat(A), torch.cat(B), n["batch"]),
            y=y,
            k=r.k.to_numpy(),
            mid_box=float(np.mean(np.abs(PR.box_ratio_logtau(r) - y)) * 1e4),
        )
    arch = dict(oxs.DEFAULT)
    if a.arch:
        pj, sh, nb_ = (int(x) for x in a.arch.split(","))
        arch.update(proj=pj, shift=sh, n_bins=nb_)
    model = oxs.OXS(n["backbone"], arch).to(dev)
    centres = model.centres

    def dev_eval():
        res = {}
        for name, s in dev_sets.items():
            o = predict(model, s["loader"], dev)
            mu = o[:, model.nb]
            res[name] = dict(
                mid=float(np.mean(np.abs(mu - s["y"])) * 1e4), mid_box=s["mid_box"]
            )
        res["score"] = float(np.mean([v["mid"] / v["mid_box"] for k, v in res.items()]))
        return res

    log, best = [], (math.inf, None, None)

    def run(loader, epochs, lr, stage):
        nonlocal best
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1
        )
        scaler = torch.amp.GradScaler(enabled=dev == "cuda")
        for ep in range(epochs):
            model.train()
            t0, tot, nb, skip = time.time(), 0.0, 0, 0
            for x, y_, t in loader:
                x, y_, t = (
                    x.to(dev, non_blocking=True),
                    y_.to(dev, non_blocking=True),
                    t.to(dev),
                )
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    out = model(x, y_)
                loss = oxs.loss_fn(out.float(), t, centres, model.p)
                if not torch.isfinite(loss):
                    skip += 1
                    continue
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot, nb = tot + float(loss.detach()), nb + 1
            v = dev_eval()
            log.append(
                dict(
                    stage=stage,
                    epoch=ep,
                    train_loss=tot / max(nb, 1),
                    skipped=skip,
                    dev=v,
                    sec=time.time() - t0,
                )
            )
            print(log[-1], flush=True)
            if v["score"] < best[0]:
                best = (
                    v["score"],
                    {
                        k: t_.detach().cpu().clone()
                        for k, t_ in model.state_dict().items()
                    },
                    dict(stage=stage, epoch=ep, dev=v),
                )

    syn1 = PR.SyntheticPairsS(
        D["items"],
        n,
        seed=a.seed,
        epoch_size=2048 if a.smoke else n["stage1_epoch_size"],
    )
    run(
        DataLoader(syn1, batch_size=n["batch"], shuffle=True, drop_last=True, **dl),
        1 if a.smoke else n["stage1_epochs"],
        n["lr"],
        1,
    )
    real = pd.concat([D["k_tr"], D["n_tr"]], ignore_index=True)
    n_syn = int(len(real) * n["synthetic_share"] / (1 - n["synthetic_share"]))
    mix = ConcatDataset(
        [
            PR.RealPairsS(real, n, train=True, seed=a.seed),
            PR.SyntheticPairsS(D["items"], n, seed=a.seed + 1, epoch_size=n_syn),
        ]
    )
    run(
        DataLoader(mix, batch_size=n["batch"], shuffle=True, drop_last=True, **dl),
        1 if a.smoke else n["stage2_epochs"],
        n["lr"] / 2,
        2,
    )
    model.load_state_dict(best[1])
    # sigma scale: Laplace MLE of |err| / predicted sd on the dev sets (pooled)
    errs, sds = [], []
    for s in dev_sets.values():
        o = predict(model, s["loader"], dev)
        errs.append(np.abs(o[:, model.nb] - s["y"]))
        sds.append(np.exp(o[:, model.nb + 1]))
    sigma_scale = float(np.mean(np.concatenate(errs) / np.concatenate(sds)))
    tag = f"oxs{('_' + a.arch.replace(',', '-')) if a.arch else ''}_s{a.seed}" + ("_smoke" if a.smoke else "")
    run_dir = out_dir(cfg, tag)
    torch.save(
        dict(
            state=model.state_dict(),
            backbone=n["backbone"],
            p=model.p,
            net=n,
            sigma_scale=sigma_scale,
        ),
        run_dir / "best.pt",
    )
    res = dict(
        seed=a.seed,
        best=best[2],
        sigma_scale=sigma_scale,
        smoke=a.smoke,
        n_pairs=dict(
            kitti_train=len(D["k_tr"]),
            nusc_train=len(D["n_tr"]),
            synthetic_stage2=n_syn,
            kitti_holdout=len(D["k_ho"]),
            nusc_val=len(D["n_va"]),
            stage1_objects=len(D["items"]),
        ),
        excluded_object_frames=D["n_excl"],
        train_sequences=D["tr_seqs"],
        holdout_sequences=D["hold"],
        log=log,
    )
    write_json(run_dir / "run.json", res, cfg, n_samples=int(len(real)), seed=a.seed)
    print(f"best {best[2]}; sigma_scale {sigma_scale:.3f}; wrote {run_dir}")


if __name__ == "__main__":
    main()
