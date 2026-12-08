"""v10 step 3: train OX-M (Siamese crop net -> log motion-in-depth) in two stages.

  /d/adas_work/.venv/Scripts/python.exe scripts/77_train_ttcnet.py --backbone mobilenetv4_conv_small.e2400_r224_in1k --seed 17
  options: --no-stage1 (ablation: real pairs only)  --smoke (tiny run)

Stage 1: synthetic zoom pairs from KITTI Object day D1 (split 'train', not holdout), minus every Object frame that is a
near-duplicate of a Tracking EVAL frame (76_sf15_overlap). Stage 2: real pairs (k = 1, 2) of the Tracking DEV sequences
except v10.holdout_sequences, GT log tau from a local quadratic fit of the nearest-face distance. Holdout sequences pick the
checkpoint (lowest MiD on detector-like noisy GT boxes) and the sigma scale. Eval sequences are never read here.
Output: outputs/<utc>_ttcnet_<backbone>_s<seed>/{best.pt, run.json}."""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio
from dtt.config import latest_run, load_config, out_dir, path_of, write_json
from dtt.kitti_io import apply_filter, load_all_objects
from dtt.ttcnet.data import RealPairs, SyntheticPairs, tracking_pairs
from dtt.ttcnet.model import ScaleNet, laplace_nll


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def stage1_items(cfg):
    ov = json.loads((latest_run(cfg, "sf15_overlap") / "overlap.json").read_text())
    excl = set(ov["object_frames_matching_tracking_eval"])
    frames = json.loads((latest_run(cfg, "split") / "split.json").read_text())["frames"]
    df = apply_filter(load_all_objects(cfg), cfg)
    keep = df.frame.map(
        lambda f: (
            frames[f]["day"] == "D1"
            and frames[f]["split"] == "train"
            and not frames[f]["holdout"]
            and f not in excl
        )
    )
    df = df[keep & (df.box_h >= cfg["v10"]["net"]["min_box_px"])]
    base = path_of(cfg, "kitti_object") / "image_2"
    return [
        (str(base / f"{r.frame}.png"), (r.x1, r.y1, r.x2, r.y2))
        for r in df.itertuples()
    ], len(excl)


def real_pairs(cfg, seqs):
    tcfg = cfg
    n = cfg["v10"]["net"]
    parts = []
    for s in seqs:
        lab = tio.read_labels(tcfg, s)
        p = tracking_pairs(
            lab,
            lambda f, s=s: tio.image_path(tcfg, s, f),
            cfg["v10"]["gaps"],
            n["gt_fit_half"],
            n["min_box_px"],
            cfg["filter"]["classes"],
        )
        p["seq"] = s
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def noisy_eval_rows(rows, ncfg, seed):
    """Fixed detector-like noise on the GT boxes of the holdout (same for every checkpoint and for box-ratio)."""
    r = rows.copy()
    rng = np.random.default_rng(seed)
    for p in ("e", "l"):
        w, h = r[f"{p}x2"] - r[f"{p}x1"], r[f"{p}y2"] - r[f"{p}y1"]
        for c, s in (("x1", w), ("y1", h), ("x2", w), ("y2", h)):
            r[f"{p}{c}"] = (
                r[f"{p}{c}"] + rng.normal(0, ncfg["size_jitter"] / 2, len(r)) * s
            )
    return r


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = []
    for a, b, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(model(a.to(dev), b.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def run_epochs(model, loader, epochs, lr, dev, val_fn, log):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1
    )
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    best = (math.inf, None, -1)
    for ep in range(epochs):
        model.train()
        t0, tot, skipped = time.time(), 0.0, 0
        for a, b, y in loader:
            a, b, y = (
                a.to(dev, non_blocking=True),
                b.to(dev, non_blocking=True),
                y.to(dev),
            )
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out = model(a, b)
            loss = laplace_nll(out.float(), y)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
        v = val_fn()
        log.append(
            dict(epoch=ep, train_nll=tot / max(len(loader) - skipped, 1), skipped_batches=skipped, val_mid=v, sec=time.time() - t0)
        )
        print(log[-1], flush=True)
        if v < best[0]:
            best = (
                v,
                {k: t.detach().cpu().clone() for k, t in model.state_dict().items()},
                ep,
            )
    model.load_state_dict(best[1])
    return best[0], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--no-stage1", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    v10, n = cfg["v10"], cfg["v10"]["net"]
    seed_all(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hold = v10["holdout_sequences"]
    tr_seqs = [s for s in cfg["v8"]["kf"]["dev_sequences"] if s not in hold]
    rows_tr, rows_ho = real_pairs(cfg, tr_seqs), real_pairs(cfg, hold)
    if args.smoke:
        rows_tr, rows_ho = (
            rows_tr.sample(min(512, len(rows_tr)), random_state=0),
            rows_ho.sample(min(256, len(rows_ho)), random_state=0),
        )
    ho_eval = noisy_eval_rows(rows_ho, n, seed=1234)
    y_ho = ho_eval.logtau.to_numpy()
    box_ratio = np.log((ho_eval.ey2 - ho_eval.ey1).to_numpy()) - np.log(
        (ho_eval.ly2 - ho_eval.ly1).to_numpy()
    )  # Z_l/Z_e = h_e/h_l
    mid_box = float(np.mean(np.abs(box_ratio - y_ho)) * 1e4)
    dl = dict(
        num_workers=args.workers,
        pin_memory=dev == "cuda",
        persistent_workers=args.workers > 0,
    )
    ho_loader = DataLoader(
        RealPairs(ho_eval, n), batch_size=n["batch"], shuffle=False, **dl
    )

    def val_fn():
        mu = predict(model, ho_loader, dev)[:, 0]
        return float(np.mean(np.abs(mu - y_ho)) * 1e4)

    model = ScaleNet(
        n["backbones"][0] if args.backbone == "default" else args.backbone
    ).to(dev)
    log, info = [], {}
    if not args.no_stage1:
        items, n_excl = stage1_items(cfg)
        ep_size = 2048 if args.smoke else 40000
        ld = DataLoader(
            SyntheticPairs(items, n, seed=args.seed, epoch_size=ep_size),
            batch_size=n["batch"],
            shuffle=True,
            drop_last=True,
            **dl,
        )
        v1, e1 = run_epochs(
            model,
            ld,
            1 if args.smoke else n["stage1_epochs"],
            n["lr"],
            dev,
            val_fn,
            log,
        )
        info["stage1"] = dict(
            n_objects=len(items),
            excluded_object_frames=n_excl,
            epoch_size=ep_size,
            best_val_mid=v1,
            best_epoch=e1,
        )
    ld = DataLoader(
        RealPairs(rows_tr, n, train=True, seed=args.seed),
        batch_size=n["batch"],
        shuffle=True,
        drop_last=True,
        **dl,
    )
    v2, e2 = run_epochs(
        model,
        ld,
        1 if args.smoke else n["stage2_epochs"],
        n["lr"] / 2,
        dev,
        val_fn,
        log,
    )
    out = predict(model, ho_loader, dev)
    sd = np.exp(out[:, 1])
    sigma_scale = float(
        np.mean(np.abs(out[:, 0] - y_ho) / sd)
    )  # Laplace scale MLE given the predicted shape
    res = dict(
        backbone=args.backbone,
        seed=args.seed,
        use_stage1=not args.no_stage1,
        train_sequences=tr_seqs,
        holdout_sequences=hold,
        n_pairs_train=int(len(rows_tr)),
        n_pairs_holdout=int(len(rows_ho)),
        holdout_mid_net=v2,
        holdout_mid_box_ratio=mid_box,
        holdout_mid_by_k={
            int(k): float(
                np.mean(
                    np.abs(
                        out[ho_eval.k.to_numpy() == k, 0]
                        - y_ho[ho_eval.k.to_numpy() == k]
                    )
                )
                * 1e4
            )
            for k in v10["gaps"]
        },
        sigma_scale=sigma_scale,
        best_epoch_stage2=e2,
        log=log,
        smoke=args.smoke,
        **info,
    )
    tag = (
        "ttcnet_"
        + args.backbone.split(".")[0]
        + ("_nos1" if args.no_stage1 else "")
        + f"_s{args.seed}"
        + ("_smoke" if args.smoke else "")
    )
    run = out_dir(cfg, tag)
    torch.save(
        dict(
            state=model.state_dict(),
            backbone=args.backbone,
            sigma_scale=sigma_scale,
            net=n,
        ),
        run / "best.pt",
    )
    write_json(run / "run.json", res, cfg, n_samples=int(len(rows_tr)), seed=args.seed)
    print(
        f"holdout MiD net {v2:.1f} vs box-ratio {mid_box:.1f}; sigma_scale {sigma_scale:.3f}; wrote {run}"
    )


if __name__ == "__main__":
    main()
