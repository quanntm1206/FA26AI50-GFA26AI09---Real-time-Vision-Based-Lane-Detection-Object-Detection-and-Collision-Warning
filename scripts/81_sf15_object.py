"""v10 benchmark B2: object-level motion in depth on KITTI Scene Flow 2015 (pair 10 -> 11), objects = obj_map instances.

  /d/adas_work/.venv/Scripts/python.exe scripts/81_sf15_object.py --split k160 --dense p3_kitti=<run> --oxm <ttcnet run>   # dev
  /d/adas_work/.venv/Scripts/python.exe scripts/81_sf15_object.py --split k40                                              # locked

GT per object: median of log(d0/d1) over its valid pixels (|log tau| < log 2), objects with >= v10 min pixels.
Dense cues (79_cache_expansion sf15 maps): median over the object mask (oracle segmentation) and over the core of its box.
OX-M: one crop pair; frame-10 box from the mask, frame-11 box = mask warped by the GT flow (oracle tracker, like the oracle mask). Metric: object MiD mean x 1e4,
RTE % median and TTC-bin MiD. K-40 runs only from protocol_v10_ttc.json (committed): cue runs fixed there."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root, write_json
from dtt.expansion import pool_logtau
from dtt.sf15_io import DT, SceneFlow15, k40_ids, k160_ids, objects, read_flow
from dtt.ttcnet.data import pair_crops, to_tensor
from dtt.ttcnet.model import ScaleNet

MIN_PX = 200


def gt_objects(sf, ids):
    rows = []
    for i in ids:
        gt, ok = sf.logtau_gt(i)
        fu, fw, fv = read_flow(sf.tr / "flow_occ" / f"{i:06d}_10.png")
        for k, m, box in objects(sf.obj_map(i), MIN_PX):
            # frame-11 box of the object = its frame-10 pixels moved by the GT flow (an oracle tracker, the counterpart
            # of the oracle mask given to the dense methods); robust 1-99 percentile extent
            ys, xs = np.nonzero(m & fv)
            if len(xs) < 20:
                continue
            x2, y2 = xs + fu[ys, xs], ys + fw[ys, xs]
            box11 = tuple(float(q) for q in (np.percentile(x2, 1), np.percentile(y2, 1), np.percentile(x2, 99), np.percentile(y2, 99)))
            box10 = tuple(float(q) for q in (np.percentile(xs, 1), np.percentile(ys, 1), np.percentile(xs, 99), np.percentile(ys, 99)))
            v = gt[m & ok & (np.abs(gt) < np.log(2))]
            if len(v) >= 20:
                rows.append(
                    dict(
                        scene=i,
                        obj=k,
                        box=box,
                        box10=box10,
                        box11=box11,
                        gt=float(np.median(v)),
                        n_gt=int(len(v)),
                        mask_px=int(m.sum()),
                    )
                )
    return rows


def oxm_predict(run_dir, sf, objs):
    ck = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    n = ck["net"]
    model = ScaleNet(ck["backbone"], pretrained=False)
    model.load_state_dict(ck["state"])
    model.eval()
    out, cache = [], {}
    with torch.no_grad():
        for o in objs:
            i = o["scene"]
            if i not in cache:
                cache = {
                    i: (
                        sf.image(i, 10)[:, :, ::-1].copy(),
                        sf.image(i, 11)[:, :, ::-1].copy(),
                    )
                }
            a, b = pair_crops(*cache[i], o["box10"], o["box11"], n["crop_pad"], n["crop"])
            mu = model(to_tensor(a)[None], to_tensor(b)[None])[0, 0].item()
            out.append(mu)
    return np.array(out)


def score(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = np.isfinite(pred)
    e = np.abs(pred[ok] - gt[ok]) * 1e4
    tgt = np.where(gt < 0, DT / (1 - np.exp(gt)), np.inf)
    tpr = np.where(pred < 0, DT / (1 - np.exp(np.clip(pred, -0.69, 0.69))), np.inf)
    appr = ok & (gt < 0)
    rte = np.abs(tpr[appr] - tgt[appr]) / tgt[appr] * 100
    bins = {}
    for lo, hi in ((0, 3), (3, 6), (6, 20)):
        m = appr & (tgt > lo) & (tgt <= hi)
        if m.sum():
            bins[f"{lo}-{hi}"] = dict(
                n=int(m.sum()), mid_mean=float(np.mean(np.abs(pred[m] - gt[m])) * 1e4)
            )
    return dict(
        n=int(ok.sum()),
        coverage=float(ok.mean()),
        mid_mean=float(e.mean()),
        mid_median=float(np.median(e)),
        rte_median_approaching=float(np.median(rte)) if len(rte) else None,
        by_ttc_bin=bins,
    )


def boot_ci(pred_a, pred_b, gt, scenes, n_boot=2000, seed=17):
    """Paired MiD difference a - b, bootstrap over scenes."""
    d = (np.abs(pred_a - gt) - np.abs(pred_b - gt)) * 1e4
    ok = np.isfinite(d)
    d, scenes = d[ok], np.asarray(scenes)[ok]
    groups = [np.where(scenes == s)[0] for s in np.unique(scenes)]
    rng = np.random.default_rng(seed)
    bs = [
        d[
            np.concatenate(
                [groups[j] for j in rng.integers(0, len(groups), len(groups))]
            )
        ].mean()
        for _ in range(n_boot)
    ]
    return dict(
        est=float(d.mean()),
        ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        n=int(len(d)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["k160", "k40"], required=True)
    ap.add_argument(
        "--dense",
        action="append",
        default=[],
        help="name=run dir with sf15_logtau.npz (k160 only)",
    )
    ap.add_argument(
        "--oxm", action="append", default=[], help="OX-M ttcnet run dir (k160 only)"
    )
    args = ap.parse_args()
    cfg = load_config()
    v10 = cfg["v10"]
    if args.split == "k40":
        if not subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", v10["protocol"]],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
        ).stdout.strip():
            sys.exit("REFUSED: protocol_v10_ttc.json not committed")
        proto = json.loads((PROJECT_DIR / v10["protocol"]).read_text())["sf15"]
        dense, oxm = proto["dense"], proto["oxm"]
    else:
        dense, oxm = (
            dict(d.split("=", 1) for d in args.dense),
            {Path(r).name: r for r in args.oxm},
        )
    sf = SceneFlow15(root() / v10["sf15_dir"])
    ids = k40_ids() if args.split == "k40" else k160_ids()
    objs = gt_objects(sf, ids)
    gt = np.array([o["gt"] for o in objs])
    scenes = [o["scene"] for o in objs]
    preds = {}
    for name, rd in dense.items():
        z = np.load(Path(rd) / "sf15_logtau.npz")
        for mode in ("mask", "box"):
            p = []
            for o in objs:
                lt = z[f"s{o['scene']:03d}"].astype(np.float32)
                m = sf.obj_map(o["scene"]) == o["obj"] if mode == "mask" else None
                p.append(
                    pool_logtau(
                        lt, box=o["box"], mask=m, shrink=v10["cue"]["core_shrink"]
                    )[0]
                )
            preds[f"{name}-{mode}"] = np.array(p)
    for name, rd in oxm.items():
        preds[f"oxm-{name}"] = oxm_predict(rd, sf, objs)
    res = {m: score(p, gt) for m, p in preds.items()}
    names = list(preds)
    pairs = {
        f"{a}_minus_{b}": boot_ci(preds[a], preds[b], gt, scenes)
        for a in names
        for b in names
        if a < b
    }
    run = out_dir(cfg, f"sf15_object_{args.split}")
    pd.DataFrame(
        [
            dict(
                scene=o["scene"],
                obj=o["obj"],
                gt=o["gt"],
                **{m: preds[m][j] for m in preds},
            )
            for j, o in enumerate(objs)
        ]
    ).to_csv(run / "objects.csv", index=False)
    write_json(
        run / "sf15_object.json",
        dict(
            split=args.split,
            n_objects=len(objs),
            n_scenes=len(set(scenes)),
            results=res,
            paired=pairs,
            dense=dense,
            oxm=oxm,
            min_px=MIN_PX,
        ),
        cfg,
    )
    for m, r in res.items():
        print(
            f"{m:40s} MiD {r['mid_mean']:7.1f} (median {r['mid_median']:6.1f}) RTE {r['rte_median_approaching']} n {r['n']}"
        )
    print("wrote", run)


if __name__ == "__main__":
    main()
