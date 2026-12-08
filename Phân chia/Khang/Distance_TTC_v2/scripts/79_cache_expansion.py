"""v10: run a dense optical-expansion model and cache its log motion-in-depth (run with .venv_ttc).

  /d/adas_work/.venv_ttc/Scripts/python.exe scripts/79_cache_expansion.py --model p3_driving --target sf15
  /d/adas_work/.venv_ttc/Scripts/python.exe scripts/79_cache_expansion.py --model p3_driving --target tracking

--target sf15: all 200 training scenes (pair 10 -> 11): full log tau maps (float16 npz) + paper pixel MiD on K-40 / K-160.
--target tracking: dev + eval sequences; for every pair (t-k, t), k in v10.gaps, the map is pooled in each D1 track box of
frame t (track cache of the ADAS E1 run) and in each GT box -> CSV (seq, frame, id, src, k, med, sd, n). Maps not stored.
Models: p3_driving = expansion exp-driving (synthetic only, no KITTI), p3_kitti = exp-kitti-train (K-160 fine-tuned:
leaks 18 eval-sequence scenes, so it is used on SF2015 only)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio
from dtt.config import load_config, out_dir, root, write_json
from dtt.expansion import pixel_mid_paper, pool_logtau
from dtt.sf15_io import N_SCENES, SceneFlow15

TRACK_CACHE = "ADAS_Pipeline_v1/outputs/20261028T130305Z_e1/track_cache"


def third_party(cfg):
    return Path(os.environ.get("DTT_THIRD_PARTY", cfg["v10"]["third_party"]))


def load_model(name, cfg):
    tp = third_party(cfg)
    if name.startswith("p3"):
        from dtt.expansion.vcn import VCNExpansion

        w = {"p3_driving": "exp-driving", "p3_kitti": "exp-kitti-train"}[name]
        return VCNExpansion(
            tp / "expansion", tp / "expansion" / "weights" / w / f"{w}.pth"
        )
    if name.startswith(("p4", "p5", "oxp")):
        from dtt.expansion.scaleflow import ScaleFlowPP

        return ScaleFlowPP(tp / "CSCV", Path(os.environ["DTT_SCALEFLOW_CKPT"]), arch="tpcv" if "tpcv" in name else "scaleflowpp")
    raise ValueError(name)


def run_sf15(model, cfg, run):
    sf = SceneFlow15(root() / cfg["v10"]["sf15_dir"])
    maps, per, ms = {}, {}, []
    for i in range(N_SCENES):
        t0 = time.time()
        lt = model(sf.image(i, 10), sf.image(i, 11))
        ms.append(time.time() - t0)
        gt, ok = sf.logtau_gt(i)
        per[i] = pixel_mid_paper(lt, gt, ok)
        maps[f"s{i:03d}"] = lt.astype(np.float16)
    np.savez_compressed(run / "sf15_logtau.npz", **maps)
    # sign convention check on K-160 only: pixel correlation of the map with GT log(d0/d1)
    xs, ys = [], []
    for i in [j for j in range(N_SCENES) if j % 5][:40]:
        gt, ok = sf.logtau_gt(i)
        m = ok & (np.abs(gt) < np.log(2))
        xs.append(maps[f"s{i:03d}"].astype(np.float32)[m][::50])
        ys.append(gt[m][::50])
    sign_corr = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    k40 = [per[i] for i in range(0, N_SCENES, 5)]
    k160 = [per[i] for i in range(N_SCENES) if i % 5]
    return dict(
        pixel_mid_k40=float(np.mean(k40)),
        pixel_mid_k160=float(np.mean(k160)),
        per_scene=per,
        ms_median=float(np.median(ms[3:])), sign_check_corr_k160=sign_corr,
    )


def run_tracking(model, cfg, run):
    kf, gaps = cfg["v8"]["kf"], cfg["v10"]["gaps"]
    seqs = kf["dev_sequences"] + kf["eval_sequences"]
    rows, ms = [], []
    for s in seqs:
        trk = pd.read_csv(next((root() / TRACK_CACHE).glob(f"yolo_tracks_{s}_*.csv")))
        lab = tio.read_labels(cfg, s)
        frames = sorted(
            int(p.stem) for p in (tio.tracking_dir(cfg) / "image_02" / s).glob("*.png")
        )
        imgs = {}
        for f in frames:
            imgs[f] = cv2.imread(str(tio.image_path(cfg, s, f)))
            for k in gaps:
                if f - k not in imgs:
                    continue
                t0 = time.time()
                lt = model(imgs[f - k], imgs[f])
                ms.append(time.time() - t0)
                for src, d, idc in (
                    ("yolo", trk[trk.frame == f], "yolo_id"),
                    ("gt", lab[lab.frame == f], "track_id"),
                ):
                    for r in d.itertuples():
                        med, sd, n = pool_logtau(
                            lt,
                            box=(r.x1, r.y1, r.x2, r.y2),
                            shrink=cfg["v10"]["cue"]["core_shrink"],
                        )
                        rows.append((s, f, int(getattr(r, idc)), src, k, med, sd, n))
            imgs.pop(f - max(gaps), None)
        print(s, len(rows), flush=True)
    df = pd.DataFrame(
        rows, columns=["seq", "frame", "id", "src", "k", "med", "sd", "n"]
    )
    df.to_csv(run / "tracking_box_logtau.csv", index=False)
    return dict(sequences=seqs, n_rows=int(len(df)), ms_median=float(np.median(ms[3:])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--target", choices=["sf15", "tracking"], required=True)
    args = ap.parse_args()
    cfg = load_config()
    model = load_model(args.model, cfg)
    run = out_dir(cfg, f"exp_{args.model}_{args.target}")
    res = (
        run_sf15(model, cfg, run)
        if args.target == "sf15"
        else run_tracking(model, cfg, run)
    )
    res.update(
        model=args.model, target=args.target, ckpt=os.environ.get("DTT_SCALEFLOW_CKPT")
    )
    write_json(run / "summary.json", res, cfg)
    print({k: v for k, v in res.items() if k != "per_scene"}, "wrote", run)


if __name__ == "__main__":
    main()
