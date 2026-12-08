"""v10: OX-M predictions on the D1 track boxes (and GT boxes) of the dev + eval sequences, same CSV schema as
79_cache_expansion.py (seq, frame, id, src, k, med, sd, n) so 80/81 treat every image cue the same way.

  /d/adas_work/.venv/Scripts/python.exe scripts/83_ttcnet_predict.py --run outputs/<utc>_ttcnet_<backbone>_s<seed> [--onnx model.onnx]

For each box at frame t and k in v10.gaps, the earlier box is the same track's box at t - k (D1 track id / GT track id);
pairs without that box are skipped. sd = exp(log sigma) * sigma_scale (holdout calibration of the run)."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio
from dtt.config import load_config, root, write_json
from dtt.ttcnet.data import RealPairs
from dtt.ttcnet.model import ScaleNet

TRACK_CACHE = "ADAS_Pipeline_v1/outputs/20261028T130305Z_e1/track_cache"


def box_pairs(cfg, seq, gaps):
    trk = pd.read_csv(
        next((root() / TRACK_CACHE).glob(f"yolo_tracks_{seq}_*.csv"))
    ).rename(columns={"yolo_id": "id"})
    lab = tio.read_labels(cfg, seq).rename(columns={"track_id": "id"})
    out = []
    for src, d in (("yolo", trk), ("gt", lab)):
        d = d[["frame", "id", "x1", "y1", "x2", "y2"]]
        for k in gaps:
            e = d.assign(frame=d.frame + k)
            j = d.merge(e, on=["frame", "id"], suffixes=("_l", "_e"))
            j = j[(j.y2_l - j.y1_l) >= cfg["v10"]["net"]["min_box_px"]]
            out.append(
                pd.DataFrame(
                    dict(
                        seq=seq,
                        frame=j.frame,
                        id=j.id,
                        src=src,
                        k=k,
                        img_e=[str(tio.image_path(cfg, seq, f - k)) for f in j.frame],
                        img_l=[str(tio.image_path(cfg, seq, f)) for f in j.frame],
                        ex1=j.x1_e,
                        ey1=j.y1_e,
                        ex2=j.x2_e,
                        ey2=j.y2_e,
                        lx1=j.x1_l,
                        ly1=j.y1_l,
                        lx2=j.x2_l,
                        ly2=j.y2_l,
                        logtau=np.nan,
                    )
                )
            )
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    run = Path(args.run)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    n = ck["net"]
    model = ScaleNet(ck["backbone"], pretrained=False)
    model.load_state_dict(ck["state"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    kf = cfg["v8"]["kf"]
    rows = pd.concat(
        [
            box_pairs(cfg, s, cfg["v10"]["gaps"])
            for s in kf["dev_sequences"] + kf["eval_sequences"]
        ],
        ignore_index=True,
    )
    ld = DataLoader(
        RealPairs(rows, n), batch_size=256, shuffle=False, num_workers=args.workers
    )
    outs, t0 = [], time.time()
    with torch.no_grad():
        for a, b, _ in ld:
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                outs.append(model(a.to(dev), b.to(dev)).float().cpu().numpy())
    o = np.concatenate(outs)
    res = rows[["seq", "frame", "id", "src", "k"]].assign(
        med=o[:, 0], sd=np.exp(o[:, 1]) * ck["sigma_scale"], n=1
    )
    res.to_csv(run / "tracking_box_logtau.csv", index=False)
    write_json(
        run / "predict.json",
        dict(
            n_rows=int(len(res)),
            sec=time.time() - t0,
            sequences=kf["dev_sequences"] + kf["eval_sequences"],
        ),
        cfg,
    )
    print(len(res), "rows ->", run / "tracking_box_logtau.csv")


if __name__ == "__main__":
    main()
