"""v5_focal step 2-4 on DEV data only: KITTI Object day D1 (vanishing points) and Tracking 0000-0002 (two-view).

  python scripts/40_focal_dev.py [--max-images N]

Outputs outputs/<utc>_focal_dev/: focal_dev.json, vp_pairs_D1.npz (all orthogonal VP pairs, for convergence curves).
The calibration is read here only to SCORE; dtt.focal never sees it.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio  # noqa: E402
from dtt.config import load_config, out_dir, path_of, write_json  # noqa: E402
from dtt.focal import api  # noqa: E402
from dtt.kitti_io import read_calib  # noqa: E402
from dtt.split import load_split  # noqa: E402


def gray(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def rel(a, b):
    return float(a / b - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument(
        "--split", default=None, help="split.json (default: newest outputs/*_split)"
    )
    args = ap.parse_args()
    cfg = load_config()
    fc = cfg["v5_focal"]
    split_path = (
        Path(args.split)
        if args.split
        else sorted(path_of(cfg, "outputs").glob("*_split"))[-1] / "split.json"
    )
    frames = load_split(split_path)
    day = fc["dev"]["object_day"]
    dev = sorted(f for f, m in frames.items() if m["day"] == day)
    assert all(frames[f]["day"] != "D3" for f in dev)
    if args.max_images:
        dev = dev[: args.max_images]
    obj = path_of(cfg, "kitti_object")
    calib = read_calib(obj / "calib" / f"{dev[0]}.txt")
    true = (calib["fx"], calib["cx"], calib["cy"])
    out = out_dir(cfg, "focal_dev")
    res = {
        "split": str(split_path),
        "object_day": day,
        "n_images": len(dev),
        "true_K_object": true,
    }

    # --- vanishing points: pooled + single image
    t = time.time()
    rng = np.random.default_rng(fc["seed"])
    PI, PJ, KIND, img_of, single = [], [], [], [], []
    for k, fr in enumerate(dev):
        g = gray(obj / "image_2" / f"{fr}.png")
        (pi, pj, kinds), _ = api.image_pairs(g, fc, rng)
        PI += pi
        PJ += pj
        KIND += kinds
        img_of += [k] * len(pi)
        s = api.estimate_single(g, fc, np.random.default_rng(fc["seed"] + k))
        single.append(s.f if s.status == "ok" else np.nan)
    size = (g.shape[1], g.shape[0])
    PI, PJ, img_of = np.array(PI), np.array(PJ), np.array(img_of)
    np.savez(out / f"vp_pairs_{day}.npz", PI=PI, PJ=PJ, kind=np.array(KIND), img=img_of)
    res["vp_seconds"] = time.time() - t
    res["vp_pairs"] = {k: KIND.count(k) for k in ("vh", "hh")}
    single = np.array(single)
    ok = np.isfinite(single)
    res["single"] = {
        "coverage": float(ok.mean()),
        "median_abs_rel": float(np.median(np.abs(single[ok] / true[0] - 1)))
        if ok.any()
        else None,
        "share_within_5pct": float(np.mean(np.abs(single[ok] / true[0] - 1) <= 0.05))
        if ok.any()
        else None,
    }
    conv = {}
    rng2 = np.random.default_rng(fc["seed"])
    for n in (100, 300, 1000, 3000, len(dev)):
        n = min(n, len(dev))
        pick = rng2.choice(len(dev), size=n, replace=False)
        m = np.isin(img_of, pick)
        r = api.estimate_pooled_from_pairs(PI[m], PJ[m], size, fc)
        conv[str(n)] = {
            "status": r.status,
            "f": r.f,
            "cx": r.cx,
            "cy": r.cy,
            "rel_err_f": rel(r.f, true[0]) if r.status == "ok" else None,
        }
    res["pooled_convergence"] = conv
    print("VP single", res["single"], "\nVP pooled", conv, flush=True)

    # --- two-view on dev tracking sequences
    tcfg = tio.load_config()
    tv = {}
    for seq in fc["dev"]["tracking_seqs"]:
        files = sorted((tio.tracking_dir(tcfg) / "image_02" / seq).glob("*.png"))
        t = time.time()
        g0 = gray(files[0])
        pairs = api.video_pairs([gray(p) for p in files], fc)
        r = api.estimate_video_from_pairs(pairs, (g0.shape[1], g0.shape[0]), fc)
        fy = tio.read_fy(tcfg, seq)
        tv[seq] = {
            "status": r.status,
            "f": r.f,
            "cx": r.cx,
            "cy": r.cy,
            "f_ci95": r.f_ci95,
            "n_pairs": r.n_pairs,
            "n_turning": r.n_turning,
            "true_f": fy,
            "rel_err_f": rel(r.f, fy) if np.isfinite(r.f) else None,
            "seconds": time.time() - t,
        }
        print("two-view", seq, tv[seq], flush=True)
    res["twoview_dev"] = tv
    write_json(out / "focal_dev.json", res, cfg, n_samples=len(dev), seed=fc["seed"])
    print("wrote", out)


if __name__ == "__main__":
    main()
