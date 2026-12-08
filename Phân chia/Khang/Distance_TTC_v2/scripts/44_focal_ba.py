"""v5b focal by self-calibrating bundle adjustment on KITTI Tracking sequences.

  python scripts/44_focal_ba.py --set dev          # sequences 0000-0002 (tuning, sanity)
  python scripts/44_focal_ba.py --set test         # the 15 other sequences; only after protocol_v5b_ba.json is committed
  python scripts/44_focal_ba.py --set test --scale 0.8   # G4b equivariance run (frames resized by s)
  python scripts/44_focal_ba.py --set test --crop 60     # G4b equivariance run (crop 60 columns from the left)

Windows of one sequence run in parallel processes. Calibration is read here only to score.
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio  # noqa: E402
from dtt.config import PROJECT_DIR, load_config, out_dir, write_json  # noqa: E402
from dtt.focal import api  # noqa: E402

PROTOCOL = PROJECT_DIR / "protocols" / "protocol_v5b_ba.json"


def load(tcfg, seq, scale, crop):
    files = sorted((tio.tracking_dir(tcfg) / "image_02" / seq).glob("*.png"))
    out = []
    for p in files:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if crop:
            g = g[:, crop:]
        if scale != 1.0:
            g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        out.append(g)
    return out


def _win(args):
    obs, size, fc = args
    t = time.time()
    r = api.ba_window(obs, size, fc)
    return r, time.time() - t


def protocol_committed():
    r = subprocess.run(["git", "status", "--porcelain", str(PROTOCOL)], cwd=PROJECT_DIR, capture_output=True, text=True)
    tracked = subprocess.run(["git", "ls-files", str(PROTOCOL)], cwd=PROJECT_DIR, capture_output=True, text=True)
    return PROTOCOL.exists() and tracked.stdout.strip() != "" and r.stdout.strip() == ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--seqs", nargs="*", default=None, help="subset (equivariance runs)")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    cfg = load_config()
    fc = cfg["v5_focal"]
    if a.set == "test" and not protocol_committed():
        sys.exit("protocol_v5b_ba.json must be committed (clean) before the test sequences are scored")
    tcfg = tio.load_config()
    allseq = tio.list_sequences(tcfg)
    dev = fc["dev"]["tracking_seqs"]
    seqs = dev if a.set == "dev" else [s for s in allseq if s not in fc["test"]["tracking_exclude"]]
    if a.seqs:
        seqs = [s for s in seqs if s in a.seqs]
    tag = f"focal_ba_{a.set}" + (f"_s{a.scale}" if a.scale != 1 else "") + (f"_crop{a.crop}" if a.crop else "")
    out = out_dir(cfg, tag)
    res = {"set": a.set, "scale": a.scale, "crop": a.crop, "seqs": {}}
    with ProcessPoolExecutor(a.jobs) as ex:
        for seq in seqs:
            t = time.time()
            frames = load(tcfg, seq, a.scale, a.crop)
            wins, size = api.ba_window_obs(frames, fc)
            t_track = time.time() - t
            rs = list(ex.map(_win, [(o, size, fc) for _, _, o in wins]))
            wr = [r for r, _ in rs]
            comb = api.ba_combine(wr, fc)
            fy = tio.read_fy(tcfg, seq)
            true_f = fy * a.scale
            res["seqs"][seq] = {
                "true_f": true_f,
                "n_frames": len(frames),
                "size": list(size),
                "status": comb.status,
                "f": comb.f,
                "cx": comb.cx,
                "cy": comb.cy,
                "f_ci95": list(comb.f_ci95),
                "birge": comb.birge,
                "n_windows": comb.n_windows,
                "n_ok": comb.n_ok,
                "rel_err_f": float(comb.f / true_f - 1) if np.isfinite(comb.f) else None,
                "windows": [
                    {**asdict(r), "frames": [int(w0), int(w1)], "seconds": round(sec, 1),
                     "rel_err_f": float(r.f / true_f - 1) if np.isfinite(r.f) else None}
                    for (w0, w1, _), (r, sec) in zip(wins, rs)
                ],
                "seconds_tracking": round(t_track, 1),
                "seconds": round(time.time() - t, 1),
            }
            v = res["seqs"][seq]
            print(seq, v["status"], "f", round(v["f"], 1) if np.isfinite(v["f"]) else None, "true", round(true_f, 1),
                  "err", v["rel_err_f"], "ok", v["n_ok"], "/", v["n_windows"],
                  [(w["status"], round(w["f"], 1) if w["f"] == w["f"] else None, round(w["sigma_logf"], 4) if w["sigma_logf"] == w["sigma_logf"] else None, round(w["rot_deg"], 1)) for w in v["windows"]],
                  f"{v['seconds']}s", flush=True)
    write_json(out / "focal_ba.json", res, cfg, seed=fc["seed"])
    print("wrote", out)


if __name__ == "__main__":
    main()
