"""v5_focal G4: equivariance on real KITTI frames (anti-memorisation check, no calibration needed).

  python scripts/42_focal_equivariance.py

Resizing the frames by s must give f_hat(s) = s * f_hat(1) (and cx, cy scaled); cropping c columns from the left must
move cx_hat by -c and leave f_hat unchanged. A method that had learnt "721" could not pass this. Run on the first
sequences of the test list whose base (s = 1) two-view estimate is ok, at most `n_seqs`.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio  # noqa: E402
from dtt.config import load_config, out_dir, write_json  # noqa: E402
from dtt.focal import api  # noqa: E402

N_SEQS = 3  # sequences used (time budget); chosen as the first in list order with an ok base estimate


def run(imgs, fc):
    size = (imgs[0].shape[1], imgs[0].shape[0])
    return api.estimate_video_from_pairs(api.video_pairs(imgs, fc), size, fc)


def main():
    cfg = load_config()
    fc = cfg["v5_focal"]
    eq = fc["equivariance"]
    tcfg = tio.load_config()
    seqs = [
        s for s in tio.list_sequences(tcfg) if s not in fc["test"]["tracking_exclude"]
    ]
    out = out_dir(cfg, "focal_equivariance")
    res, used = {}, 0
    for seq in seqs:
        if used >= N_SEQS:
            break
        files = sorted((tio.tracking_dir(tcfg) / "image_02" / seq).glob("*.png"))
        base_imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]
        base = run(base_imgs, fc)
        if base.status != "ok":
            res[seq] = {"base_status": base.status}
            continue
        used += 1
        r = {"base": [base.f, base.cx, base.cy], "scales": {}, "crop": None}
        for s in eq["scales"]:
            imgs = [
                cv2.resize(
                    g,
                    None,
                    fx=s,
                    fy=s,
                    interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                )
                for g in base_imgs
            ]
            e = run(imgs, fc)
            r["scales"][str(s)] = {
                "status": e.status,
                "f": e.f,
                "cx": e.cx,
                "cy": e.cy,
                "f_ratio_dev": float(e.f / (s * base.f) - 1)
                if e.status == "ok"
                else None,
            }
        c = eq["crop_px"]
        e = run([g[:, c:] for g in base_imgs], fc)
        r["crop"] = {
            "status": e.status,
            "f": e.f,
            "cx": e.cx,
            "f_dev": float(e.f / base.f - 1) if e.status == "ok" else None,
            "cx_shift_dev_px": float((e.cx - base.cx) + c)
            if e.status == "ok"
            else None,
        }
        res[seq] = r
        print(seq, json.dumps(r), flush=True)
    devs = [
        abs(v["f_ratio_dev"])
        for r in res.values()
        if "scales" in r
        for v in r["scales"].values()
        if v["f_ratio_dev"] is not None
    ]
    crop_f = [
        abs(r["crop"]["f_dev"])
        for r in res.values()
        if r.get("crop") and r["crop"]["f_dev"] is not None
    ]
    crop_cx = [
        abs(r["crop"]["cx_shift_dev_px"])
        for r in res.values()
        if r.get("crop") and r["crop"]["cx_shift_dev_px"] is not None
    ]
    n_expected = used * (len(eq["scales"]) + 1)
    ok = (
        used > 0
        and len(devs) + len(crop_f) == n_expected
        and max(devs + crop_f) <= eq["max_scale_dev"]
        and max(crop_cx) <= eq["max_cx_dev_px"]
    )
    res["summary"] = {
        "n_seqs": used,
        "max_scale_dev": max(devs) if devs else None,
        "max_crop_f_dev": max(crop_f) if crop_f else None,
        "max_crop_cx_dev_px": max(crop_cx) if crop_cx else None,
        "G4": "PASS" if ok else "FAIL",
    }
    write_json(out / "focal_equivariance.json", res, cfg, seed=fc["seed"])
    print(res["summary"], "\nwrote", out)


if __name__ == "__main__":
    main()
