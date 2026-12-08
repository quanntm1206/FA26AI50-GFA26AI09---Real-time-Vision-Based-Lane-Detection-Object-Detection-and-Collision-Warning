"""v5_focal TEST scoring (run once, after protocols/protocol_v5_focal.json is committed): gates G1, G2, G3, G6.

  python scripts/41_focal_eval.py

Object Val days D2, D4 (vanishing points, pooled per day + single image) and Tracking sequences outside the dev set
(two-view per sequence; pooled VPs are not fused, see protocol). D3 is never read. Calibration is read here only to score.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio  # noqa: E402
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of, write_json  # noqa: E402
from dtt.focal import api  # noqa: E402
from dtt.kitti_io import read_calib  # noqa: E402
from dtt.split import load_split  # noqa: E402


def gray(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def rel(a, b):
    return float(a / b - 1) if np.isfinite(a) else None


def vp_block(images, fc, seed):
    """Pooled VP estimate with image bootstrap + single-image estimates for a list of grey images (one camera)."""
    rng = np.random.default_rng(seed)
    PI, PJ, img_of, single = [], [], [], []
    for k, g in enumerate(images):
        (pi, pj, _), _ = api.image_pairs(g, fc, rng)
        PI += pi
        PJ += pj
        img_of += [k] * len(pi)
        s = api.estimate_single(g, fc, np.random.default_rng(seed + k))
        single.append(s.f if s.status == "ok" else np.nan)
    size = (images[0].shape[1], images[0].shape[0])
    PI, PJ, img_of = (
        np.array(PI).reshape(-1, 3),
        np.array(PJ).reshape(-1, 3),
        np.array(img_of),
    )
    r = api.estimate_pooled_from_pairs(PI, PJ, size, fc)
    boot = (
        api.bootstrap_pooled(PI, PJ, img_of, size, fc, fc["twoview"]["n_boot"], seed)
        if r.status == "ok"
        else None
    )
    return r, boot, np.array(single), size


def main():
    cfg = load_config()
    fc = cfg["v5_focal"]
    proto = json.loads(
        (PROJECT_DIR / "protocols" / "protocol_v5_focal.json").read_text(
            encoding="utf-8"
        )
    )
    g = fc["gates"]
    split_path = sorted(path_of(cfg, "outputs").glob("*_split"))[-1] / "split.json"
    frames = load_split(split_path)
    obj = path_of(cfg, "kitti_object")
    out = out_dir(cfg, "focal_eval")
    res = {
        "protocol": proto["status"],
        "split": str(split_path),
        "object_days": {},
        "tracking": {},
    }

    # ---------- Object Val days (G1, G3)
    singles_rel = []
    for day in fc["test"]["object_days"]:
        assert day != "D3"
        fr = sorted(f for f, m in frames.items() if m["day"] == day)
        t = time.time()
        imgs = [gray(obj / "image_2" / f"{f}.png") for f in fr]
        r, boot, single, _ = vp_block(imgs, fc, fc["seed"])
        c = read_calib(obj / "calib" / f"{fr[0]}.txt")
        ok = np.isfinite(single)
        singles_rel += list(single[ok] / c["fx"] - 1)
        res["object_days"][day] = {
            "n_images": len(fr),
            "true": [c["fx"], c["cx"], c["cy"]],
            "status": r.status,
            "f": r.f,
            "cx": r.cx,
            "cy": r.cy,
            "rel_err_f": rel(r.f, c["fx"]),
            "f_ci95": [
                float(np.percentile(boot, 2.5)),
                float(np.percentile(boot, 97.5)),
            ]
            if boot is not None and len(boot) >= 10
            else None,
            "single_coverage": float(ok.mean()),
            "seconds": time.time() - t,
        }
        print(day, res["object_days"][day], flush=True)
    n_single = sum(v["n_images"] for v in res["object_days"].values())
    sr = np.abs(np.array(singles_rel))
    res["single_pooled_days"] = {
        "coverage": len(sr) / n_single,
        "median_abs_rel": float(np.median(sr)) if len(sr) else None,
        "share_within_5pct": float(np.mean(sr <= 0.05)) if len(sr) else None,
    }

    # ---------- Tracking sequences (G2, G6)
    tcfg = tio.load_config()
    seqs = [
        s for s in tio.list_sequences(tcfg) if s not in fc["test"]["tracking_exclude"]
    ]
    for seq in seqs:
        files = sorted((tio.tracking_dir(tcfg) / "image_02" / seq).glob("*.png"))
        t = time.time()
        imgs = [gray(p) for p in files]
        size = (imgs[0].shape[1], imgs[0].shape[0])
        tv = api.estimate_video_from_pairs(api.video_pairs(imgs, fc), size, fc)
        # dev (protocol): pooled VPs are biased on KITTI (-15.8 % on D1 with a tight bootstrap), so they are not fused
        fused = {
            "status": tv.status,
            "f": tv.f if tv.status == "ok" else float("nan"),
            "source": "twoview",
        }
        fy = tio.read_fy(tcfg, seq)
        res["tracking"][seq] = {
            "true_f": fy,
            "n_frames": len(files),
            "twoview": {
                "status": tv.status,
                "f": tv.f,
                "cx": tv.cx,
                "cy": tv.cy,
                "f_ci95": tv.f_ci95,
                "n_turning": tv.n_turning,
                "rel_err_f": rel(tv.f, fy),
            },
            "fused": {**fused, "rel_err_f": rel(fused["f"], fy)},
            "seconds": time.time() - t,
        }
        print(
            seq,
            {k: res["tracking"][seq][k] for k in ("true_f", "twoview", "fused")},
            flush=True,
        )

    # ---------- gates
    day_err = [
        abs(v["rel_err_f"])
        for v in res["object_days"].values()
        if v["rel_err_f"] is not None
    ]
    seq_err = {
        s: abs(v["fused"]["rel_err_f"])
        for s, v in res["tracking"].items()
        if v["fused"]["status"] in ("ok", "disagree")
        and v["fused"]["rel_err_f"] is not None
    }
    sp = res["single_pooled_days"]
    gates = {
        "G1": bool(
            len(day_err) == len(fc["test"]["object_days"])
            and np.median(day_err) <= g["g1_day_median_rel"]
        ),
        "G2": bool(
            seq_err
            and np.median(list(seq_err.values())) <= g["g2_seq_median_rel"]
            and max(seq_err.values()) <= g["g2_seq_worst_rel"]
        ),
        "G3": bool(
            sp["coverage"] >= g["g3_min_coverage"]
            and sp["median_abs_rel"] is not None
            and sp["median_abs_rel"] <= g["g3_median_rel"]
        ),
    }
    groups = {}
    for s, v in res["tracking"].items():
        if s in seq_err:
            groups.setdefault(round(v["true_f"], 1), []).append(v["fused"]["f"])
    lo, hi = proto["g6_groups"]["low_f"], proto["g6_groups"]["high_f"]
    a, b = np.array(groups.get(lo, [])), np.array(groups.get(hi, []))
    g6 = None
    if len(a) >= 2 and len(b) >= 2:
        rng = np.random.default_rng(fc["seed"])
        d = [
            rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
            for _ in range(fc["bootstrap_n"])
        ]
        g6 = {
            "diff_mean": float(a.mean() - b.mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "n_low": len(a),
            "n_high": len(b),
        }
        gates["G6"] = bool(g6["ci95"][1] < 0)
    else:
        gates["G6"] = None
    res["seq_abs_rel"] = seq_err
    res["coverage_tracking"] = {"returned": len(seq_err), "total": len(seqs)}
    res["g6"] = g6
    res["day_abs_rel"] = day_err
    res["gates"] = {
        k: ("PASS" if v else ("FAIL" if v is not None else "NOT EVALUATED"))
        for k, v in gates.items()
    }
    write_json(out / "focal_eval.json", res, cfg, seed=fc["seed"])
    print(json.dumps(res["gates"], indent=1), "\nseq abs rel", seq_err, "\nwrote", out)


if __name__ == "__main__":
    main()
