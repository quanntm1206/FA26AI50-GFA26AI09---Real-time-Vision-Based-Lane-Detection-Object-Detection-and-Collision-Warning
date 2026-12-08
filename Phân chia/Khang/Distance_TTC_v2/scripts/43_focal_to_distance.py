"""v5_focal step 7: what the estimated focal does to V2-M distance (Object Val, YOLO boxes, nearest-face reference).

  python scripts/43_focal_to_distance.py [--eval outputs/<..._focal_eval>]

Z = f * H / h with H = V2-M near priors (fitted with the TRUE f on the fit set, as deployed) and f either the
calibration (reference) or an estimate of focal_eval:
  vp_day     pooled vanishing-point estimate of that day (images only)
  video_cam  two-view estimates of the Tracking sequences recorded by the same camera, averaged (camera identity =
             same recording day; declared, the value of f is never used for grouping in the estimator itself)
Since Z is linear in f, Z_est = Z_true_f * f_est / f_true exactly; the script still recomputes Z from scratch.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import (
    fit_set,
    for_ref,
    load_audit_objects,
    load_script,
    ref_height,
    val_with_yolo,
)  # noqa: E402
from dtt.config import latest_run, load_config, out_dir, write_json  # noqa: E402
from dtt.metrics import bootstrap_diff, per_object_value  # noqa: E402


def absrel(p, z):
    return float(np.mean(np.abs(p - z) / z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=None)
    args = ap.parse_args()
    cfg = load_config()
    ev = json.loads(
        (
            Path(args.eval)
            if args.eval
            else latest_run(cfg, "focal_eval") / "focal_eval.json"
        ).read_text()
    )
    kept, frames, _ = load_audit_objects(cfg)
    mod03 = load_script("03_run_distance.py")
    val = val_with_yolo(cfg, mod03, kept, frames)
    v = for_ref(val, "near")
    v = v[v.matched].reset_index(drop=True)
    H = ref_height(for_ref(fit_set(kept), "near"), "near", cfg["filter"]["classes"])
    h_cls = v.ycls.map(H).to_numpy(float)
    z, h = v.z_near.to_numpy(), v.ybox_h.to_numpy()
    fr = v.frame.to_numpy()
    res = {"n_objects": int(len(v)), "by_day": {}}
    for day, d in ev["object_days"].items():
        m = (v.day == day).to_numpy()
        f_true = d["true"][0]
        assert np.allclose(v.fy[m], f_true)
        same_cam = [
            t["twoview"]["f"]
            for t in ev["tracking"].values()
            if abs(t["true_f"] - f_true) < 1e-6 and t["twoview"]["status"] == "ok"
        ]
        options = {
            "calibration": f_true,
            "vp_day": d["f"] if d["status"] == "ok" else np.nan,
            "video_cam": float(np.mean(same_cam)) if same_cam else np.nan,
        }
        ref = f_true * h_cls[m] / h[m]
        row = {"n": int(m.sum()), "n_video_sequences": len(same_cam)}
        for name, f in options.items():
            if not np.isfinite(f):
                row[name] = None
                continue
            p = f * h_cls[m] / h[m]
            row[name] = {
                "f": float(f),
                "f_rel_err": float(f / f_true - 1),
                "absrel_near": absrel(p, z[m]),
                "bias_near": float(np.mean((p - z[m]) / z[m])),
                "absrel_minus_calibration": bootstrap_diff(
                    per_object_value(p, z[m], "abs_rel"),
                    per_object_value(ref, z[m], "abs_rel"),
                    fr[m],
                    cfg["bootstrap"]["n"],
                    cfg["seed"],
                )
                if name != "calibration"
                else None,
            }
        res["by_day"][day] = row
        print(day, json.dumps(row, default=str), flush=True)
    out = out_dir(cfg, "focal_distance")
    write_json(
        out / "focal_distance.json", res, cfg, n_samples=len(v), seed=cfg["seed"]
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
