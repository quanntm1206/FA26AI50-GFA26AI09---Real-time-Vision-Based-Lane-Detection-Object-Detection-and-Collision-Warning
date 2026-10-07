"""Runtime-parity check: score the hook's size cue (exactly the deployed function) on the P-day test objects.

The offline 'deployable' model (b_shape_ens_48) uses the full 4-way type softmax and prediction-conditioned priors;
the runtime only receives a top-1 vehicle_type (>= 48 px, conf >= 0.7 car / 0.6 truck) and size_prior_v1.json.
This script feeds GT boxes + runtime-style vehicle_type through FusionEngine._size_cue and reports AbsRel on the
same rows as the test tables. Post-hoc measurement of an already-chosen model (no selection is made from it).
Usage: python scripts/eval_runtime_parity.py
"""

from __future__ import annotations

import json

import numpy as np

from geodepth.config import PROJECT_ROOT, load_yaml, paths
from geodepth.data.table import load_table
from geodepth.eval.bootstrap import paired_bootstrap
from geodepth.eval.metrics import binned_metrics, distance_metrics
from geodepth.integration.handoff_hook import FusionEngine
from geodepth.io import new_run_dir, read_jsonl, run_path, write_json
from geodepth.perception.vehicle_type import runtime_vehicle_type


def profile_for(row: dict, path) -> None:
    doc = {
        "schema": "camera-profile-v1",
        "camera_id": "kitti_object",
        "image_width": row["img_w"],
        "image_height": row["img_h"],
        "fx": row["fx"],
        "fy": row["fy"],
        "cx": row["cx"],
        "cy": row["cy"],
        "distortion_coefficients": [0.0] * 5,
        "camera_height_m": 1.65,
        "camera_pitch_deg": 0.0,
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "KITTI P2",
        "calibration_error": 0.0,
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


def main() -> None:
    cfg = load_yaml(PROJECT_ROOT / "configs" / "data" / "kitti_object.yaml")
    rows = {r["object_id"]: r for r in load_table("type_probs_run")}  # classifier on >= 48 px, as the runtime
    preds = read_jsonl(run_path("eval_p_day_final_rt48_test") / "predictions.jsonl")
    out = new_run_dir(paths()["outputs"], "runtime_parity")
    engines: dict[str, FusionEngine] = {}
    z_rt, z_off, gt = [], [], []
    for p in preds:
        r = rows[p["object_id"]]
        key = r["calib_key"]
        if key not in engines:
            prof = out / f"camera_{len(engines)}.json"
            profile_for(r, prof)
            engines[key] = FusionEngine.from_files(
                size_prior=run_path("size_prior_v1") / "size_prior_v1.json",
                camera=prof,
                residual=run_path("export_b_shape_ens_48") / "b_residual.json",
            )
        broad = cfg["broad_class"][r["kitti_class"]]
        det = {
            "broad_class": broad,
            "bbox_xyxy_px": r["bbox_xyxy"],
            "vehicle_type": runtime_vehicle_type(r.get("type_probs"), r.get("head"), r["box_h"]),
        }
        cue = engines[key]._size_cue(det, [r["img_w"], r["img_h"]], 1)[0]
        z_rt.append(cue.longitudinal_m if cue.valid else np.nan)
        z_off.append(p["z_b_shape_ens_48"])
        gt.append(r["gt_nearest_m"])
    z_rt, z_off, gt = (np.asarray(v, float) for v in (z_rt, z_off, gt))
    res = {
        "n": int(gt.size),
        "runtime_size_cue": distance_metrics(z_rt, gt),
        "offline_b_shape_ens_48": distance_metrics(z_off, gt),
        "runtime_bins": binned_metrics(z_rt, gt, cfg["bins_m"]),
        "paired_runtime_minus_offline": paired_bootstrap(np.abs(z_rt - gt) / gt, np.abs(z_off - gt) / gt),
        "size_prior_run": run_path("size_prior_v1").name,
        "residual_export": run_path("export_b_shape_ens_48").name,
    }
    write_json(out / "parity.json", res)
    print(out)
    print(
        json.dumps(
            {k: res[k] for k in ("n", "runtime_size_cue", "offline_b_shape_ens_48", "paired_runtime_minus_offline")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
