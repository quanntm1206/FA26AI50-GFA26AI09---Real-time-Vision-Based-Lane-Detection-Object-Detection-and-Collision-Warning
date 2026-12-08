"""v13: deploy bundle for the ADAS pipeline (dtt.v13.online): results/v13_deploy/{deploy.json, ladder_params.json, priors_near_v2m.json,
l1_ens_int8.onnx, fuc_fit_near.json, oxm_int8.onnx}. Every parameter is COPIED from a locked / selected source named in deploy.json["sources"].

Methods (user decision 2026-11-21: 'model' = the best learned model of each module on Argoverse 2, the v13 external test):
  depth math = D5, depth model = L1 (v11 FUc+R, 3-seed ensemble, int8 backbones; AV2 AbsRel 0.1060 vs L2-int8 0.1097)
  TTC   math = T3, TTC   model = EKF-h + OX-M cue (v10 OX-M, int8; AV2 MiD 64.3 vs T-M/OX-S 70.5)
The choice was made AFTER the Argoverse 2 results (post-hoc on the test set): their AV2 numbers are optimistic for these two models.

  /d/adas_work/.venv/Scripts/python.exe scripts/136_v13_deploy_bundle.py --l1-export outputs/<utc>_l1ens_export --oxm-export outputs/20261110T123018Z_ttcnet_export
"""

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config  # noqa: E402
from dtt.v12 import ladder as LD  # noqa: E402

OUT = PROJECT_DIR / "results" / "v13_deploy"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return Path(p).resolve().relative_to(PROJECT_DIR).as_posix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1-export", required=True)
    ap.add_argument("--oxm-export", required=True)
    a = ap.parse_args()
    cfg = load_config()
    sp = importlib.util.spec_from_file_location(
        "s95", PROJECT_DIR / "scripts" / "95_v11_ttc_depth.py"
    )
    s95 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(s95)
    p12 = json.loads(
        (PROJECT_DIR / "protocols" / "protocol_v12.json").read_text(encoding="utf-8")
    )
    l1 = json.loads((Path(a.l1_export) / "meta.json").read_text(encoding="utf-8"))
    oxm = json.loads((Path(a.oxm_export) / "oxm_meta.json").read_text(encoding="utf-8"))
    rung_oxm = p12["rungs"]["OXM"]
    assert Path(oxm["source_run"]).as_posix() in rung_oxm["weights"].replace(
        "\\", "/"
    ), "OX-M export is not of the evaluated checkpoint"
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "ladder_params.json": PROJECT_DIR / p12["ladder_params"]["path"],
        "priors_near_v2m.json": PROJECT_DIR / "protocols" / "priors_near_v2m.json",
        "l1_ens_int8.onnx": Path(a.l1_export) / "l1_ens_int8.onnx",
        "fuc_fit_near.json": Path(a.l1_export) / "fuc_fit_near.json",
        "oxm_int8.onnx": Path(a.oxm_export) / "oxm_int8.onnx",
    }
    for dst, src in files.items():
        shutil.copyfile(src, OUT / dst)
    assert sha(OUT / "ladder_params.json") == p12["ladder_params"]["sha256"]
    t3, d5, n10 = p12["rungs"]["T3"], p12["rungs"]["D5"], cfg["v10"]["net"]
    gate = cfg["v10"]["cue"]["gate_nis"]
    dep = {
        "about": "Deploy bundle of Khang's depth/TTC modules, read by dtt.v13.online and ADAS_Pipeline_v1 range_ttc. math: D5 / T3; "
        "model: L1 ensemble / EKF-h + OX-M (best learned models on Argoverse 2, chosen post-hoc).",
        "ladder_params": "ladder_params.json",
        "priors_json": "priors_near_v2m.json",
        "l1_onnx": "l1_ens_int8.onnx",
        "l1_fuc_fit": "fuc_fit_near.json",
        "oxm_onnx": "oxm_int8.onnx",
        "ekf_params": s95.ekf_params(cfg),
        "depth": {
            "model": "l1",
            "calib_every_frames": 50,
            "min_dets": LD.MIN_DETS_PER_CAMERA,
            "calib_window": 2000,
            "d5_kappa": d5["kappa"],
            "d5_floor": d5["floor"],
        },
        "ttc": {
            "min_age": cfg["v8"]["kf"]["min_age"],
            "math": {
                "cue": "klt",
                "sigma_scale": t3["sigma_scale"],
                "sigma_floor": t3["sigma_floor"],
                "gaps": t3["gaps"],
                "gate_nis": gate,
            },
            "model": {
                "cue": "oxm",
                "sigma_scale": rung_oxm["sigma_scale"],
                "sigma_floor": rung_oxm["sigma_floor"],
                "gaps": rung_oxm["gaps"],
                "gate_nis": gate,
            },
        },
        "oxm": {
            "crop": n10["crop"],
            "crop_pad": n10["crop_pad"],
            "min_box_px": n10["min_box_px"],
            "sigma_scale": oxm["sigma_scale"],
        },
        "models": {
            "l1": {
                "latency_ms_1thread_per_object": l1["latency_ms_1thread_per_object"][
                    "median"
                ],
                "size_mb": l1["size_mb"]["int8"],
                "calib": l1["calib_chosen"],
                "export": rel(a.l1_export),
            },
            "oxm": {
                "latency_ms_1thread_per_pair": oxm["latency_ms_1thread"]["int8"][
                    "median"
                ],
                "holdout_mid_int8_vs_torch": [
                    oxm["holdout_mid"]["int8"],
                    oxm["holdout_mid"]["torch"],
                ],
                "export": rel(a.oxm_export),
                "note": "the v12/v13 evaluations used the torch fp32 checkpoint; this is its int8 ONNX (KITTI holdout MiD 127.5 vs 126.1)",
            },
        },
        "sha256": {k: sha(OUT / k) for k in files},
        "sources": {
            "ladder_params / T3 / D5 / OX-M cue parameters": "protocols/protocol_v12.json (locked 511941b)",
            "L1": "protocols/protocol_v11_step2.json main checkpoints s17/s29/s41 -> scripts/139 ensemble export",
            "ekf_params": "config v8.kf + protocols/protocol_v8_ttc_kf.json (scripts/95 ekf_params)",
            "model choice": "results/v13/tables.md (Argoverse 2), user decision 2026-11-21",
            "depth calibration cadence": "calib_window = pipeline range.fusion_gp.offset_window (2000); min_dets = dtt.v12.ladder.MIN_DETS_PER_CAMERA",
        },
    }
    (OUT / "deploy.json").write_text(json.dumps(dep, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'deploy.json'}")


if __name__ == "__main__":
    main()
