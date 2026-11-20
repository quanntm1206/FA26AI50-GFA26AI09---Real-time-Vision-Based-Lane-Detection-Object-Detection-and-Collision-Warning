"""v13: deploy bundle for the ADAS pipeline (dtt.v13.online): results/v13_deploy/{deploy.json, ladder_params.json, priors_near_v2m.json,
l2_int8.onnx, oxs_int8.onnx}. Every parameter is COPIED from a locked / selected source named in deploy.json["sources"].

  /d/adas_work/.venv/Scripts/python.exe scripts/136_v13_deploy_bundle.py --oxs-export outputs/<utc>_oxs_export --selection outputs/<utc>_v13_dev/selection.json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oxs-export", required=True)
    ap.add_argument("--selection", required=True)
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
    sel = json.loads(Path(a.selection).read_text(encoding="utf-8"))
    ox = json.loads((Path(a.oxs_export) / "oxs_meta.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "ladder_params.json": PROJECT_DIR / p12["ladder_params"]["path"],
        "priors_near_v2m.json": PROJECT_DIR / "protocols" / "priors_near_v2m.json",
        "l2_int8.onnx": Path(p12["models"]["l2"]["onnx"]["int8"]),
        "oxs_int8.onnx": Path(a.oxs_export) / "oxs_int8.onnx",
    }
    for dst, src in files.items():
        shutil.copyfile(src, OUT / dst)
    assert sha(OUT / "ladder_params.json") == p12["ladder_params"]["sha256"]
    assert sha(OUT / "l2_int8.onnx") == p12["models"]["l2"]["onnx"]["int8_sha256"]
    t3 = p12["rungs"]["T3"]
    d5 = p12["rungs"]["D5"]
    dep = {
        "about": "Deploy bundle of Khang's depth/TTC modules (v12 ladder + v13 OX-S), read by dtt.v13.online and ADAS_Pipeline_v1 range_ttc.",
        "ladder_params": "ladder_params.json",
        "priors_json": "priors_near_v2m.json",
        "l2_onnx": "l2_int8.onnx",
        "oxs_onnx": "oxs_int8.onnx",
        "ekf_params": s95.ekf_params(cfg),
        "depth": {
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
                "gate_nis": cfg["v10"]["cue"]["gate_nis"],
            },
            "model": {
                "cue": "oxs",
                "sigma_scale": sel["sigma_scale"],
                "sigma_floor": sel["sigma_floor"],
                "gaps": sel["gaps"],
                "gate_nis": cfg["v10"]["cue"]["gate_nis"],
            },
        },
        "oxs": {
            "p": ox["p"],
            "crop_pad": ox["crop_pad"],
            "min_box_px": ox["min_box_px"],
            "sigma_scale": ox["sigma_scale"],
        },
        "sha256": {k: sha(OUT / k) for k in files},
        "sources": {
            "ladder_params / L2 / T3 / D5": "protocols/protocol_v12.json (locked 511941b)",
            "ekf_params": "config v8.kf + protocols/protocol_v8_ttc_kf.json (scripts/95 ekf_params)",
            "OX-S": Path(a.oxs_export).resolve().relative_to(PROJECT_DIR).as_posix(),
            "T-M cue parameters": Path(a.selection).resolve().relative_to(PROJECT_DIR).as_posix(),
            "depth calibration cadence": "calib_window = pipeline range.fusion_gp.offset_window (2000); min_dets = dtt.v12.ladder.MIN_DETS_PER_CAMERA",
        },
    }
    (OUT / "deploy.json").write_text(json.dumps(dep, indent=1), encoding="utf-8")
    print(json.dumps(dep, indent=1))


if __name__ == "__main__":
    main()
