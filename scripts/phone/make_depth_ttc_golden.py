"""Golden data for the AdasTest Kotlin depth/TTC port (app_test_protocol_v1, Task 4).

Runs the reference implementation online, frame by frame, on KITTI Tracking ground-truth 2D boxes:
  - Distance_TTC_v2 `dtt` (V2-M prior, ground plane, fuse_log, ttc_from_scale, ScaleEKF, Hysteresis) and
  - ADAS_Pipeline_v1 `adas.range_ttc.RangeTTC` + `adas.range_fusion.GroundFusion` (how the pipeline calls dtt online),
read with `git show` from the team repo (nothing is copied into this repo).
Writes one JSON with the inputs of every frame and, per object, V2-M Z, FUc Z + fuc_status, LS-5 TTC/level, EKF-h TTC/level/rate,
plus the parameter asset the app ships (`depth_ttc_v1.json`): priors, class map, FUc cue params, TTC/EKF settings, source sha256.

  python scripts/phone/make_depth_ttc_golden.py --repo <team repo> --dtt "E:/Đồ án/Distance_TTC_v2" \
      --kitti "E:/Đồ án/data/canonical/KITTI/Tracking/training" --seqs 0001 0005 0011 --max-frames 150
"""

import argparse
import copy
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REF_BRANCH = "origin/pipeline/exp-adas-v1-range-v7"
# detector class names of the app (BDD) -> KITTI prior class: ADAS_Pipeline_v1 config.yaml range.class_to_prior
CLASS_TO_PRIOR = {"car": "Car", "truck": "Truck", "bus": "Truck", "pedestrian": "Pedestrian", "rider": "Cyclist",
                  "motorcycle": "Cyclist", "bicycle": "Cyclist"}
# KITTI tracking GT type -> detector class used for the golden inputs (Van counts as car like the BDD detector)
GT_TO_DET = {"Car": "car", "Van": "car", "Truck": "truck", "Pedestrian": "pedestrian", "Cyclist": "rider"}
# ADAS_Pipeline_v1 exp/range-v7 config.yaml (ttc: block, range.fusion_gp: block), values copied verbatim
TTC_CFG = {"fps": 10.0, "window": 5, "max_ttc_s": 10.0, "warn_s": 2.7, "critical_s": 1.5, "min_closing_mps": 0.5,
           "kf": {"sigma_e": 1.5, "sigma_a": 10.0, "sa_min": 0.05, "sa_max": 1.0, "sigma_l0": 0.05, "sigma_r0": 0.5,
                  "gate_nis": 9.0, "max_skips": 3, "max_jump": 1.3, "max_gap_s": 0.25, "max_rT": 0.5, "min_age": 5,
                  "warn_off_s": 3.2, "critical_off_s": 1.8, "min_hold_s": 0.5}}
FUSION_CFG = {"offset_window": 2000, "offset_min_n": 200, "offset_ratio_range": [0.7, 1.4]}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_show(repo: str, spec: str) -> str:
    return subprocess.run(["git", "-C", repo, "show", spec], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def load_reference(repo: str, dtt_root: Path):
    """Import adas.range_ttc / adas.range_fusion of the pipeline branch next to dtt."""
    tmp = Path(tempfile.mkdtemp(prefix="adas_ref_"))
    pkg = tmp / "adas_ref"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for name in ("range_ttc.py", "range_fusion.py"):
        (pkg / name).write_text(git_show(repo, f"{REF_BRANCH}:src/adas/{name}"), encoding="utf-8")
    sys.path[:0] = [str(dtt_root / "src"), str(tmp)]
    from adas_ref.range_ttc import RangeTTC  # noqa: E402
    return RangeTTC


def read_calib_p2(path: Path) -> dict:
    for line in path.read_text().splitlines():
        if line.startswith("P2:"):
            p = [float(x) for x in line.split()[1:]]
            return {"fx": p[0], "cx": p[2], "fy": p[5], "cy": p[6]}
    raise ValueError(f"no P2 in {path}")


def png_size(path: Path) -> tuple:
    """(width, height) from the PNG header, no decoding."""
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def read_tracking_labels(path: Path) -> dict:
    """frame -> list of {track_id, cls, box} (GT 2D boxes of the classes the app ranges)."""
    out = {}
    for line in path.read_text().splitlines():
        t = line.split()
        if len(t) < 17 or t[2] not in GT_TO_DET:
            continue
        out.setdefault(int(t[0]), []).append(
            {"track_id": int(t[1]), "cls": GT_TO_DET[t[2]], "box": [float(t[6]), float(t[7]), float(t[8]), float(t[9])]})
    return out


def pipeline_cfg(dtt_root: Path, filt: str, cam_h: float) -> dict:
    return {"range": {"priors_json": str(dtt_root / "protocols/priors_near_v2m.json"), "class_to_prior": CLASS_TO_PRIOR,
                      "fusion_gp": dict(FUSION_CFG, enabled=True, protocol_json=str(dtt_root / "protocols/protocol_v6.json"),
                                        camera_height_m=cam_h)},
            "ttc": dict(copy.deepcopy(TTC_CFG), filter=filt)}


def num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def run_sequence(RangeTTC, dtt_root, seq_dir_labels, calib, img_h, frames, cam_h):
    """One online pass per filter; returns per-frame inputs + outputs."""
    out_frames = []
    runs = {f: RangeTTC(pipeline_cfg(dtt_root, f, cam_h), calib["fy"], calib["cy"]) for f in ("ls5", "ekf_h")}
    for fr in frames:
        objs = seq_dir_labels.get(fr, [])
        rec = {"frame": fr, "objects": [dict(o) for o in objs]}
        for filt, rt in runs.items():
            res = rt.update(fr, [dict(o) for o in objs], img_h=img_h)
            for o, r in zip(rec["objects"], res):
                o["v2m_z"] = num(r.get("z_v2m_m", r["z_m"]))
                o["fuc_z"] = num(r["z_m"])
                o["fuc_status"] = r.get("fuc_status")
                o[f"{filt}_ttc"] = num(r["ttc_s"])
                o[f"{filt}_level"] = int(r["level"])
                if filt == "ekf_h":
                    o["ekf_h_rate"] = num(r.get("ttc_rate"))
        out_frames.append(rec)
    return out_frames


def build_asset(dtt_root: Path) -> dict:
    proto = json.loads((dtt_root / "protocols/protocol_v6.json").read_text(encoding="utf-8"))
    priors = json.loads((dtt_root / "protocols/priors_near_v2m.json").read_text(encoding="utf-8"))
    pick = lambda p: {k: p[k] for k in ("bias", "a", "b", "sigma_min")}  # noqa: E731
    return {
        "version": "depth_ttc_v1",
        "sources": {"priors_near_v2m.json": sha256(dtt_root / "protocols/priors_near_v2m.json"),
                    "protocol_v6.json": sha256(dtt_root / "protocols/protocol_v6.json"),
                    "pipeline": f"{REF_BRANCH} config.yaml (ttc, range.fusion_gp, range.class_to_prior)"},
        "priors_m": priors["priors"],
        "class_to_prior": CLASS_TO_PRIOR,
        "fuc": {"cue_v2m": pick(proto["params"]["cue_params"]["v2m"]), "cue_gpc": pick(proto["params"]["cue_params"]["gpc"]),
                "camera_height_m": proto["config_ground"]["camera_height_m"],
                "horizon_offset_px": proto["config_ground"]["horizon_offset_px"], "gp_min_px": proto["config_ground"]["gp_min_px"],
                "gp_bottom_edge_px": proto["config_v6"]["gp_bottom_edge_px"],
                "min_det_box_h_px": proto["config_v6"]["min_det_box_h_px"], **FUSION_CFG},
        "ttc": TTC_CFG,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dtt", type=Path, required=True)
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", default=["0001", "0005", "0011"])
    ap.add_argument("--max-frames", type=int, default=150)
    ap.add_argument("--rejected-cam-h", type=float, default=3.3, help="extra pass with a wrong camera height -> offset_rejected")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--asset-out", type=Path, required=True)
    a = ap.parse_args()
    RangeTTC = load_reference(a.repo, a.dtt)
    asset = build_asset(a.dtt)
    golden = {"asset": asset, "sequences": []}
    for i, seq in enumerate(a.seqs):
        calib = read_calib_p2(a.kitti / "calib" / f"{seq}.txt")
        labels = read_tracking_labels(a.kitti / "label_02" / f"{seq}.txt")
        img_h = png_size(a.kitti / "image_02" / seq / "000000.png")[1]
        frames = list(range(min(a.max_frames, max(labels) + 1)))
        cam_h = asset["fuc"]["camera_height_m"] if i < len(a.seqs) - 1 else a.rejected_cam_h
        golden["sequences"].append({"seq": seq, "calib": calib, "img_h": img_h, "cam_h": cam_h,
                                    "frames": run_sequence(RangeTTC, a.dtt, labels, calib, img_h, frames, cam_h)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(golden, separators=(",", ":")), encoding="utf-8")
    a.asset_out.parent.mkdir(parents=True, exist_ok=True)
    a.asset_out.write_text(json.dumps(asset, indent=1), encoding="utf-8")
    objs = [o for s in golden["sequences"] for f in s["frames"] for o in f["objects"]]
    stat = {k: sum(1 for o in objs if o["fuc_status"] == k) for k in ("warmup", "fused", "offset_rejected")}
    lv = {f: {n: sum(1 for o in objs if o[f"{f}_level"] == n) for n in (0, 1, 2)} for f in ("ls5", "ekf_h")}
    print(json.dumps({"objects": len(objs), "fuc_status": stat, "levels": lv,
                      "ls5_ttc": sum(o["ls5_ttc"] is not None for o in objs), "ekf_ttc": sum(o["ekf_h_ttc"] is not None for o in objs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
