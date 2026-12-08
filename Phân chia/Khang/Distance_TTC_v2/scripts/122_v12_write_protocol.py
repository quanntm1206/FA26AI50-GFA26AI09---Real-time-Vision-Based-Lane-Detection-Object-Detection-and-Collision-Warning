"""v12 part C step 1: assemble protocols/protocol_v12.json (+ protocols/paper_numbers_v12.json) from the part-B draft, the part-B selection
results and the DEV TTC evidence (scripts/119). Verifies every sha256 of the draft on disk. Reads NO val / B1-eval / nuScenes-val value.

  /d/adas_work/.venv/Scripts/python.exe scripts/122_v12_write_protocol.py --select outputs/20261114T045217Z_v12_select --dev-evidence outputs/<utc>_v12_dev_evidence
Writes the two JSON files; the caller commits them, then writes and commits TEST_OPENED_v12_nuscenes.json, then runs scripts/120 --mode locked."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR

CODE_FILES = [
    "src/dtt/v12/ladder.py",
    "src/dtt/v12/l2.py",
    "src/dtt/v12/horizon.py",
    "src/dtt/v12/truncation.py",
    "src/dtt/v12/klt_scale.py",
    "src/dtt/v12/nusc.py",
    "src/dtt/v12/models_io.py",
    "src/dtt/v12/evalkit.py",
    "src/dtt/v11/baselines.py",
    "src/dtt/v11/head.py",
    "src/dtt/v11/ttc_depth.py",
    "src/dtt/ttc_kf.py",
    "src/dtt/ttc_multi.py",
    "src/dtt/fusion.py",
    "src/dtt/v6.py",
    "src/dtt/matching.py",
    "src/dtt/ttcnet/model.py",
    "src/dtt/ttcnet/data.py",
    "scripts/75_ttc_kf.py",
    "scripts/80_ttc_v10.py",
    "scripts/91_v11_baselines.py",
    "scripts/93_v11_head_train.py",
    "scripts/94_v11_step2_eval.py",
    "scripts/95_v11_ttc_depth.py",
    "scripts/114_v12_track_select.py",
    "scripts/120_v12_locked_eval.py",
]
PAPER = {
    "_about": "Hand-entered numbers quoted from DistFormer (Panariello et al., CVIU 2025; arXiv 2401.03191v2). Every other number in the v12 tables is read from result JSON files. AbsRel / delta1 stored as fractions, RMSE in metres.",
    "source": "arXiv 2401.03191v2 Tables 2,3,5, read 2026-11-14",
    "nuscenes_table2": {
        "protocol": "nuScenes, GT boxes, GT = camera z of the 3D box CENTRE (Li et al. 2022 export_kitti.py protocol); every learned method is trained ON nuScenes",
        "methods": {
            "SVR": {"abs_rel": 0.5765, "rmse": 19.18, "d1": 0.3249},
            "DisNet": {"abs_rel": 0.1847, "rmse": 8.270, "d1": 0.7660},
            "Zhu & Fang": {"abs_rel": 0.1495, "rmse": 7.507, "d1": 0.8454},
            "DistFormer (no MoM)": {"abs_rel": 0.1116, "rmse": 6.363, "d1": 0.9110},
            "DistFormer (+MoM)": {"abs_rel": 0.0813, "rmse": 5.092, "d1": 0.9533},
        },
    },
    "nuscenes_zero_shot_table5": {
        "protocol": "DistFormer +MoM trained on MOTSynth (synthetic), tested on nuScenes, Pedestrian only",
        "DistFormer (+MoM), MOTSynth -> nuScenes, Pedestrian": {"abs_rel": 0.1994},
    },
    "kitti_table3": {
        "protocol": "KITTI 3DOP val, GT boxes, GT = LiDAR p10 distance (DistFormer protocol); Car-only rows in protocols/paper_numbers_v11.json",
        "methods": {
            "SVR": {"abs_rel": 1.472},
            "IPM": {"abs_rel": 0.3900},
            "DisNet": {"abs_rel": 0.2530},
            "Zhu & Fang": {"abs_rel": 0.5410},
            "DepthAnythingV2-L": {"abs_rel": 0.2722},
            "DistFormer": {"abs_rel": 0.1039},
        },
        "car_only_source": "protocols/paper_numbers_v11.json distance_kitti_3dop.methods",
    },
}


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(
        ["git", *a], cwd=PROJECT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()


def ci(d):
    return dict(est=d["est"], lo=d["lo"], hi=d["hi"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", required=True)
    ap.add_argument("--dev-evidence", required=True)
    a = ap.parse_args()
    draft = json.loads(
        (PROJECT_DIR / "protocols" / "protocol_v12_draft.json").read_text()
    )
    sel = json.loads((PROJECT_DIR / a.select / "results.json").read_text())
    dev = json.loads((PROJECT_DIR / a.dev_evidence / "results.json").read_text())
    # ---- sha256 verification of the draft against disk
    files = {}

    def reg(key, path, want=None):
        p = Path(path)
        p = p if p.is_absolute() else PROJECT_DIR / p
        got = sha256(p)
        assert want is None or got == want, (
            f"{key}: sha256 on disk {got} != draft {want}"
        )
        files[key] = dict(path=str(path), sha256=got)

    d = draft["data"]
    reg("kitti_train_split", d["object_train_split"], d["object_train_split_sha256"])
    reg(
        "objects_csv_kitti_v11_gt_A1",
        "outputs/20261112T141711Z_v11_gt_A1/objects.csv",
        d["objects_csv_sha256"],
    )
    for k, v in d["cached_detections"]["sha256"].items():
        reg(k, f"outputs/_cache_v12/{k}", v)
    for k, v in d["cached_lanes"]["sha256"].items():
        reg(k, f"outputs/_cache_v12/{k}", v)
    for k, v in d["cached_klt"]["sha256"].items():
        reg(k, f"outputs/_cache_v12/{k}", v)
    reg(
        "d1_onnx",
        draft["models"]["d1_onnx"]["path"],
        draft["models"]["d1_onnx"]["sha256"],
    )
    reg(
        "clrnet_r18_onnx",
        draft["models"]["clrnet_r18_onnx"]["path"],
        draft["models"]["clrnet_r18_onnx"]["sha256"],
    )
    for s, v in draft["models"]["l2"]["checkpoints"].items():
        reg(f"l2_{s}", v["path"], v["sha256"])
    reg(
        "l2_int8_onnx",
        draft["models"]["l2"]["onnx"]["int8"],
        draft["models"]["l2"]["onnx"]["int8_sha256"],
    )
    reg(
        "l2_fp32_onnx",
        draft["models"]["l2"]["onnx"]["fp32"],
        draft["models"]["l2"]["onnx"]["fp32_sha256"],
    )
    reg(
        "ladder_params",
        draft["ladder_params"]["path"],
        draft["ladder_params"]["sha256"],
    )
    p11 = json.loads(
        (PROJECT_DIR / "protocols" / "protocol_v11_step2.json").read_text()
    )
    for k, v in p11["checkpoints"].items():
        if k.startswith("main_"):
            reg(f"v11_head_{k}", v["path"], v["sha256"])
    reg("v11_fuc_fit_near", "outputs/_cache_v11_ttcdepth/fuc_fit_near.pkl")
    oxm_path = "outputs/20261110T115702Z_ttcnet_mobilenetv4_conv_small_s17/best.pt"
    reg("oxm_s17_best", oxm_path)
    reg(
        "oxm_s17_cue_kitti",
        "outputs/20261110T115702Z_ttcnet_mobilenetv4_conv_small_s17/tracking_box_logtau.csv",
    )
    reg("oxm_int8_onnx", "outputs/20261110T123018Z_ttcnet_export/oxm_int8.onnx")
    sc = json.loads((PROJECT_DIR / "protocols" / "v12_nusc_scenes.json").read_text())
    reg("nusc_scenes", "protocols/v12_nusc_scenes.json")
    reg("nusc_splits_official", "protocols/v12_nusc_splits_official.json")
    nu_gt, nu_ca = (
        "outputs/20261114T042908Z_v12_nusc_gt",
        "outputs/20261114T042529Z_v12_nusc_cache",
    )
    for f in ("objects.csv", "tracks.csv"):
        reg(f"nusc_gt_{f}", f"{nu_gt}/{f}")
    for f in ("det.csv", "lanes.jsonl", "images.csv"):
        reg(f"nusc_cache_{f}", f"{nu_ca}/{f}")
    # ---- committed copy of the DEV TTC evidence (the outputs/ folder is not under git)
    (PROJECT_DIR / "protocols" / "v12_dev_ttc_evidence.json").write_text(json.dumps(dev, indent=1), encoding="utf-8")
    reg("dev_ttc_evidence", "protocols/v12_dev_ttc_evidence.json")
    # ---- paper numbers
    pp = PROJECT_DIR / "protocols" / "paper_numbers_v12.json"
    pp.write_text(json.dumps(PAPER, indent=1), encoding="utf-8")
    reg("paper_numbers_v12", "protocols/paper_numbers_v12.json")
    # ---- comparisons with the KITTI evidence of part B (verbatim) + DEV TTC evidence
    dpair = sel["depth"]["paired_deltas_vs_previous_rung"]
    ev_depth = lambda k: dict(
        source=f"{a.select}/results.json depth.paired_deltas_vs_previous_rung['{k}'] (KITTI Object TRAIN, 5-fold dHash-cluster OOF, D1 boxes, GT = z_near, bootstrap over dHash clusters)",
        n=dpair[k]["n"],
        metric="abs_rel",
        **ci(dpair[k]["abs_rel"]),
    )  # noqa: E731
    l2p = sel["l2_cv"]["paired"]
    ev_l2 = lambda k, note: dict(
        source=f"{a.select}/results.json l2_cv.paired['{k}'] (KITTI Object TRAIN 5-fold OOF, GT boxes, GT = z_near, clean condition)",
        note=note,
        n=l2p[k]["n"],
        metric="abs_rel",
        **ci(l2p[k]["abs_rel"]),
    )  # noqa: E731
    d5 = sel["track"]["paired_deltas_dev_clean"]["D5-D4|clean"]
    dp = dev["paired"]

    def ev_ttc(name, src_note):
        return dict(
            source=f"{a.dev_evidence}/results.json paired['{name}'].all_dev (KITTI Tracking DEV, all 8 sequences, v8.paired_mid, bootstrap over GT tracks)"
            + src_note,
            n=dp[name]["all_dev"]["n"],
            metric="mid_x1e4",
            est=dp[name]["all_dev"]["est"],
            lo=dp[name]["all_dev"]["ci95"][0],
            hi=dp[name]["all_dev"]["ci95"][1],
        )

    sens = lambda name: {
        "leakage_free_dev_tracks": dict(
            est=dp[name]["leakage_free"]["est"],
            lo=dp[name]["leakage_free"]["ci95"][0],
            hi=dp[name]["leakage_free"]["ci95"][1],
            n=dp[name]["leakage_free"]["n"],
        )
    }  # noqa: E731
    comps = [
        dict(
            new="D1",
            base="D0",
            kind="depth",
            kitti_evidence=ev_depth("D1-D0|yolo|z_near"),
        ),
        dict(
            new="D2",
            base="D1",
            kind="depth",
            kitti_evidence=ev_depth("D2-D1|yolo|z_near"),
        ),
        dict(
            new="D3",
            base="D2",
            kind="depth",
            note="D3 (lane VP horizon) was NOT kept by the KITTI selection; scored for completeness",
            kitti_evidence=ev_depth("D3-D2|yolo|z_near"),
        ),
        dict(
            new="D4",
            base="D2",
            kind="depth",
            note="D3 not kept, D4 builds on D2 (horizon source cy)",
            kitti_evidence=ev_depth("D4-D2|yolo|z_near"),
        ),
        dict(
            new="D5",
            base="D4",
            kind="depth",
            note="track-level (sequences only): HybridEKF on ln Z; KITTI evidence = Tracking DEV leakage-free tracks, AbsRel z_near",
            kitti_evidence=dict(
                source=f"{a.select}/results.json track.paired_deltas_dev_clean['D5-D4|clean']",
                n=d5["n"],
                metric="abs_rel",
                **ci(d5["abs_rel"]),
            ),
        ),
        dict(
            new="L1",
            base="D2",
            kind="depth",
            note="L1 = locked v11 FUc+R head (3-seed ensemble) on the v11 FUc base; KITTI evidence is the PROXY L1ref-D2 (v11 head recipe retrained on z_near targets in part B, GT boxes): the locked v11 head has no KITTI-train OOF number",
            kitti_evidence=ev_l2("L1ref-D2|clean|z_near", "proxy for the locked L1"),
        ),
        dict(
            new="L2",
            base="D4",
            kind="depth",
            note="L2-aug = camera-invariant head, 3-seed ensemble; KITTI evidence uses GT boxes (the L2 CV was run with GT boxes only)",
            kitti_evidence=ev_l2("L2-aug-base|clean|z_near", "base = D4"),
        ),
        dict(
            new="L2",
            base="L1",
            kind="depth",
            note="KITTI evidence: L2-aug minus L1ref (retrained v11 recipe), clean condition, GT boxes; under the camera stress conditions of part B L2 is better",
            kitti_evidence=ev_l2("L2-aug-L1ref|clean|z_near", "base = L1ref proxy"),
        ),
        dict(
            new="T1",
            base="T0",
            kind="ttc",
            kitti_evidence=ev_ttc("T1-T0", ""),
            kitti_evidence_sensitivity=sens("T1-T0"),
        ),
        dict(
            new="T2",
            base="T1",
            kind="ttc",
            kitti_evidence=ev_ttc("T2-T1", ""),
            kitti_evidence_sensitivity=sens("T2-T1"),
        ),
        dict(
            new="T3",
            base="T2",
            kind="ttc",
            kitti_evidence=ev_ttc(
                "T3-T2", "; equals part B T3_vs_EKFh_paired -19.20 [-24.33, -14.11]"
            ),
            kitti_evidence_sensitivity=sens("T3-T2"),
        ),
        dict(
            new="T4",
            base="T2",
            kind="ttc",
            kitti_evidence=ev_ttc(
                "T4-T2", "; part B listed all tracks -1.25 and leakage-free -0.08"
            ),
            kitti_evidence_sensitivity=sens("T4-T2"),
        ),
        dict(
            new="OX-M",
            base="T2",
            kind="ttc",
            note="OX-M v10 zero-shot on nuScenes; on KITTI DEV it is IN-SAMPLE for 6 of 8 sequences (holdout 0005, 0008 reported in the evidence json)",
            kitti_evidence=ev_ttc("OX-M-T2", ""),
            kitti_evidence_sensitivity=dict(
                sens("OX-M-T2"),
                holdout_0005_0008=dict(
                    est=dp["OX-M-T2"]["holdout_0005_0008"]["est"],
                    lo=dp["OX-M-T2"]["holdout_0005_0008"]["ci95"][0],
                    hi=dp["OX-M-T2"]["holdout_0005_0008"]["ci95"][1],
                    n=dp["OX-M-T2"]["holdout_0005_0008"]["n"],
                ),
            ),
        ),
    ]
    rungs = {k: draft["rungs"][k] for k in ("D0", "D1", "D2", "D3", "D4", "D5")}
    rungs["T0"], rungs["T1"], rungs["T2"] = (
        "P0 box-height ratio of 2 frames",
        "LS5: least-squares slope of ln h over 5 frames",
        "EKF-h (v8 locked params, config v8.kf + protocols/protocol_v8_ttc_kf.json)",
    )
    rungs["T3"] = dict(
        draft["rungs"]["T3"], desc="MultiCueEKF with the KLT scale cue (gap 1)"
    )
    rungs["T4"] = draft["rungs"]["T4"]
    rungs["OXM"] = dict(
        desc="v10 OX-M (Siamese MobileNetV4-S crop net, seed 17) as MultiCueEKF cue, zero-shot on nuScenes",
        **{
            k: v
            for k, v in json.loads(
                (PROJECT_DIR / "protocols" / "protocol_v10_ttc.json").read_text()
            )["methods"]["OX-M"].items()
        },
        weights=oxm_path,
        weights_note="torch fp32 best.pt (the cue of the v10 runs); int8 ONNX export exists (holdout MiD 127.5 vs 126.1) and is not used here",
    )
    rungs["L1"] = (
        "v11 FUc+R: 3-seed ensemble of the locked v11 step-2 checkpoints (protocol_v11_step2.json) on the v11 FUc base (near-face FUc fit, camera offsets self-calibrated label-free on the new camera)"
    )
    rungs["L2"] = dict(
        draft["models"]["l2"],
        desc="L2-aug 3-seed ensemble (mean r_hat), base D4; int8 s17 ONNX scored as an extra row 'L2-int8'",
    )
    rungs["L2"]["onnx"] = dict(
        draft["models"]["l2"]["onnx"], int8_rel=draft["models"]["l2"]["onnx"]["int8"]
    )
    head = git("rev-parse", "HEAD")
    proto = {
        "name": "v12 part C: improvement ladder, KITTI -> nuScenes external test (locked before nuScenes val, KITTI Object val and B1-eval were scored)",
        "status": "LOCKED at the commit of this file; TEST_OPENED_v12_nuscenes.json follows",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "code_commit_when_written": head,
        "draft": "protocols/protocol_v12_draft.json (part B, selection on KITTI train / Tracking DEV only)",
        "selection_run": a.select,
        "dev_evidence_run": a.dev_evidence,
        "dev_evidence_file": "protocols/v12_dev_ttc_evidence.json",
        "plan": "~/.claude/plans/b-n-ang-hi-u-sai-delegated-token.md",
        "rungs": rungs,
        "ladder_params": draft["ladder_params"],
        "models": {k: v for k, v in draft["models"].items()},
        "comparisons": comps,
        "rule": {
            "text": "A rung is ADOPTED iff the KITTI paired delta CI95 upper bound < 0 AND the nuScenes paired delta CI95 upper bound < margin. Labels: accuracy (KITTI hi < 0 and nuScenes hi < 0); non-inferior (KITTI hi < 0, 0 <= nuScenes hi < margin); repetition (KITTI hi < 0, nuScenes hi >= margin); no KITTI gain (KITTI hi >= 0). Delta = new - base, negative = better.",
            "margin_abs_rel": 0.005,
            "margin_mid": 5.0,
            "primary_condition": "nuScenes val, YOLOv8s D1 boxes (deployment), GT = z_near (near face), classes Car/Pedestrian/Cyclist; for TTC the same classes, D1 + ByteTrack tracks. df_exact (LiDAR p10), GT boxes and 'all mapped classes' are reported alongside and printed as alternative decisions.",
            "kitti_evidence": "the numbers stored in each comparison (part-B selection runs); not recomputed in the locked run. Depth: KITTI Object train OOF (D1 boxes, z_near) except L-rungs (GT boxes, clean) and D5 (Tracking DEV leakage-free). TTC: Tracking DEV all tracks, leakage-free tracks as sensitivity.",
        },
        "data": {
            "kitti_object_val": "protocols/split_3dop/val.txt, head population (df_exact > 0, 6 prior classes, z_near > 0.5), GT columns z_near and df_exact of outputs/20261112T141711Z_v11_gt_A1/objects.csv; descriptive (opened several times in v11)",
            "kitti_b1_eval": "Tracking sequences cfg v8.kf.eval_sequences, D1 + ByteTrack tracks (ADAS_Pipeline_v1 E1 cache), GT = near-face TTC of frames_near_V2M.csv; descriptive",
            "nuscenes": {
                "scenes_file": "protocols/v12_nusc_scenes.json",
                "root_note": "root read from the scenes file, env NUSC_ROOT overrides",
                "gt_run": nu_gt,
                "cache_run": nu_ca,
                "val_scenes": sc["val_scenes"]
                if isinstance(sc["val_scenes"][0], str)
                else [s["scene"] for s in sc["val_scenes"]],
                "n_val_scenes": sc["counts"]["val"]["n_scenes"],
                "split": "official nuScenes val scenes available in blob 01 (23 of 150); CAM_FRONT only",
            },
            "nusc_depth_objects": "class in Car/Pedestrian/Cyclist/Truck/Bus (Bus -> prior class Truck; 'primary' = Car/Pedestrian/Cyclist), projected box clipped to the image, z_near > 0.5 m AND df_exact > 0 (>= 1 LiDAR point in the 3D box) so that all GT definitions are scored on the same objects; no truncation / visibility / LiDAR-count filter. 'all' = primary + Truck/Bus. Excluded: Other (cones, barriers), ConstrVeh, Trailer.",
            "yolo_matching": "same one-to-one greedy IoU matching as v11 / part B (dtt.v6.match_dets), IoU >= 0.5 (config yolo.match_iou) between the GT box of the object and the cached D1 detections (conf >= 0.25, mapped classes); unmatched objects are not scored in the YOLO conditions",
            "detector_conf": "cached nuScenes detections stored with conf >= 0.1; scoring uses conf >= 0.25 (pipeline detector.conf, as the KITTI caches)",
        },
        "gt_definitions": {
            "z_near": "camera z of the nearest face of the 3D box (primary, acceptance rule)",
            "df_exact": "DistFormer-style LiDAR distance: 10th percentile (by height) of the LiDAR points inside the box (secondary)",
            "z_center": "camera z of the 3D box centre; paper condition (DistFormer Table 2 protocol)",
        },
        "paper_condition": {
            "boxes": "GT boxes",
            "gt": "z_center",
            "prediction": "Z_near_pred + 0.5 * L_prior(class); L_prior = median 3D box length per class of KITTI Object TRAIN labels (dtt dim_l; computed in the run and stored in results.json l_prior_kitti_train); a crude conversion (yaw ignored)",
            "paper_numbers": "protocols/paper_numbers_v12.json; all learned rows are trained on nuScenes, only the zero-shot MOTSynth row is comparable to our zero-shot setting",
        },
        "self_calibration_nuscenes": {
            "what": "label-free per-camera ground-cue offset of D2/D3/D4 (LD.self_calibrate) and of the v11 FUc (gp_offsets, same guard) from the D1 detections (conf >= 0.25) of the val scenes' CAM_FRONT images (keyframes + sweeps); guard >= 200 usable detections, else offset 0; cue bias / sigma(Z) and class priors stay the KITTI-train values; no label is read; the fitted offsets are stored in results.json nusc_depth.selfcal",
        },
        "ttc_nuscenes": {
            "tracker": "ultralytics BYTETracker (bytetrack.yaml defaults of the installed ultralytics 8.4.171, track_buffer 30), the tracker ADAS_Pipeline_v1 / the KITTI Tracking caches use, fed with the cached D1 ONNX detections conf >= 0.25 (all 10 BDD classes, then traffic light / sign / train dropped); one tracker per scene over keyframes + sweeps (~12 Hz) in time order; filter time = real image timestamps",
            "scoring": "at keyframes: track boxes matched one-to-one (IoU >= 0.5) to the GT objects (mapped classes, projected boxes) of that keyframe; the GT TTC is outputs/20261114T042908Z_v12_nusc_gt/tracks.csv ttc_gt of the matched instance, rows with ttc_gt undefined are not scored",
            "metrics": "MiD x1e4 = |ln(1 - dt r) - ln(1 - dt / TTC_gt)| with dt = 0.1 s (KITTI convention on both datasets), GT TTC in (dt, 10 s] (config ttc.max_ttc_s), raw rate with r dt < 0.95; RTE median % and bins 0-3 / 3-6 / 6-20 s on every approaching row with an estimate; coverage = scored / GT-approaching rows",
            "false_alerts": "omitted on nuScenes: GT is 2 Hz keyframes, continuous GT warning events (and an ego corridor) cannot be defined; reported on KITTI B1-eval with the existing Hysteresis (warn 2.7 s, critical 1.5 s)",
            "T1": "LS5 = least-squares slope of ln h over 5 CONSECUTIVE images with the real image timestamps (nuScenes images are 0.05 / 0.10 s apart), same end-point correction as dtt.ttc_kf.WindowLS",
        },
        "bootstrap": {
            "unit": "nuScenes: scene (23 clusters); KITTI Object val: dHash cluster; B1-eval: GT track",
            "seed": 17,
            "n": 2000,
            "paired": True,
        },
        "latency_ms_cpu_1thread": dict(
            draft["latency_ms_cpu_1thread"],
            v11_head_int8_ms=None,
            oxm_int8_median_ms=2.6298000011593103,
            source="copied from the part-B draft (protocol_v12_draft.json) and outputs/20261110T123018Z_ttcnet_export/oxm_meta.json; L1 latency see outputs/20261112T151022Z_v11_head_final/final.json",
        ),
        "files_sha256": files,
        "code_sha256": {f: sha256(PROJECT_DIR / f) for f in CODE_FILES},
        "amendments": [],
    }
    proto["latency_ms_cpu_1thread"]["v11_head_int8_ms"] = json.loads(
        (PROJECT_DIR / "outputs/20261112T151022Z_v11_head_final/final.json").read_text()
    )["latency"]["int8"]["mean_ms"]
    (PROJECT_DIR / "protocols" / "protocol_v12.json").write_text(
        json.dumps(proto, indent=1), encoding="utf-8"
    )
    print(
        "wrote protocols/protocol_v12.json,",
        len(files),
        "files hashed,",
        len(CODE_FILES),
        "code files",
    )


if __name__ == "__main__":
    main()
