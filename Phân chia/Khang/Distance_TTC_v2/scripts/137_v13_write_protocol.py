"""v13: write protocols/protocol_v13.json (the lock of the Argoverse 2 external test). Pure bookkeeping, reads no AV2 label.

  python scripts/137_v13_write_protocol.py --gt outputs/<utc>_v13_av2_gt --cache outputs/<utc>_v13_av2_cache \
      --selection outputs/<utc>_v13_dev/selection.json --oxs-export outputs/<utc>_oxs_export

Commit the file BEFORE running scripts/135_v13_eval.py --mode locked (its preflight checks that it is committed and that every
file hash below still matches)."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return Path(p).resolve().relative_to(REPO).as_posix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--oxs-export", required=True)
    a = ap.parse_args()
    sel = json.loads(Path(a.selection).read_text())
    gt_sum = json.loads((Path(a.gt) / "summary.json").read_text())
    oxs_run = REPO / sel["oxs_run"]
    files = {
        rel(p): sha(p)
        for p in [
            Path(a.gt) / "objects.csv",
            Path(a.gt) / "tracks.csv",
            Path(a.cache) / "det.csv",
            Path(a.cache) / "images.csv",
            Path(a.cache) / "lanes.jsonl",
            oxs_run / "best.pt",
            Path(a.oxs_export) / "oxs_int8.onnx",
            REPO / "protocols" / "v13_av2_logs.json",
            REPO / "protocols" / "protocol_v12.json",
        ]
    }
    code = {
        f: sha(REPO / f)
        for f in [
            "scripts/135_v13_eval.py",
            "scripts/120_v12_locked_eval.py",
            "src/dtt/v13/oxs.py",
            "src/dtt/v13/pairs.py",
            "src/dtt/v13/av2.py",
            "src/dtt/v12/evalkit.py",
            "src/dtt/v12/ladder.py",
            "src/dtt/ttc_multi.py",
        ]
    }
    margin_t, margin_d = 5.0, 0.005
    proto = {
        "name": "v13 external test: Argoverse 2 Sensor val (ring_front_center), TTC model T-M (EKF-h + OX-S) and the v12 ladder",
        "status": "locked",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_commit_when_written": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip(),
        "question": "Does the learned TTC cue (OX-S, trained on KITTI + nuScenes train, selected on KITTI holdout + nuScenes val) improve "
        "EKF-h on an unseen camera / city / frame rate, unlike OX-M (v12: repetition)? Second: do the v12 depth and TTC "
        "ladder conclusions hold on a third dataset?",
        "data": {
            "root": gt_sum["root"],
            "gt_run": rel(a.gt),
            "cache_run": rel(a.cache),
            "logs": "protocols/v13_av2_logs.json",
            "n_logs": gt_sum["n_logs"],
            "n_objects_gt": gt_sum["n_objects"],
            "camera": "ring_front_center 1550x2048, 20 Hz, radially distorted",
            "gt_definitions": "src/dtt/v13/av2.py docstring (z_near = min corner Z, ttc_gt = smoothed z_near / closing speed, +-1 s fit)",
            "population": "as v12 nuScenes: Car/Pedestrian/Cyclist(/Truck/Bus) in-image, z_near > 0.5 m, >= 1 LiDAR point (num_interior_pts); "
            "detector D1 conf >= 0.25, ByteTrack over keyframes + sweeps; TTC scored at annotation keyframes",
        },
        "rungs": {
            "T-M": {
                "desc": "MultiCueEKF (EKF-h) + OX-S cue (gap 1)",
                "oxs_run": sel["oxs_run"],
                "sigma_scale": sel["sigma_scale"],
                "sigma_floor": sel["sigma_floor"],
                "gaps": sel["gaps"],
                "selection": rel(a.selection),
                "dev_mid_primary_nuscenes_val": sel["dev_mid_primary"],
            },
            "others": "T0..T4, OX-M, D0..L2-int8, D5: exactly the v12 locked definitions (protocols/protocol_v12.json rungs / models)",
        },
        "comparisons": [
            {
                "new": "T-M",
                "base": "T2",
                "kind": "ttc",
                "rule": "primary",
                "margin": margin_t,
            },
            {
                "new": "T-M",
                "base": "T3",
                "kind": "ttc",
                "rule": None,
                "margin": margin_t,
            },
            {
                "new": "T-M",
                "base": "OX-M",
                "kind": "ttc",
                "rule": None,
                "margin": margin_t,
            },
            {
                "new": "T1",
                "base": "T0",
                "kind": "ttc",
                "rule": "replication",
                "margin": margin_t,
            },
            {
                "new": "T2",
                "base": "T1",
                "kind": "ttc",
                "rule": "replication",
                "margin": margin_t,
            },
            {
                "new": "T3",
                "base": "T2",
                "kind": "ttc",
                "rule": "replication",
                "margin": margin_t,
            },
            {
                "new": "T4",
                "base": "T2",
                "kind": "ttc",
                "rule": "replication",
                "margin": margin_t,
            },
            {
                "new": "OX-M",
                "base": "T2",
                "kind": "ttc",
                "rule": "replication",
                "margin": margin_t,
            },
            {
                "new": "D1",
                "base": "D0",
                "kind": "depth",
                "rule": "replication",
                "margin": margin_d,
            },
            {
                "new": "D2",
                "base": "D1",
                "kind": "depth",
                "rule": "replication",
                "margin": margin_d,
            },
            {
                "new": "D3",
                "base": "D2",
                "kind": "depth",
                "rule": "replication",
                "margin": margin_d,
            },
            {
                "new": "D4",
                "base": "D2",
                "kind": "depth",
                "rule": "replication",
                "margin": margin_d,
            },
            {
                "new": "L1",
                "base": "D2",
                "kind": "depth",
                "rule": "replication",
                "margin": margin_d,
            },
            {
                "new": "L2",
                "base": "D4",
                "kind": "depth",
                "rule": "replication",
                "margin": margin_d,
            },
            {
                "new": "L2",
                "base": "L1",
                "kind": "depth",
                "rule": None,
                "margin": margin_d,
            },
        ],
        "rule": {
            "primary": "T-M is ADOPTED as the pipeline 'model' TTC iff the AV2 cluster-bootstrap CI95 of MiD(T-M) - MiD(T2) (primary classes, "
            "D1 boxes) has upper bound < 0 ('accuracy'); upper bound < +5 MiD = 'non-inferior' (kept but not recommended over T3); "
            "otherwise negative result. No change after opening.",
            "replication": "label per comparison on AV2: CI upper < 0 accuracy, < margin non-inferior, else not shown. Descriptive; does not "
            "change the v12 adoption, it says whether each v12 label generalises to a third dataset.",
            "depth_condition": "yolo|z_near|primary (as v12 primary); z_center and GT-box conditions reported, df_exact NOT (no LiDAR)",
        },
        "bootstrap": {"cluster": "log", "n_boot": 2000, "seed": 17, "paired": True},
        "files_sha256": files,
        "code_sha256": code,
        "amendments": [],
    }
    out = REPO / "protocols" / "protocol_v13.json"
    out.write_text(json.dumps(proto, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
