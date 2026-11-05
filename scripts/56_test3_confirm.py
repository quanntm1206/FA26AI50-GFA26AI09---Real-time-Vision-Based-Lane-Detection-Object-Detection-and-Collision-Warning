"""v6 step 8: THIRD and only v6 opening of KITTI Object Test (day D3). Scores the methods frozen in protocols/protocol_v6.json.

  /d/adas_work/.venv/Scripts/python.exe scripts/56_test3_confirm.py --open-test-3rd

Refuses unless: the flag is given, outputs/TEST_OPENED_3rd.json does not exist, the working tree is clean (untracked
.claude/ allowed) and the protocol is committed. The lock file is written BEFORE any Test label or image is read.
Nothing is fitted here: H, depth ROI, frame-scale rule and cue bias/sigma all come from the protocol."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import frame_clusters, load_script
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.fm_depth import DepthModel, roi_columns
from dtt.metrics import (
    bin_labels,
    bin_names,
    bootstrap_diff_clustered,
    bootstrap_mean_clustered,
    per_object_value,
)
from dtt.v6 import box_rows, cues, detections, match_dets, methods, test_objects

V2_ASIS = "outputs/20261028T060235Z_distance_val_yolo/priors_eff.json"
TEST2 = dict(
    abs_rel=0.0781, n=1247
)  # Test #2, V2 (H_eff), centre reference, YOLO boxes (report §2.1)


def git(*a):
    return subprocess.run(
        ["git", *a], cwd=PROJECT_DIR, capture_output=True, text=True, check=True
    ).stdout


def preflight(cfg, lock):
    if lock.exists():
        sys.exit(f"REFUSED: {lock.name} exists, the third opening has been used")
    dirty = [
        l
        for l in git("status", "--porcelain").splitlines()
        if not l.startswith("?? .claude/")
    ]
    if dirty:
        sys.exit("REFUSED: working tree not clean:\n" + "\n".join(dirty))
    proto_path = cfg["v6"]["protocol_path"]
    commit = git("log", "-1", "--format=%H %cI", "--", proto_path).strip()
    if not commit:
        sys.exit("REFUSED: protocol not committed")
    return commit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open-test-3rd", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    v6, dec = cfg["v6"], cfg["v6"]["decision"]
    if not args.open_test_3rd:
        sys.exit("REFUSED: pass --open-test-3rd")
    lock = path_of(cfg, "outputs") / v6["test_lock"]
    proto_commit = preflight(cfg, lock)
    proto = json.loads((PROJECT_DIR / v6["protocol_path"]).read_text())
    lodo = json.loads((latest_run(cfg, "lodo_v6") / "lodo_v6.json").read_text())
    assert lodo["cand"] == proto["frozen_methods"]["cand"], (
        "LODO run is for another CAND"
    )
    # every run and setting used below must be the one frozen in the protocol
    assert latest_run(cfg, "select_v6").name == proto["select_run"], "latest select_v6 run is not the protocol's"
    assert lodo["protocol_select_run"] == proto["select_run"] and lodo["fm_cache_run"] == proto["fm_cache_run"], "LODO run not tied to the protocol"
    assert dec == proto["gates"], "decision gates differ from the protocol"
    assert {k: v for k, v in v6.items() if k != "decision"} == proto["config_v6"], "config v6 differs from the protocol"
    assert dict(camera_height_m=cfg["camera_height_m"], horizon_offset_px=cfg["horizon_offset_px"], gp_min_px=cfg["gp_min_px"]) == proto["config_ground"]
    old_locks = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path_of(cfg, "outputs").glob("TEST_OPENED*.json")
    }
    from dtt.split import load_split

    split = load_split(latest_run(cfg, "split") / "split.json")
    frames = sorted(f for f, v in split.items() if v["split"] == "test")
    lock.write_text(
        json.dumps(
            dict(
                opened_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                opening="third (v6)",
                protocol_commit=proto_commit,
                head=git("rev-parse", "HEAD").strip(),
                test_frames=len(frames),
                test_frames_sha256=hashlib.sha256(
                    "\n".join(frames).encode()
                ).hexdigest(),
                methods=proto["frozen_methods"],
                previous_locks_sha256=old_locks,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Test #3 opened, lock written:", lock, flush=True)

    # ---- data (Test only)
    kept, frames_t = test_objects(cfg)
    assert frames_t == frames
    det = detections(cfg, frames)
    cols = roi_columns(v6["fm_rois"], v6["fm_percentiles"])
    model = DepthModel(cfg)
    assert (
        model.weights_sha256()
        == json.loads((latest_run(cfg, "select_v6") / "select_v6.json").read_text())[
            "fm_weights_sha256"
        ]
    )
    det_fm, gt_fm, ms = load_script("50_fm_cache.py").run_frames(
        cfg, model, frames, det, kept
    )
    det = det.merge(det_fm, on=["frame", "det_idx"], how="left")
    objs = match_dets(kept, det, cfg["yolo"]["match_iou"])
    clusters = frame_clusters(cfg, frames)
    n_b, seed = dec["bootstrap_n"], cfg["seed"]
    prm = proto["params"]
    Q = dict(H=prm["H"], fm_col=prm["fm_col"], ss_min=prm["ss_min"])
    from dtt.v6 import camera_key, camera_offsets
    cams = set(camera_key(objs.fy, objs.cy).tolist())
    assert cams <= set(camera_offsets(det, Q["H"], Q["fm_col"], cfg)), "a Test camera has no detections for its offset"
    P = prm["cue_params"]
    cand = proto["frozen_methods"]["cand"]
    asis = json.loads((PROJECT_DIR / V2_ASIS).read_text())["priors"]
    b1 = cfg["prior_fixed_h"]
    edges = cfg["distance_bins_m"]

    # ---- reproduction check: Test #2 number (V2 H_eff, centre reference, YOLO boxes)
    oc = objs[objs.matched].reset_index(drop=True)
    bc = box_rows(oc, "yolo", gt_fm, det_fm, cols)
    zc = oc.Z.to_numpy()
    v2_center = float(
        np.mean(
            np.abs(bc.fy * np.array([asis[c] for c in bc.cls]) / (bc.y2 - bc.y1) - zc)
            / zc
        )
    )
    repro = dict(
        abs_rel=v2_center,
        n=int(len(zc)),
        test2=TEST2,
        ok=bool(abs(v2_center - TEST2["abs_rel"]) < 5e-5 and len(zc) == TEST2["n"]),
    )
    print("reproduction of Test #2:", repro, flush=True)

    # ---- near reference
    on = objs[objs.matched & objs.near_ok].reset_index(drop=True)
    z, cl = on.z_near.to_numpy(), on.frame.map(clusters).to_numpy()
    res = {}
    for boxes in ("yolo", "gt"):
        b = box_rows(on, boxes, gt_fm, det_fm, cols)
        m = methods(cues(b, det, Q, cfg), P)
        h = (b.y2 - b.y1).to_numpy(float)
        m["V2-asis"] = b.fy.to_numpy(float) * np.array([asis[c] for c in b.cls]) / h
        m["B1"] = b.fy.to_numpy(float) * np.array([b1[c] for c in b.cls]) / h
        ab = {k: per_object_value(p, z, "abs_rel") for k, p in m.items()}
        bins = bin_labels(z, edges)
        cls = b.cls.to_numpy()
        res[boxes] = {
            k: dict(
                abs_rel=bootstrap_mean_clustered(ab[k], cl, n_b, seed),
                bias=bootstrap_mean_clustered(
                    per_object_value(m[k], z, "bias"), cl, n_b, seed
                ),
                minus_V2M=bootstrap_diff_clustered(ab[k], ab["V2-M"], cl, n_b, seed)
                if k != "V2-M"
                else None,
                by_bin={
                    bn: dict(
                        n=int((bins == bn).sum()),
                        abs_rel=float(ab[k][bins == bn].mean()),
                    )
                    for bn in bin_names(edges)
                    if (bins == bn).any()
                },
                by_class={
                    c: dict(
                        n=int((cls == c).sum()), abs_rel=float(ab[k][cls == c].mean())
                    )
                    for c in sorted(set(cls))
                },
            )
            for k in m
        }
        if boxes == "yolo":
            lo, hi = dec["g4_near_bin_m"]
            near_bin = (z >= lo) & (z < hi)
            g4_diff = float(ab[cand][near_bin].mean() - ab["V2-M"][near_bin].mean())
    prim = res["yolo"][cand]["minus_V2M"]
    sel = json.loads((latest_run(cfg, "select_v6") / "select_v6.json").read_text())
    geometric = cand in ("GP", "FU", "GPc", "FUc")
    gates = dict(
        G1=bool(prim["hi"] < 0),
        G2=bool(prim["est"] <= -dec["g2_min_improvement"]),
        G3=bool(lodo["g3_pass"]),
        G4=bool(g4_diff <= dec["g4_max_worse"]),
        G5=bool(sel["latency_geometry_ms"]["p95"] < dec["g5_p95_ms_per_object"])
        if geometric
        else "PC only (depth model)",
    )
    adopt = all(v is True for k, v in gates.items() if k != "G5") and (
        gates["G5"] is True or not geometric
    )
    run = out_dir(cfg, "test3_confirm")
    write_json(
        run / "test3_confirm.json",
        dict(
            protocol_commit=proto_commit,
            lock=str(lock),
            cand=cand,
            n_near=int(len(z)),
            n_frames=len(frames),
            n_filtered=int(len(kept)),
            n_matched=int(objs.matched.sum()),
            reproduction=repro,
            primary=prim,
            g4_near_bin_diff=g4_diff,
            gates=gates,
            adopt_cand=adopt,
            results=res,
            fm_ms_per_image=float(np.mean(ms[1:] or ms)),
            not_scored=proto["frozen_methods"]["not_scored"],
        ),
        cfg,
        n_samples=len(z),
        seed=seed,
    )
    for k, v in gates.items():
        print(f"{k}: {'PASS' if v is True else ('FAIL' if v is False else v)}")
    print(
        f"primary {cand} - V2-M = {prim['est']:+.4f} [{prim['lo']:+.4f}; {prim['hi']:+.4f}]; adopt CAND: {adopt}"
    )
    print(
        "near YOLO AbsRel:",
        {k: round(v["abs_rel"]["est"], 4) for k, v in res["yolo"].items()},
    )
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
