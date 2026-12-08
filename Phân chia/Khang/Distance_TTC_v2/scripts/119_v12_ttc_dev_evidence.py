"""v12 part C, pre-lock: KITTI Tracking DEV evidence for the TTC comparisons that part B did not store as paired numbers
(T1-T0, T2-T1, OX-M - T2) and the same convention for T3-T2 / T4-T2, so that every TTC comparison of the acceptance rule has its KITTI
evidence in one place before nuScenes val is opened.

  /d/adas_work/.venv/Scripts/python.exe scripts/119_v12_ttc_dev_evidence.py --select-run outputs/<utc>_v12_select_track --depth-run outputs/<utc>_v12_select_depth
Reads: Tracking DEV sequences only (cfg v8.kf.dev_sequences). No nuScenes data, no KITTI Object val label, no B1-eval row.
Convention: v8.paired_mid (MiD paired on frames where both methods have an estimate, bootstrap over GT tracks, 2000 resamples, seed 17 of
scripts/75), on ALL DEV tracks (primary) and on the leakage-free tracks (sensitivity). OX-M (v10, s17) was trained on 6 of the 8 DEV sequences
(holdout 0005, 0008): the paired value on the two holdout sequences is reported next to it.
Output: outputs/<utc>_v12_dev_evidence/results.json"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir

CACHE = PROJECT_DIR / "outputs" / "_cache_v12"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


S95 = _load("script_95", "95_v11_ttc_depth.py")
S114 = _load("script_114", "114_v12_track_select.py")
M80, v8 = S95.M80, S95.v8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--select-run", required=True
    )  # outputs/<utc>_v12_select_track (D3/D4/T3/T4 parameters of part B)
    a = ap.parse_args()
    cfg = load_config()
    kf, tcfg = cfg["v8"]["kf"], cfg["ttc"]
    dev = kf["dev_sequences"]
    sel = json.loads((Path(a.select_run) / "results.json").read_text())
    t3, t4 = sel["T3_selected"], sel["T4_selected"]
    ekf_p = S95.ekf_params(cfg)
    methods = M80.base_methods(ekf_p)
    methods["T3"] = dict(
        kind="multi",
        p=ekf_p,
        cue="klt",
        sigma_scale=t3["sigma_scale"],
        sigma_floor=t3["sigma_floor"],
        gaps=t3["gaps"],
    )
    kl = pd.read_csv(CACHE / "tracking_klt.csv", dtype={"seq": str})
    kl = kl[np.isfinite(kl.logtau) & np.isfinite(kl.sd) & kl.seq.isin(dev)]
    klt = {
        (r.seq, int(r.frame), int(r.id), int(r.k)): (float(r.logtau), float(r.sd))
        for r in kl.itertuples()
    }
    pt = json.loads((PROJECT_DIR / "protocols" / "protocol_v10_ttc.json").read_text())
    oxm = pt["methods"]["OX-M"]
    methods["OX-M"] = dict(
        kind="multi",
        p=ekf_p,
        cue="oxm",
        sigma_scale=oxm["sigma_scale"],
        sigma_floor=oxm["sigma_floor"],
        gaps=oxm["gaps"],
    )
    cues = {"klt": klt, "oxm": M80.load_cue(PROJECT_DIR / pt["cue_runs"]["oxm"])}
    tabs, hours = M80.build(cfg, dev, methods, cues)
    # T4: HybridEKF with D4 depth (S114 pieces)
    P = json.loads((Path(sel["select_run"]) / "ladder_params.json").read_text())
    allseq = dev + kf["eval_sequences"]
    calib = {}
    for s in allseq:
        c = S95.tracking_calib(s)
        W, H = v8.img_wh(s)
        calib[s] = dict(c, W=W, H=H)
    lanes = S114.load_lanes()
    hz, _ = S114.horizon_series(
        allseq, lanes, calib, sel["d3"], sel["D3_window_selected"]
    )
    Q = S114.adapt_params(P, S114.build_det_table(allseq, calib, hz))
    from dtt.v12 import ladder as LD

    trk = {s: S95.yolo_boxes(s) for s in dev}
    b = pd.concat(
        [S114.rows_with_geometry(trk[s], s, calib, hz) for s in dev], ignore_index=True
    )
    z4, s4 = LD.depth_rungs(b, Q, ("D4",))["D4"]
    hd = b.assign(logz=np.log(z4), sig=s4)[
        ["seq", "frame", "id", "cls", "x1", "y1", "x2", "y2", "logz", "sig"]
    ]
    near = S95.near_table(dev)
    specs = S95.specs_for(
        ekf_p,
        1.0 / tcfg["fps"],
        hybrid={"T4": dict(kappa=t4["kappa"], floor=t4["floor"])},
    )
    tabs4, _ = S95.build_tabs(hd, dev, specs, cfg, near, "yolo_id")
    tabs["T4"] = tabs4["T4"]
    # leakage-free
    leak = json.loads(S95.LEAK_MANIFEST.read_text())
    excl = S95.expand(
        {(s, f) for s, fl in leak["matched_tracking_frames"].items() for f in fl}
    )
    ctabs, _ = S95.clean_tabs(tabs, excl, dev, tcfg)
    names = {
        "P0-box-ratio": "T0",
        "LS5": "T1",
        "EKF-h": "T2",
        "T3": "T3",
        "T4": "T4",
        "OX-M": "T4x",
    }
    out = dict(
        dev_sequences=dev,
        method_defs=dict(
            T0="P0-box-ratio",
            T1="LS5",
            T2="EKF-h",
            T3="T3 "
            + json.dumps(
                {k: t3[k] for k in ("name", "sigma_scale", "sigma_floor", "gaps")}
            ),
            T4="HybridEKF " + json.dumps(t4),
            OXM=pt["methods"]["OX-M"],
        ),
        mid_mean={
            m: v8.metrics(t, tcfg, kf, hours)["mid_mean"] for m, t in tabs.items()
        },
        n_tracks_all=int(tabs["EKF-h"].groupby(["seq", "track_id"]).ngroups),
        paired={},
    )
    comps = {
        "T1-T0": ("LS5", "P0-box-ratio"),
        "T2-T1": ("EKF-h", "LS5"),
        "T3-T2": ("T3", "EKF-h"),
        "T4-T2": ("T4", "EKF-h"),
        "OX-M-T2": ("OX-M", "EKF-h"),
    }
    for name, (n_, b_) in comps.items():
        out["paired"][name] = dict(
            all_dev=v8.paired_mid(tabs[n_], tabs[b_], cfg),
            leakage_free=v8.paired_mid(ctabs[n_], ctabs[b_], cfg),
        )
        print(name, out["paired"][name], flush=True)
    hold = ["0005", "0008"]
    ho = {m: t[t.seq.isin(hold)] for m, t in tabs.items()}
    out["paired"]["OX-M-T2"]["holdout_0005_0008"] = v8.paired_mid(
        ho["OX-M"], ho["EKF-h"], cfg
    )
    out["select_run"] = str(a.select_run)
    run = out_dir(cfg, "v12_dev_evidence")
    (run / "results.json").write_text(
        json.dumps(
            out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        ),
        encoding="utf-8",
    )
    print("wrote", run)


if __name__ == "__main__":
    main()
