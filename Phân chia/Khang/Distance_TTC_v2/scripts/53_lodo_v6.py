"""v6 step 5 (gate G3): leave-one-day-out for CAND vs V2-M, with the hyper-parameters frozen in protocols/protocol_v6.json.

  /d/adas_work/.venv_paper/Scripts/python.exe scripts/53_lodo_v6.py

Fold = one of the non-test days (D1, D2, D4). Fit H and the cue bias/sigma on the other two days (all their objects, YOLO
boxes), score the held-out day (near reference, YOLO boxes). The Test day is never read."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import load_script, ref_height
from dtt.config import PROJECT_DIR, load_config, out_dir, write_json
from dtt.fm_depth import roi_columns
from dtt.metrics import bootstrap_diff, bootstrap_mean, per_object_value
from dtt.v6 import cues, fit_cues, methods


def main():
    cfg = load_config()
    v6, classes = cfg["v6"], cfg["filter"]["classes"]
    sel = load_script("52_select_v6.py")
    proto = json.loads((PROJECT_DIR / v6["protocol_path"]).read_text())
    cand, prm = proto["frozen_methods"]["cand"], proto["params"]
    objs, det, gt_fm, det_fm, info, fm_run, _ = sel.load_tables(cfg)
    assert fm_run == proto["fm_cache_run"], (
        "depth cache differs from the one in the protocol"
    )
    cols = roi_columns(v6["fm_rois"], v6["fm_percentiles"])
    n_b, seed = cfg["bootstrap"]["n"], cfg["seed"]
    folds, wins = {}, 0
    for day in sorted(objs.day.unique()):
        fit, ev = objs[objs.day != day], objs[objs.day == day]
        H = ref_height(fit, "near", classes)
        fo, fb = sel.rows(fit, "yolo", det_fm, gt_fm, cols)
        Q = dict(H=H, fm_col=prm["fm_col"], ss_min=prm["ss_min"])
        P = fit_cues(cues(fb, det, Q, cfg), fo.z_near.to_numpy(), cfg)
        eo, eb = sel.rows(ev, "yolo", det_fm, gt_fm, cols)
        z, fr = eo.z_near.to_numpy(), eo.frame.to_numpy()
        m = methods(cues(eb, det, Q, cfg), P)
        ab = {k: per_object_value(m[k], z, "abs_rel") for k in m}
        d = bootstrap_diff(ab[cand], ab["V2-M"], fr, n_b, seed)
        wins += d["est"] < 0
        folds[day] = dict(
            n=int(len(z)),
            n_fit=int(len(fo)),
            fit_days=sorted(fit.day.unique()),
            abs_rel={k: bootstrap_mean(ab[k], fr, n_b, seed) for k in m},
            cand_minus_v2m=d,
        )
        print(
            day,
            len(z),
            {k: round(float(v.mean()), 4) for k, v in ab.items()},
            "CAND-V2M",
            round(d["est"], 4),
            flush=True,
        )
    g3 = wins >= v6["decision"]["g3_min_folds"]
    run = out_dir(cfg, "lodo_v6")
    write_json(
        run / "lodo_v6.json",
        dict(fm_cache_run=fm_run, protocol_select_run=proto["select_run"]) |
        dict(
            test_drop=info,
            cand=cand,
            folds=folds,
            wins=int(wins),
            g3_pass=bool(g3),
            protocol_sha_note="protocol read from " + v6["protocol_path"],
        ),
        cfg,
    )
    print(f"G3 {'PASS' if g3 else 'FAIL'} ({wins}/{len(folds)} folds); wrote {run}")


if __name__ == "__main__":
    main()
