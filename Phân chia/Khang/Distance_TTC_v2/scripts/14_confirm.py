"""v4 confirmation: CAND vs V2-M with everything frozen by protocols/protocol_v4.json.

Evidence (protocol primary_evidence = lodo): G1, G2 and G - V2-M read the pooled LODO delta of scripts/15, G3 the LODO folds;
G4, G5 (and the latency sample of G6) use the SECONDARY Tracking set confirmation_sequences.kept. If
tracking_secondary_available is false, the Tracking block is skipped and G4/G5 are NOT EVALUATED. Sequences listed in
confirmation_sequences.not_scored_for_learned_methods (near-duplicates of the Test day D3) and any sequence whose calibration equals
the D3 P2 are refused. Tracking distance deltas are written as secondary_descriptive.

  /d/adas_work/.venv_paper/Scripts/python.exe scripts/14_confirm.py [--lodo PATH] [--rerun-reason "text"] [--dry-run]

Refuses to run unless protocol + src + scripts are committed and clean, the protocol has confirmation_sequences and the CAND files
match their sha256. A second run needs --rerun-reason (logged in outputs/CONFIRM_RUNS.json). --dry-run does all the checks and stops
before any data is read or any metric computed. The Test day of the Object benchmark is dropped and asserted gone (fit set)."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import ttc as T
from dtt.audit import (
    add_cx,
    assert_no_test_day,
    fit_set,
    for_ref,
    load_audit_objects,
    load_script,
)
from dtt import tracking_io as tio
from dtt.audit_tracking import (
    TRACK_REF_COL,
    method_tables_calib,
    seq_calib,
    tracking_repeatability,
    ttc_scores,
)
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.confirm import (
    check_secondary_sequences,
    decide_gates,
    frozen_methods,
    git_guard,
    load_frozen_cand,
)
from dtt.metrics import (
    all_metrics,
    bin_labels,
    bootstrap_diff_clustered,
    bootstrap_mean_clustered,
    by_group,
    per_object_value,
)
from dtt.residual_svr import box_table, timing_ms

METHODS = ["B1", "V2-asis", "V2-M", "G", "CAND"]
DIFFS = [
    ("CAND", "V2-M"),
    ("G", "V2-M"),
    ("CAND", "G"),
    ("CAND", "V2-asis"),
    ("G", "V2-asis"),
    ("V2-M", "V2-asis"),
]  # first = primary
BOX_COLS = ["x1", "y1", "x2", "y2"]


def seq_calib_line(cfg, seq):
    """The P2 line of a Tracking sequence (calib file only)."""
    return next(
        l
        for l in (tio.tracking_dir(cfg) / "calib" / f"{seq}.txt")
        .read_text()
        .splitlines()
        if l.startswith("P2:")
    )


def runs_guard(cfg, reason, dry):
    log = path_of(cfg, "outputs") / "CONFIRM_RUNS.json"
    runs = json.loads(log.read_text()) if log.exists() else []
    if runs and not reason:
        raise RuntimeError(
            f'confirmation already run {len(runs)} time(s) ({log}); pass --rerun-reason "..." to run again'
        )
    return log, runs


def box_df(calib, g):
    """Box table that residual_svr / the geometry methods expect, for the rows g of one sequence."""
    b = g[BOX_COLS + ["cls"]].reset_index(drop=True).copy()
    for k in ("fx", "fy", "cx", "cy", "img_w", "img_h"):
        b[k] = calib[k]
    return b


def pick_rows(df, ref):
    return df[df.near_ok] if ref == "near" else df


def metrics_block(pred, z, cluster, cfg):
    n_b, seed = cfg["v4"]["decision"]["bootstrap_n"], cfg["seed"]
    m = {
        k: bootstrap_mean_clustered(per_object_value(pred, z, k), cluster, n_b, seed)
        for k in ("abs_rel", "mae", "bias", "delta10")
    }
    m["n"] = int(len(z))
    return m


def ttc_extra(df, ref, col, cfg):
    """Signed TTC error median (pred - GT) on the same rows as ttc_scores."""
    mx = cfg["ttc"]["max_ttc_s"]
    ok = df["ttc_" + ref].between(0, mx, inclusive="right") & df[col].notna()
    if ref == "near":
        ok &= df.near_ok
    return float((df.loc[ok, col] - df.loc[ok, "ttc_" + ref]).median())


def warning_block(df, ref, col, cfg):
    d = df[df.near_ok] if ref == "near" else df
    tmp = pd.DataFrame(
        dict(
            lvl_gt=T.warning_level(d["ttc_" + ref], cfg["ttc"]),
            lvl_p=T.warning_level(d[col], cfg["ttc"]),
        )
    )
    c = T.confusion(tmp, "lvl_p")
    return dict(
        matrix=c["matrix"],
        recall_warning_or_critical=c["recall_warning_or_critical"],
        per_class=c["per_class"],
    )


def score_tracking(cfg, meth, cand, minfo, seqs):
    """Score the frozen methods on the secondary Tracking sequences. Returns (distance, ttc_near, repeatability, latency)."""
    edges, dec = cfg["distance_bins_m"], cfg["v4"]["decision"]
    mod04, cache = (
        load_script("04_run_ttc.py"),
        path_of(cfg, "outputs") / "cache_yolo_tracks",
    )
    tables, shared = {}, {}
    for ref in ("near", "center"):
        for name in METHODS:
            key = (
                (name,) if name in ("B1", "V2-asis") else (name, ref)
            )  # reference-free methods are scored once
            if key not in shared:
                fn = meth[ref][name]
                shared[key] = method_tables_calib(
                    cfg,
                    mod04,
                    lambda calib, g, fn=fn: fn(box_df(calib, g)),
                    cache,
                    seqs,
                )
            tables[(ref, name)] = shared[key]
    dist = {}
    for ref in ("near", "center"):
        dist[ref] = {}
        for mode in ("yolo", "gt"):
            base = pick_rows(tables[(ref, "V2-M")][mode], ref)
            keyc = base[["seq", "track_id", "frame"]].astype(str).agg("_".join, axis=1)
            cl = (base.seq.astype(str) + "_" + base.track_id.astype(str)).to_numpy()
            z = base[TRACK_REF_COL[ref]].to_numpy()
            preds = {}
            for name in METHODS:
                d = pick_rows(tables[(ref, name)][mode], ref)
                assert (
                    d[["seq", "track_id", "frame"]]
                    .astype(str)
                    .agg("_".join, axis=1)
                    .to_numpy()
                    == keyc.to_numpy()
                ).all(), "row sets differ between methods"
                preds[name] = d.z_hat.to_numpy()
            blk = dict(
                n=len(z),
                n_clusters=int(len(set(cl))),
                methods={k: metrics_block(p, z, cl, cfg) for k, p in preds.items()},
                paired={},
            )
            for a, b in DIFFS:
                blk["paired"][f"{a} - {b}"] = bootstrap_diff_clustered(
                    per_object_value(preds[a], z, "abs_rel"),
                    per_object_value(preds[b], z, "abs_rel"),
                    cl,
                    dec["bootstrap_n"],
                    cfg["seed"],
                )
            blk["per_class"] = {
                k: {
                    g: {q: m[q] for q in ("n", "abs_rel", "bias")}
                    for g, m in by_group(p, z, base.cls.to_numpy()).items()
                }
                for k, p in preds.items()
            }
            blk["per_distance_bin"] = {
                k: {
                    g: {q: m[q] for q in ("n", "abs_rel", "bias")}
                    for g, m in by_group(p, z, bin_labels(z, edges)).items()
                }
                for k, p in preds.items()
            }
            if ref == "near" and mode == "yolo":
                seq_rows = []
                for s in seqs:
                    mk = (base.seq == s).to_numpy()
                    if mk.any():
                        a, b = (
                            np.mean(per_object_value(preds[m][mk], z[mk], "abs_rel"))
                            for m in ("CAND", "V2-M")
                        )
                        seq_rows.append(
                            dict(
                                seq=s,
                                n=int(mk.sum()),
                                n_tracks=int(base[mk].track_id.nunique()),
                                abs_rel_V2M=float(b),
                                abs_rel_CAND=float(a),
                                delta=float(a - b),
                            )
                        )
                blk["per_sequence"] = seq_rows
            dist[ref][mode] = blk

    # ---- TTC (near GT TTC, YOLO boxes = deployment setting; GT boxes descriptive)
    ttc = {}
    for mode in ("yolo", "gt"):
        ttc[mode] = {}
        for name in METHODS:
            df = tables[("near", name)][mode]
            ttc[mode][name] = {
                kind: dict(
                    ttc_scores(df, "near", col, cfg),
                    signed_median_err_s=ttc_extra(df, "near", col, cfg),
                    warning=warning_block(df, "near", col, cfg),
                )
                for kind, col in (("dist-diff", "ttc_dd"), ("scale-change", "ttc_sc"))
            }

    # G5 compares CAND and V2-M on the frames where BOTH give a TTC, so a coverage difference cannot bias it.
    cand_t, v2m_t = tables[("near", "CAND")]["yolo"], tables[("near", "V2-M")]["yolo"]
    assert len(cand_t) == len(v2m_t), "TTC tables must hold the same rows"
    both = (
        cand_t["ttc_near"]
        .between(0, cfg["ttc"]["max_ttc_s"], inclusive="right")
        .to_numpy()
        & cand_t.near_ok.to_numpy()
        & cand_t.ttc_dd.notna().to_numpy()
        & v2m_t.ttc_dd.notna().to_numpy()
    )
    gt_t = cand_t["ttc_near"].to_numpy()[both]
    ttc["yolo_common_frames_dist_diff"] = dict(
        n=int(both.sum()),
        mae_cand_s=float(np.abs(cand_t.ttc_dd.to_numpy()[both] - gt_t).mean()),
        mae_v2m_s=float(np.abs(v2m_t.ttc_dd.to_numpy()[both] - gt_t).mean()),
    )

    # ---- repeatability (G4) and latency (G6)
    rep = {
        n: tracking_repeatability(tables[("near", n)]["yolo"], "near", cfg)
        for n in METHODS
    }
    yb = pick_rows(tables[("near", "CAND")]["yolo"], "near")
    sample = yb.sample(
        min(cfg["v4"]["svr"]["latency_objects"], len(yb)), random_state=cfg["seed"]
    )
    cal = {s: seq_calib(cfg, s) for s in seqs}
    singles = [
        (box_df(cal[sample.seq.iloc[i]], sample.iloc[[i]]),) for i in range(len(sample))
    ]
    cand.predict(singles[0][0])
    lat = timing_ms(cand.predict, singles)
    latency = dict(
        lat,
        n_support_vectors=cand.n_support_vectors,
        npz_bytes=minfo["npz_bytes"],
        note="features + SVR for one object, numpy path, this machine; rows from the confirmation sequences",
    )
    return dist, ttc, rep, latency


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lodo",
        default=None,
        help="LODO run folder (default: the latest outputs/*_lodo)",
    )
    ap.add_argument("--rerun-reason", default=None)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="run every refusal check, then stop before reading data / computing metrics",
    )
    args = ap.parse_args()
    cfg = load_config()
    pp = PROJECT_DIR / cfg["v4"]["protocol_path"]
    git = git_guard(
        PROJECT_DIR, ["protocols", "src", "scripts"], cfg["v4"]["protocol_path"]
    )
    protocol = json.loads(pp.read_text(encoding="utf-8"))
    cs = protocol.get("confirmation_sequences")
    if not cs or "tracking_secondary_available" not in protocol:
        raise RuntimeError(
            "protocol has no confirmation_sequences / tracking_secondary_available (run scripts/13 and commit the protocol first)"
        )
    available = bool(protocol["tracking_secondary_available"])
    if available and not cs["kept"]:
        raise RuntimeError(
            "tracking_secondary_available is true but no sequence is kept"
        )
    split_run = latest_run(cfg, "split")
    d3_line = json.loads((split_run / "split.json").read_text())["summary"]["days"][
        cfg["v4"]["fit_splits_exclude_day"]
    ]["p2_line"]  # calibration of the Test day, from the split summary (no Test data)
    p2_of = {
        s: np.array([float(x) for x in seq_calib_line(cfg, s).split()[1:]])
        for s in cs["kept"]
    }
    check_secondary_sequences(
        cs["kept"],
        cs.get("not_scored_for_learned_methods", []),
        p2_of,
        np.array([float(x) for x in d3_line.split()[1:]]),
    )
    load_frozen_cand(
        protocol, PROJECT_DIR
    )  # sha256 check, raises ValueError on mismatch
    log, runs = runs_guard(cfg, args.rerun_reason, args.dry_run)
    lodo_dir = (
        Path(args.lodo)
        if args.lodo
        else (
            latest_run(cfg, "lodo")
            if list(path_of(cfg, "outputs").glob("*_lodo"))
            else None
        )
    )
    lodo = (
        json.loads((lodo_dir / "lodo.json").read_text())
        if lodo_dir and (lodo_dir / "lodo.json").exists()
        else None
    )
    primary_evidence = protocol.get(
        "primary_evidence", cs.get("primary_evidence", "tracking")
    )
    print(
        f"checks passed: git HEAD {git['head'][:10]}, {len(cs['kept'])} secondary sequences (available={available}, "
        f"none is 0018/0019-like or D3-calibrated), primary_evidence={primary_evidence}, "
        f"LODO={'found at ' + str(lodo_dir) if lodo else 'missing (G1/G2/G3 NOT EVALUATED)'}",
        flush=True,
    )
    if args.dry_run:
        print("dry run: stopping before any data is read")
        return
    runs.append(
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            git_head=git["head"],
            reason=args.rerun_reason,
            protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        )
    )
    log.write_text(
        json.dumps(runs, indent=2), encoding="utf-8"
    )  # logged BEFORE any metric: opening the set counts

    dec = cfg["v4"]["decision"]
    kept, _, info = load_audit_objects(cfg)
    add_cx(kept, cfg)
    assert_no_test_day(kept, cfg)
    fit = fit_set(kept)
    meth, minfo, cand = frozen_methods(cfg, protocol, PROJECT_DIR, fit)
    seqs = cs["kept"] if available else []
    run = out_dir(cfg, "confirm")
    res = dict(
        git=git,
        test_drop=info,
        protocol_sha256=runs[-1]["protocol_sha256"],
        primary_evidence=primary_evidence,
        sequences=seqs,
        frozen_methods=minfo,
        n_bootstrap=dec["bootstrap_n"],
        rows_note="Rows = those of scripts/04 (a full TTC window, filter passed at frame t; YOLO: ByteTrack track with full window, matched to GT at IoU >= "
        f"{cfg['yolo']['match_iou']}). Detector class feeds the anchor methods. Near rows need z_near >= filter.min_z_m. Cluster = sequence + GT track id.",
    )

    if available:
        dist, ttc, rep, lat = score_tracking(cfg, meth, cand, minfo, seqs)
    else:  # no usable Tracking sequence: G4, G5 NOT EVALUATED; latency timed on Object fit boxes (no data of D3)
        dist = ttc = rep = None
        b = box_table(for_ref(fit, "near"), "gt")
        sample = b.sample(
            min(cfg["v4"]["svr"]["latency_objects"], len(b)), random_state=cfg["seed"]
        )
        singles = [
            (sample.iloc[[i]].reset_index(drop=True),) for i in range(len(sample))
        ]
        cand.predict(singles[0][0])
        lat = dict(
            timing_ms(cand.predict, singles),
            n_support_vectors=cand.n_support_vectors,
            npz_bytes=minfo["npz_bytes"],
            note="features + SVR for one object, numpy path, this machine; rows = Object fit boxes (no Tracking set available)",
        )
    res["distance_secondary_descriptive"] = dict(
        note="Descriptive only: the confirmation sequences overlap Object Val frames used for choosing CAND, so these deltas are not evidence for the decision.",
        data=dist,
    )
    res["ttc_near"], res["repeatability_near_yolo"], res["latency_numpy"] = (
        ttc,
        rep,
        lat,
    )

    # ---- gates and decision
    thr = protocol["gates"]
    lodo = lodo or {}
    g_pooled = lodo.get("pooled_g_minus_v2m_near_yolo")
    r = dict(
        delta=dist["near"]["yolo"]["paired"]["CAND - V2-M"]
        if dist
        else None,  # Tracking, descriptive under lodo
        lodo_delta=lodo.get("pooled_near_yolo"),
        lodo_wins=lodo.get("cand_wins_folds_near_yolo"),
        rc_cand=rep["CAND"]["rc"] if rep else None,
        rc_v2m=rep["V2-M"]["rc"] if rep else None,
        ttc_mae_cand_dd=ttc["yolo_common_frames_dist_diff"]["mae_cand_s"] if ttc else None,
        ttc_mae_v2m_dd=ttc["yolo_common_frames_dist_diff"]["mae_v2m_s"] if ttc else None,
        ttc_mae_cand_sc=ttc["yolo"]["CAND"]["scale-change"]["mae_s"] if ttc else None,
        p95_ms=lat["p95_ms"],
        g_minus_v2m_hi=dist["near"]["yolo"]["paired"]["G - V2-M"]["hi"]
        if dist
        else None,
        lodo_g_minus_v2m_hi=g_pooled["hi"] if g_pooled else None,
    )
    d = decide_gates(r, thr, primary_evidence)
    res["gate_inputs"], res["gates"], res["decision"], res["decision_flags"] = (
        r,
        d["gates"],
        d["recommendation"],
        d["flags"],
    )
    res["lodo_run"] = str(lodo_dir) if lodo else None
    write_json(
        run / "confirm.json",
        res,
        cfg,
        n_samples=dist["near"]["yolo"]["n"] if dist else 0,
    )
    for g, v in d["gates"].items():
        print(f"{g}: {v}")
    print("decision:", d["recommendation"], d["flags"], "| written to", run)


if __name__ == "__main__":
    main()
