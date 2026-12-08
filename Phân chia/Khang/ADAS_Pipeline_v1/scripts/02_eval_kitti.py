"""E1 — run the full pipeline on all KITTI Tracking sequences and score it (protocols/protocol_e1.json).

  python scripts/02_eval_kitti.py [--seqs 0000 0001] [--reuse <outputs/..._e1 dir>]

Step 1 runs the pipeline (lane + D1 + ByteTrack + corridor) and stores per-object rows per sequence.
Step 2 scores them with Khang's own TTC scorer (Distance_TTC_v2/scripts/04_run_ttc.py: gt_table / yolo_table),
so TTC numbers are directly comparable with the Task 2 depth report, then adds the paired D1-vs-YOLOv10s
comparison (M4) and the corridor alert analysis (M5).
"""

import argparse
import datetime
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, config_sha256, file_sha256, load_config  # noqa: E402

PROTOCOL = HERE / "protocols" / "protocol_e1.json"
REF_TTC_RUN = "outputs/20261028T060251Z_ttc_yolo"  # YOLOv10s run of the depth report


def load_dtt_scorer(cfg):
    spec = importlib.util.spec_from_file_location(
        "run_ttc", Path(cfg["paths"]["dtt_repo"]) / "scripts" / "04_run_ttc.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cache_tag(weights_name, imgsz, conf):
    """Same tag as dtt.tracking_io.yolo_tracks, so its scorer reads our rows as a track cache."""
    return hashlib.sha256(f"{weights_name}{imgsz}{conf}".encode()).hexdigest()[:8]


def run_pipeline(cfg, seqs, out):
    """Step 1: per sequence, a CSV of tracked objects with both corridor flags."""
    from adas.detect import Detector
    from adas.lane import LaneModule, load_profile
    from adas.pipeline import Pipeline
    from adas.sources import kitti_source
    from dtt.tracking_io import DEFAULT_YOLO_CLASS_MAP

    det = Detector(cfg)
    tag = cache_tag(
        Path(cfg["models"]["detector_pt"]).name,
        cfg["detector"]["imgsz"],
        cfg["detector"]["conf"],
    )
    cache = out / "track_cache"
    cache.mkdir(parents=True, exist_ok=True)
    lane_stats, lat = {}, []
    for seq in seqs:
        src = kitti_source(cfg, seq)
        prof = load_profile(src["profile"], src["width"])
        det.model.predictor = None  # fresh ByteTrack state per sequence
        pipe = Pipeline(
            cfg, det, LaneModule(cfg, prof), prof.fx, prof.fy, prof.cx, parallel=True, cy=prof.cy
        )
        rows, n_lane = [], 0
        for fid, (bgr, t_ns) in zip(src["frame_ids"], src["frames"]):
            r = pipe.process(bgr, t_ns)
            n_lane += r["corridor_rule"] == "lane"
            lat.append(r["ms"])
            bounds = pipe.corr.lane_bounds(
                r["lane"]["lanes"], r["lane"]["ego_idx"], bgr.shape[0]
            )
            fixed = [abs(o["lateral_m"]) <= pipe.corr.half_w for o in r["objects"]]
            for o, fx_in in zip(r["objects"], fixed):
                rows.append(
                    [
                        fid,
                        o["track_id"],
                        DEFAULT_YOLO_CLASS_MAP[o["cls"]],
                        o["conf"],
                        *o["box"],
                        o["cls"],
                        bool(fx_in),
                        bool(o["in_path"]) if bounds is not None else bool(fx_in),
                    ]
                )
        pipe.close()
        df = pd.DataFrame(
            rows,
            columns=[
                "frame",
                "yolo_id",
                "cls",
                "conf",
                "x1",
                "y1",
                "x2",
                "y2",
                "det_cls",
                "in_fixed",
                "in_lane",
            ],
        )
        df.to_csv(cache / f"yolo_tracks_{seq}_{tag}.csv", index=False)
        lane_stats[seq] = {"frames": src["n"], "lane_rule_frames": int(n_lane)}
        print(
            f"seq {seq}: {src['n']} frames, {len(df)} object rows, ego lane in {n_lane}",
            flush=True,
        )
    return cache, lane_stats, lat


def cluster_boot(df, fn, n=2000, seed=17):
    """95 % CI of fn(df) by resampling sequences with replacement."""
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in df.groupby("seq")}
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, len(keys), replace=True)
        v = fn(pd.concat([groups[k] for k in pick]))
        if v is not None and np.isfinite(v):
            vals.append(v)
    return (
        [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        if vals
        else None
    )


def score(cfg, seqs, cache, out):
    """Step 2: TTC/distance with the depth-report scorer, paired comparison, corridor alerts."""
    from dtt import tracking_io as tio
    from dtt import ttc as T

    m = load_dtt_scorer(cfg)
    dcfg = tio.load_config(Path(cfg["paths"]["dtt_repo"]) / "config.yaml")
    priors = m.load_priors(dcfg, cfg["range"]["priors_json"])
    d1cfg = json.loads(json.dumps(dcfg))
    d1cfg["paths"]["yolo_weights"] = "UNUSED/" + Path(cfg["models"]["detector_pt"]).name
    d1cfg["yolo"].update(imgsz=cfg["detector"]["imgsz"], conf=cfg["detector"]["conf"])
    ref_cache = Path(cfg["paths"]["dtt_repo"]) / "outputs" / "cache_yolo_tracks"

    tabs = {"d1": [], "v10s": []}
    for seq in seqs:
        gt = m.gt_table(dcfg, seq, priors)
        lab = tio.read_labels(dcfg, seq)[["frame", "track_id", "X"]]
        for name, c, cd in (("d1", d1cfg, cache), ("v10s", dcfg, ref_cache)):
            df = m.yolo_table(c, seq, priors, gt, cd).copy()
            df["seq"] = seq
            df = df.merge(lab, on=["frame", "track_id"], how="left")
            if name == "d1":
                flags = pd.read_csv(next(Path(cache).glob(f"yolo_tracks_{seq}_*.csv")))
                df = df.merge(
                    flags[["frame", "yolo_id", "in_fixed", "in_lane"]],
                    on=["frame", "yolo_id"],
                    how="left",
                )
            tabs[name].append(df)
    res = {}
    for name in tabs:
        df = pd.concat(tabs[name], ignore_index=True)
        for col in ("lvl_gt", "lvl_dd", "lvl_sc"):
            src = {"lvl_gt": "ttc_gt", "lvl_dd": "ttc_dd", "lvl_sc": "ttc_sc"}[col]
            df[col] = T.warning_level(df[src], dcfg["ttc"])
        df["z_absrel"] = (df["z_hat"] - df["z_gt"]).abs() / df["z_gt"]
        df.to_csv(out / f"ttc_frames_{name}.csv", index=False, float_format="%.4f")
        s = T.summarize(df, dcfg["ttc"])
        s["z_absrel"] = float(df["z_absrel"].mean())
        s["z_absrel_ci95"] = cluster_boot(df, lambda d: d["z_absrel"].mean())
        s["ttc_sc_mae_ci95"] = cluster_boot(
            df, lambda d: T.ttc_error_stats(d, "ttc_sc", dcfg["ttc"])["mae_s"]
        )
        res[name] = s
        tabs[name] = df

    # M4 paired: GT object-frames (seq, frame, track_id) matched by both detectors
    key = ["seq", "frame", "track_id"]
    a, b = tabs["d1"], tabs["v10s"]
    p = a.merge(b, on=key, suffixes=("_d1", "_v"))
    mx = dcfg["ttc"]["max_ttc_s"]
    pt = p[
        (p["ttc_gt_d1"] > 0)
        & (p["ttc_gt_d1"] <= mx)
        & p["ttc_sc_d1"].notna()
        & p["ttc_sc_v"].notna()
    ].copy()
    pt["d_err"] = (pt["ttc_sc_d1"] - pt["ttc_gt_d1"]).abs() - (
        pt["ttc_sc_v"] - pt["ttc_gt_d1"]
    ).abs()
    p["d_zrel"] = p["z_absrel_d1"] - p["z_absrel_v"]
    res["paired"] = {
        "n_object_frames_both": int(len(p)),
        "n_ttc_frames_both": int(len(pt)),
        "only_d1": int(len(a) - len(p)),
        "only_v10s": int(len(b) - len(p)),
        "ttc_abs_err_diff_mean_s": float(pt["d_err"].mean()),
        "ttc_abs_err_diff_ci95": cluster_boot(pt, lambda d: d["d_err"].mean()),
        "z_absrel_diff_mean": float(p["d_zrel"].mean()),
        "z_absrel_diff_ci95": cluster_boot(p, lambda d: d["d_zrel"].mean()),
    }

    # M5 corridor alerts on D1 rows
    d = tabs["d1"].copy()
    d = d[d["X"].notna()]
    d["gt_alert"] = (d["lvl_gt"] >= 1) & (
        d["X"].abs() <= cfg["corridor"]["half_width_m"]
    )
    gates = {
        "none": np.ones(len(d), bool),
        "fixed": d["in_fixed"].fillna(False).to_numpy(bool),
        "lane": d["in_lane"].fillna(False).to_numpy(bool),
    }

    def pr(dd, g):
        pred = (dd["lvl_sc"] >= 1).to_numpy() & g
        tp = int((pred & dd["gt_alert"].to_numpy()).sum())
        return tp, int(pred.sum()), int(dd["gt_alert"].sum())

    res["corridor"] = {}
    for gname, g in gates.items():
        d["_g"] = g
        tp, npred, ngt = pr(d, g)
        res["corridor"][gname] = {
            "tp": tp,
            "pred_alerts": npred,
            "gt_alerts": ngt,
            "precision": tp / npred if npred else None,
            "recall": tp / ngt if ngt else None,
            "precision_ci95": cluster_boot(
                d,
                lambda x: (lambda t: t[0] / t[1] if t[1] else np.nan)(
                    pr(x, x["_g"].to_numpy(bool))
                ),
            ),
            "recall_ci95": cluster_boot(
                d,
                lambda x: (lambda t: t[0] / t[2] if t[2] else np.nan)(
                    pr(x, x["_g"].to_numpy(bool))
                ),
            ),
        }
    return res


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument(
        "--reuse", help="existing E1 output dir: skip step 1, re-score its track_cache"
    )
    args = ap.parse_args()
    cfg = load_config()
    cfg["corridor"]["mode"] = "lane_then_fixed"   # E1 protocol scores both gates from this mode
    add_import_paths(cfg)
    from dtt import tracking_io as tio

    dcfg = tio.load_config(Path(cfg["paths"]["dtt_repo"]) / "config.yaml")
    seqs = args.seqs or tio.list_sequences(dcfg)
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.reuse:
        out = Path(args.reuse)
        cache, lane_stats, lat = (
            out / "track_cache",
            json.loads((out / "lane_stats.json").read_text()),
            None,
        )
    else:
        out = Path(cfg["paths"]["outputs"]) / f"{utc}_e1"
        out.mkdir(parents=True)
        cache, lane_stats, lat = run_pipeline(cfg, seqs, out)
        (out / "lane_stats.json").write_text(json.dumps(lane_stats, indent=2))
    res = score(cfg, seqs, cache, out)
    tot = sum(v["frames"] for v in lane_stats.values())
    res["lane_availability"] = {
        "frames": tot,
        "lane_rule_frames": sum(v["lane_rule_frames"] for v in lane_stats.values()),
        "per_sequence": lane_stats,
    }
    res["lane_availability"]["share"] = (
        res["lane_availability"]["lane_rule_frames"] / tot
    )
    if lat:
        res["latency_ms_kitti"] = {
            k: {
                "p50": float(np.percentile([x[k] for x in lat], 50)),
                "p95": float(np.percentile([x[k] for x in lat], 95)),
            }
            for k in lat[0]
        }
    res["reference_v10s_report_run"] = REF_TTC_RUN
    res["_meta"] = {
        "argv": sys.argv,
        "utc": utc,
        "config_sha256": config_sha256(),
        "protocol_sha256": file_sha256(PROTOCOL),
        "seqs": seqs,
        "detector_sha256": file_sha256(cfg["models"]["detector_pt"]),
    }
    (out / "e1_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: res[k] for k in ("paired", "corridor", "lane_availability")}, indent=1
        )[:3000]
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
