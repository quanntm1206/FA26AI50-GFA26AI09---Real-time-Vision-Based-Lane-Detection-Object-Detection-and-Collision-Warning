"""E1 re-score with the NEAR-face distance prior (exp/range-v4), re-using the D1 track cache of an E1 run.

  python scripts/20_e1_near_reference.py [--reuse outputs/<..._e1>] [--priors-old X.json] [--priors-near Y.json]

Detections / ByteTrack tracks do not depend on the distance prior, so the D1 cache of the E1 run (same 18 sequences,
same detector, imgsz, conf, tracker) is re-used as is; only Z = f_y*H/h (and what depends on it) is recomputed for
two priors and scored against two GT references on the SAME matched object-frames:
  center = KITTI label Z (3D box centre)       near = dtt.reference.z_nearest(Z, l, w, ry) (nearest face)
Scoring sets: "all18" = E1's original set (labelled; TTC/FCW comparison); "excl_0018_0019" = without the two
sequences that overlap Test D3 (the distance numbers use this set only). The fixed-corridor flag is recomputed from
the new Z (the cached flag was made with the old prior); the lane gate is not re-evaluated (needs the lane model).
FCW alert = scale-change level >= Warning AND |X_hat| <= corridor.half_width_m (fixed corridor, the config default);
GT alert = GT level >= Warning AND |X_gt| <= half width. False alerts per minute = predicted alert object-frames
that are not GT alerts / video minutes of the scored sequences (frames / ttc.fps / 60).
"""

import argparse
import datetime
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, config_sha256, file_sha256, load_config  # noqa: E402

N_BOOT, SEED = 2000, 17  # same bootstrap convention as protocols/protocol_e1.json
EXCLUDE_D3 = ["0018", "0019"]  # overlap Test D3 -> excluded from the distance scoring
DEFAULT_E1 = "outputs/20261028T130305Z_e1"
OLD_KEY, NEAR_KEY = "old_H_eff_center", "near_V2M"


def boot_ci(df, fn):
    rng = np.random.default_rng(SEED)
    groups = {s: g for s, g in df.groupby("seq")}
    keys = list(groups)
    vals = []
    for _ in range(N_BOOT):
        v = fn(
            pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        )
        if v is not None and np.isfinite(v):
            vals.append(v)
    return (
        [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        if vals
        else None
    )


def read_priors(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d.get("priors", d)


def load_dtt_scorer(cfg):
    spec = importlib.util.spec_from_file_location(
        "run_ttc", Path(cfg["paths"]["dtt_repo"]) / "scripts" / "04_run_ttc.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def calib_fx_cx(dcfg, tio, seq):
    for line in (
        (tio.tracking_dir(dcfg) / "calib" / f"{seq}.txt").read_text().splitlines()
    ):
        if line.startswith("P2:"):
            p = [float(x) for x in line.split()[1:]]
            return p[0], p[2]  # P2[0,0], P2[0,2]
    raise ValueError(seq)


def build_tables(cfg, seqs, cache, prior_files):
    """Per prior: matched object-frame table with GT centre/near distance, near-GT TTC, lateral offset of the estimate."""
    from dtt import reference as R
    from dtt import tracking_io as tio
    from dtt import ttc as T

    m = load_dtt_scorer(cfg)
    dcfg = tio.load_config(Path(cfg["paths"]["dtt_repo"]) / "config.yaml")
    d1cfg = json.loads(json.dumps(dcfg))
    d1cfg["paths"]["yolo_weights"] = "UNUSED/" + Path(cfg["models"]["detector_pt"]).name
    d1cfg["yolo"].update(imgsz=cfg["detector"]["imgsz"], conf=cfg["detector"]["conf"])
    tcfg = dcfg["ttc"]
    priors = {k: read_priors(v) for k, v in prior_files.items()}
    tabs = {k: [] for k in priors}
    for seq in seqs:
        fx, cx = calib_fx_cx(dcfg, tio, seq)
        lab = tio.read_labels(dcfg, seq)
        # near-face GT distance and GT TTC on the same 5-frame window as the centre GT (dtt gt_table)
        lab["z_near"] = R.z_nearest(lab["Z"], lab["l"], lab["w"], lab["ry"])
        parts = []
        sel = lab[lab["type"].isin(dcfg["filter"]["classes"])].sort_values(
            ["track_id", "frame"]
        )
        for _, g in sel.groupby("track_id"):
            g = g.copy()
            _, g["ttc_gt_near"] = T.ttc_from_depth(
                g["frame"].to_numpy(), g["z_near"].to_numpy(), tcfg
            )
            parts.append(g[["frame", "track_id", "z_near", "ttc_gt_near", "X"]])
        near = pd.concat(parts)
        for name, pr in priors.items():
            gt = m.gt_table(dcfg, seq, pr)
            df = m.yolo_table(d1cfg, seq, pr, gt, cache).copy()
            df["seq"] = seq
            df = df.merge(near, on=["frame", "track_id"], how="left")
            df["lateral_hat"] = (0.5 * (df["x1"] + df["x2"]) - cx) * df["z_hat"] / fx
            tabs[name].append(df)
    out = {}
    for name, parts in tabs.items():
        df = pd.concat(parts, ignore_index=True)
        df["lvl_gt_center"] = T.warning_level(df["ttc_gt"], tcfg)
        df["lvl_gt_near"] = T.warning_level(df["ttc_gt_near"], tcfg)
        df["lvl_sc"] = T.warning_level(df["ttc_sc"], tcfg)
        out[name] = df
    return out, tcfg


def dist_metrics(df):
    out = {}
    for ref, col in (("near", "z_near"), ("center", "z_gt")):
        e = df["z_hat"] - df[col]
        rel = e / df[col]
        out[ref] = {
            "absrel": float(rel.abs().mean()),
            "absrel_ci95": boot_ci(df.assign(_r=rel.abs()), lambda d: d["_r"].mean()),
            "bias_rel": float(rel.mean()),
            "bias_m": float(e.mean()),
            "mae_m": float(e.abs().mean()),
        }
    return out


def ttc_metrics(df, tcfg):
    mx = tcfg["max_ttc_s"]
    out = {}
    for ref, col in (("near", "ttc_gt_near"), ("center", "ttc_gt")):
        d = df[(df[col] > 0) & (df[col] <= mx)]
        both = d[d["ttc_sc"].notna()]
        err = both["ttc_sc"] - both[col]
        out[ref] = {
            "n_gt_ttc_frames": int(len(d)),
            "n_pred_available": int(len(both)),
            "coverage": float(len(both) / len(d)) if len(d) else None,
            "mae_s": float(err.abs().mean()),
            "median_abs_err_s": float(err.abs().median()),
            "signed_mean_s": float(err.mean()),
            "signed_median_s": float(err.median()),
        }
    return out


def fcw_metrics(df, half_w, minutes):
    """Fixed-corridor FCW against GT level from the centre TTC (as E1) and from the near-face TTC."""
    d = df[df["X"].notna()].copy()
    d["pred"] = (d["lvl_sc"] >= 1) & (d["lateral_hat"].abs() <= half_w)
    d["gt_in_path"] = d["X"].abs() <= half_w
    npred = int(d["pred"].sum())
    out = {"n_rows": int(len(d)), "pred_alert_object_frames": npred}
    for ref in ("center", "near"):
        gt = (d[f"lvl_gt_{ref}"] >= 1) & d["gt_in_path"]
        tp = int((d["pred"] & gt).sum())
        fp = int((d["pred"] & ~gt).sum())
        ng = int(gt.sum())
        # frame level: a false-alert frame has a predicted alert and no GT alert object
        fr = d.assign(_g=gt).groupby(["seq", "frame"])[["pred", "_g"]].any()
        nff = int((fr["pred"] & ~fr["_g"]).sum())
        out[f"gt_{ref}"] = {
            "gt_alerts": ng,
            "tp": tp,
            "false_alert_object_frames": fp,
            "precision": tp / npred if npred else None,
            "recall": tp / ng if ng else None,
            "false_alerts_per_min": fp / minutes,
            "false_alert_frames": nff,
            "false_alert_frames_per_min": nff / minutes,
        }
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument(
        "--reuse",
        default=str(HERE / DEFAULT_E1),
        help="E1 output dir with track_cache/ + lane_stats.json",
    )
    ap.add_argument("--priors-near", default=None)
    ap.add_argument("--priors-old", default=None)
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    dtt = Path(cfg["paths"]["dtt_repo"])
    e1 = Path(args.reuse)
    near_p = args.priors_near or cfg["range"]["priors_json"]
    old_p = args.priors_old or str(
        dtt / "outputs/20261028T060235Z_distance_val_yolo/priors_eff.json"
    )
    e1m = json.loads((e1 / "e1_metrics.json").read_text())
    seqs = e1m["_meta"]["seqs"]
    lane_stats = json.loads((e1 / "lane_stats.json").read_text())
    tabs, tcfg = build_tables(
        cfg, seqs, e1 / "track_cache", {OLD_KEY: old_p, NEAR_KEY: near_p}
    )
    a, b = tabs[OLD_KEY], tabs[NEAR_KEY]
    key = ["seq", "frame", "track_id"]
    assert a[key].equals(b[key]), "matched rows differ between priors (must not happen)"
    half_w = cfg["corridor"]["half_width_m"]
    sets = {"all18": seqs, "excl_0018_0019": [s for s in seqs if s not in EXCLUDE_D3]}
    res = {"sets": sets, "priors": {OLD_KEY: old_p, NEAR_KEY: near_p}}
    for sname, sq in sets.items():
        minutes = sum(lane_stats[s]["frames"] for s in sq) / tcfg["fps"] / 60.0
        res[sname] = {
            "video_minutes": minutes,
            "n_matched_object_frames": int(a["seq"].isin(sq).sum()),
        }
        for pname, df in tabs.items():
            d = df[df["seq"].isin(sq)]
            r = {
                "ttc": ttc_metrics(d, tcfg),
                "fcw_fixed_corridor": fcw_metrics(d, half_w, minutes),
            }
            if (
                sname == "excl_0018_0019"
            ):  # distance numbers only without the D3-overlapping sequences
                r["distance"] = dist_metrics(d)
            res[sname][pname] = r
    # sanity: old prior on all18 vs the original E1 numbers (same matched rows, centre GT)
    f_old = res["all18"][OLD_KEY]["fcw_fixed_corridor"]
    o = e1m["corridor"]["fixed"]
    res["sanity_vs_original_e1"] = {
        "e1_fixed_tp_pred_gt": [o["tp"], o["pred_alerts"], o["gt_alerts"]],
        "rescored_fixed_tp_pred_gt": [
            f_old["gt_center"]["tp"],
            f_old["pred_alert_object_frames"],
            f_old["gt_center"]["gt_alerts"],
        ],
        "e1_ttc_sc_mae_s": e1m["d1"]["ttc_scale_change"]["mae_s"],
        "rescored_ttc_sc_mae_center_s": res["all18"][OLD_KEY]["ttc"]["center"]["mae_s"],
    }
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_e1near"
    out.mkdir(parents=True)
    for pname, df in tabs.items():
        df.to_csv(out / f"frames_{pname}.csv", index=False, float_format="%.4f")
    res["_meta"] = {
        "argv": sys.argv,
        "utc": utc,
        "reused_e1": str(e1),
        "config_sha256": config_sha256(),
        "near_priors_sha256": file_sha256(near_p),
        "old_priors_sha256": file_sha256(old_p),
        "detector_run": "D1 not re-run: track cache of the E1 run re-used (detections do not depend on the prior)",
        "distance_scoring_excludes": EXCLUDE_D3,
        "distance_exclusion_reason": "0018/0019 overlap Test D3",
        "lane_gate": "not re-evaluated",
    }
    (out / "e1_near_metrics.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    print(json.dumps(res["sanity_vs_original_e1"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
