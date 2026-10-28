"""E1b — score pipeline variants P0 / P1 (CIPV) / P2 (cut-in) on the stored E1 tracks (protocols/protocol_e1b.json).

  python scripts/05_variants_kitti.py --e1 outputs/<..._e1>

No detector is run: the variants are post-detector rules applied to E1's D1 + ByteTrack tracks, with the distance/TTC
code of Distance_TTC_v2 (predict_series) and the online policies of adas.policies (same code as the live pipeline).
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

PROTOCOL = HERE / "protocols" / "protocol_e1b.json"
VEHICLE = {"Car", "Van", "Truck", "Tram"}
ENTRY_FRAMES = 20  # 2 s at 10 Hz
NBOOT, SEED = 2000, 17


def load_04(cfg):
    spec = importlib.util.spec_from_file_location(
        "run_ttc", Path(cfg["paths"]["dtt_repo"]) / "scripts" / "04_run_ttc.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def detections(cfg, m, dcfg, priors, seq, cache_csv, p2):
    """All tracked detections of one sequence with z_hat, ttc_sc, level, lateral X_hat, in_path, cutin flag."""
    from adas.policies import CutInTracker
    from dtt import ttc as T

    fx, cx, fy = p2[0, 0], p2[0, 2], p2[1, 1]
    d = pd.read_csv(cache_csv)
    d["h_px"] = d["y2"] - d["y1"]
    d = pd.concat(
        [
            m.predict_series(g.sort_values("frame").copy(), fy, priors, dcfg["ttc"])
            for _, g in d.groupby("yolo_id")
        ],
        ignore_index=True,
    )
    d["level"] = T.warning_level(d["ttc_sc"], dcfg["ttc"])
    d["lateral_m"] = (0.5 * (d["x1"] + d["x2"]) - cx) * d["z_hat"] / fx
    d["in_path"] = d["lateral_m"].abs() <= cfg["corridor"]["half_width_m"]
    tr = CutInTracker(cfg)  # online, frame by frame, exactly as in the pipeline
    flags = {}
    for f, g in d.sort_values("frame").groupby("frame"):
        objs = [
            {
                "track_id": int(r.yolo_id),
                "lateral_m": float(r.lateral_m),
                "z_m": float(r.z_hat),
            }
            for r in g.itertuples()
        ]
        for o in tr.update(int(f), objs):
            flags[(int(f), o["track_id"])] = o["cutin"]
    d["cutin"] = [flags[(int(f), int(y))] for f, y in zip(d["frame"], d["yolo_id"])]
    return d


def gt_table(dcfg, seq):
    """All GT objects of the analysed classes with GT TTC (5-frame fit on GT Z), no cleaning filter."""
    from dtt import tracking_io as tio
    from dtt import ttc as T

    lab = tio.read_labels(dcfg, seq)
    lab = lab[lab["type"].isin(dcfg["filter"]["classes"])].copy()
    parts = []
    for _, g in lab.sort_values(["track_id", "frame"]).groupby("track_id"):
        g = g.copy()
        _, g["ttc_gt"] = T.ttc_from_depth(
            g["frame"].to_numpy(), g["Z"].to_numpy(), dcfg["ttc"]
        )
        parts.append(g)
    return pd.concat(parts, ignore_index=True) if parts else lab.assign(ttc_gt=np.nan)


def match(det, gt, iou_min):
    """Per-frame greedy one-to-one IoU matching -> {(frame, yolo_id): gt track_id}."""
    from dtt.tracking_io import iou_matrix

    out = {}
    gtf = {f: g for f, g in gt.groupby("frame")}
    for f, y in det.groupby("frame"):
        if f not in gtf:
            continue
        g = gtf[f]
        iou = iou_matrix(
            y[["x1", "y1", "x2", "y2"]].to_numpy(),
            g[["x1", "y1", "x2", "y2"]].to_numpy(),
        )
        used_y, used_g = set(), set()
        for flat in np.argsort(-iou, axis=None):
            i, j = divmod(int(flat), iou.shape[1])
            if iou[i, j] < iou_min:
                break
            if i in used_y or j in used_g:
                continue
            used_y.add(i)
            used_g.add(j)
            out[(int(f), int(y.iloc[i]["yolo_id"]))] = int(g.iloc[j]["track_id"])
    return out


def fcw_frames(det, gt, frames, half_w, warn_s):
    """Frame-level FCW counts for P0 and P1 on one sequence."""
    from adas.policies import lead_only

    gt_in = gt[gt["X"].abs() <= half_w]
    gt_alert = set()
    for f, g in gt_in.groupby("frame"):
        lead = g.loc[g["Z"].idxmin()]
        if lead["ttc_gt"] > 0 and lead["ttc_gt"] <= warn_s:
            gt_alert.add(int(f))
    p0, p1 = set(), set()
    for f, g in det.groupby("frame"):
        objs = [
            {"z_m": r.z_hat, "in_path": bool(r.in_path), "level": int(r.level)}
            for r in g.itertuples()
        ]
        if any(o["in_path"] and o["level"] >= 1 for o in objs):
            p0.add(int(f))
        lead = lead_only(objs)
        if lead is not None and lead["level"] >= 1:
            p1.add(int(f))
    res = {}
    for name, pred in (("P0", p0), ("P1", p1)):
        tp = len(pred & gt_alert)
        res[name] = {
            "tp": tp,
            "fp": len(pred - gt_alert),
            "fn": len(gt_alert - pred),
            "frames": int(frames),
        }
    return res


def cutin_events(det, gt, mt, half_w, outer, max_z):
    """Cut-in recall/precision records for one sequence."""
    ev = []  # GT events: (track, entry_frame, class)
    for tid, g in gt.sort_values("frame").groupby("track_id"):
        ax, z, fr = g["X"].abs().to_numpy(), g["Z"].to_numpy(), g["frame"].to_numpy()
        for i in range(len(ax)):
            if half_w < ax[i] <= outer:
                j = np.where(
                    (ax[i + 1 :] <= half_w) & (fr[i + 1 :] - fr[i] <= ENTRY_FRAMES)
                )[0]
                if len(j) and z[i + 1 + j[0]] <= max_z:
                    ev.append((int(tid), int(fr[i + 1 + j[0]]), g["type"].iloc[0]))
                    break
    alerts = det[det["cutin"]][["frame", "yolo_id", "cls"]].astype(
        {"frame": int, "yolo_id": int}
    )
    recs = []
    for tid, entry, cls in ev:
        hit = [
            f
            for f, y in zip(alerts["frame"], alerts["yolo_id"])
            if mt.get((f, y)) == tid and entry - ENTRY_FRAMES <= f <= entry
        ]
        recs.append(
            {
                "track": tid,
                "cls": cls,
                "detected": bool(hit),
                "lead_s": (entry - min(hit)) / 10.0 if hit else None,
            }
        )
    gt_in = {
        (int(t), int(f))
        for t, f, x in zip(gt["track_id"], gt["frame"], gt["X"])
        if abs(x) <= half_w
    }
    gt_cls = dict(zip(gt["track_id"].astype(int), gt["type"]))
    prec = []
    for y, g in alerts.groupby("yolo_id"):
        f = int(g["frame"].min())  # first alert of each detection track
        tid = mt.get((f, int(y)))
        ok = tid is not None and any(
            (tid, f + k) in gt_in for k in range(1, ENTRY_FRAMES + 1)
        )
        cls = gt_cls.get(tid, g["cls"].iloc[0]) if tid is not None else g["cls"].iloc[0]
        prec.append({"cls": cls, "true": bool(ok)})
    return recs, prec


def boot_ci(per_seq, fn):
    rng = np.random.default_rng(SEED)
    keys = list(per_seq)
    vals = []
    for _ in range(NBOOT):
        pick = rng.choice(keys, len(keys), replace=True)
        v = fn([per_seq[k] for k in pick])
        if v is not None and np.isfinite(v):
            vals.append(v)
    return (
        [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        if vals
        else None
    )


def ratio(a, b):
    return a / b if b else None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--e1", required=True, help="E1 output dir with track_cache/")
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    from adas.sources import read_p2
    from dtt import tracking_io as tio

    m = load_04(cfg)
    dcfg = tio.load_config(Path(cfg["paths"]["dtt_repo"]) / "config.yaml")
    priors = m.load_priors(dcfg, cfg["range"]["priors_json"])
    e1 = Path(args.e1)
    half_w, warn = cfg["corridor"]["half_width_m"], dcfg["ttc"]["warn_s"]
    c = cfg["cutin"]
    per_seq, recs_all, prec_all, check_rows = {}, [], [], []
    for seq in tio.list_sequences(dcfg):
        p2 = read_p2(Path(cfg["paths"]["kitti_tracking"]) / "calib" / f"{seq}.txt")
        det = detections(
            cfg,
            m,
            dcfg,
            priors,
            seq,
            next((e1 / "track_cache").glob(f"yolo_tracks_{seq}_*.csv")),
            p2,
        )
        gt = gt_table(dcfg, seq)
        nfr = len(
            list(
                (Path(cfg["paths"]["kitti_tracking"]) / "image_02" / seq).glob("*.png")
            )
        )
        per_seq[seq] = fcw_frames(det, gt, nfr, half_w, warn)
        mt = match(det, gt, dcfg["yolo"]["match_iou"])
        r, p = cutin_events(det, gt, mt, half_w, c["band_outer_m"], c["max_z_m"])
        recs_all += [{**x, "seq": seq} for x in r]
        prec_all += [{**x, "seq": seq} for x in p]
        flags = pd.read_csv(
            next((e1 / "track_cache").glob(f"yolo_tracks_{seq}_*.csv"))
        )[["frame", "yolo_id", "in_fixed"]]
        chk = det.merge(flags, on=["frame", "yolo_id"])
        check_rows.append(int((chk["in_path"] != chk["in_fixed"]).sum()))
        print(
            f"seq {seq}: frames {nfr}, dets {len(det)}, GT cut-in events {len(r)}, cut-in alerts {len(p)}",
            flush=True,
        )

    def agg(lst, name):
        tp = sum(x[name]["tp"] for x in lst)
        fp = sum(x[name]["fp"] for x in lst)
        fn = sum(x[name]["fn"] for x in lst)
        fr = sum(x[name]["frames"] for x in lst)
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "frames": fr,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "false_alerts_per_min": fp / (fr / 600.0),
        }

    fcw = {k: agg(list(per_seq.values()), k) for k in ("P0", "P1")}
    for k in fcw:
        fcw[k]["precision_ci95"] = boot_ci(
            per_seq, lambda l, k=k: agg(l, k)["precision"]
        )
        fcw[k]["recall_ci95"] = boot_ci(per_seq, lambda l, k=k: agg(l, k)["recall"])
    d = lambda l, key: (agg(l, "P1")[key] or 0) - (agg(l, "P0")[key] or 0)  # noqa: E731
    fcw["P1_minus_P0"] = {
        "precision": d(list(per_seq.values()), "precision"),
        "recall": d(list(per_seq.values()), "recall"),
        "precision_ci95": boot_ci(per_seq, lambda l: d(l, "precision")),
        "recall_ci95": boot_ci(per_seq, lambda l: d(l, "recall")),
    }
    better = (
        fcw["P1_minus_P0"]["precision_ci95"][0] > 0
        and fcw["P1"]["recall"] >= 0.9 * fcw["P0"]["recall"]
    )
    fcw["decision"] = "P1 better than P0" if better else "not shown"

    R, P = pd.DataFrame(recs_all), pd.DataFrame(prec_all)

    def cut(sub_r, sub_p):
        return {
            "gt_events": int(len(sub_r)),
            "detected": int(sub_r["detected"].sum()) if len(sub_r) else 0,
            "recall": ratio(int(sub_r["detected"].sum()), len(sub_r))
            if len(sub_r)
            else None,
            "alerts": int(len(sub_p)),
            "true_alerts": int(sub_p["true"].sum()) if len(sub_p) else 0,
            "precision": ratio(int(sub_p["true"].sum()), len(sub_p))
            if len(sub_p)
            else None,
            "lead_time_median_s": float(sub_r["lead_s"].dropna().median())
            if len(sub_r) and sub_r["lead_s"].notna().any()
            else None,
            "events_per_seq": sub_r.groupby("seq").size().to_dict()
            if len(sub_r)
            else {},
        }

    veh_r, veh_p = R[R["cls"].isin(VEHICLE)], P[P["cls"].isin(VEHICLE)]
    cutin = {
        "all": cut(R, P),
        "vehicle": cut(veh_r, veh_p),
        "vulnerable": cut(R[~R["cls"].isin(VEHICLE)], P[~P["cls"].isin(VEHICLE)]),
    }
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_e1b"
    out.mkdir(parents=True)
    R.to_csv(out / "cutin_events.csv", index=False)
    P.to_csv(out / "cutin_alerts.csv", index=False)
    res = {
        "fcw_frame_level": fcw,
        "cutin": cutin,
        "per_sequence_fcw": per_seq,
        "check_in_path_vs_e1_mismatch_rows": int(sum(check_rows)),
        "_meta": {
            "argv": sys.argv,
            "utc": utc,
            "protocol_sha256": file_sha256(PROTOCOL),
            "config_sha256": config_sha256(),
            "e1_dir": str(e1),
            "cutin_params": c,
            "half_width_m": half_w,
        },
    }
    (out / "e1b_metrics.json").write_text(
        json.dumps(res, indent=2, default=str), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "fcw": {
                    k: {kk: vv for kk, vv in v.items()}
                    for k, v in fcw.items()
                    if k != "decision"
                },
                "decision": fcw["decision"],
                "cutin": cutin,
                "check_mismatch": res["check_in_path_vs_e1_mismatch_rows"],
            },
            indent=1,
            default=str,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
