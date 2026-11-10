"""v10 steps 5-6: object TTC with image cues on the D1 tracks of KITTI Tracking (B1). Same rows, GT (nearest face) and
metrics as v8 (scripts/75_ttc_kf.py); methods added: P0 box ratio, raw image cues, MultiCueEKF (EKF-h + cue).

  /d/adas_work/.venv/Scripts/python.exe scripts/80_ttc_v10.py --phase dev  --cue oxm=<run dir> [--cue p3=<run dir> ...]
  /d/adas_work/.venv/Scripts/python.exe scripts/80_ttc_v10.py --phase eval        # reads protocols/protocol_v10_ttc.json (committed)

A cue run dir holds tracking_box_logtau.csv (seq, frame, id, src, k, med, sd, n) from 79_cache_expansion.py / 83_ttcnet_predict.py.
dev: grid sigma_scale x gaps per cue, rule = lowest MiD among configs whose Warning onset delay (hysteresis) <= EKF-h + 0.2 s
and false events / h <= EKF-h; eval: the locked configs only, paired MiD vs EKF-h and vs LS-5 (bootstrap over tracks)."""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root, write_json
from dtt.ttc_kf import HEIGHT_ONLY_CLASSES, ScaleEKF, WindowLS
from dtt.ttc_multi import MultiCueEKF, r_of_logtau

_spec = importlib.util.spec_from_file_location(
    "v8kf", PROJECT_DIR / "scripts" / "75_ttc_kf.py"
)
v8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v8)


def load_cue(run_dir):
    d = pd.read_csv(Path(run_dir) / "tracking_box_logtau.csv", dtype={"seq": str})
    d = d[d.src == "yolo"]
    d["seq"] = d.seq.str.zfill(4)
    return {
        (r.seq, int(r.frame), int(r.id), int(r.k)): (r.med, r.sd)
        for r in d.itertuples()
    }


def run_seq(seq, methods, kfp, tcfg, priors, cues, v10):
    d = pd.read_csv(next((root() / v8.CACHE).glob(f"yolo_tracks_{seq}_*.csv")))
    fy, _, _ = v8.calib(seq)
    W, Himg = v8.img_wh(seq)
    dt = 1.0 / tcfg["fps"]
    floor = v10["cue"]["sigma_floor"]
    out = {m: [] for m in methods}
    for yid, g in d.sort_values("frame").groupby("yolo_id"):
        st = {m: None for m in methods}
        prev_h = {}
        for r in g.itertuples():
            h, w = max(r.y2 - r.y1, 1.0), max(r.x2 - r.x1, 1.0)
            z = fy * priors.get(r.cls, 1.6) / h
            t = r.frame * dt
            edge = r.x1 <= 2 or r.y1 <= 2 or r.x2 >= W - 2 or r.y2 >= Himg - 2
            honly = True  # EKF-h (v8 choice): height only for every class
            for m, sp in methods.items():
                kind = sp["kind"]
                if kind == "box_ratio":
                    ph = prev_h.get(r.frame - 1)
                    rr = r_of_logtau(np.log(ph / h), 1, dt) if ph else None
                elif kind == "ls":
                    st[m] = st[m] or WindowLS(sp["n"], tcfg["fps"])
                    rr = st[m].step(r.frame, h)
                elif kind == "cue_raw":
                    c = cues[sp["cue"]].get((seq, int(r.frame), int(yid), 1))
                    rr = r_of_logtau(c[0], 1, dt) if c and np.isfinite(c[0]) else None
                else:  # ekf / multi
                    if st[m] is None:
                        st[m] = (
                            MultiCueEKF(sp["p"], v10["cue"]["gate_nis"])
                            if kind == "multi"
                            else ScaleEKF(sp["p"])
                        )
                    cl = []
                    if kind == "multi":
                        # one cue (cue, sigma_scale, sigma_floor, gaps) or several (OX-MP: list under "cues")
                        for cs in sp.get("cues", [sp]):
                            for k in cs["gaps"]:
                                c = cues[cs["cue"]].get(
                                    (seq, int(r.frame), int(yid), k)
                                )
                                if c and np.isfinite(c[0]) and np.isfinite(c[1]):
                                    sd = float(
                                        np.hypot(
                                            float(c[1]) * cs["sigma_scale"],
                                            cs.get("sigma_floor", floor),
                                        )
                                    )
                                    cl.append((k, float(c[0]), sd, dt))
                        o = st[m].step(
                            t,
                            w,
                            h,
                            z,
                            honly or edge or r.cls in HEIGHT_ONLY_CLASSES,
                            cl,
                        )
                    else:
                        o = st[m].step(
                            t, w, h, z, honly or edge or r.cls in HEIGHT_ONLY_CLASSES
                        )
                    min_age = sp.get("min_age", kfp["min_age"])
                    rr = o["r"] if o["age"] >= min_age else np.nan
                raw = np.nan if rr is None else rr
                rr = raw
                if not np.isnan(rr) and rr * z <= tcfg["min_closing_mps"]:
                    rr = 0.0
                out[m].append((r.frame, yid, raw, rr))
            prev_h[r.frame] = h
    return {
        m: pd.DataFrame(v, columns=["frame", "yolo_id", "r_raw", "r"])
        for m, v in out.items()
    }


def build(cfg, seqs, methods, cues):
    tcfg, kfp = cfg["ttc"], cfg["v8"]["kf"]
    near = pd.read_csv(root() / v8.ROWS / "frames_near_V2M.csv", dtype={"seq": str})
    old = pd.read_csv(
        root() / v8.ROWS / "frames_old_H_eff_center.csv", dtype={"seq": str}
    )
    near["lateral_old"] = old.lateral_hat
    near = near[near.seq.isin(seqs)]
    priors = json.loads(
        (PROJECT_DIR / "protocols" / "priors_near_v2m.json").read_text()
    )["priors"]
    tabs = {m: [] for m in methods}
    for s in seqs:
        rs = run_seq(s, methods, kfp, tcfg, priors, cues, cfg["v10"])
        rows = near[near.seq == s]
        for m, df in rs.items():
            tabs[m].append(rows.merge(df, on=["frame", "yolo_id"], how="left"))
    frames = sum(
        len(list((root() / v8.TRACKING / "image_02" / s).glob("*.png"))) for s in seqs
    )
    return {
        m: pd.concat(v).sort_values(["seq", "track_id", "frame"])
        for m, v in tabs.items()
    }, frames / tcfg["fps"] / 3600


def base_methods(ekf_p):
    return {
        "P0-box-ratio": dict(kind="box_ratio"),
        "LS5": dict(kind="ls", n=5),
        "EKF-h": dict(kind="ekf", p=ekf_p),
    }


def ttc_bins(tab, tcfg, edges=(0, 3, 6, 20)):
    """RTE (%) and MiD by TSTTC bins on approaching frames (raw rate, finite TTC estimate)."""
    dt = 1.0 / tcfg["fps"]
    a = tab[(tab.ttc_gt_near > dt) & tab.r_raw.notna() & (tab.r_raw * dt < 0.95)]
    est = (1 / a.r_raw.where(a.r_raw > 1e-6)).fillna(1e3).clip(upper=1e3)
    rte = np.abs(est - a.ttc_gt_near) / a.ttc_gt_near * 100
    mid = np.abs(np.log(1 - dt * a.r_raw) - np.log(1 - dt / a.ttc_gt_near)) * 1e4
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a.ttc_gt_near > lo) & (a.ttc_gt_near <= hi)
        if m.sum():
            out[f"{lo}-{hi}"] = dict(
                n=int(m.sum()),
                mid_mean=float(mid[m].mean()),
                rte_median=float(rte[m].median()),
            )
    return out


def sf15_seen_frames(cfg, margin=10):
    """(seq, frame) of tracking frames within +-margin of a frame that is a near-duplicate of a KITTI SF2015 TRAINING
    scene (K-160 or K-40) - frames a KITTI-fine-tuned dense model may have seen (sensitivity analysis)."""
    import importlib.util as iu

    from dtt.config import latest_run
    from dtt.split import dhash

    ov = latest_run(cfg, "sf15_overlap")
    z = np.load(ov / "tracking_dhash.npz")
    sf = root() / cfg["v10"]["sf15_dir"] / "training" / "image_2"
    sh = np.stack(
        [dhash(sf / f"{i:06d}_{t}.png") for i in range(200) for t in (10, 11)]
    )
    sp = iu.spec_from_file_location(
        "o76", PROJECT_DIR / "scripts" / "76_sf15_overlap.py"
    )
    o76 = iu.module_from_spec(sp)
    sp.loader.exec_module(o76)
    hits = {
        (str(z["seq"][j]), int(z["frame"][j]))
        for _, j, _ in o76.cross_pairs(sh, z["hash"], cfg["v10"]["dhash_max_dist"])
    }
    return {(s, f + d) for s, f in hits for d in range(-margin, margin + 1)}


def drop_frames(tabs, frames):
    key = lambda t: list(zip(t.seq.astype(str), t.frame.astype(int)))  # noqa: E731
    return {m: t[[k not in frames for k in key(t)]] for m, t in tabs.items()}


def evaluate(tabs, cfg, hours, ref="EKF-h"):
    tcfg, kfp = cfg["ttc"], cfg["v8"]["kf"]
    res = {
        m: dict(v8.metrics(t, tcfg, kfp, hours), tsttc_bins=ttc_bins(t, tcfg))
        for m, t in tabs.items()
    }
    for m in tabs:
        for b in (ref, "LS5"):
            if m != b and m not in ("LS5",):
                res[m][f"paired_mid_minus_{b}"] = v8.paired_mid(tabs[m], tabs[b], cfg)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "eval"], required=True)
    ap.add_argument(
        "--cue", action="append", default=[], help="name=run_dir (dev only)"
    )
    args = ap.parse_args()
    cfg = load_config()
    kfp, v10 = cfg["v8"]["kf"], cfg["v10"]
    ekf_p = dict(
        kfp,
        **json.loads((PROJECT_DIR / cfg["v8"]["protocol_ttc_kf"]).read_text())[
            "ekf_params"
        ],
    )
    if args.phase == "dev":
        cue_dirs = dict(c.split("=", 1) for c in args.cue)
        cues = {k: load_cue(v) for k, v in cue_dirs.items()}
        methods = base_methods(ekf_p)
        for c in cues:
            methods[f"{c}-raw"] = dict(kind="cue_raw", cue=c)
            for sc in v10["cue"]["sigma_scale_grid"]:
                for fl in v10["cue"][
                    "sigma_floor_grid"
                ]:  # per-object systematic error, added in quadrature
                    for gaps in ([1], [1, 2]):
                        methods[f"OX-{c}_s{sc}_f{fl}_k{''.join(map(str, gaps))}"] = (
                            dict(
                                kind="multi",
                                p=ekf_p,
                                cue=c,
                                sigma_scale=sc,
                                sigma_floor=fl,
                                gaps=gaps,
                            )
                        )
        tabs, hours = build(cfg, kfp["dev_sequences"], methods, cues)
        res = evaluate(tabs, cfg, hours)
        ref = res["EKF-h"]["hyst"]
        chosen = {}
        for c in cues:
            ok = {
                m: r
                for m, r in res.items()
                if m.startswith(f"OX-{c}_")
                and r["hyst"]["onset_delay_warning_median_s"] is not None
                and r["hyst"]["onset_delay_warning_median_s"]
                <= ref["onset_delay_warning_median_s"]
                + kfp["max_onset_delay_increase_s"]
                and r["hyst"]["false_events_per_hour"] <= ref["false_events_per_hour"]
            }
            best = min(ok, key=lambda m: ok[m]["mid_mean"]) if ok else None
            chosen[c] = dict(
                method=best,
                spec={k: v for k, v in methods[best].items() if k != "p"}
                if best
                else None,
                run_dir=cue_dirs[c],
            )
        picked = [dict(chosen[c]["spec"]) for c in cues if chosen[c]["method"]]
        if (
            len(picked) >= 2
        ):  # OX-MP: every chosen cue together, each with its own dev-chosen settings (analysis)
            mp = {
                "LS5": methods["LS5"],
                "EKF-h": methods["EKF-h"],
                "OX-MP": dict(kind="multi", p=ekf_p, cues=picked),
            }
            tmp, _ = build(cfg, kfp["dev_sequences"], mp, cues)
            r_mp = evaluate(tmp, cfg, hours)["OX-MP"]
            res["OX-MP"] = r_mp
            chosen["MP"] = dict(method="OX-MP", spec=dict(cues=picked))
        run = out_dir(cfg, "ttc_v10_dev")
        write_json(
            run / "ttc_v10_dev.json",
            dict(
                results=res,
                chosen=chosen,
                hours=hours,
                cue_dirs=cue_dirs,
                rule="lowest MiD; Warning onset delay (hyst) <= EKF-h + max_onset_delay_increase_s; false events/h <= EKF-h",
            ),
            cfg,
        )
        for m, r in res.items():
            p = r.get("paired_mid_minus_EKF-h", {})
            print(
                f"{m:26s} MiD {r['mid_mean']:7.1f} dEKF {p.get('est', float('nan')):7.1f} {p.get('ci95', '')} jit {r['jitter_sd_dr']:.3f} "
                f"delay {r['hyst']['onset_delay_warning_median_s']} FA/h {r['hyst']['false_events_per_hour']:.1f} cov {r['coverage']:.2f}"
            )
        print("chosen", chosen, "wrote", run)
        return
    proto_path = PROJECT_DIR / v10["protocol"]
    if not subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", v10["protocol"]],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    ).stdout.strip():
        sys.exit("REFUSED: protocol_v10_ttc.json not committed")
    proto = json.loads(proto_path.read_text())
    cues = {
        c: load_cue(PROJECT_DIR / d if not Path(d).is_absolute() else d)
        for c, d in proto["cue_runs"].items()
    }
    methods = base_methods(ekf_p)
    for c in cues:
        methods[f"{c}-raw"] = dict(kind="cue_raw", cue=c)
    for name, sp in proto["methods"].items():
        methods[name] = dict(sp, kind="multi", p=ekf_p)
    tabs, hours = build(cfg, kfp["eval_sequences"], methods, cues)
    res = evaluate(tabs, cfg, hours)
    seen = sf15_seen_frames(cfg, proto.get("sensitivity_margin_frames", 10))
    sub = drop_frames(tabs, seen)
    sens = {
        m: dict(
            mid_mean=v8.metrics(t, cfg["ttc"], kfp, hours)["mid_mean"],
            paired_mid_minus_EKF=v8.paired_mid(t, sub["EKF-h"], cfg)
            if m not in ("EKF-h", "LS5")
            else None,
        )
        for m, t in sub.items()
    }
    run = out_dir(cfg, "ttc_v10_eval")
    write_json(
        run / "ttc_v10_eval.json",
        dict(
            results=res,
            sensitivity_without_sf15_seen_frames=dict(
                n_frames_dropped=len(seen), results=sens
            ),
            protocol=v10["protocol"],
            sequences=kfp["eval_sequences"],
            hours=hours,
        ),
        cfg,
    )
    for m, r in res.items():
        p = r.get("paired_mid_minus_EKF-h", {})
        print(
            f"{m:22s} MiD {r['mid_mean']:7.1f} dEKF {p.get('est', float('nan')):7.1f} {p.get('ci95', '')} jit {r['jitter_sd_dr']:.3f} "
            f"delay {r['hyst']['onset_delay_warning_median_s']} FA/h {r['hyst']['false_events_per_hour']:.1f} ev {r['hyst']['detected_windowed']}/{r['hyst']['gt_events']}"
        )
    print("wrote", run)


if __name__ == "__main__":
    main()
