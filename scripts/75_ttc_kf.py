"""v8: Kalman / alternative TTC filters on the final system's D1 tracks (KITTI Tracking), dev tuning then locked eval.

  /d/adas_work/.venv/Scripts/python.exe scripts/75_ttc_kf.py --phase dev     # grid sigma_e x sigma_a on dev sequences
  /d/adas_work/.venv/Scripts/python.exe scripts/75_ttc_kf.py --phase eval    # needs protocols/protocol_v8_ttc_kf.json committed

Every filter runs online over ALL tracked detections of a D1 track (ADAS_Pipeline_v1 E1 track cache), frame order; the
matched rows of the E1-near run carry the GT (nearest-face TTC, lateral X). Reference = nearest face, 0018/0019 never used.
Metrics: MiD and TTC error by GT bin (approaching objects), jitter = SD of frame-to-frame change of r, warning flicker
(level changes per track beyond GT changes), onset delay of Warning / Critical vs GT, event recall and false events / hour."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root, write_json
from dtt.ttc_kf import (
    HEIGHT_ONLY_CLASSES,
    AlphaBeta,
    ScaleEKF,
    WindowLS,
    ema,
    levels_hysteresis,
    levels_plain,
)

ROWS = "ADAS_Pipeline_v1/outputs/20261030T104806Z_e1near"
CACHE = "ADAS_Pipeline_v1/outputs/20261028T130305Z_e1/track_cache"
TRACKING = "00_SHARED_INTEGRATION/canonical/KITTI/Tracking/training"
HALF_W = 1.75
BINS = [0, 1.5, 2.7, 5, 10]
N_BOOT, SEED = 2000, 17


def calib(seq):
    for line in (root() / TRACKING / "calib" / f"{seq}.txt").read_text().splitlines():
        if line.startswith("P2:"):
            p = [float(x) for x in line.split()[1:]]
            return p[5], p[2], p[0]  # fy, cx, fx
    raise ValueError(seq)


def img_wh(seq):
    import cv2

    im = cv2.imread(
        str(sorted((root() / TRACKING / "image_02" / seq).glob("*.png"))[0])
    )
    return im.shape[1], im.shape[0]


def run_filters(seq, methods, kfp, tcfg, priors):
    """{method: DataFrame(frame, yolo_id, r)} for every tracked detection of the sequence."""
    d = pd.read_csv(next((root() / CACHE).glob(f"yolo_tracks_{seq}_*.csv")))
    fy, _, _ = calib(seq)
    W, Himg = img_wh(seq)
    dt = 1.0 / tcfg["fps"]
    out = {m: [] for m in methods}
    for yid, g in d.sort_values("frame").groupby("yolo_id"):
        st = {m: None for m in methods}
        for r in g.itertuples():
            h, w = max(r.y2 - r.y1, 1.0), max(r.x2 - r.x1, 1.0)
            z = fy * priors.get(r.cls, 1.6) / h
            t = r.frame * dt
            edge = r.x1 <= 2 or r.y1 <= 2 or r.x2 >= W - 2 or r.y2 >= Himg - 2
            for m, spec in methods.items():
                kind = spec["kind"]
                if st[m] is None:
                    if kind in ("ekf", "kflin"):
                        st[m] = ScaleEKF(
                            dict(kfp, **spec.get("p", {})), linear=kind == "kflin"
                        )
                    elif kind == "ls":
                        st[m] = WindowLS(spec["n"], tcfg["fps"])
                    elif kind == "ema":
                        st[m] = [WindowLS(5, tcfg["fps"]), None]
                    elif kind == "ab":
                        st[m] = AlphaBeta(
                            *kfp["alpha_beta"], tcfg["fps"], kfp["max_gap_s"]
                        )
                if kind in ("ekf", "kflin"):
                    o = st[m].step(
                        t,
                        w,
                        h,
                        z,
                        spec.get("h_only", False)
                        or r.cls in HEIGHT_ONLY_CLASSES
                        or edge,
                    )
                    rr = o["r"] if o["age"] >= kfp["min_age"] else np.nan
                elif kind == "ls":
                    rr = st[m].step(r.frame, h)
                elif kind == "ema":
                    x = st[m][0].step(r.frame, h)
                    st[m][1] = (
                        ema(st[m][1], x, kfp["ema_gamma"])
                        if x is not None
                        else st[m][1]
                    )
                    rr = st[m][1] if x is not None else None
                else:
                    rr = st[m].step(t, h)
                rr = np.nan if rr is None else rr
                if not np.isnan(rr) and rr * z <= tcfg["min_closing_mps"]:
                    rr = 0.0  # not closing fast enough: no TTC (Safe), same gate as dtt.ttc.ttc_from_scale
                out[m].append((r.frame, yid, rr))
    return {
        m: pd.DataFrame(v, columns=["frame", "yolo_id", "r"]) for m, v in out.items()
    }


def metrics(tab, tcfg, kfp, hours):
    """tab: matched rows with r (one method) sorted by seq, track, frame."""
    dt = 1.0 / tcfg["fps"]
    lv_cfg = dict(
        warn_s=tcfg["warn_s"],
        critical_s=tcfg["critical_s"],
        warn_off_s=kfp["warn_off_s"],
        critical_off_s=kfp["critical_off_s"],
        min_hold_s=kfp["min_hold_s"],
    )
    a = tab[
        (tab.ttc_gt_near > dt)
        & (tab.ttc_gt_near <= tcfg["max_ttc_s"])
        & tab.r.notna()
        & (tab.r > 0)
        & (tab.r * dt < 0.95)
    ]
    mid = np.abs(np.log(1 - dt * a.r) - np.log(1 - dt / a.ttc_gt_near)) * 1e4
    err = 1 / a.r - a.ttc_gt_near
    res = dict(
        n_approach=int(len(a)),
        mid_mean=float(mid.mean()),
        mid_median=float(np.median(mid)),
        coverage=float(
            len(a)
            / max(
                ((tab.ttc_gt_near > dt) & (tab.ttc_gt_near <= tcfg["max_ttc_s"])).sum(),
                1,
            )
        ),
    )
    res["by_bin"] = {
        f"{lo}-{hi}": dict(
            n=int(m.sum()),
            median_abs=float(err[m].abs().median()),
            p90_abs=float(err[m].abs().quantile(0.9)),
            signed_mean=float(err[m].mean()),
            mid_mean=float(mid[m].mean()),
        )
        for lo, hi in zip(BINS[:-1], BINS[1:])
        for m in [(a.ttc_gt_near > lo) & (a.ttc_gt_near <= hi)]
        if m.sum()
    }
    jit, flick, delays, delays_c, ev = [], [], [], [], []
    for (s, tid), g in tab.groupby(["seq", "track_id"]):
        r = g.r.to_numpy()
        ok = ~np.isnan(r[1:]) & ~np.isnan(r[:-1]) & (np.diff(g.frame.to_numpy()) == 1)
        jit += list(np.diff(r)[ok])
        t = g.frame.to_numpy() * dt
        for name, lv in (
            ("plain", levels_plain(r, lv_cfg)),
            ("hyst", levels_hysteresis(r, t, lv_cfg)),
        ):
            g = g.assign(**{f"lvl_{name}": lv})
        gt_lv = levels_plain(
            1 / g.ttc_gt_near.where(g.ttc_gt_near > 0).to_numpy(), lv_cfg
        )
        for name in ("plain", "hyst"):
            lv = g[f"lvl_{name}"].to_numpy()
            flick.append(
                (
                    name,
                    max(
                        0,
                        int((np.diff(lv) != 0).sum())
                        - int((np.diff(gt_lv) != 0).sum()),
                    ),
                )
            )
        inp = (g.X.abs() <= HALF_W).to_numpy()
        inpred = (g.lateral_old.abs() <= HALF_W).to_numpy()
        gt_on = np.where((gt_lv >= 1) & inp)[0]
        for name in ("plain", "hyst"):
            lv = g[f"lvl_{name}"].to_numpy()
            pr_on = np.where((lv >= 1) & inpred)[0]
            ev.append((name, len(gt_on) > 0, len(pr_on) > 0))
            if len(gt_on) and len(pr_on):
                delays.append((name, (t[pr_on[0]] - t[gt_on[0]])))
            gc, pc = np.where((gt_lv >= 2) & inp)[0], np.where((lv >= 2) & inpred)[0]
            if len(gc) and len(pc):
                delays_c.append((name, t[pc[0]] - t[gc[0]]))
    res["jitter_sd_dr"] = float(np.std(jit))
    for name in ("plain", "hyst"):
        e = [(gt, pr) for n, gt, pr in ev if n == name]
        dl = [x for n, x in delays if n == name]
        dc = [x for n, x in delays_c if n == name]
        res[name] = dict(
            extra_level_changes_per_track=float(
                np.mean([f for n, f in flick if n == name])
            ),
            onset_delay_warning_median_s=float(np.median(dl)) if dl else None,
            onset_delay_critical_median_s=float(np.median(dc)) if dc else None,
            gt_events=int(sum(g for g, _ in e)),
            detected=int(sum(g and p for g, p in e)),
            false_events_per_hour=float(sum(p and not g for g, p in e) / hours),
        )
    return res


def build(cfg, seqs, methods):
    """Matched rows of the E1-near run + r of every method (merged on seq, frame, yolo_id)."""
    tcfg, kfp = cfg["ttc"], cfg["v8"]["kf"]
    near = pd.read_csv(root() / ROWS / "frames_near_V2M.csv", dtype={"seq": str})
    old = pd.read_csv(root() / ROWS / "frames_old_H_eff_center.csv", dtype={"seq": str})
    near["lateral_old"] = old.lateral_hat
    near = near[near.seq.isin(seqs)]
    priors = json.loads(
        (PROJECT_DIR / "protocols" / "priors_near_v2m.json").read_text()
    )["priors"]
    tabs = {m: [] for m in methods}
    for s in seqs:
        rs = run_filters(s, methods, kfp, tcfg, priors)
        rows = near[near.seq == s]
        for m, df in rs.items():
            tabs[m].append(rows.merge(df, on=["frame", "yolo_id"], how="left"))
    frames = sum(
        len(list((root() / TRACKING / "image_02" / s).glob("*.png"))) for s in seqs
    )
    hours = frames / tcfg["fps"] / 3600
    return {
        m: pd.concat(v).sort_values(["seq", "track_id", "frame"])
        for m, v in tabs.items()
    }, hours


def methods_all(kfp, ekf_p):
    return {
        "LS5": dict(kind="ls", n=5),
        "LS9": dict(kind="ls", n=9),
        "EMA": dict(kind="ema"),
        "AB": dict(kind="ab"),
        "KF-lin": dict(kind="kflin", p=ekf_p, h_only=True),
        "EKF-h": dict(kind="ekf", p=ekf_p, h_only=True),
        "EKF": dict(kind="ekf", p=ekf_p),
        "EKF-nogate": dict(kind="ekf", p=dict(ekf_p, gate_nis=1e9)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "eval"], required=True)
    args = ap.parse_args()
    cfg = load_config()
    kfp = cfg["v8"]["kf"]
    if args.phase == "dev":
        grid = {
            f"EKF_e{e}_a{a}": dict(kind="ekf", p=dict(sigma_e=e, sigma_a=a))
            for e in kfp["sigma_e_grid"]
            for a in kfp["sigma_a_grid"]
        }
        methods = dict(LS5=dict(kind="ls", n=5), **grid)
        tabs, hours = build(cfg, kfp["dev_sequences"], methods)
        res = {m: metrics(t, cfg["ttc"], kfp, hours) for m, t in tabs.items()}
        base_delay = res["LS5"]["plain"]["onset_delay_warning_median_s"]
        ok = {
            m: r
            for m, r in res.items()
            if m != "LS5"
            and r["hyst"]["onset_delay_warning_median_s"] is not None
            and r["hyst"]["onset_delay_warning_median_s"]
            <= base_delay + kfp["max_onset_delay_increase_s"]
        }
        best = min(ok, key=lambda m: ok[m]["mid_mean"]) if ok else None
        run = out_dir(cfg, "ttc_kf_dev")
        write_json(
            run / "ttc_kf_dev.json",
            dict(
                results=res,
                chosen=best,
                chosen_params=methods[best]["p"] if best else None,
                rule="lowest MiD mean among EKF configs whose median Warning onset delay (hysteresis) <= LS5 + "
                f"{kfp['max_onset_delay_increase_s']} s",
                hours=hours,
            ),
            cfg,
        )
        for m, r in res.items():
            print(
                f"{m:14s} MiD {r['mid_mean']:.1f} jit {r['jitter_sd_dr']:.3f} delay {r['plain']['onset_delay_warning_median_s']}/{r['hyst']['onset_delay_warning_median_s']} flick {r['plain']['extra_level_changes_per_track']:.2f}/{r['hyst']['extra_level_changes_per_track']:.2f}"
            )
        print("chosen", best, "wrote", run)
        return
    proto = json.loads((PROJECT_DIR / cfg["v8"]["protocol_ttc_kf"]).read_text())
    if not subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", cfg["v8"]["protocol_ttc_kf"]],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    ).stdout.strip():
        sys.exit("REFUSED: protocol_v8_ttc_kf.json not committed")
    methods = methods_all(kfp, proto["ekf_params"])
    tabs, hours = build(cfg, kfp["eval_sequences"], methods)
    res = {m: metrics(t, cfg["ttc"], kfp, hours) for m, t in tabs.items()}
    # paired bootstrap over tracks: MiD and jitter, EKF - LS5
    dt = 1.0 / cfg["ttc"]["fps"]
    a, b = tabs["EKF"], tabs["LS5"]
    key = ["seq", "track_id", "frame"]
    j = a.merge(b, on=key, suffixes=("_k", "_l"))
    j = j[
        (j.ttc_gt_near_k > dt)
        & (j.ttc_gt_near_k <= cfg["ttc"]["max_ttc_s"])
        & (j.r_k > 0)
        & (j.r_l > 0)
        & (j.r_k * dt < 0.95)
        & (j.r_l * dt < 0.95)
    ]
    g = np.log(1 - dt / j.ttc_gt_near_k)
    j["d"] = (
        np.abs(np.log(1 - dt * j.r_k) - g) - np.abs(np.log(1 - dt * j.r_l) - g)
    ) * 1e4
    tr = {k: v.d.to_numpy() for k, v in j.groupby(["seq", "track_id"])}
    keys = list(tr)
    rng = np.random.default_rng(SEED)
    boot = [
        np.concatenate(
            [tr[keys[i]] for i in rng.integers(0, len(keys), len(keys))]
        ).mean()
        for _ in range(N_BOOT)
    ]
    res["paired_mid_EKF_minus_LS5"] = dict(
        est=float(j.d.mean()),
        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        n=int(len(j)),
        n_tracks=len(keys),
    )
    run = out_dir(cfg, "ttc_kf_eval")
    write_json(
        run / "ttc_kf_eval.json",
        dict(
            results=res,
            protocol=cfg["v8"]["protocol_ttc_kf"],
            ekf_params=proto["ekf_params"],
            hours=hours,
        ),
        cfg,
    )
    for m, r in res.items():
        if m.startswith("paired"):
            print(m, r)
            continue
        print(
            f"{m:11s} MiD {r['mid_mean']:.1f} jit {r['jitter_sd_dr']:.3f} delayW {r['plain']['onset_delay_warning_median_s']}/{r['hyst']['onset_delay_warning_median_s']} "
            f"flick {r['plain']['extra_level_changes_per_track']:.2f}/{r['hyst']['extra_level_changes_per_track']:.2f} ev {r['hyst']['detected']}/{r['hyst']['gt_events']} FA/h {r['hyst']['false_events_per_hour']:.1f}"
        )
    print("wrote", run)


if __name__ == "__main__":
    main()
