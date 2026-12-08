"""v4 audit 1 - repeatability of the V2 (class height) distance method.

  R1  is the pipeline deterministic? (V2 fit twice; geometric methods recomputed; 03 re-run for DisNet)
  R2  how many objects are needed to calibrate the class height H? (N = 1 is the paper's single-reference calibration)
  R3  does H change from one recording day to another?
  R4  repeatability on KITTI Tracking (within-track noise, between-track bias, ICC, RC) for V2-asis, V2-M and G
  R5  sensitivity to +-1/+-2 px of box noise

  python scripts/10_audit_repeatability.py [--skip-rerun-03]
The Test day is dropped right after loading and never used."""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import (
    REF_COL,
    REFS,
    class_height,
    fit_set,
    for_ref,
    frame_clusters,
    jitter_sensitivity,
    load_audit_objects,
    load_script,
    val_with_yolo,
)
from dtt.audit_tracking import method_tables, tracking_methods, tracking_repeatability
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.geometry import (
    apply_height_offset,
    fit_effective_height,
    z_from_height,
)
from dtt.metrics import bootstrap_median_clustered

plt.rcParams.update(
    {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 12}
)
COLORS = {"near": "#1f77b4", "center": "#d62728"}
METRICS = ["abs_rel", "mae", "rmse", "delta10", "bias"]


def float_hash(values) -> str:
    return hashlib.sha256(np.asarray(values, float).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------ R1
def r1(cfg, kept, frames, fit, mod03, run, skip_rerun):
    classes, stamp = cfg["filter"]["classes"], cfg["v4"]["audit"]["baseline_stamp"]
    base = path_of(cfg, "outputs")
    old_prior = json.loads(
        (base / f"{stamp}_distance_val_yolo" / "priors_eff.json").read_text()
    )["priors"]
    old = json.loads((base / f"{stamp}_ablation_val" / "ablation.json").read_text())[
        "modes"
    ]
    h1 = [fit_effective_height(fit, classes)[c] for c in classes]
    h2 = [fit_effective_height(fit, classes)[c] for c in classes]
    out = dict(
        v2_fit_twice=dict(
            hash_run1=float_hash(h1),
            hash_run2=float_hash(h2),
            identical_bits=float_hash(h1) == float_hash(h2),
            equals_saved_priors_eff_json=[old_prior[c] for c in classes] == h1,
        )
    )

    # geometric methods in-process (DisNet shrunk to 1 epoch / 1 seed: only B1,V1a,V1,V2,V3 are compared)
    fast = copy.deepcopy(cfg)
    fast["disnet"]["epochs"], fast["seeds_disnet"], fast["bootstrap"]["n"] = (
        1,
        cfg["seeds_disnet"][:1],
        20,
    )
    F = mod03.fit_on_train(fast, None, kept)
    dets = {f: v for f, v in mod03.load_detections(cfg).items() if f in set(frames)}
    diffs = {}
    for mode in ["gt", "yolo"]:
        res, _ = mod03.evaluate(fast, F, kept, dets, "val", mode)
        for m in ["B1", "V1a", "V1", "V2", "V3"]:
            d = max(
                abs(res["overall"][m][k] - old[mode]["overall"][m][k]) for k in METRICS
            )
            assert res["overall"][m]["n"] == old[mode]["overall"][m]["n"]
            diffs.setdefault(m, {})[mode] = d
    out["geometric_max_abs_diff_vs_baseline"] = diffs
    worst = max(d for v in diffs.values() for d in v.values())
    out["geometric_worst"] = worst
    if worst > 1e-9:
        out["STOPPED"] = "geometric methods differ from the baseline run"
        write_json(run / "audit_repeatability.json", {"r1": out}, cfg)
        sys.exit(f"STOP: geometric diff {worst} > 1e-9, see {run}")
    if skip_rerun:
        return out

    # DisNet: run 03 for real (new run folders, nothing overwritten) and compare B2 / B2e with the baseline
    log = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "03_run_distance.py"),
            "--eval-split",
            "val",
            "--boxes",
            "both",
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    )
    (run / "rerun_03.log").write_text(log.stdout + "\n" + log.stderr, encoding="utf-8")
    assert log.returncode == 0, log.stderr[-2000:]
    new_dir = latest_run(cfg, "ablation_val")
    assert new_dir.name != f"{stamp}_ablation_val"
    new = json.loads((new_dir / "ablation.json").read_text())["modes"]
    out["rerun_03_folder"] = new_dir.name
    out["disnet_diff_vs_baseline"] = {
        m: {
            mode: {
                k: new[mode]["overall"][m][k] - old[mode]["overall"][m][k]
                for k in METRICS
            }
            for mode in ["gt", "yolo"]
        }
        for m in ["B2", "B2e"]
    }
    out["disnet_max_abs_diff"] = {
        m: max(abs(v) for mode in x.values() for v in mode.values())
        for m, x in out["disnet_diff_vs_baseline"].items()
    }
    out["geometric_max_abs_diff_rerun03"] = {
        m: max(
            abs(new[mode]["overall"][m][k] - old[mode]["overall"][m][k])
            for mode in ["gt", "yolo"]
            for k in METRICS
        )
        for m in ["B1", "V1a", "V1", "V2", "V3"]
    }
    return out


# ------------------------------------------------------------------ R2
def r2(cfg, fit, val, run):
    rc, classes = cfg["v4"]["repeatability"], cfg["filter"]["classes"]
    sizes, reps, target = rc["r2_sizes"], rc["r2_repeats"], rc["r2_cv_target_pct"]
    rng = np.random.RandomState(cfg["seed"])
    yv = val[val.matched]
    out = dict(
        note="N = 1 is the paper's single-reference calibration F = P*D/W: one object sets the class scale. "
        "H[class] = median(Z_ref*box_h/f_y) of N objects drawn WITHOUT replacement from the fit set; AbsRel on Val YOLO boxes "
        "(detector class), against the same reference. If a class has fewer than N fit objects all of them are used (capped=true); "
        "capped sizes are not used for the minimum-N rule.",
        n_repeats=reps,
        cv_target_pct=target,
    )
    for ref in REFS:
        f, v = for_ref(fit, ref), for_ref(yv, ref)
        q = {
            c: (
                f[f.type == c][REF_COL[ref]] * f[f.type == c].box_h / f[f.type == c].fy
            ).to_numpy()
            for c in classes
        }
        z, fy, h = v[REF_COL[ref]].to_numpy(), v.fy.to_numpy(), v.ybox_h.to_numpy()
        cidx = np.array([classes.index(c) for c in v.ycls])
        absrel = lambda Hrow: np.mean(
            np.abs(fy * Hrow[..., cidx] / h - z) / z, axis=-1
        )  # works for (classes,) and (reps, classes)
        table = {c: [] for c in classes}
        curve = []
        for N in sizes:
            Hmat = np.empty((reps, len(classes)))
            for k, c in enumerate(classes):
                x, n_use = q[c], min(N, len(q[c]))
                if n_use >= len(x):
                    Hmat[:, k] = np.median(x)
                else:
                    pick = np.argpartition(
                        rng.random((reps, len(x))), n_use - 1, axis=1
                    )[:, :n_use]  # random subset, no replacement
                    Hmat[:, k] = np.median(x[pick], axis=1)
                table[c].append(
                    dict(
                        N=N,
                        n_available=len(x),
                        n_used=n_use,
                        capped=bool(n_use < N),
                        H_mean=float(Hmat[:, k].mean()),
                        cv_pct=float(Hmat[:, k].std(ddof=1) / Hmat[:, k].mean() * 100),
                        p2_5=float(np.percentile(Hmat[:, k], 2.5)),
                        p97_5=float(np.percentile(Hmat[:, k], 97.5)),
                    )
                )
            ar = absrel(Hmat)
            curve.append(
                dict(
                    N=N,
                    abs_rel_mean=float(ar.mean()),
                    abs_rel_p2_5=float(np.percentile(ar, 2.5)),
                    abs_rel_p97_5=float(np.percentile(ar, 97.5)),
                )
            )
        H_all = np.array([np.median(q[c]) for c in classes])
        min_n = {}
        for c in classes:
            ok = [r["N"] for r in table[c] if not r["capped"] and r["cv_pct"] < target]
            min_n[c] = min(ok) if ok else None
        out[ref] = dict(
            n_fit_objects={c: len(q[c]) for c in classes},
            n_val_yolo_objects=len(v),
            per_class=table,
            curve=curve,
            all=dict(
                H={c: float(h_) for c, h_ in zip(classes, H_all)},
                abs_rel=float(absrel(H_all)),
            ),
            min_N_cv_below_target=min_n,
        )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for ref in REFS:
        c = out[ref]["curve"]
        x = [r["N"] for r in c]
        ax.plot(
            x,
            [r["abs_rel_mean"] for r in c],
            "o-",
            color=COLORS[ref],
            label=f"{ref}: mean of {reps} repeats",
        )
        ax.fill_between(
            x,
            [r["abs_rel_p2_5"] for r in c],
            [r["abs_rel_p97_5"] for r in c],
            color=COLORS[ref],
            alpha=0.2,
            label=f"{ref}: 2.5-97.5 %",
        )
        ax.axhline(
            out[ref]["all"]["abs_rel"],
            color=COLORS[ref],
            ls="--",
            lw=1.2,
            label=f"{ref}: all fit objects",
        )
    ax.set_xscale("log")
    ax.set(
        xlabel="Calibration objects per class, N (log scale; N = 1 is the paper's single reference)",
        ylabel="AbsRel on Val, YOLO boxes (fraction)",
        title="V2 accuracy vs number of calibration objects",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run / "fig_r2_absrel_vs_N.png", dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ R3
def r3(cfg, kept, clusters, run):
    classes, n_boot, seed = cfg["filter"]["classes"], cfg["bootstrap"]["n"], cfg["seed"]
    days = sorted(kept.day.unique())
    rows = []
    for ref in REFS:
        for c in classes:
            for day in days:
                s = for_ref(kept[(kept.type == c) & (kept.day == day)], ref)
                if len(s) == 0:
                    continue
                q = (s[REF_COL[ref]] * s.box_h / s.fy).to_numpy()
                cl = s.frame.map(clusters).to_numpy()
                ci = bootstrap_median_clustered(q, cl, n_boot, seed)
                rows.append(
                    dict(
                        ref=ref,
                        cls=c,
                        day=day,
                        n=len(s),
                        n_clusters=int(len(set(cl))),
                        H=ci["est"],
                        lo=ci["lo"],
                        hi=ci["hi"],
                    )
                )
    for r in rows:
        d1 = next(
            (
                x["H"]
                for x in rows
                if x["ref"] == r["ref"] and x["cls"] == r["cls"] and x["day"] == "D1"
            ),
            None,
        )
        r["dev_from_D1_pct"] = None if d1 is None else (r["H"] / d1 - 1) * 100
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, ref in zip(axs, REFS):
        for k, day in enumerate(days):
            rr = [
                next(
                    (
                        x
                        for x in rows
                        if x["ref"] == ref and x["cls"] == c and x["day"] == day
                    ),
                    None,
                )
                for c in classes
            ]
            xs = np.arange(len(classes)) + (k - (len(days) - 1) / 2) * 0.25
            H = np.array([r["H"] if r else np.nan for r in rr])
            err = np.array(
                [[r["H"] - r["lo"], r["hi"] - r["H"]] if r else [0, 0] for r in rr]
            ).T
            ax.bar(xs, H, 0.25, yerr=err, capsize=3, label=day)
        ax.set_xticks(range(len(classes)), classes)
        ax.set(xlabel="Class", title=f"Effective height H, reference = {ref}")
    axs[0].set_ylabel("H = median(Z_ref * box_h / f_y)  (m)")
    axs[0].legend(title="Recording day (95 % CI over dHash clusters)")
    fig.tight_layout()
    fig.savefig(run / "fig_r3_H_per_day.png", dpi=150)
    plt.close(fig)
    return dict(
        note="H per recording day on all filtered objects of that day (D1 includes its holdout frames; D2 and D4 are Val days, "
        "used here only as a description, never for fitting). CI = 95 % cluster bootstrap of the median (weighted-median "
        "implementation); clusters are dHash near-duplicate components.",
        rows=rows,
    )


# ------------------------------------------------------------------ R4
def r4(cfg, fit, run):
    mod04 = load_script("04_run_ttc.py")
    stamp = cfg["v4"]["audit"]["baseline_stamp"]
    fns, scored, params = tracking_methods(
        cfg,
        fit,
        path_of(cfg, "outputs") / f"{stamp}_distance_val_yolo" / "priors_eff.json",
    )
    cache = path_of(cfg, "outputs") / "cache_yolo_tracks"
    tables = {name: method_tables(cfg, mod04, fn, cache) for name, fn in fns.items()}
    rows = []
    for ref in REFS:
        for label, name in scored[ref].items():
            for mode in ["gt", "yolo"]:
                rows.append(
                    dict(
                        ref=ref,
                        method=label,
                        boxes=mode,
                        **tracking_repeatability(tables[name][mode], ref, cfg),
                    )
                )
    return dict(
        note="e = log(Z_hat/Z_ref) per observation; track = sequence + GT track id; rows = those of scripts/04 (full TTC window, filter at frame t); "
        "near rows also need z_near >= filter.min_z_m. V2-M(center) is V2-asis refitted: identical H.",
        params=params,
        rows=rows,
    )


# ------------------------------------------------------------------ R5
def r5(cfg, val, params):
    edges, jit = cfg["distance_bins_m"], cfg["v4"]["repeatability"]["jitter_px"]
    yv = val[val.matched]
    out = {}
    for ref in REFS:
        v = for_ref(yv, ref)
        fy, cls = v.fy.to_numpy(), list(v.ycls)
        Hc = class_height(params["H_M"][ref], cls)
        preds = {
            "V2-M": lambda h, w: z_from_height(fy, Hc, h),
            "G": lambda h, w: apply_height_offset(fy, params["G"][ref], cls, h),
        }
        out[ref] = {
            name: jitter_sensitivity(p, v.ybox_h, v.ybox_w, v[REF_COL[ref]], edges, jit)
            for name, p in preds.items()
        }
        out[ref]["n"] = len(v)
    out["note"] = (
        "box height AND width shifted by +-j px (width is not used by V2-M/G); mean |dZ/Z| per distance bin of the reference, averaged over the two signs."
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip-rerun-03",
        action="store_true",
        help="skip the subprocess run of scripts/03 (DisNet comparison)",
    )
    args = ap.parse_args()
    cfg = load_config()
    kept, frames, info = load_audit_objects(cfg)
    print("Test rows dropped:", info, flush=True)
    run = out_dir(cfg, "audit_repeatability")
    fit = fit_set(kept)
    mod03 = load_script("03_run_distance.py")
    val = val_with_yolo(cfg, mod03, kept, frames)
    clusters = frame_clusters(cfg, frames)
    result = dict(test_drop=info, n_fit_objects=len(fit), n_val_objects=len(val))
    result["r1"] = r1(cfg, kept, frames, fit, mod03, run, args.skip_rerun_03)
    print(
        "R1",
        json.dumps(
            {k: v for k, v in result["r1"].items() if k != "disnet_diff_vs_baseline"},
            indent=1,
        ),
        flush=True,
    )
    result["r2"] = r2(cfg, fit, val, run)
    result["r3"] = r3(cfg, kept, clusters, run)
    result["r4"] = r4(cfg, fit, run)
    result["r5"] = r5(cfg, val, result["r4"]["params"])
    write_json(run / "audit_repeatability.json", result, cfg, n_samples=len(kept))
    print("written to", run)


if __name__ == "__main__":
    main()
