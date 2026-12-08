"""v4 leave-one-day-out (LODO) on the Object benchmark: does CAND beat V2-M when a whole recording day is unseen?

  /d/adas_work/.venv_paper/Scripts/python.exe scripts/15_lodo.py

Folds hold out D1, D2, D4 in turn (never D3 = Test). Each fold fits on the filtered objects of the OTHER two days (no holdout split,
no tuning: CAND uses the frozen hyper-parameters of protocols/protocol_v4.json), and evaluates the held-out day on the objects with
a YOLO box, with YOLO boxes (detector class) and GT boxes (GT class), near (primary) and centre (secondary).
Methods: V2-asis (old centre-fitted H_eff, not refitted), V2-M, G, CAND.

Pooled LODO (primary evidence, near + YOLO boxes): per-object AbsRel of all folds are concatenated and CAND - V2-M and G - V2-M are
bootstrapped over dHash near-duplicate components of the Object frames (Test day excluded); written as pooled_near_yolo and
pooled_g_minus_v2m_near_yolo = {est, lo, hi, n, n_clusters}."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import (
    REF_COL,
    REFS,
    add_cx,
    assert_no_test_day,
    for_ref,
    frame_clusters,
    load_audit_objects,
    load_script,
    match_yolo,
    ref_height,
)
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of, write_json
from dtt.confirm import _g_fn, _height_fn, fit_frozen_hyper
from dtt.metrics import (
    bootstrap_diff,
    bootstrap_diff_clustered,
    bootstrap_mean,
    per_object_value,
)
from dtt.residual_svr import box_table

POOLED_METHODS = ("V2-M", "G", "CAND")
MIN_CLASS_N = 30  # per-class AbsRel is reported only when the held-out day has at least this many objects of the class


def evaluate_fold(cfg, protocol, fit, vm, H_asis, keep=None):
    """{ref: {boxes: {method: row, ...}}} for one fold: fit on `fit`, score on the held-out YOLO-matched objects `vm`.
    keep (optional dict): receives the per-object frames and AbsRel of V2-M, G, CAND (near, YOLO boxes) for the pooled LODO."""
    classes, n_b, seed = cfg["filter"]["classes"], cfg["bootstrap"]["n"], cfg["seed"]
    out = {}
    for ref in REFS:
        f, col = for_ref(fit, ref), REF_COL[ref]
        G_model, _ = fit_frozen_hyper(protocol, cfg, f, col, classes)
        methods = {
            "V2-asis": _height_fn(H_asis),
            "V2-M": _height_fn(ref_height(f, ref, classes)),
            "G": _g_fn(G_model.G),
            "CAND": G_model.predict,
        }
        v = for_ref(vm, ref)
        z, fr = v[col].to_numpy(), v.frame.to_numpy()
        out[ref] = {}
        for boxes in ("yolo", "gt"):
            b = box_table(v, boxes)
            pred = {k: fn(b) for k, fn in methods.items()}
            ab = {k: per_object_value(p, z, "abs_rel") for k, p in pred.items()}
            if keep is not None and (ref, boxes) == ("near", "yolo"):
                keep.update(frame=fr, **{k: ab[k] for k in POOLED_METHODS})
            rows = {
                k: dict(
                    abs_rel=bootstrap_mean(ab[k], fr, n_b, seed),
                    bias=bootstrap_mean(
                        per_object_value(pred[k], z, "bias"), fr, n_b, seed, "bias"
                    ),
                    n=int(len(z)),
                )
                for k in pred
            }
            for k in ("G", "CAND"):
                rows[k]["paired_vs_V2-M"] = bootstrap_diff(
                    ab[k], ab["V2-M"], fr, n_b, seed
                )
            cls = b.cls.to_numpy()
            for k in pred:
                rows[k]["per_class"] = {
                    c: dict(
                        n=int((cls == c).sum()), abs_rel=float(ab[k][cls == c].mean())
                    )
                    for c in sorted(set(cls))
                    if (cls == c).sum() >= MIN_CLASS_N
                }
            out[ref][boxes] = rows
    return out


def pooled_diffs(parts, cluster_of, n_boot, seed):
    """Pooled LODO: concatenate the per-object AbsRel of all folds (`parts` = list of keep dicts) and bootstrap CAND - V2-M and
    G - V2-M over clusters (cluster_of: frame -> dHash component id). Returns {name: {est, lo, hi, n, n_clusters}}."""
    cat = {
        k: np.concatenate([np.asarray(p[k]) for p in parts])
        for k in ("frame",) + POOLED_METHODS
    }
    cl = np.array([cluster_of[f] for f in cat["frame"]])
    return {
        name: dict(
            bootstrap_diff_clustered(cat[a], cat["V2-M"], cl, n_boot, seed),
            n=int(len(cl)),
            n_clusters=int(len(set(cl.tolist()))),
        )
        for name, a in (
            ("pooled_near_yolo", "CAND"),
            ("pooled_g_minus_v2m_near_yolo", "G"),
        )
    }


def main():
    cfg = load_config()
    protocol = json.loads(
        (PROJECT_DIR / cfg["v4"]["protocol_path"]).read_text(encoding="utf-8")
    )
    kept, frames, info = load_audit_objects(cfg)
    add_cx(kept, cfg)
    assert_no_test_day(kept, cfg)
    print("Test rows dropped:", info, flush=True)
    H_asis = json.loads(
        (
            path_of(cfg, "outputs")
            / f"{cfg['v4']['audit']['baseline_stamp']}_distance_val_yolo"
            / "priors_eff.json"
        ).read_text()
    )["priors"]
    mod03 = load_script("03_run_distance.py")
    folds, parts = {}, []
    for day in sorted(kept.day.unique()):
        held = kept[kept.day == day]
        ev = match_yolo(cfg, mod03, held, sorted(held.frame.unique()))
        vm = ev[ev.matched].reset_index(drop=True)
        fit = kept[kept.day != day]
        assert set(fit.day) == set(kept.day) - {day}
        # A class absent from the fit days has no prior (Tram exists only on D1): those objects are dropped and counted.
        seen = set(fit.type)
        has_prior = vm.type.isin(seen) & vm.ycls.isin(seen)
        n_no_prior = int((~has_prior).sum())
        vm = vm[has_prior].reset_index(drop=True)
        keep = {}
        res = evaluate_fold(cfg, protocol, fit, vm, H_asis, keep)
        parts.append(keep)
        res["n_heldout_dropped_class_without_prior"] = n_no_prior
        res["n_fit_objects"], res["n_fit_frames"] = len(fit), int(fit.frame.nunique())
        res["n_heldout_objects"], res["n_heldout_matched"], res["n_heldout_frames"] = (
            len(held),
            len(vm),
            int(held.frame.nunique()),
        )
        folds[day] = res
        print(day, "n_fit_frames", res["n_fit_frames"], "matched", len(vm), flush=True)
    summary = {}
    for ref in REFS:
        for boxes in ("yolo", "gt"):
            wins = [
                d
                for d, f in folds.items()
                if f[ref][boxes]["CAND"]["abs_rel"]["est"]
                < f[ref][boxes]["V2-M"]["abs_rel"]["est"]
            ]
            sig = [
                d
                for d, f in folds.items()
                if f[ref][boxes]["CAND"]["paired_vs_V2-M"]["hi"] < 0
            ]
            summary[f"{ref}_{boxes}"] = dict(
                folds_cand_better=wins,
                n_folds_cand_better=len(wins),
                folds_cand_better_ci_below_0=sig,
                n_folds=len(folds),
            )
    dec = cfg["v4"]["decision"]
    pooled = pooled_diffs(
        parts, frame_clusters(cfg, frames), dec["bootstrap_n"], cfg["seed"]
    )
    run = out_dir(cfg, "lodo")
    write_json(
        run / "lodo.json",
        dict(
            test_drop=info,
            folds=folds,
            summary=summary,
            cand_wins_folds_near_yolo=summary["near_yolo"]["n_folds_cand_better"],
            **pooled,
            cand_hyperparameters_frozen=protocol["cand"]["hyperparameters"],
            cand_features=protocol["cand"]["base_features"],
            notes=[
                "Fold D1 fits on D2+D4, which is only 1,066 frames (D1 alone has 6,057): its fit is much smaller than the others.",
                "Limitation: CAND and its hyper-parameters were chosen on Object Val (D2 and D4) in step 6, so folds D2 and D4 are not fully independent "
                "of that choice; only the fit set differs. Folds are evidence about day-to-day stability, not a clean test.",
                "Pooled: per-object AbsRel of the three folds concatenated; cluster = dHash near-duplicate component over the Object frames (Test day excluded); "
                f"bootstrap_n = {dec['bootstrap_n']}, seed = {cfg['seed']}.",
                "No tuning in any fold: frozen C/epsilon/gamma, all filtered objects of the two fit days (no holdout split).",
                "Held-out objects = those with a YOLO box (IoU match); GT-box rows use the same objects with the GT box and GT class.",
                f"Per-class AbsRel only where the class has >= {MIN_CLASS_N} held-out objects.",
            ],
        ),
        cfg,
        n_samples=len(kept),
    )
    print(
        json.dumps(summary, indent=1), json.dumps(pooled, indent=1), "\nwritten to", run
    )


if __name__ == "__main__":
    main()
