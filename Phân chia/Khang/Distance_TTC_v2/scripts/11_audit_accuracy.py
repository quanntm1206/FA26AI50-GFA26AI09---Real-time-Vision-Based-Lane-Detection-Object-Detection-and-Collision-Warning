"""v4 audit 2 - where does the V2 (class height) distance error come from?

  A1  height / offset table per class, box-height-to-true-height ratio per distance bin, V2-asis bias against the near reference
  A2  error budget on Val: sequential oracles from "GT box + own height" to "YOLO box + detector class"
  A3  subgroup table (class, distance, occlusion, class mismatch, image edge) on Val with YOLO boxes
  A4  YOLO recall on the filtered Val objects
  A5  TTC on KITTI Tracking: error of dist-diff and scale-change against the TTC of each reference

  python scripts/11_audit_accuracy.py
The Test day is dropped right after loading and never used."""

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
    load_audit_objects,
    load_script,
    metric_cis,
    ref_height,
    subgroups,
    val_with_yolo,
)
from dtt.audit_tracking import (
    implied_offset_s,
    method_tables,
    tracking_methods,
    ttc_scores,
)
from dtt.config import load_config, out_dir, path_of, write_json
from dtt.geometry import fit_height_offset
from dtt.metrics import bin_labels, bin_names, bootstrap_diff, per_object_value

plt.rcParams.update(
    {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 12}
)
COLORS = {"near": "#1f77b4", "center": "#d62728"}


# ------------------------------------------------------------------ A1
def a1(cfg, fit, val, run):
    classes, au = cfg["filter"]["classes"], cfg["v4"]["audit"]
    H = {r: ref_height(for_ref(fit, r), r, classes) for r in REFS}
    G = {r: fit_height_offset(for_ref(fit, r), REF_COL[r], classes) for r in REFS}
    rows, mismatches = {}, []
    for c in classes:
        s = fit[fit.type == c]
        rows[c] = dict(
            n=len(s),
            dim_h_median=float(s.dim_h.median()),
            dim_l_median=float(s.dim_l.median()),
            half_l_median=float(s.dim_l.median() / 2),
            H_center=H["center"][c],
            H_near=H["near"][c],
            d_center=G["center"][c][1],
            d_near=G["near"][c][1],
        )
        got = [rows[c]["dim_h_median"], rows[c]["H_center"], rows[c]["H_near"]]
        for name, e, g in zip(
            ["dim_h", "H_center", "H_near"], au["a1_expected"][c], got
        ):
            if abs(e - g) > au["a1_tolerance"]:
                mismatches.append(dict(cls=c, quantity=name, expected=e, got=g))
    edges = au["ratio_bins_m"]
    ratio = {}
    for ref in REFS:
        f = for_ref(fit, ref)
        ratio[ref] = {}
        for c in au["ratio_classes"]:
            s = f[f.type == c]
            r, b = (
                (s[REF_COL[ref]] * s.box_h / (s.fy * s.dim_h)).to_numpy(),
                bin_labels(s[REF_COL[ref]], edges),
            )
            ratio[ref][c] = {
                n: dict(
                    n=int((b == n).sum()),
                    mean=float(r[b == n].mean()),
                    median=float(np.median(r[b == n])),
                )
                for n in bin_names(edges)
                if (b == n).any()
            }
    # V2-asis (centre-fitted H_eff) against the near reference on Val
    asis = {}
    v = for_ref(val, "near")
    for boxes, h, cls in [("gt", v.box_h, v.type), ("yolo", v.ybox_h, v.ycls)]:
        ok = np.ones(len(v), bool) if boxes == "gt" else v.matched.to_numpy()
        z = v.fy.to_numpy() * class_height(H["center"], cls) / h.to_numpy()
        d, zn = (z - v.z_near.to_numpy())[ok], v.z_near.to_numpy()[ok]
        asis[boxes] = {
            c: dict(
                n=int(m.sum()),
                mean_err_m=float(d[m].mean()),
                mean_signed_rel=float((d[m] / zn[m]).mean()),
            )
            for c in classes
            if (m := (v.type.to_numpy()[ok] == c)).any()
        }
        asis[boxes]["all"] = dict(
            n=int(ok.sum()),
            mean_err_m=float(d.mean()),
            mean_signed_rel=float((d / zn).mean()),
        )
    # figure: ratio vs distance, Car first then the other classes (small multiples)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, c in zip(axs.ravel(), au["ratio_classes"]):
        for ref in REFS:
            names = [n for n in bin_names(edges) if n in ratio[ref][c]]
            mid = [
                (float(n.split("-")[0]) + float(n.split("-")[1])) / 2
                if "-" in n
                else edges[-1]
                for n in names
            ]
            ax.plot(
                mid,
                [ratio[ref][c][n]["median"] for n in names],
                "o-",
                color=COLORS[ref],
                label=f"reference = {ref}",
            )
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set(title=c, ylabel="median of Z*h / (f*H_true)  (ratio)")
        ax.grid(alpha=0.3)
    axs[0, 0].legend()
    for ax in axs[1]:
        ax.set_xlabel("Distance Z of the reference (m, bin centre)")
    fig.suptitle(
        "Box height vs projected true height: 1 means the 2D box matches f*H/Z"
    )
    fig.tight_layout()
    fig.savefig(run / "fig_a1_ratio_vs_distance.png", dpi=150)
    plt.close(fig)
    return dict(
        per_class=rows,
        expected_mismatches=mismatches,
        expected_checked_with_tolerance=au["a1_tolerance"],
        ratio_by_bin=ratio,
        v2_asis_vs_near_on_val=asis,
        note="Table on the fit set (train frames minus holdout, filtered). d = median(Z_ref - f*dim_h/box_h) of method G; compare with half_l_median. "
        "Ratio = Z_ref*box_h/(f*dim_h of the object itself), binned by the distance of the same reference. "
        "V2-asis = H_eff fitted against the centre; val objects with z_near < min_z excluded (count in test_drop).",
    )


# ------------------------------------------------------------------ A2
def a2(cfg, fit, val):
    classes = cfg["filter"]["classes"]
    out = {}
    for ref in REFS:
        H = ref_height(for_ref(fit, ref), ref, classes)
        v = for_ref(val, ref).reset_index(drop=True)
        z, fy = v[REF_COL[ref]].to_numpy(), v.fy.to_numpy()
        p1 = (
            fy * v.dim_h.to_numpy() / v.box_h.to_numpy()
        )  # GT box, the object's own height
        p2 = (
            fy * class_height(H, v.type) / v.box_h.to_numpy()
        )  # GT box, class H with GT class
        p3 = (
            fy * class_height(H, v.ycls) / v.box_h.to_numpy()
        )  # GT box, detector class (GT class if unmatched)
        p4 = (
            fy * class_height(H, v.ycls) / v.ybox_h.to_numpy()
        )  # YOLO box + detector class (NaN-free only where matched)
        m = v.matched.to_numpy()
        fr = v.frame.to_numpy()
        steps_all = {
            "1 GT box + own dim_h": p1,
            "2 GT box + class H (GT class)": p2,
            "3 GT box + class H (detector class)": p3,
        }
        res = {
            "all_objects": {k: metric_cis(p, z, fr, cfg) for k, p in steps_all.items()},
            "matched_objects": {
                **{k: metric_cis(p[m], z[m], fr[m], cfg) for k, p in steps_all.items()},
                "4 YOLO box + class H (detector class)": metric_cis(
                    p4[m], z[m], fr[m], cfg
                ),
            },
        }
        ab = lambda p: per_object_value(p, z, "abs_rel")
        n_b, seed = cfg["bootstrap"]["n"], cfg["seed"]
        res["paired_abs_rel_diff"] = {
            "2-1 (all)": bootstrap_diff(ab(p2), ab(p1), fr, n_b, seed),
            "3-2 (all)": bootstrap_diff(ab(p3), ab(p2), fr, n_b, seed),
            "4-3 (matched, paired)": bootstrap_diff(
                ab(p4)[m], ab(p3)[m], fr[m], n_b, seed
            ),
        }
        res["H_used"] = H
        res["n_all"], res["n_matched"] = int(len(v)), int(m.sum())
        out[ref] = res
    out["note"] = (
        "Val, filtered objects. Steps 1-3 on all objects (unmatched ones keep the GT class in step 3); step 4 needs a YOLO box, so it is "
        "reported on matched objects together with steps 1-3 on that same subset. Class H = V2-M height of the scored reference "
        "(centre: H_eff). Step 1 uses dim_h, so against the centre it carries the whole box-vs-3D-height geometry bias."
    )
    return out


# ------------------------------------------------------------------ A3
def a3(cfg, fit, val):
    classes, edges, edge_px = (
        cfg["filter"]["classes"],
        cfg["distance_bins_m"],
        cfg["edge_px"],
    )
    out = {}
    for ref, label in [("near", "V2-M (near)"), ("center", "V2-asis (centre)")]:
        H = ref_height(for_ref(fit, ref), ref, classes)
        v = for_ref(val[val.matched], ref)
        z = v[REF_COL[ref]].to_numpy()
        pred = v.fy.to_numpy() * class_height(H, v.ycls) / v.ybox_h.to_numpy()
        edge = (
            (v.yx1 <= edge_px)
            | (v.yy1 <= edge_px)
            | (v.yx2 >= v.img_w - edge_px)
            | (v.yy2 >= v.img_h - edge_px)
        ).to_numpy()
        groups = {
            "class": v.type.to_numpy(),
            "distance_bin_m": bin_labels(z, edges),
            "occluded": v.occluded.to_numpy().astype(str),
            "class_mismatch": (v.ycls != v.type).to_numpy().astype(str),
            "image_edge": edge.astype(str),
        }
        out[ref] = dict(
            method=label,
            overall=subgroups(pred, z, np.zeros(len(z), int))["0"],
            **{k: subgroups(pred, z, g) for k, g in groups.items()},
        )
    return out


# ------------------------------------------------------------------ A4
def a4(cfg, val):
    edges = cfg["distance_bins_m"]
    out = dict(
        overall=dict(n=len(val), recall=float(val.matched.mean())),
        note=f"Recall = share of filtered Val objects with a YOLO box at IoU >= {cfg['yolo']['match_iou']} (class-agnostic greedy match). "
        "correct_class = among matched, detector class equals the GT class. Distance bins use the label Z (centre).",
    )
    for name, key in [
        ("by_class", val.type.to_numpy()),
        ("by_distance_bin_m", bin_labels(val.Z, edges)),
    ]:
        out[name] = {
            str(g): dict(
                n=int((key == g).sum()),
                recall=float(val.matched[key == g].mean()),
                correct_class=float(
                    (
                        val.ycls[(key == g) & val.matched]
                        == val.type[(key == g) & val.matched]
                    ).mean()
                )
                if ((key == g) & val.matched).any()
                else None,
            )
            for g in sorted(set(key))
        }
    return out


# ------------------------------------------------------------------ A5
def a5(cfg, fit, run):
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
    for mode in ["gt", "yolo"]:
        for ref in REFS:
            for label, name in scored[ref].items():
                df = tables[name][mode]
                for pred, kind in [("ttc_dd", "dist-diff"), ("ttc_sc", "scale-change")]:
                    rows.append(
                        dict(
                            boxes=mode,
                            ref=ref,
                            method=label,
                            ttc=kind,
                            **ttc_scores(df, ref, pred, cfg),
                            same_frames_both_refs=ttc_scores(
                                df, ref, pred, cfg, both_refs=True
                            ),
                        )
                    )
    offset = {
        mode: implied_offset_s(tables["V2-asis"][mode], cfg) for mode in ["gt", "yolo"]
    }
    # hypothesis: scale-change signed error vs the centre TTC is larger (more positive) than vs the near TTC
    hyp = {}
    for mode in ["gt", "yolo"]:
        sc = {
            r["ref"]: r["same_frames_both_refs"]
            for r in rows
            if r["boxes"] == mode
            and r["method"] == "V2-asis"
            and r["ttc"] == "scale-change"
        }
        hyp[mode] = dict(
            signed_err_vs_center_s=sc["center"]["signed_mean_err_s"],
            signed_err_vs_near_s=sc["near"]["signed_mean_err_s"],
            shrinks_vs_near=abs(sc["near"]["signed_mean_err_s"])
            < abs(sc["center"]["signed_mean_err_s"]),
            n_frames=sc["near"]["n_pred"],
            implied_offset_s=offset[mode]["mean_s"],
        )
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    cols = [
        ("dist-diff", "V2-asis"),
        ("dist-diff", "V2-M"),
        ("dist-diff", "G"),
        ("scale-change", "V2-asis"),
    ]
    for ax, mode in zip(axs, ["gt", "yolo"]):
        for k, ref in enumerate(REFS):
            vals = [
                next(
                    r
                    for r in rows
                    if r["boxes"] == mode
                    and r["ref"] == ref
                    and r["method"] == m
                    and r["ttc"] == t
                )["signed_mean_err_s"]
                for t, m in cols
            ]
            ax.bar(
                np.arange(len(cols)) + (k - 0.5) * 0.35,
                vals,
                0.35,
                color=COLORS[ref],
                label=f"vs {ref} TTC",
            )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(cols)), [f"{t}\n{m}" for t, m in cols])
        ax.set(title=f"{mode.upper()} boxes", xlabel="TTC method / distance method")
    axs[0].set_ylabel("Signed TTC error, predicted - GT (s)")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(run / "fig_a5_ttc_signed_error.png", dpi=150)
    plt.close(fig)
    return dict(
        rows=rows,
        implied_offset=offset,
        hypothesis_scale_change=hyp,
        params=params,
        note="GT TTC = Z_ref / v_closing with v from the same windowed linear fit as 04 (config ttc). Rows: GT TTC in (0, max_ttc_s]; near also needs "
        "z_near >= filter.min_z_m. mae/median/signed error over rows where the method gave a TTC; recall = share of GT Warning+Critical "
        "frames flagged. same_frames_both_refs = rows valid for both references (paired view). Scale-change TTC does not use H, "
        "only the closing-speed gate does, so it is almost identical across distance methods.",
    )


def main():
    cfg = load_config()
    kept, frames, info = load_audit_objects(cfg)
    print("Test rows dropped:", info, flush=True)
    run = out_dir(cfg, "audit_accuracy")
    fit = fit_set(kept)
    val = val_with_yolo(cfg, load_script("03_run_distance.py"), kept, frames)
    assert not (val.split == "test").any()
    res = dict(test_drop=info, n_fit_objects=len(fit), n_val_objects=len(val))
    res["a1"] = a1(cfg, fit, val, run)
    res["a2"] = a2(cfg, fit, val)
    res["a3"] = a3(cfg, fit, val)
    res["a4"] = a4(cfg, val)
    res["a5"] = a5(cfg, fit, run)
    write_json(run / "audit_accuracy.json", res, cfg, n_samples=len(kept))
    print("written to", run)


if __name__ == "__main__":
    main()
