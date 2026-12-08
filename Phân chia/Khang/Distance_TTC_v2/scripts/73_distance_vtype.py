"""v8 step 6: per-body-type height for the nearest-face distance (protocols/protocol_v8_vtype.json), Val + LODO.

  /d/adas_work/.venv/Scripts/python.exe scripts/73_distance_vtype.py [--run <vtype run folder>]

Same objects / boxes / matching as the v6/v7 analysis (52_select_v6.load_tables, YOLO-matched objects, near reference).
The classifier is run on the exact box of each row (GT box or matched YOLO box, pad v8.crop_pad).
V2-M: Z = f_y * H[class] / h with H = median(z_near * h / f_y) per class (fit set). VT variants replace H for rows whose
class (GT type for GT boxes, detector class for YOLO boxes) is in v8.apply_to_kitti_types, unless rejected:
  VT-web  H = H_web[type] * kappa, kappa = median(z_near * h / (f_y * dim_h)) over Car of the fit set
  VT-fit  H = median(z_near * h / f_y) over fit-set objects (GT boxes) predicted as that type
  VT-mix  log H = p log H_type + (1 - p) log H_class, H_type of the better of VT-web / VT-fit on the holdout
  reject  prediction in v8.reject_classes, confidence < tau or box height < v8.min_box_px -> H_class (= V2-M)
Variant + tau chosen on Train-D1 holdout (GT boxes); gates G1-G3 on Val (YOLO boxes) and LODO D1/D2/D4. Test D3 never read."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import frame_clusters, load_script, ref_height
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.metrics import bootstrap_diff_clustered, bootstrap_mean_clustered
from dtt.v6 import box_rows, v2m_z

K72 = load_script("72_vtype_kitti.py")
VARIANTS = ["VT-web", "VT-fit", "VT-mix"]
N_BOOT_GATE = 10000
N_BOOT_SUB = 2000


def classify_rows(model, rj, cfg, objs, b, dev):
    """probs (n, n_classes) for the box of each row of b (rows aligned with objs)."""
    imgs = path_of(cfg, "kitti_object") / "image_2"
    crops = [None] * len(b)
    for f, idx in b.groupby("frame").indices.items():
        im = cv2.imread(str(imgs / f"{f}.png"))[:, :, ::-1]
        for i in idx:
            r = b.iloc[i]
            crops[i] = K72.crop(im, r.x1, r.y1, r.x2, r.y2, cfg["v8"]["crop_pad"])
    return K72.predict(model, crops, cfg["v8"]["img_size"], dev, rj["temperature"])


def type_tables(fit_o, fit_p, H_class, heights, classes, cfg):
    """kappa (VT-web) and per-type near height (VT-fit) from the fit set, GT boxes."""
    hn = fit_o.z_near * (fit_o.y2 - fit_o.y1) / fit_o.fy
    car = fit_o.type == "Car"
    kappa = float((hn[car] / fit_o.dim_h[car]).median())
    pred = np.array(classes)[np.nan_to_num(fit_p).argmax(1)]
    app = fit_o.type.isin(cfg["v8"]["apply_to_kitti_types"]).to_numpy()
    web = {c: heights[c] * kappa for c in classes if heights.get(c)}
    fitd = {
        c: float(hn[app & (pred == c)].median())
        for c in classes
        if heights.get(c) and (app & (pred == c)).sum() >= 20
    }
    return dict(
        kappa=kappa,
        H_web=web,
        H_fit=fitd,
        n_fit_by_type={c: int((app & (pred == c)).sum()) for c in classes},
    )


def vt_z(b, p, H_class, T, variant, tau, classes, cfg, mix_base="VT-web"):
    """Distance of every row of b for one variant / tau; rows not eligible or rejected keep V2-M."""
    v8 = cfg["v8"]
    h = (b.y2 - b.y1).to_numpy(float)
    Hc = np.array([H_class[c] for c in b.cls])
    ok = ~np.isnan(p).any(1)
    pz = np.nan_to_num(p)
    pred = np.array(classes)[pz.argmax(1)]
    conf = pz.max(1)
    table = (
        T["H_fit"]
        if variant == "VT-fit" or (variant == "VT-mix" and mix_base == "VT-fit")
        else T["H_web"]
    )
    elig = (
        b.cls.isin(v8["apply_to_kitti_types"]).to_numpy() & ok & (h >= v8["min_box_px"])
    )
    use = (
        elig
        & ~np.isin(pred, v8["reject_classes"])
        & np.isin(pred, list(table))
        & (conf >= tau)
    )
    Ht = np.array([table.get(c, np.nan) for c in pred])
    if variant == "VT-mix":
        H = np.where(
            use,
            np.exp(conf * np.log(np.where(use, Ht, 1.0)) + (1 - conf) * np.log(Hc)),
            Hc,
        )
    else:
        H = np.where(use, Ht, Hc)
    return b.fy.to_numpy(float) * H / h, use


def absrel(z, ref):
    return float(np.mean(np.abs(z - ref) / ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    args = ap.parse_args()
    cfg = load_config()
    v8, seed = cfg["v8"], cfg["seed"]
    if args.run:
        run_dir = PROJECT_DIR / "outputs" / args.run
    else:
        summ = json.loads(
            (latest_run(cfg, "vtype_summary") / "vtype_summary.json").read_text()
        )
        run_dir = PROJECT_DIR / "outputs" / summ["deployed_run"]
    model, rj = K72.load_classifier(cfg, run_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    classes = rj["classes"]
    heights = json.loads((PROJECT_DIR / v8["heights_path"]).read_text())["heights_m"]
    sel = load_script("52_select_v6.py")
    objs, det, gt_fm, det_fm, info, _, _ = sel.load_tables(cfg)
    assert not (objs.split == "test").any() and "D3" not in set(objs.day)
    allo = objs  # H[class] is fitted on every object (as 52/60); rows / kappa / VT-fit use the YOLO-matched ones
    objs = objs[objs.matched].reset_index(drop=True)
    rows, P = {}, {}
    for bx in ("gt", "yolo"):
        rows[bx] = box_rows(objs, bx, gt_fm, det_fm, [])
        P[bx] = classify_rows(model, rj, cfg, objs, rows[bx], dev)
    z = objs.z_near.to_numpy()
    allc = cfg["filter"]["classes"]

    def fit_on(sel_fn):
        H = ref_height(allo[sel_fn(allo)], "near", allc)
        m = sel_fn(objs).to_numpy()
        T = type_tables(objs[m], P["gt"][m], H, heights, classes, cfg)
        return H, T

    H, T = fit_on(lambda o: (o.split == "train") & ~o.holdout)
    prior_ref = json.loads(
        (PROJECT_DIR / "protocols" / "priors_near_v2m.json").read_text()
    )["priors"]
    assert all(abs(H[c] - prior_ref[c]) < 1e-9 for c in prior_ref), (
        "V2-M priors differ from protocols/priors_near_v2m.json"
    )
    res = dict(
        classifier_run=run_dir.name,
        backbone=rj["backbone"],
        test_drop=info,
        H_class=H,
        tables=T,
    )

    # ---- selection on Train-D1 holdout, GT boxes ----
    hm = ((objs.split == "train") & objs.holdout).to_numpy()
    bh, ph, zh = rows["gt"][hm].reset_index(drop=True), P["gt"][hm], z[hm]
    base_h = absrel(v2m_z(bh, H), zh)
    grid = {}
    web_vs_fit = {}
    for v in ("VT-web", "VT-fit"):
        for tau in v8["tau_grid"]:
            zz, use = vt_z(bh, ph, H, T, v, tau, classes, cfg)
            grid[f"{v}|{tau}"] = dict(
                abs_rel=absrel(zz, zh), coverage=float(use.mean())
            )
        web_vs_fit[v] = min(grid[f"{v}|{t}"]["abs_rel"] for t in v8["tau_grid"])
    mix_base = min(web_vs_fit, key=web_vs_fit.get)
    for tau in v8["tau_grid"]:
        zz, use = vt_z(bh, ph, H, T, "VT-mix", tau, classes, cfg, mix_base)
        grid[f"VT-mix|{tau}"] = dict(abs_rel=absrel(zz, zh), coverage=float(use.mean()))
    order = {"VT-web": 0, "VT-mix": 1, "VT-fit": 2}  # ties -> fewer fitted numbers
    best = min(
        grid,
        key=lambda k: (
            round(grid[k]["abs_rel"], 6),
            order[k.split("|")[0]],
            -float(k.split("|")[1]),
        ),
    )
    var, tau = best.split("|")[0], float(best.split("|")[1])
    res["holdout"] = dict(
        V2M=base_h,
        grid=grid,
        mix_base=mix_base,
        chosen=dict(variant=var, tau=tau),
        n=int(hm.sum()),
    )
    print(
        f"holdout V2-M {base_h:.4f} chosen {best} {grid[best]['abs_rel']:.4f} cov {grid[best]['coverage']:.2f}",
        flush=True,
    )

    # ---- Val, both box types ----
    vm = (objs.split == "val").to_numpy()
    cl = (
        objs.frame[vm]
        .map(frame_clusters(cfg, sorted(objs.frame[vm].unique())))
        .to_numpy()
    )
    res["val"] = {}
    for bx in ("yolo", "gt"):
        b, p, zv = rows[bx][vm].reset_index(drop=True), P[bx][vm], z[vm]
        z0 = v2m_z(b, H)
        out = {
            "V2-M": bootstrap_mean_clustered(
                np.abs(z0 - zv) / zv, cl, N_BOOT_GATE, seed
            )
        }
        for v in VARIANTS:
            zz, use = vt_z(b, p, H, T, v, tau, classes, cfg, mix_base)
            e1, e0 = np.abs(zz - zv) / zv, np.abs(z0 - zv) / zv
            near20 = zv <= 20
            out[v] = dict(
                abs_rel=bootstrap_mean_clustered(e1, cl, N_BOOT_GATE, seed),
                coverage=float(use.mean()),
                diff_vs_V2M=bootstrap_diff_clustered(e1, e0, cl, N_BOOT_GATE, seed),
                bin_0_20=dict(
                    vt=float(e1[near20].mean()),
                    v2m=float(e0[near20].mean()),
                    n=int(near20.sum()),
                ),
                by_class={
                    c: dict(
                        n=int((b.cls == c).sum()),
                        vt=float(e1[(b.cls == c).to_numpy()].mean()),
                        v2m=float(e0[(b.cls == c).to_numpy()].mean()),
                    )
                    for c in v8["apply_to_kitti_types"]
                    if (b.cls == c).sum() >= 20
                },
                used_only=dict(
                    n=int(use.sum()),
                    vt=float(e1[use].mean()) if use.any() else None,
                    v2m=float(e0[use].mean()) if use.any() else None,
                ),
            )
        res["val"][bx] = out
        print(
            bx,
            "V2-M",
            round(out["V2-M"]["est"], 4),
            {
                v: (
                    round(out[v]["abs_rel"]["est"], 4),
                    [
                        round(x, 4)
                        for x in (
                            out[v]["diff_vs_V2M"]["lo"],
                            out[v]["diff_vs_V2M"]["hi"],
                        )
                    ],
                )
                for v in VARIANTS
            },
            flush=True,
        )

    # ---- LODO: refit H, kappa, VT-fit on the other days; chosen variant / tau fixed ----
    res["lodo"] = {}
    for day in sorted(objs.day.unique()):
        Hd, Td = fit_on(lambda o, d=day: o.day != d)
        em = (objs.day == day).to_numpy()
        b, p, zd = rows["yolo"][em].reset_index(drop=True), P["yolo"][em], z[em]
        z0 = v2m_z(b, Hd)
        zz, use = vt_z(b, p, Hd, Td, var, tau, classes, cfg, mix_base)
        cld = (
            objs.frame[em]
            .map(frame_clusters(cfg, sorted(objs.frame[em].unique())))
            .to_numpy()
        )
        e1, e0 = np.abs(zz - zd) / zd, np.abs(z0 - zd) / zd
        res["lodo"][day] = dict(
            v2m=float(e0.mean()),
            vt=float(e1.mean()),
            coverage=float(use.mean()),
            n=int(em.sum()),
            diff=bootstrap_diff_clustered(e1, e0, cld, N_BOOT_SUB, seed),
        )
        print(day, res["lodo"][day]["v2m"], res["lodo"][day]["vt"], flush=True)

    vy = res["val"]["yolo"][var]
    wins = sum(r["vt"] < r["v2m"] for r in res["lodo"].values())
    res["gates"] = dict(
        variant=var,
        tau=tau,
        G1=dict(
            ci=[vy["diff_vs_V2M"]["lo"], vy["diff_vs_V2M"]["hi"]],
            pass_=vy["diff_vs_V2M"]["hi"] < 0,
        ),
        G2=dict(wins=wins, of=len(res["lodo"]), pass_=wins >= 2),
        G3=dict(
            delta_0_20=vy["bin_0_20"]["vt"] - vy["bin_0_20"]["v2m"],
            pass_=vy["bin_0_20"]["vt"] - vy["bin_0_20"]["v2m"] <= 0.005,
        ),
        G4="see 74_export_vtype.py",
    )
    res["fuc_vt"] = (
        "not run: per-object heights are not supported by dtt.v6.cues; run only if G1-G3 pass (they did not)"
        if not (
            res["gates"]["G1"]["pass_"]
            and res["gates"]["G2"]["pass_"]
            and res["gates"]["G3"]["pass_"]
        )
        else "TODO"
    )
    run = out_dir(cfg, "distance_vtype")
    write_json(run / "distance_vtype.json", res, cfg)
    # what the pipeline needs (adas.vehicle_type): per-type near heights of the chosen variant, fitted on the fit set
    table = T["H_fit"] if var == "VT-fit" or (var == "VT-mix" and mix_base == "VT-fit") else T["H_web"]
    (run / "vt_heights_near.json").write_text(json.dumps(dict(
        variant=var, tau=tau, mix=var == "VT-mix", H_type_near=table, H_class_near=H, kappa=T["kappa"],
        reject_classes=v8["reject_classes"], min_box_px=v8["min_box_px"], classifier_run=run_dir.name,
        gates_passed=bool(res["gates"]["G1"]["pass_"] and res["gates"]["G2"]["pass_"] and res["gates"]["G3"]["pass_"])), indent=1), encoding="utf-8")
    print(json.dumps(res["gates"], indent=1), "\nwrote", run)


if __name__ == "__main__":
    main()
