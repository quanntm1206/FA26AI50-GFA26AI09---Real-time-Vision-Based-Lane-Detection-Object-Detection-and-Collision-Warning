"""v11 amendment A1: the step-1 baselines re-scored against DistFormer's EXACT GT (df_exact, see protocols/protocol_v11_A1.json).

  /d/adas_work/.venv/Scripts/python.exe scripts/92_v11_baselines_A1.py --eval-split train   # in-sample diagnosis, never reads val labels
  /d/adas_work/.venv/Scripts/python.exe scripts/92_v11_baselines_A1.py --eval-split val     # needs VAL_OPENED_v11_step1_A1.json + committed A1 protocol

Methods, fits and seeds are exactly those of scripts/91_v11_baselines.py (imported, not copied); only the GT column and the filters change.
Output: outputs/<utc>_v11_baselines_A1/{results.json,results.md} (val) or outputs/<utc>_v11_A1_train_diag/{diagnosis.json,diagnosis.md} (train)."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir
from dtt.v11 import baselines as B
from dtt.v6 import match_dets

A1 = PROJECT_DIR / "protocols" / "protocol_v11_A1.json"
LOCK = PROJECT_DIR / "VAL_OPENED_v11_step1_A1.json"


def _load91():
    spec = importlib.util.spec_from_file_location(
        "script_91", PROJECT_DIR / "scripts" / "91_v11_baselines.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


M = _load91()


def preflight_val(a1):
    why = (
        None
        if LOCK.exists()
        else "VAL_OPENED_v11_step1_A1.json missing: write and commit it first"
    )
    dirty = [
        l
        for l in M.git("status", "--porcelain").splitlines()
        if l.strip() and not l.startswith("?? .claude/")
    ]
    if not why and dirty:
        why = "working tree not clean: " + "; ".join(dirty)
    if not why and not M.git("log", "-1", "--format=%H", "--", LOCK.name).strip():
        why = "lock file not committed"
    commit = M.git(
        "log", "-1", "--format=%H", "--", "protocols/protocol_v11_A1.json"
    ).strip()
    if not why and not commit:
        why = "A1 protocol not committed"
    if not why:
        for rel, h in a1["code_sha256"].items():
            if M.sha256(PROJECT_DIR / rel) != h:
                why = f"{rel} changed since the A1 protocol was locked"
    if why:
        sys.exit("REFUSED: " + why)
    return commit


def a1_eval_proto(a1, old):
    """proto-shaped dict that scripts/91 `evaluate` / `render_md` understand."""
    return dict(
        methods=old["methods"],
        bootstrap=old["bootstrap"],
        gt_definitions={"df_exact": dict(column="df_exact")},
        filters={k: dict(classes=v["classes"]) for k, v in a1["filters"].items()},
    )


# ------------------------------------------------------------------ train-only diagnosis (in-sample!)
def border_flag(r: pd.DataFrame, tol=1.0):
    """Box touches the image border (computable at runtime from the box alone)."""
    return (
        (r.x1 <= tol)
        | (r.y1 <= tol)
        | (r.x2 >= r.img_w - tol)
        | (r.y2 >= r.img_h - tol)
    ).to_numpy()


def diagnose(rows: pd.DataFrame, preds: dict, methods) -> dict:
    gt = rows.df_exact.to_numpy()
    out = dict(
        n=int(len(rows)),
        note="TRAIN rows, GT boxes, train-fitted methods => in-sample, not a held-out estimate",
    )
    groups = {
        "class": rows.type.to_numpy(),
        "truncated(label)": pd.cut(
            rows.truncated,
            [-1e-9, 0.0, 0.3, 0.6, 1.0],
            labels=["0", "(0,0.3]", "(0.3,0.6]", "(0.6,1]"],
        )
        .astype(str)
        .to_numpy(),
        "touches_border(box)": np.where(border_flag(rows), "yes", "no"),
        "distance_bin": B.bin_of(gt),
        "n_points": pd.cut(
            rows.n_points_df,
            [-1, 4, 19, 99, 1e9],
            labels=["<5", "5-19", "20-99", ">=100"],
        )
        .astype(str)
        .to_numpy(),
    }
    out["by"] = {}
    for m in methods:
        ar = B.per_object(preds[m], gt)[:, 0]
        tot = float(ar.sum())
        d = dict(abs_rel=float(ar.mean()), median_abs_rel=float(np.median(ar)))
        order = np.argsort(-ar)
        d["top_share_of_total_error"] = {
            f"top{p}%": float(ar[order[: max(1, int(len(ar) * p / 100))]].sum() / tot)
            for p in (0.5, 1, 5, 10)
        }
        d["abs_rel_without_top1pct"] = float(ar[order[int(len(ar) * 0.01) :]].mean())
        d["groups"] = {}
        for gname, g in groups.items():
            d["groups"][gname] = {
                str(k): dict(
                    n=int((g == k).sum()),
                    n_share=float((g == k).mean()),
                    mean_abs_rel=float(ar[g == k].mean()),
                    share_of_total_error=float(ar[g == k].sum() / tot),
                )
                for k in sorted(set(g.tolist()))
            }
        top = order[: max(1, int(len(ar) * 0.01))]
        t = rows.iloc[top]
        d["top1pct_profile"] = dict(
            n=int(len(top)),
            median_df_exact=float(t.df_exact.median()),
            median_z_near=float(t.z_near.median()),
            median_truncated=float(t.truncated.median()),
            share_truncated_gt0=float((t.truncated > 0).mean()),
            share_touch_border=float(border_flag(t).mean()),
            share_df_below_5m=float((t.df_exact < 5).mean()),
            median_pred_over_gt=float(np.median(preds[m][top] / gt[top])),
            class_counts=t.type.value_counts().to_dict(),
            median_n_points=float(t.n_points_df.median()),
            median_df_over_zcenter=float((t.df_exact / t.z_center).median()),
        )
        out["by"][m] = d
    return out


def render_diag(dg, methods) -> str:
    L = [
        "# A1 train-only diagnosis (df_exact GT, GT boxes, train-fitted methods: IN-SAMPLE)",
        "",
        f"n objects = {dg['n']} (train, df_exact>0, 6 prior classes)",
        "",
    ]
    for m in methods:
        d = dg["by"][m]
        L += [
            f"## {m}: AbsRel {d['abs_rel']:.4f}, median {d['median_abs_rel']:.4f}, without top 1% errors {d['abs_rel_without_top1pct']:.4f}",
            "",
            "share of total error from the worst k% objects: "
            + ", ".join(
                f"{k} {v:.3f}" for k, v in d["top_share_of_total_error"].items()
            ),
            "",
        ]
        for g, cells in d["groups"].items():
            L += [
                f"{g}:",
                "",
                "| group | n | n share | mean AbsRel | share of total error |",
                "|---|---|---|---|---|",
            ]
            L += [
                f"| {k} | {c['n']} | {c['n_share']:.3f} | {c['mean_abs_rel']:.4f} | {c['share_of_total_error']:.3f} |"
                for k, c in cells.items()
            ]
            L.append("")
        L += ["worst 1% profile: " + json.dumps(d["top1pct_profile"]), ""]
    return "\n".join(L)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-split", choices=["train", "val"], required=True)
    ap.add_argument("--n-boot", type=int, default=0, help="train debug only")
    a = ap.parse_args()
    a1 = json.loads(A1.read_text(encoding="utf-8"))
    old = json.loads(M.PROTOCOL.read_text(encoding="utf-8"))
    cfg = load_config()
    proto_commit = (
        preflight_val(a1) if a.eval_split == "val" else "train-diagnosis-insample"
    )
    if a.eval_split == "val":
        assert not a.n_boot
    nb, seed = (a.n_boot or old["bootstrap"]["n_resamples"]), old["bootstrap"]["seed"]
    t0 = time.time()
    for s in ("train", "val"):
        assert (
            M.sha256(PROJECT_DIR / old["data"]["split_dir"] / f"{s}.txt")
            == old["data"]["split_sha256"][s]
        )
    ids = {
        s: (PROJECT_DIR / old["data"]["split_dir"] / f"{s}.txt").read_text().split()
        for s in ("train", "val")
    }
    df = M.load_objects(
        dict(
            data=dict(
                gt_run=a1["data"]["gt_run_A1"],
                objects_csv_sha256=a1["data"]["objects_csv_sha256_A1"],
            )
        ),
        cfg,
    )
    old_df = pd.read_csv(
        PROJECT_DIR / old["data"]["gt_run"] / "objects.csv", dtype={"image_id": str}
    )
    assert (
        len(old_df) == len(df)
        and np.allclose(old_df.lidar_p10.fillna(-9), df.lidar_p10.fillna(-9))
        and (old_df.n_points.to_numpy() == df.n_points.to_numpy()).all()
    ), "A1 table disagrees with the step-1 table on shared columns"
    cl = M.image_clusters(
        old, ids, old["bootstrap"]["hamming_max"]
    )  # dHash files of the step-0 run (images unchanged)
    ft = df[["frame", "fy", "cy", "cx", "img_w", "img_h"]].drop_duplicates("frame")
    det = M.detection_table(cfg, ft)
    tr = df[df.split == "train"].reset_index(drop=True)
    det_tr = det[det.frame.isin(set(ids["train"]))].reset_index(drop=True)
    fit = M.fit_all(old, cfg, tr, det_tr, cl["train"])  # UNCHANGED fits (same seeds)
    print("fit done", round(time.time() - t0, 1), "s", flush=True)

    allowed = M.FIT_CLASSES
    base = df[(df.split == a.eval_split) & (df.df_exact > 0)]
    dropped_noprior = base[~base.type.isin(allowed)].type.value_counts().to_dict()
    ev = base[base.type.isin(allowed)].reset_index(drop=True)
    methods = old["methods"]["report_order"]
    box_gt = pd.DataFrame(dict(x1=ev.x1, y1=ev.y1, x2=ev.x2, y2=ev.y2, cls=ev.type))
    preds_gt = M.predict_methods(ev, box_gt, fit, cfg)
    cov = dict(
        n_df_exact_positive=int(len(base)),
        n_evaluated=int(len(ev)),
        dropped_no_prior_class=dropped_noprior,
    )

    if a.eval_split == "train":
        dg = diagnose(ev, preds_gt, ["B1", "V2-M", "FUc", "B2e"])
        dg["coverage"] = cov
        run = out_dir(cfg, "v11_A1_train_diag")
        (run / "diagnosis.json").write_text(json.dumps(dg, indent=1), encoding="utf-8")
        (run / "diagnosis.md").write_text(
            render_diag(dg, ["B1", "V2-M", "FUc", "B2e"]), encoding="utf-8"
        )
        print("written", run)
        return

    ep = a1_eval_proto(a1, old)
    clusters_all = ev.frame.map(cl["val"]).to_numpy()
    det_ev = det[det.frame.isin(set(ids["val"]))].reset_index(drop=True)
    pairs = [tuple(p) for p in old["methods"]["paired"]]
    results = {
        "gt": {
            "df_exact": M.evaluate(
                ep,
                ev,
                preds_gt,
                "df_exact",
                "gt",
                clusters_all,
                methods,
                nb,
                seed,
                pairs,
            )
        }
    }
    mt = match_dets(ev, det_ev, cfg["yolo"]["match_iou"])
    mk = mt.matched.to_numpy()
    cov["yolo_matched"] = int(mk.sum())
    cov["yolo_match_rate_by_class"] = {
        c: float(mt.matched[mt.type == c].mean()) for c in sorted(mt.type.unique())
    }
    evm = ev[mk].reset_index(drop=True)
    box_y = pd.DataFrame(
        dict(
            x1=mt.yx1[mk].to_numpy(),
            y1=mt.yy1[mk].to_numpy(),
            x2=mt.yx2[mk].to_numpy(),
            y2=mt.yy2[mk].to_numpy(),
            cls=mt.ycls[mk].to_numpy(),
        )
    )
    preds_y = M.predict_methods(evm, box_y, fit, cfg)
    results["yolo"] = {
        "df_exact": M.evaluate(
            ep,
            evm,
            preds_y,
            "df_exact",
            "yolo",
            clusters_all[mk],
            methods,
            nb,
            seed,
            pairs,
        )
    }
    cov["disnet_clipped"] = dict(M.CLIPPED, floor_m=M.DISNET_MIN_Z_M)
    meta = dict(
        eval_split="val",
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        protocol_commit=proto_commit,
        head=M.git("rev-parse", "HEAD").strip(),
        protocol_sha256=M.sha256(A1),
        n_boot=nb,
        seed=seed,
        wall_s=round(time.time() - t0, 1),
        code_sha256={k: M.sha256(PROJECT_DIR / k) for k in a1["code_sha256"]},
    )
    res = dict(meta=meta, results=results, coverage=cov)
    run = out_dir(cfg, "v11_baselines_A1")
    (run / "results.json").write_text(
        json.dumps(
            res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        ),
        encoding="utf-8",
    )
    md = M.render_md(res, ep).replace(
        "# v11 step 1 baselines",
        "# v11 step 1 baselines, amendment A1 (GT = DistFormer-exact df_exact)",
        1,
    )
    md += "\n" + paper_table(res, a1, methods) + "\n"
    (run / "results.md").write_text(md, encoding="utf-8")
    print("written", run, flush=True)


def paper_table(res, a1, methods) -> str:
    P = a1["paper_numbers"]
    L = [
        "## Comparison with the paper (GT boxes, df_exact, AbsRel x100 [CI95])",
        "",
        "Paper numbers are the authors' runs (DistFormer, DisNet); our rows are our own fits (B2e = our DisNet recipe), so they are references, not reproductions.",
        "",
        "| row | Car | all classes (code default) | 3 classes (paper text) | Pedestrian | Cyclist |",
        "|---|---|---|---|---|---|",
    ]
    g = res["results"]["gt"]["df_exact"]
    f = lambda c: f"{100 * c['est']:.2f} [{100 * c['lo']:.2f}, {100 * c['hi']:.2f}]"  # noqa: E731
    for m in methods:
        pc = g["df_paper3"]["per_class"]
        L.append(
            f"| {m} (ours) | {f(g['car_only']['overall'][m]['ci']['abs_rel'])} | {f(g['df_code']['overall'][m]['ci']['abs_rel'])} | {f(g['df_paper3']['overall'][m]['ci']['abs_rel'])} | "
            f"{f(pc['Pedestrian']['methods'][m]['ci']['abs_rel'])} | {f(pc['Cyclist']['methods'][m]['ci']['abs_rel'])} |"
        )
    for name, v in P["rows"].items():
        L.append(
            f"| {name} (paper) | {v['Car']} | {v['All']} | n/a | {v['Pedestrian']} | {v['Cyclist']} |"
        )
    return "\n".join(L)


if __name__ == "__main__":
    main()
