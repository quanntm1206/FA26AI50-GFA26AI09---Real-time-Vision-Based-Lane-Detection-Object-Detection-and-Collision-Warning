"""v11 step 2: score FUc+R (residual head) on the 3DOP val split, ONE run, after protocols/protocol_v11_step2.json and
VAL_OPENED_v11_step2.json are committed.

  /d/adas_work/.venv/Scripts/python.exe scripts/94_v11_step2_eval.py --eval-split val
Refuses unless: lock file committed, working tree clean, protocol + code hashes + checkpoint / ONNX hashes equal the locked ones.
Output: outputs/<utc>_v11_step2/results.{json,md} (gate pass/fail, per class, distance bins, truncated vs not, paired CIs)."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir
from dtt.fusion import corrected, fit_cue, sigma
from dtt.v11 import baselines as B
from dtt.v11 import head as HD
from dtt.v6 import match_dets

STEP2 = PROJECT_DIR / "protocols" / "protocol_v11_step2.json"
LOCK = PROJECT_DIR / "VAL_OPENED_v11_step2.json"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


M = _load("script_91", "91_v11_baselines.py")
T = _load("script_93", "93_v11_head_train.py")


def preflight(p2):
    why = None if LOCK.exists() else "VAL_OPENED_v11_step2.json missing"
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
        "log", "-1", "--format=%H", "--", "protocols/protocol_v11_step2.json"
    ).strip()
    if not why and not commit:
        why = "step-2 protocol not committed"
    if not why:
        for rel, h in p2["code_sha256"].items():
            if M.sha256(PROJECT_DIR / rel) != h:
                why = f"{rel} changed since the protocol was locked"
        for k, v in p2["checkpoints"].items():
            if M.sha256(PROJECT_DIR / v["path"]) != v["sha256"]:
                why = f"{k} checkpoint hash differs from the protocol"
        for k, v in p2["onnx"].items():
            if M.sha256(PROJECT_DIR / v["path"]) != v["sha256"]:
                why = f"{k} onnx hash differs from the protocol"
    if why:
        sys.exit("REFUSED: " + why)
    return commit


def load_models(p2, dev):
    out = {}
    for kind in ("main", "geom"):
        ms = []
        for seed in p2["seeds"]:
            ck = torch.load(
                PROJECT_DIR / p2["checkpoints"][f"{kind}_s{seed}"]["path"],
                map_location="cpu",
            )
            m = HD.make_model(
                ck["cfg"]["use_image"],
                ck["g_mean"].numpy(),
                ck["g_std"].numpy(),
                pretrained=False,
            )
            m.load_state_dict(ck["state"])
            ms.append((m.to(dev), ck["cfg"]))
        out[kind] = ms
    return out


def ens_predict(models, crops, geom, dev):
    """Ensemble mean of r_hat and total log-space sigma sqrt(mean sigma_k^2 + var_k(r_hat_k)); also the first (seed 17) member's r_hat."""
    outs = [T.predict_head(m, crops, geom, cfg["crop"], dev) for m, cfg in models]
    r = np.stack([o[:, 0] for o in outs])
    s = np.exp(np.stack([np.clip(o[:, 1], HD.LOGSIG_MIN, HD.LOGSIG_MAX) for o in outs]))
    return r.mean(0), np.sqrt((s**2).mean(0) + r.var(0)), r[0]


def methods_for(rows, box, base_preds, fit, cfg, models, p2, fuc_sig, onnx_sess, dev):
    """base methods + head variants for rows with the given boxes."""
    E = T.build_eval_arrays(None_S, rows, box, fit, cfg)
    z = E["z"]
    assert np.allclose(z, base_preds["FUc"], rtol=1e-9), (
        "Z_FUc of the head pipeline differs from step-1 FUc"
    )
    out = dict(base_preds)
    r, sg, r17 = ens_predict(models["main"], E["crops"], E["geom"], dev)
    rg, sgg, _ = ens_predict(models["geom"], E["crops"], E["geom"], dev)
    out["FUc+R"] = HD.apply_residual(z, r)
    out["FUc+R-geom"] = HD.apply_residual(z, rg)
    est1 = corrected(
        z, fuc_sig
    )  # FUc corrected by its train-fit bias, sigma(Z) from the train fit
    out["FUc+R-fuse"] = HD.fuse_log_obj(
        np.stack([np.log(est1), np.log(z) + r]), np.stack([sigma(est1, fuc_sig), sg])
    )
    out["FUc+R-s17"] = HD.apply_residual(z, r17)
    size = p2["config"]["crop"]
    img = T.prep_np(E["crops"], size)
    for prec in ("fp32", "int8"):
        o = T.ort_predict(onnx_sess[prec], img, E["geom"])
        out[f"FUc+R-s17-onnx-{prec}"] = HD.apply_residual(z, o[:, 0])
    return out, E


def extra_groups(rows, box, preds, gt, clusters, methods, pairs, nb, seed):
    """df_code filter only: AbsRel [CI] and paired FUc+R - FUc by label truncation and by box-touches-border (box-based, runtime-computable)."""
    tb = HD.touches_border(box.x1, box.y1, box.x2, box.y2, rows.img_w, rows.img_h).any(
        1
    )
    tr = rows.truncated.to_numpy()
    groups = {
        "label truncated=0": tr == 0,
        "label 0<truncated<=0.3": (tr > 0) & (tr <= 0.3),
        "label truncated>0.3": tr > 0.3,
        "box touches border": tb,
        "box inside image": ~tb,
    }
    out = {}
    for g, mk in groups.items():
        if mk.sum() < 20:
            continue
        out[g] = dict(
            n=int(mk.sum()),
            methods={
                m: B.cluster_ci(
                    preds[m][mk], gt[mk], clusters[mk], nb, seed, metrics=("abs_rel",)
                )["abs_rel"]
                for m in methods
            },
            paired={
                f"{a} - {b}": B.paired_ci(
                    preds[a][mk],
                    preds[b][mk],
                    gt[mk],
                    clusters[mk],
                    nb,
                    seed,
                    metrics=("abs_rel",),
                )["abs_rel"]
                for a, b in pairs
            },
        )
    return out


def fmt(c, nd=4):
    return f"{c['est']:.{nd}f} [{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-split", choices=["val", "train"], required=True, help="train = in-sample code-path debug (50 resamples), never reads val labels")
    a = ap.parse_args()
    split = a.eval_split
    global None_S
    p2 = json.loads(STEP2.read_text(encoding="utf-8"))
    commit = preflight(p2) if split == "val" else "debug-train-insample"
    t0 = time.time()
    S = T.setup()
    None_S = S
    cfg, old, a1 = S["cfg"], S["old"], S["a1"]
    fit, dev = S["fit"], "cuda"
    nb, seed = (old["bootstrap"]["n_resamples"] if split == "val" else 50), old["bootstrap"]["seed"]
    base = S["df"][(S["df"].split == split) & (S["df"].df_exact > 0)]
    ev = base[base.type.isin(HD.CLASSES)].reset_index(drop=True)
    clusters_all = ev.frame.map(S["cl"][split]).to_numpy()
    det_ev = S["det"][S["det"].frame.isin(set(S["ids"][split]))].reset_index(drop=True)
    # FUc sigma(Z) for the fusion ablation: fitted on TRAIN GT boxes (log(Z_FUc/GT)), never on val
    pop = T.head_pop(S["tr"])
    zt = T.zfuc(
        fit,
        cfg,
        pd.DataFrame(dict(x1=pop.x1, y1=pop.y1, x2=pop.x2, y2=pop.y2, cls=pop.type)),
        pop.fy,
        pop.cy,
        pop.img_h,
    )
    v6 = cfg["v6"]
    fuc_sig = fit_cue(
        zt, pop.df_exact.to_numpy(float), v6["sigma_z_bins_m"], v6["sigma_min"]
    )
    models = load_models(p2, dev)
    onnx_sess = {
        prec: T.ort_session(PROJECT_DIR / p2["onnx"][f"final_s17_{prec}"]["path"])
        for prec in ("fp32", "int8")
    }

    methods = p2["methods"]["report_order"]
    pairs = [tuple(p) for p in p2["methods"]["paired"]]
    ep = dict(
        methods=dict(report_order=methods, paired=pairs),
        bootstrap=old["bootstrap"],
        gt_definitions={"df_exact": dict(column="df_exact")},
        filters={k: dict(classes=v["classes"]) for k, v in a1["filters"].items()},
    )
    res = dict(results={}, extra={})
    cov = dict(
        n_df_exact_positive=int(len(base)),
        n_evaluated=int(len(ev)),
        dropped_no_prior_class=base[~base.type.isin(HD.CLASSES)]
        .type.value_counts()
        .to_dict(),
    )
    # ---- GT boxes
    box_gt = pd.DataFrame(dict(x1=ev.x1, y1=ev.y1, x2=ev.x2, y2=ev.y2, cls=ev.type))
    bp = M.predict_methods(ev, box_gt, fit, cfg)
    pg, _ = methods_for(ev, box_gt, bp, fit, cfg, models, p2, fuc_sig, onnx_sess, dev)
    res["results"]["gt"] = {
        "df_exact": M.evaluate(
            ep, ev, pg, "df_exact", "gt", clusters_all, methods, nb, seed, pairs
        )
    }
    gt = ev.df_exact.to_numpy(float)
    res["extra"]["gt"] = extra_groups(
        ev,
        box_gt,
        pg,
        gt,
        clusters_all,
        ["V2-M", "FUc", "B2e", "FUc+R"],
        [("FUc+R", "FUc")],
        nb,
        seed,
    )
    # ---- YOLO boxes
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
    bpy = M.predict_methods(evm, box_y, fit, cfg)
    py, _ = methods_for(evm, box_y, bpy, fit, cfg, models, p2, fuc_sig, onnx_sess, dev)
    res["results"]["yolo"] = {
        "df_exact": M.evaluate(
            ep, evm, py, "df_exact", "yolo", clusters_all[mk], methods, nb, seed, pairs
        )
    }
    res["extra"]["yolo"] = extra_groups(
        evm,
        box_y,
        py,
        evm.df_exact.to_numpy(float),
        clusters_all[mk],
        ["V2-M", "FUc", "B2e", "FUc+R"],
        [("FUc+R", "FUc")],
        nb,
        seed,
    )

    # ---- gates / claims (rules from the locked protocol)
    r = res["results"]
    G = p2["gates"]
    g1 = r["yolo"]["df_exact"]["df_code"]["paired"]["FUc+R - FUc"]["abs_rel"]
    g2 = r["gt"]["df_exact"]["df_code"]["paired"]["FUc+R - V2-M"]["abs_rel"]
    fin = json.loads((PROJECT_DIR / p2["final_json"]).read_text())
    g3_dev = fin["dev_fold0"]["int8_minus_fp32"]
    val_int8 = r["gt"]["df_exact"]["df_code"]["paired"][
        "FUc+R-s17-onnx-int8 - FUc+R-s17-onnx-fp32"
    ]["abs_rel"]
    lat = fin["latency"]
    g3_ok = g3_dev <= G["G3_max"]
    deploy = "int8" if g3_ok else "fp32"
    g4_ms = lat[deploy]["mean_ms"]
    car, allc = (
        r["gt"]["df_exact"]["car_only"]["overall"]["FUc+R"]["ci"]["abs_rel"],
        r["gt"]["df_exact"]["df_code"]["overall"]["FUc+R"]["ci"]["abs_rel"],
    )
    gates = dict(
        G1=dict(rule=G["G1"], value=g1, passed=bool(g1["hi"] < 0)),
        G2=dict(rule=G["G2"], value=g2, passed=bool(g2["hi"] < 0)),
        G3=dict(
            rule=G["G3"],
            dev_int8_minus_fp32=g3_dev,
            passed=bool(g3_ok),
            val_int8_minus_fp32_info=val_int8,
        ),
        G4=dict(
            rule=G["G4"],
            deploy_precision=deploy,
            mean_ms=g4_ms,
            latency=lat,
            passed=bool(g4_ms <= G["G4_max_ms"]),
        ),
        claim_car=dict(
            rule=G["claim_car"],
            value=car,
            paper=p2["paper"]["distformer_car"],
            passed=bool(car["hi"] < p2["paper"]["distformer_car"]),
        ),
        claim_all=dict(
            rule=G["claim_all"],
            value=allc,
            paper=p2["paper"]["distformer_all"],
            passed=bool(allc["hi"] < p2["paper"]["distformer_all"]),
        ),
    )
    meta = dict(
        split=split,
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        protocol_commit=commit,
        head=M.git("rev-parse", "HEAD").strip(),
        n_boot=nb,
        seed=seed,
        wall_s=round(time.time() - t0, 1),
        protocol_sha256=M.sha256(STEP2),
        code_sha256={k: M.sha256(PROJECT_DIR / k) for k in p2["code_sha256"]},
        fuc_sigma_fit=dict(
            bias=fuc_sig["bias"], a=fuc_sig["a"], b=fuc_sig["b"], n=fuc_sig["n"]
        ),
    )
    out = dict(meta=meta, gates=gates, results=r, extra=res["extra"], coverage=cov)
    run = out_dir(cfg, "v11_step2" if split == "val" else "v11_step2_DEBUG_train")
    (run / "results.json").write_text(
        json.dumps(
            out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        ),
        encoding="utf-8",
    )
    (run / "results.md").write_text(render(out, ep, p2), encoding="utf-8")
    print("written", run, flush=True)
    print(json.dumps({k: dict(passed=v["passed"]) for k, v in gates.items()}))


def render(out, ep, p2) -> str:
    md = M.render_md(
        dict(
            meta=dict(
                eval_split=out["meta"]["split"],
                utc=out["meta"]["utc"],
                protocol_commit=out["meta"]["protocol_commit"],
                head=out["meta"]["head"],
            ),
            results=out["results"],
            coverage=out["coverage"],
        ),
        ep,
    )
    md = md.replace(
        "# v11 step 1 baselines", "# v11 step 2: residual head FUc+R (GT = df_exact)", 1
    )
    L = [
        "",
        "## Gates and claims",
        "",
        "| gate | rule | outcome | value |",
        "|---|---|---|---|",
    ]
    for k, g in out["gates"].items():
        v = g.get("value") or g.get("dev_int8_minus_fp32") or g.get("mean_ms")
        L.append(
            f"| {k} | {g['rule']} | {'PASS' if g['passed'] else 'FAIL'} | {fmt(v) if isinstance(v, dict) else v} |"
        )
    L += [
        "",
        f"G3 val (info): {fmt(out['gates']['G3']['val_int8_minus_fp32_info'])}; G4 latency: {json.dumps(out['gates']['G4']['latency'])}",
        "",
    ]
    for box in ("gt", "yolo"):
        L += [
            f"## Truncated vs not, df_code filter, boxes={box} (AbsRel [CI95]; paired FUc+R - FUc)",
            "",
            "| group | n | V2-M | FUc | B2e | FUc+R | FUc+R - FUc |",
            "|---|---|---|---|---|---|---|",
        ]
        for g, c in out["extra"][box].items():
            L.append(
                f"| {g} | {c['n']} | "
                + " | ".join(
                    fmt(c["methods"][m]) for m in ("V2-M", "FUc", "B2e", "FUc+R")
                )
                + f" | {fmt(c['paired']['FUc+R - FUc'])} |"
            )
        L.append("")
    return md + "\n".join(L)


if __name__ == "__main__":
    main()
