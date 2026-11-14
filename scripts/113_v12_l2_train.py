"""v12 L2: camera-invariant residual head. KITTI Object TRAIN only (5-fold dHash-cluster CV, then 3 seeds on the full train set).

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/113_v12_l2_train.py --stage cv    --select-run outputs/<utc>_v12_select_depth
  $PY scripts/113_v12_l2_train.py --stage final --select-run outputs/<utc>_v12_select_depth --cv-run outputs/<utc>_v12_l2_cv
Configs (declared before the run): L1ref = v11 geometry on the D2 base, no augmentation (reference, retrained with this recipe);
L2-norm = horizon-normalised geometry on the best geometric base rung, no augmentation; L2-aug / L2-aug-strong = + camera augmentation
(dtt.v12.l2.AUG). Target r = log(z_near / Z_base) (near-face GT; v11 used df_exact), loss / optimiser / epochs / batch as v11 (scripts/93).
Selection among the L2 configs: lowest mean over the 7 conditions of dtt.v12.l2.STRESS (clean + 6 camera stress tests applied to the
held-out boxes) of the pooled out-of-fold AbsRel (z_near, GT boxes). Crops of the stress conditions are the unchanged crops
(synthetic stress changes geometry only: limitation stated in the report)."""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, out_dir
from dtt.v11 import baselines as B
from dtt.v11 import head as HD
from dtt.v12 import l2 as L2

CACHE = PROJECT_DIR / "outputs" / "_cache_v12"
BATCH, EPOCHS, WD, LR, CROP = (
    128,
    8,
    1e-4,
    3e-4,
    128,
)  # B5 named constants (v11 recipe; crop / lr = the v11 selection)
SEEDS = [17, 29, 41]
CAL_N = 256
N_BOOT, SEED = 2000, 17
CONFIGS = {
    "L1ref": dict(feats="v11", aug="none"),
    "L2-norm": dict(feats="v12", aug="none"),
    "L2-aug": dict(feats="v12", aug="aug"),
    "L2-aug-strong": dict(feats="v12", aug="aug_strong"),
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


S111 = _load("script_111", "111_v12_kitti_select.py")
T93, M91 = S111.T93, S111.M91


def jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def dump(p, o):
    Path(p).write_text(
        json.dumps(o, indent=1, default=jd, allow_nan=True), encoding="utf-8"
    )


# ------------------------------------------------------------------ data
def setup(select_run):
    sel = json.loads((Path(select_run) / "results.json").read_text())
    W = S111.load_world()
    pop = W["pop"]
    hz = S111.horizon_frames(W, sel["D3_selected"])
    boxes, cls, ymask = T93.box_variants(pop, W["det"], W["cfg"], seed=17)
    key = hashlib.sha256(boxes.tobytes()).hexdigest()[:12]
    cache = CACHE / f"l2_crops_{len(pop)}_{key}.npy"
    if cache.exists():
        crops = np.load(cache)
    else:
        crops = np.zeros(
            (len(pop), T93.N_VARIANTS, HD.CROP_STORE, HD.CROP_STORE, 3), np.uint8
        )
        for f, g in pop.groupby("frame").indices.items():
            img = T93.read_rgb(W["S"]["obj_dir"], f)
            for i in g:
                for v in range(T93.N_VARIANTS):
                    crops[i, v] = HD.crop_box(img, boxes[i, v])
        np.save(cache, crops)
    D = dict(
        crops=torch.from_numpy(crops),
        boxes=boxes,
        cls=cls,
        ymask=ymask,
        fx=pop.fx.to_numpy(float),
        fy=pop.fy.to_numpy(float),
        cx=pop.cx.to_numpy(float),
        cy=pop.cy.to_numpy(float),
        img_w=pop.img_w.to_numpy(float),
        img_h=pop.img_h.to_numpy(float),
        hr=pop.frame.map(hz.y_vp).to_numpy(float),
        z_near=pop.z_near.to_numpy(float),
        df_exact=pop.df_exact.to_numpy(float),
    )
    return dict(
        W=W,
        sel=sel,
        hz=hz,
        D=D,
        base=sel["base_for_L2"],
        fold=W["fold"],
        clusters=W["clusters"],
        pop=pop,
    )


def fold_params(Z, k):
    """Ladder parameters of fold k (fit on the other folds; k = -1: all TRAIN) with the selected d3 / d4 / horizon source."""
    sel = Z["sel"]
    P, _ = S111.fit_fold(
        Z["W"],
        Z["hz"],
        k,
        sel["D3_selected"],
        sel["D4_selected"],
        sel["D4_horizon_source"],
    )
    return P


def rows(D, ii, vv):
    """dict of arrays of the (object, variant) pairs."""
    a = {k: D[k][ii] for k in ("fx", "fy", "cx", "cy", "img_w", "img_h")}
    b = D["boxes"][ii, vv]
    a.update(
        x1=b[:, 0],
        y1=b[:, 1],
        x2=b[:, 2],
        y2=b[:, 3],
        horizon_row=D["hr"][ii],
        cls=D["cls"][ii, vv],
    )
    return a


def features(a, P, base, feats, aug_cfg=None, rng=None, fixed=None):
    """(geom float32, Z_base, s_focal) for rows `a`; aug_cfg -> random camera augmentation, fixed=(s, pitch, c) -> a stress condition."""
    n = len(a["x1"])
    s = np.ones(n)
    if aug_cfg is not None:
        ag = L2.sample_aug(n, rng, aug_cfg)
        a, s = L2.apply_aug(a, ag), ag["s"]
    elif fixed is not None:
        ag = dict(
            s=np.full(n, fixed[0]), pitch=np.full(n, fixed[1]), c=np.full(n, fixed[2])
        )
        a, s = L2.apply_aug(a, ag), ag["s"]
    g, z = L2.geom_v12(a, P, base) if feats == "v12" else L2.geom_v11(a, P)
    return g, z, s


def prep(batch_u8, s, train, dev):
    """(B,128,128,3) uint8 -> normalised (B,3,CROP,CROP); train adds flip + brightness / contrast, and a blur for focal s < 1."""
    x = batch_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if CROP != x.shape[-1]:
        x = F.interpolate(
            x, size=(CROP, CROP), mode="bilinear", antialias=True, align_corners=False
        )
    if train:
        n = x.shape[0]
        flip = torch.rand(n, device=dev) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        c = 1 + 0.3 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 2
        b = 0.15 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 2
        x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
        small = torch.from_numpy(s < 0.9).to(dev)
        if small.any():  # zoomed-out camera: fewer pixels on the object -> down / up sampling at the mean factor
            f = float(np.clip(s[s < 0.9].mean(), 0.5, 0.9))
            lo = F.interpolate(
                x, scale_factor=f, mode="bilinear", antialias=True, align_corners=False
            )
            lo = F.interpolate(
                lo, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
            x = torch.where(small.view(-1, 1, 1, 1), lo, x)
    return (x - MEAN.to(dev)) / STD.to(dev)


# ------------------------------------------------------------------ train / predict
def train_head(Z, P, ch, idx, seed, dev, log=None):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    D, base = Z["D"], Z["base"]
    aug_cfg = L2.AUG[ch["aug"]]
    ii = rng.choice(idx, size=min(20000, len(idx) * 4))
    g0, _, _ = features(
        rows(D, ii, rng.randint(0, 4, len(ii))), P, base, ch["feats"], aug_cfg, rng
    )
    model = L2.make_model(g0.shape[1], g0.mean(0), g0.std(0) + 1e-6).to(dev)
    steps = EPOCHS * int(np.ceil(len(idx) / BATCH))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=steps, pct_start=0.15
    )
    t0 = time.time()
    model.train()
    for ep in range(EPOCHS):
        perm = rng.permutation(idx)
        tot = 0.0
        for s0 in range(0, len(perm), BATCH):
            ii = perm[s0 : s0 + BATCH]
            vv = rng.randint(0, T93.N_VARIANTS, len(ii))
            g, z, s = features(rows(D, ii, vv), P, base, ch["feats"], aug_cfg, rng)
            t = HD.build_target(D["z_near"][ii], z).astype(np.float32)
            img = prep(D["crops"][ii, vv], s, True, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(img, torch.from_numpy(g).to(dev))
            loss = HD.nll(
                out[:, 0].float(), out[:, 1].float(), torch.from_numpy(t).to(dev)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(ii)
        if log is not None:
            log.append(tot / len(idx))
    model.gpu_s = time.time() - t0
    return model


@torch.no_grad()
def predict(model, D, P, base, feats, ii, fixed, dev, bs=256):
    """(r_hat, Z_base) of the held-out objects `ii` (variant 0 = GT box) under the stress condition `fixed` = (s, pitch, c)."""
    model.eval()
    a = rows(D, ii, np.zeros(len(ii), int))
    g, z, _ = features(a, P, base, feats, None, None, fixed)
    r = []
    for s0 in range(0, len(ii), bs):
        img = prep(
            D["crops"][ii[s0 : s0 + bs], 0], np.ones(len(ii[s0 : s0 + bs])), False, dev
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r.append(
                model(img, torch.from_numpy(g[s0 : s0 + bs]).to(dev))
                .float()
                .cpu()
                .numpy()[:, 0]
            )
    return np.concatenate(r), z


def base_only(D, P, base, ii, fixed):
    a = rows(D, ii, np.zeros(len(ii), int))
    return features(a, P, base, "v12", None, None, fixed)[1]


# ------------------------------------------------------------------ stages
def stage_cv(Z, a):
    dev = "cuda"
    pop, fold = Z["pop"], Z["fold"]
    N = len(pop)
    run = out_dir(Z["W"]["cfg"], "v12_l2_cv")
    oof = {c: {k: np.full(N, np.nan) for k in L2.STRESS} for c in CONFIGS}
    oof["base"] = {k: np.full(N, np.nan) for k in L2.STRESS}
    oof["D2"] = {k: np.full(N, np.nan) for k in L2.STRESS}
    gpu, folds = 0.0, []
    for k in range(S111.CV_K):
        P = fold_params(Z, k)
        tr, ho = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
        for cond, fx in L2.STRESS.items():
            oof["base"][cond][ho] = base_only(Z["D"], P, Z["base"], ho, fx)
            oof["D2"][cond][ho] = features(
                rows(Z["D"], ho, np.zeros(len(ho), int)), P, "D2", "v12", None, None, fx
            )[1]
        for name, ch in CONFIGS.items():
            log = []
            m = train_head(Z, P, ch, tr, S111.CV_SEED, dev, log)
            gpu += m.gpu_s
            for cond, fx in L2.STRESS.items():
                r, z = predict(m, Z["D"], P, Z["base"], ch["feats"], ho, fx, dev)
                oof[name][cond][ho] = HD.apply_residual(z, r)
            ar = {
                n: float(
                    np.mean(
                        np.abs(oof[n]["clean"][ho] - Z["D"]["z_near"][ho])
                        / Z["D"]["z_near"][ho]
                    )
                )
                for n in (name, "base")
            }
            folds.append(
                dict(
                    fold=k,
                    config=name,
                    abs_rel_clean=ar[name],
                    abs_rel_base_clean=ar["base"],
                    train_nll_last=log[-1],
                    gpu_s=round(m.gpu_s, 1),
                )
            )
            print(folds[-1], flush=True)
            del m
            torch.cuda.empty_cache()
    gt = {c: Z["D"][c] for c in ("z_near", "df_exact")}
    res = dict(
        base_rung=Z["base"],
        n=N,
        folds=folds,
        gpu_seconds=round(gpu, 1),
        configs=CONFIGS,
        conditions=L2.STRESS,
        table={},
        paired={},
    )
    for name in list(CONFIGS) + ["base", "D2"]:
        for cond in L2.STRESS:
            for g in gt:
                p = oof[name][cond]
                m = np.isfinite(p) & (p > 0)
                res["table"][f"{name}|{cond}|{g}"] = dict(
                    abs_rel=float(np.mean(np.abs(p[m] - gt[g][m]) / gt[g][m])),
                    n=int(m.sum()),
                )
    rob = {
        n: float(
            np.mean([res["table"][f"{n}|{c}|z_near"]["abs_rel"] for c in L2.STRESS])
        )
        for n in CONFIGS
        if n != "L1ref"
    }
    sel = min(rob, key=rob.get)
    res.update(
        robust_score_mean_over_conditions=rob,
        selected=sel,
        selection_rule="min over the L2 configs of the mean over the stress conditions of pooled OOF AbsRel(z_near, GT boxes)",
    )
    cl = Z["clusters"]
    for cur, prev in (
        (sel, "base"),
        (sel, "L1ref"),
        ("L1ref", "D2"),
        ("L2-norm", "base"),
    ):
        for cond in ("clean", "f0.7", "f1.4", "pitch+2deg", "h0.8"):
            for g in gt:
                x, y, t = oof[cur][cond], oof[prev][cond], gt[g]
                m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
                res["paired"][f"{cur}-{prev}|{cond}|{g}"] = dict(
                    n=int(m.sum()),
                    **B.paired_ci(
                        x[m], y[m], t[m], cl[m], N_BOOT, SEED, metrics=("abs_rel",)
                    ),
                )
    np.savez_compressed(
        run / "oof.npz", **{f"{n}|{c}": oof[n][c] for n in oof for c in L2.STRESS}
    )
    dump(run / "cv.json", res)
    print("CV done", run, "selected", sel, "robust", rob, "gpu_s", res["gpu_seconds"])


def export_onnx(model, size, path, geom_dim):
    model.eval().cpu()
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, size, size), torch.zeros(1, geom_dim)),
        str(path),
        input_names=["img", "geom"],
        output_names=["out"],
        opset_version=17,
        dynamic_axes={"img": {0: "b"}, "geom": {0: "b"}, "out": {0: "b"}},
        dynamo=False,
    )


def latency(sess, size, geom_dim, n_warm=50, n_run=300):
    rng = np.random.RandomState(0)
    feed = {
        "img": rng.rand(1, 3, size, size).astype(np.float32),
        "geom": rng.rand(1, geom_dim).astype(np.float32),
    }
    for _ in range(n_warm):
        sess.run(None, feed)
    t = []
    for _ in range(n_run):
        t0 = time.perf_counter()
        sess.run(None, feed)
        t.append((time.perf_counter() - t0) * 1e3)
    t = np.array(t)
    return dict(
        mean_ms=float(t.mean()),
        median_ms=float(np.median(t)),
        p95_ms=float(np.percentile(t, 95)),
        n_warm=n_warm,
        n_run=n_run,
        threads=1,
    )


def stage_final(Z, a):
    dev = "cuda"
    cv = json.loads((Path(a.cv_run) / "cv.json").read_text())
    name = cv["selected"]
    ch = CONFIGS[name]
    pop = Z["pop"]
    P = fold_params(Z, -1)
    dump(Path(a.cv_run) / "ladder_params_full_train_used.json", P)
    run = out_dir(Z["W"]["cfg"], "v12_l2_final")
    allidx = np.arange(len(pop))
    out = dict(
        selected=name,
        cfg=ch,
        base_rung=Z["base"],
        cv_run=str(a.cv_run),
        select_run=str(a.select_run),
        seeds=SEEDS,
        ckpt={},
        train_nll={},
        gpu_s={},
    )
    models, gpu = {}, 0.0
    for seed in SEEDS:
        log = []
        m = train_head(Z, P, ch, allidx, seed, dev, log)
        gpu += m.gpu_s
        p = run / f"l2_{name}_s{seed}.pt"
        torch.save(
            dict(
                state=m.state_dict(),
                cfg=ch,
                g_mean=m.g_mean.cpu(),
                g_std=m.g_std.cpu(),
                seed=seed,
                base_rung=Z["base"],
            ),
            p,
        )
        out["ckpt"][f"s{seed}"] = dict(path=str(p), sha256=M91.sha256(p))
        out["train_nll"][f"s{seed}"], out["gpu_s"][f"s{seed}"] = log, round(m.gpu_s, 1)
        models[seed] = m
        print("seed", seed, "nll", log[-1], "gpu_s", round(m.gpu_s, 1), flush=True)
    out["gpu_seconds_final"] = round(gpu, 1)
    # ---- ONNX: seed 17, fp32 + static int8 of the backbone only (geometry embedding + MLP stay fp32), 1-thread CPU latency
    rng = np.random.RandomState(1)
    cal = rng.choice(len(pop), CAL_N, replace=False)
    gc, _, _ = features(
        rows(Z["D"], cal, np.zeros(CAL_N, int)), P, Z["base"], ch["feats"]
    )
    cal_img = prep(Z["D"]["crops"][cal, 0], np.ones(CAL_N), False, "cpu").numpy()
    m = models[17]
    fp, i8 = run / f"l2_{name}_s17_fp32.onnx", run / f"l2_{name}_s17_int8.onnx"
    export_onnx(m, CROP, fp, gc.shape[1])
    T93.quantize_int8(fp, i8, cal_img, gc)
    out["onnx"] = dict(
        fp32=str(fp),
        int8=str(i8),
        fp32_sha256=M91.sha256(fp),
        int8_sha256=M91.sha256(i8),
        fp32_mb=round(fp.stat().st_size / 1e6, 2),
        int8_mb=round(i8.stat().st_size / 1e6, 2),
    )
    out["latency"] = {
        p: latency(T93.ort_session(out["onnx"][p]), CROP, gc.shape[1])
        for p in ("fp32", "int8")
    }
    # ---- int8 vs fp32 parity on CV-style held-out rows is NOT scored here (no held-out set in a full-train fit); parity on train rows only
    ho = rng.choice(len(pop), 512, replace=False)
    g_, z_, _ = features(
        rows(Z["D"], ho, np.zeros(len(ho), int)), P, Z["base"], ch["feats"]
    )
    im = prep(Z["D"]["crops"][ho, 0], np.ones(len(ho)), False, "cpu").numpy()
    r32 = T93.ort_predict(T93.ort_session(fp), im, g_)[:, 0]
    r8 = T93.ort_predict(T93.ort_session(i8), im, g_)[:, 0]
    out["int8_vs_fp32_on_train_rows"] = dict(
        n=len(ho),
        mean_abs_r_diff=float(np.mean(np.abs(r8 - r32))),
        abs_rel_fp32=float(
            np.mean(
                np.abs(z_ * np.exp(r32) - Z["D"]["z_near"][ho]) / Z["D"]["z_near"][ho]
            )
        ),
        abs_rel_int8=float(
            np.mean(
                np.abs(z_ * np.exp(r8) - Z["D"]["z_near"][ho]) / Z["D"]["z_near"][ho]
            )
        ),
    )
    out["torch"] = dict(
        version=torch.__version__,
        device=torch.cuda.get_device_name(0),
        max_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
    )
    dump(run / "final.json", out)
    print("final done", run, out["latency"], out["torch"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cv", "final"], required=True)
    ap.add_argument("--select-run", required=True)
    ap.add_argument("--cv-run", default="")
    a = ap.parse_args()
    Z = setup(a.select_run)
    t0 = time.time()
    (stage_cv if a.stage == "cv" else stage_final)(Z, a)
    print("wall_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
