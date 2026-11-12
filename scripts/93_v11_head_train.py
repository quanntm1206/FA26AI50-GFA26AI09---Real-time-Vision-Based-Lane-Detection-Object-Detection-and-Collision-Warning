"""v11 step 2: residual head (FUc+R). TRAIN images only; val labels are never read here.

  /d/adas_work/.venv/Scripts/python.exe scripts/93_v11_head_train.py --stage cv                    # 5-fold dHash-cluster CV grid
  /d/adas_work/.venv/Scripts/python.exe scripts/93_v11_head_train.py --stage final --cv-run <dir>  # chosen config, 3 seeds, ONNX fp32/int8, latency
Output: outputs/<utc>_v11_head_cv/ and outputs/<utc>_v11_head_final/ (json + checkpoints + onnx).
VRAM stays <= ~2 GB (batch 128, bf16 autocast, crops kept in host RAM)."""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of
from dtt.kitti_io import read_calib
from dtt.v11 import baselines as B
from dtt.v11 import head as HD
from dtt.v6 import match_dets

A1 = PROJECT_DIR / "protocols" / "protocol_v11_A1.json"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
N_VARIANTS = 4  # per training object: GT box, 2 jittered GT boxes, matched YOLO box (else a third jitter)
JITTER_SIGMA = 0.06
BATCH, EPOCHS, WD = 128, 8, 1e-4  # B5 named constants
SEEDS = [17, 29, 41]
GRID = dict(lr=[3e-4, 1e-3], crop=[96, 128])
CV_K, CV_SEED = 5, 17
CAL_N = 256  # static-int8 calibration crops (train)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


M = _load("script_91", PROJECT_DIR / "scripts" / "91_v11_baselines.py")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ shared setup (also used by 94)
def add_fx(df: pd.DataFrame, obj_dir: Path) -> pd.DataFrame:
    fx = {
        f: read_calib(obj_dir / "calib" / f"{f}.txt")["fx"] for f in df.frame.unique()
    }
    return df.assign(fx=df.frame.map(fx))


def setup(need_fit=True):
    a1 = json.loads(A1.read_text(encoding="utf-8"))
    old = json.loads(M.PROTOCOL.read_text(encoding="utf-8"))
    cfg = load_config()
    ids = {
        s: (PROJECT_DIR / old["data"]["split_dir"] / f"{s}.txt").read_text().split()
        for s in ("train", "val")
    }
    for s in ids:
        assert (
            M.sha256(PROJECT_DIR / old["data"]["split_dir"] / f"{s}.txt")
            == old["data"]["split_sha256"][s]
        )
    df = M.load_objects(
        dict(
            data=dict(
                gt_run=a1["data"]["gt_run_A1"],
                objects_csv_sha256=a1["data"]["objects_csv_sha256_A1"],
            )
        ),
        cfg,
    )
    obj_dir = path_of(cfg, "kitti_object_v11")
    df = add_fx(df, obj_dir)
    cl = M.image_clusters(old, ids, old["bootstrap"]["hamming_max"])
    ft = df[["frame", "fy", "cy", "cx", "img_w", "img_h"]].drop_duplicates("frame")
    det = M.detection_table(cfg, ft)
    tr = df[df.split == "train"].reset_index(drop=True)
    det_tr = det[det.frame.isin(set(ids["train"]))].reset_index(drop=True)
    fit = M.fit_all(old, cfg, tr, det_tr, cl["train"]) if need_fit else None
    return dict(
        a1=a1,
        old=old,
        cfg=cfg,
        ids=ids,
        df=df,
        cl=cl,
        det=det,
        tr=tr,
        det_tr=det_tr,
        fit=fit,
        obj_dir=obj_dir,
    )


def zfuc(fit, cfg, box: pd.DataFrame, fy, cy, img_h):
    """Z_FUc of arbitrary boxes (x1..y2, cls) with the TRAIN-fit near-face FUc (the primary FUc of step 1)."""
    b = box.assign(fy=np.asarray(fy), cy=np.asarray(cy), img_h=np.asarray(img_h))
    return B.apply_fuc(
        b, fit["near"]["H"], fit["near"]["offsets"], fit["near"]["cue_params"], cfg
    )


def head_pop(df: pd.DataFrame) -> pd.DataFrame:
    """Rows the head is trained / scored on: df_exact>0, the 6 prior classes (no truncation / occlusion / size filter)."""
    return df[(df.df_exact > 0) & df.type.isin(HD.CLASSES)].reset_index(drop=True)


def read_rgb(obj_dir: Path, frame: str):
    return cv2.cvtColor(
        cv2.imread(str(obj_dir / "image_2" / f"{frame}.png")), cv2.COLOR_BGR2RGB
    )


def box_variants(pop: pd.DataFrame, det: pd.DataFrame, cfg, seed: int):
    """(N,V,4) boxes and (N,V) class names for the training variants + a bool 'variant 3 is a YOLO box'."""
    rng = np.random.RandomState(seed)
    gt = pop[["x1", "y1", "x2", "y2"]].to_numpy(float)
    W, Hh = pop.img_w.to_numpy(float), pop.img_h.to_numpy(float)
    boxes = np.zeros((len(pop), N_VARIANTS, 4))
    cls = np.tile(pop.type.to_numpy()[:, None], (1, N_VARIANTS)).astype(object)
    boxes[:, 0] = gt
    for v in (1, 2, 3):
        boxes[:, v] = HD.jitter_boxes(gt, W, Hh, rng, JITTER_SIGMA)
    mt = match_dets(pop, det[det.frame.isin(set(pop.frame))], cfg["yolo"]["match_iou"])
    mk = mt.matched.to_numpy()
    boxes[mk, 3] = np.column_stack(
        [mt.yx1[mk], mt.yy1[mk], mt.yx2[mk], mt.yy2[mk]]
    ).astype(float)
    cls[mk, 3] = mt.ycls[mk].to_numpy()
    return boxes, cls, mk


def build_train_arrays(S, pop, det, fit, cfg, seed=17):
    """crops (N,V,128,128,3) uint8, geom (N,V,G) float32, target (N,V) float32, z_fuc (N,V), gt (N,)."""
    boxes, cls, ymask = box_variants(pop, det, cfg, seed)
    N = len(pop)
    z = np.zeros((N, N_VARIANTS))
    geom = np.zeros((N, N_VARIANTS, HD.GEOM_DIM), np.float32)
    for v in range(N_VARIANTS):
        bx = pd.DataFrame(
            dict(
                x1=boxes[:, v, 0],
                y1=boxes[:, v, 1],
                x2=boxes[:, v, 2],
                y2=boxes[:, v, 3],
                cls=cls[:, v],
            )
        )
        z[:, v] = zfuc(fit, cfg, bx, pop.fy, pop.cy, pop.img_h)
        geom[:, v] = HD.geom_vector(
            bx.x1,
            bx.y1,
            bx.x2,
            bx.y2,
            bx.cls,
            pop.fx,
            pop.fy,
            pop.cx,
            pop.cy,
            pop.img_w,
            pop.img_h,
            z[:, v],
        )
    gt = pop.df_exact.to_numpy(float)
    target = np.stack(
        [HD.build_target(gt, z[:, v]) for v in range(N_VARIANTS)], 1
    ).astype(np.float32)
    cache = (
        PROJECT_DIR
        / "outputs"
        / "_cache_v11_head"
        / f"train_crops_{N}_{seed}_{hashlib.sha256(boxes.tobytes()).hexdigest()[:12]}.npy"
    )
    if cache.exists():
        crops = np.load(cache)
    else:
        crops = np.zeros((N, N_VARIANTS, HD.CROP_STORE, HD.CROP_STORE, 3), np.uint8)
        for f, g in pop.groupby("frame").indices.items():
            img = read_rgb(S["obj_dir"], f)
            for i in g:
                for v in range(N_VARIANTS):
                    crops[i, v] = HD.crop_box(img, boxes[i, v])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, crops)
    return dict(
        crops=torch.from_numpy(crops), geom=geom, target=target, z=z, gt=gt, ymask=ymask
    )


def build_eval_arrays(S, rows: pd.DataFrame, box: pd.DataFrame, fit, cfg):
    """crops (n,128,128,3) uint8, geom (n,G), z_fuc (n,) for rows with the given boxes (x1..y2, cls). Used for GT and YOLO boxes."""
    z = zfuc(fit, cfg, box, rows.fy, rows.cy, rows.img_h)
    geom = HD.geom_vector(
        box.x1,
        box.y1,
        box.x2,
        box.y2,
        box.cls,
        rows.fx,
        rows.fy,
        rows.cx,
        rows.cy,
        rows.img_w,
        rows.img_h,
        z,
    )
    crops = np.zeros((len(rows), HD.CROP_STORE, HD.CROP_STORE, 3), np.uint8)
    frames = rows.frame.to_numpy()
    for f in np.unique(frames):
        img = read_rgb(S["obj_dir"], f)
        for i in np.nonzero(frames == f)[0]:
            crops[i] = HD.crop_box(
                img, box[["x1", "y1", "x2", "y2"]].to_numpy(float)[i]
            )
    return dict(crops=crops, geom=geom, z=z)


# ------------------------------------------------------------------ torch side
def prep(batch_u8, size, train, dev):
    """(B,128,128,3) uint8 tensor -> normalised (B,3,size,size) on dev; train adds flip + brightness/contrast jitter."""
    x = batch_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if size != x.shape[-1]:
        x = F.interpolate(
            x, size=(size, size), mode="bilinear", antialias=True, align_corners=False
        )
    if train:
        B_ = x.shape[0]
        flip = torch.rand(B_, device=dev) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        c = 1 + 0.3 * (torch.rand(B_, 1, 1, 1, device=dev) - 0.5) * 2
        b = 0.15 * (torch.rand(B_, 1, 1, 1, device=dev) - 0.5) * 2
        x = ((x - 0.5) * c + 0.5 + b).clamp(0, 1)
    return (x - MEAN.to(dev)) / STD.to(dev)


def train_head(D, idx, cfg_h, seed, dev, log=None):
    """Train on objects `idx` of the train arrays D (random variant per object per step). cfg_h: use_image, lr, crop. Returns model."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    g_all = D["geom"][idx].reshape(-1, HD.GEOM_DIM)
    mu, sd = g_all.mean(0), g_all.std(0) + 1e-6
    model = HD.make_model(cfg_h["use_image"], mu, sd).to(dev)
    steps = EPOCHS * int(np.ceil(len(idx) / BATCH))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg_h["lr"], weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg_h["lr"], total_steps=steps, pct_start=0.15
    )
    geom_t, tgt_t = torch.from_numpy(D["geom"]), torch.from_numpy(D["target"])
    t0 = time.time()
    model.train()
    for ep in range(EPOCHS):
        perm = rng.permutation(idx)
        tot = 0.0
        for s in range(0, len(perm), BATCH):
            ii = torch.from_numpy(perm[s : s + BATCH])
            vv = torch.from_numpy(rng.randint(0, N_VARIANTS, len(ii)))
            g, t = geom_t[ii, vv].to(dev), tgt_t[ii, vv].to(dev)
            img = (
                prep(D["crops"][ii, vv], cfg_h["crop"], True, dev)
                if cfg_h["use_image"]
                else torch.zeros(1, device=dev)
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(img, g)
            loss = HD.nll(out[:, 0].float(), out[:, 1].float(), t)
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
def predict_head(model, crops_u8, geom, size, dev, bs=256):
    """(n,2) numpy [r_hat, log_sigma]; crops_u8: (n,128,128,3) uint8 (ignored for a geometry-only model)."""
    model.eval()
    out = []
    g = torch.from_numpy(np.asarray(geom, np.float32))
    for s in range(0, len(g), bs):
        img = (
            prep(torch.from_numpy(crops_u8[s : s + bs]), size, False, dev)
            if model.use_image
            else torch.zeros(1, device=dev)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(img, g[s : s + bs].to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def abs_rel(p, g):
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(g)) / np.asarray(g)))


# ------------------------------------------------------------------ stages
def stage_cv(S, a):
    dev = "cuda"
    pop = head_pop(S["df"][S["df"].split == "train"].reset_index(drop=True))
    D = build_train_arrays(S, pop, S["det_tr"], S["fit"], S["cfg"])
    clusters = pop.frame.map(S["cl"]["train"]).to_numpy()
    fold = HD.cluster_folds(clusters, CV_K, CV_SEED)
    run = out_dir(S["cfg"], "v11_head_cv")
    configs = [
        dict(use_image=True, lr=lr, crop=c) for lr in GRID["lr"] for c in GRID["crop"]
    ] + [dict(use_image=False, lr=lr, crop=0) for lr in GRID["lr"]]
    z0, gt = D["z"][:, 0], D["gt"]
    res = dict(
        n_objects=len(pop),
        n_yolo_variant=int(D["ymask"].sum()),
        fold_sizes=np.bincount(fold).tolist(),
        epochs=EPOCHS,
        batch=BATCH,
        fuc_abs_rel_by_fold=[
            abs_rel(z0[fold == k], gt[fold == k]) for k in range(CV_K)
        ],
        configs=[],
    )
    gpu_s = 0.0
    for ch in configs:
        name = f"{'img' if ch['use_image'] else 'geom'}_lr{ch['lr']:g}_crop{ch['crop']}"
        folds = []
        for k in range(CV_K):
            tri, hoi = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
            log = []
            m = train_head(D, tri, ch, CV_SEED, dev, log)
            gpu_s += m.gpu_s
            o = predict_head(
                m, D["crops"][hoi, 0].numpy(), D["geom"][hoi, 0], ch["crop"], dev
            )
            zr = HD.apply_residual(z0[hoi], o[:, 0])
            folds.append(
                dict(
                    fold=k,
                    n=int(len(hoi)),
                    fuc=abs_rel(z0[hoi], gt[hoi]),
                    fuc_r=abs_rel(zr, gt[hoi]),
                    train_nll_last=log[-1],
                    gpu_s=round(m.gpu_s, 1),
                )
            )
            if k == 0:
                torch.save(
                    dict(
                        state=m.state_dict(),
                        cfg=ch,
                        g_mean=m.g_mean.cpu(),
                        g_std=m.g_std.cpu(),
                    ),
                    run / f"fold0_{name}.pt",
                )
            print(name, folds[-1], flush=True)
            del m
            torch.cuda.empty_cache()
        res["configs"].append(
            dict(
                name=name,
                cfg=ch,
                folds=folds,
                mean_cv_abs_rel=float(np.mean([f["fuc_r"] for f in folds])),
                mean_fuc_abs_rel=float(np.mean([f["fuc"] for f in folds])),
            )
        )
    best_img = min(
        [c for c in res["configs"] if c["cfg"]["use_image"]],
        key=lambda c: c["mean_cv_abs_rel"],
    )
    best_geom = min(
        [c for c in res["configs"] if not c["cfg"]["use_image"]],
        key=lambda c: c["mean_cv_abs_rel"],
    )
    best = min(res["configs"], key=lambda c: c["mean_cv_abs_rel"])
    res.update(
        selected=best["name"],
        selected_with_image=best_img["name"],
        selected_geom_only=best_geom["name"],
        gpu_seconds=round(gpu_s, 1),
        selection_rule="min over configs of the mean over the 5 folds of AbsRel(FUc+R) (df_exact, GT boxes, 6 prior classes, no truncation filter)",
    )
    (run / "cv.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("CV done", run, "selected", best["name"], "gpu_s", res["gpu_seconds"])


def export_onnx(model, size, path):
    model.eval().cpu()
    img = torch.zeros(1, 3, size, size)
    geom = torch.zeros(1, HD.GEOM_DIM)
    torch.onnx.export(
        model,
        (img, geom),
        str(path),
        input_names=["img", "geom"],
        output_names=["out"],
        opset_version=17,
        dynamic_axes={"img": {0: "b"}, "geom": {0: "b"}, "out": {0: "b"}},
        dynamo=False,
    )


class CalReader:
    def __init__(self, imgs, geoms):
        self.it = iter([{"img": i[None], "geom": g[None]} for i, g in zip(imgs, geoms)])

    def get_next(self):
        return next(self.it, None)


def quantize_int8(fp32, int8, cal_img, cal_geom):
    """Static QDQ int8 of the backbone (per-channel S8 weights, U8 MinMax activations, calibration on train crops). The geometry embedding
    and the MLP (every node not under /backbone) stay fp32: with them quantized too the dev int8-fp32 gap was 0.0039 (> G3 0.003), with
    them in fp32 it was 0.0020 (settings compared on the dev fold only, before val)."""
    import onnx
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    keep_fp32 = [
        n.name
        for n in onnx.load(str(fp32)).graph.node
        if not n.name.startswith("/backbone")
    ]
    quantize_static(
        nodes_to_exclude=keep_fp32,
        model_input=str(fp32),
        model_output=str(int8),
        calibration_data_reader=CalReader(cal_img, cal_geom),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
    )


def ort_session(path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_predict(sess, imgs, geoms, bs=64):
    out = []
    for s in range(0, len(geoms), bs):
        out.append(
            sess.run(
                None,
                {
                    "img": imgs[s : s + bs].astype(np.float32),
                    "geom": geoms[s : s + bs].astype(np.float32),
                },
            )[0]
        )
    return np.concatenate(out)


def latency(sess, size, n_warm=50, n_run=300):
    rng = np.random.RandomState(0)
    feed = {
        "img": rng.rand(1, 3, size, size).astype(np.float32),
        "geom": rng.rand(1, HD.GEOM_DIM).astype(np.float32),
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


def prep_np(crops_u8, size, dev="cpu"):
    return prep(torch.from_numpy(crops_u8), size, False, dev).numpy()


def stage_final(S, a):
    dev = "cuda"
    cv = json.loads((Path(a.cv_run) / "cv.json").read_text())
    sel = next(c for c in cv["configs"] if c["name"] == cv["selected"])["cfg"]
    sel_geom = next(c for c in cv["configs"] if c["name"] == cv["selected_geom_only"])[
        "cfg"
    ]
    pop = head_pop(S["df"][S["df"].split == "train"].reset_index(drop=True))
    D = build_train_arrays(S, pop, S["det_tr"], S["fit"], S["cfg"])
    run = out_dir(S["cfg"], "v11_head_final")
    allidx = np.arange(len(pop))
    out = dict(
        selected=sel,
        selected_geom_only=sel_geom,
        cv_run=str(a.cv_run),
        seeds=SEEDS,
        ckpt={},
        train_nll={},
        gpu_s={},
    )
    gpu = 0.0
    models = {}
    prev = (
        json.loads((Path(a.reuse_final) / "final.json").read_text())
        if a.reuse_final
        else None
    )
    for kind, ch in (("main", sel), ("geom", sel_geom)):
        for seed in SEEDS:
            if prev:  # re-export only: load the checkpoints of an earlier final run, no retraining
                ck = prev["ckpt"][f"{kind}_s{seed}"]
                c = torch.load(PROJECT_DIR / ck["path"], map_location="cpu")
                m = HD.make_model(
                    ch["use_image"],
                    c["g_mean"].numpy(),
                    c["g_std"].numpy(),
                    pretrained=False,
                )
                m.load_state_dict(c["state"])
                m.to(dev)
                assert sha256(PROJECT_DIR / ck["path"]) == ck["sha256"]
                out["ckpt"][f"{kind}_s{seed}"] = dict(ck)
                out["train_nll"][f"{kind}_s{seed}"] = prev["train_nll"][
                    f"{kind}_s{seed}"
                ]
                out["gpu_s"][f"{kind}_s{seed}"] = prev["gpu_s"][f"{kind}_s{seed}"]
                models[(kind, seed)] = m
                continue
            log = []
            m = train_head(D, allidx, ch, seed, dev, log)
            gpu += m.gpu_s
            p = run / f"head_{kind}_s{seed}.pt"
            torch.save(
                dict(
                    state=m.state_dict(),
                    cfg=ch,
                    g_mean=m.g_mean.cpu(),
                    g_std=m.g_std.cpu(),
                    seed=seed,
                ),
                p,
            )
            out["ckpt"][f"{kind}_s{seed}"] = dict(
                path=str(p.relative_to(PROJECT_DIR))
                if p.is_relative_to(PROJECT_DIR)
                else str(p),
                sha256=sha256(p),
            )
            out["train_nll"][f"{kind}_s{seed}"] = log
            out["gpu_s"][f"{kind}_s{seed}"] = round(m.gpu_s, 1)
            models[(kind, seed)] = m
            print(kind, seed, "nll", log[-1], "gpu_s", round(m.gpu_s, 1), flush=True)
    out["gpu_seconds_final"] = round(gpu, 1)
    out["reused_checkpoints_from"] = a.reuse_final or None

    # ---- ONNX of the deployable single network (main config): (a) final seed-17 model, (b) CV fold-0 model for the dev int8 check
    size = sel["crop"]
    rng = np.random.RandomState(1)
    cal = rng.choice(len(pop), CAL_N, replace=False)
    cal_img = prep_np(D["crops"][cal, 0].numpy(), size)
    cal_geom = D["geom"][cal, 0]
    onnx = {}
    for tag in ("final_s17", "fold0"):
        if tag == "final_s17":
            m = models[("main", 17)]
        else:
            ck = torch.load(
                Path(a.cv_run) / f"fold0_{cv['selected']}.pt", map_location="cpu"
            )
            m = HD.make_model(
                True, ck["g_mean"].numpy(), ck["g_std"].numpy(), pretrained=False
            )
            m.load_state_dict(ck["state"])
        fp, i8 = run / f"head_{tag}_fp32.onnx", run / f"head_{tag}_int8.onnx"
        export_onnx(m, size, fp)
        quantize_int8(fp, i8, cal_img, cal_geom)
        onnx[tag] = dict(
            fp32=str(fp),
            int8=str(i8),
            fp32_sha256=sha256(fp),
            int8_sha256=sha256(i8),
            fp32_mb=round(fp.stat().st_size / 1e6, 2),
            int8_mb=round(i8.stat().st_size / 1e6, 2),
        )
        m.to(dev)
    out["onnx"] = onnx

    # ---- G3 dev: CV fold 0 holdout, fold-0 model, GT boxes, df_exact: torch vs ONNX fp32 vs ONNX int8 AbsRel of FUc+R
    clusters = pop.frame.map(S["cl"]["train"]).to_numpy()
    fold = HD.cluster_folds(clusters, CV_K, CV_SEED)
    ho = np.nonzero(fold == 0)[0]
    ho_img = prep_np(D["crops"][ho, 0].numpy(), size)
    ho_geom, z0, gt = D["geom"][ho, 0], D["z"][ho, 0], D["gt"][ho]
    dev_res = dict(n=int(len(ho)), fuc=abs_rel(z0, gt))
    ck = torch.load(Path(a.cv_run) / f"fold0_{cv['selected']}.pt", map_location="cpu")
    mt = HD.make_model(
        True, ck["g_mean"].numpy(), ck["g_std"].numpy(), pretrained=False
    )
    mt.load_state_dict(ck["state"])
    mt.to(dev)
    dev_res["torch_fp32"] = abs_rel(
        HD.apply_residual(
            z0, predict_head(mt, D["crops"][ho, 0].numpy(), ho_geom, size, dev)[:, 0]
        ),
        gt,
    )
    for prec in ("fp32", "int8"):
        o = ort_predict(ort_session(onnx["fold0"][prec]), ho_img, ho_geom)
        dev_res[f"onnx_{prec}"] = abs_rel(HD.apply_residual(z0, o[:, 0]), gt)
    dev_res["int8_minus_fp32"] = dev_res["onnx_int8"] - dev_res["onnx_fp32"]
    out["dev_fold0"] = dev_res
    print("dev", dev_res, flush=True)

    # ---- G4: 1-thread CPU latency per crop (final_s17 exports)
    out["latency"] = {
        prec: latency(ort_session(onnx["final_s17"][prec]), size)
        for prec in ("fp32", "int8")
    }
    for prec in ("fp32", "int8"):
        out["latency"][prec]["ensemble3_mean_ms_est"] = (
            3 * out["latency"][prec]["mean_ms"]
        )
    out["torch"] = dict(version=torch.__version__, device=torch.cuda.get_device_name(0))
    (run / "final.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("final done", run, out["latency"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cv", "final"], required=True)
    ap.add_argument("--cv-run", default="")
    ap.add_argument(
        "--reuse-final",
        default="",
        help="re-export ONNX/int8 from the checkpoints of this earlier final run (no retraining)",
    )
    a = ap.parse_args()
    S = setup()
    assert (S["tr"].split == "train").all()
    t0 = time.time()
    (stage_cv if a.stage == "cv" else stage_final)(S, a)
    print("wall_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
