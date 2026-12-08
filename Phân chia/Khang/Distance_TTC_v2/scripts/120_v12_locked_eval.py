"""v12 part C: the ONE locked run. Scores the whole improvement ladder on the nuScenes val external test (primary + paper conditions),
KITTI Object val (descriptive) and KITTI Tracking B1-eval (descriptive), then applies the acceptance rule of protocols/protocol_v12.json.

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/120_v12_locked_eval.py --mode locked            # refuses unless protocol_v12.json + TEST_OPENED_v12_nuscenes.json are committed, tree clean, hashes equal
  $PY scripts/120_v12_locked_eval.py --mode debug [--scenes 3] # nuScenes TRAIN scenes, KITTI Object TRAIN (in-sample), Tracking DEV: code-path check, never val

Output: outputs/<utc>_v12_locked[_DEBUG]/{results.json, results.md}. Nothing is tuned here: every parameter comes from the protocol / the part-B runs."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root
from dtt.v11 import baselines as B
from dtt.v11 import head as HD
from dtt.v6 import match_dets
from dtt.v12 import evalkit as EK
from dtt.v12 import horizon as HZ
from dtt.v12 import klt_scale as KS
from dtt.v12 import l2 as L2
from dtt.v12 import ladder as LD
from dtt.v12 import models_io as MIO

PROTO = PROJECT_DIR / "protocols" / "protocol_v12.json"
LOCK = PROJECT_DIR / "TEST_OPENED_v12_nuscenes.json"
CACHE = PROJECT_DIR / "outputs" / "_cache_v12"
N_BOOT, SEED = 2000, 17
Z_MIN = (
    0.5  # B5: population filter z_near > Z_MIN m (same as the part-B KITTI population)
)
PRIMARY = ("Car", "Pedestrian", "Cyclist")
NUSC_TO_PRIOR = {
    "Car": "Car",
    "Pedestrian": "Pedestrian",
    "Cyclist": "Cyclist",
    "Truck": "Truck",
    "Bus": "Truck",
}
MIN_DET_CONF = 0.25  # pipeline detector conf (ADAS_Pipeline_v1 config detector.conf); the nuScenes cache stores conf >= 0.1
KEEP_DET = set(MIO.D1_TO_PRIOR)  # collision classes of the pipeline (keep_classes)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


S95 = _load("script_95", "95_v11_ttc_depth.py")
S114 = _load("script_114", "114_v12_track_select.py")
M91, T93, E94, M80, v8 = S95.M91, S95.T93, S95.E94, S95.M80, S95.v8


def jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def dump(p, o):
    Path(p).write_text(
        json.dumps(o, indent=1, default=jd, allow_nan=True), encoding="utf-8"
    )


def tick(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------ preflight
def preflight(proto):
    why = None if LOCK.exists() else "TEST_OPENED_v12_nuscenes.json missing"
    dirty = [
        l
        for l in M91.git("status", "--porcelain").splitlines()
        if l.strip() and not l.startswith("?? .claude/")
    ]
    if not why and dirty:
        why = "working tree not clean: " + "; ".join(dirty)
    if not why and not M91.git("log", "-1", "--format=%H", "--", LOCK.name).strip():
        why = "lock file not committed"
    commit = M91.git(
        "log", "-1", "--format=%H", "--", "protocols/protocol_v12.json"
    ).strip()
    if not why and not commit:
        why = "protocol_v12.json not committed"
    if not why:
        lk = json.loads(LOCK.read_text())
        # the lock names the commit that locked the protocol; later commits may only touch `amendments`, `code_sha256`, `status`
        # (amendment mechanism: configs, rule, data and model definitions are compared with the locked version)
        locked = json.loads(M91.git("show", f"{lk['protocol_commit']}:protocols/protocol_v12.json"))
        core = lambda p: {k: v for k, v in p.items() if k not in ("amendments", "code_sha256", "status")}  # noqa: E731
        if core(locked) != core(proto):
            why = "protocol core (configs / rule / data / models) differs from the locked version"
    if not why:
        for rel, h in proto["code_sha256"].items():
            if M91.sha256(PROJECT_DIR / rel) != h:
                why = f"{rel} changed since the protocol was locked"
    if not why:
        for k, f in proto["files_sha256"].items():
            if M91.sha256(PROJECT_DIR / f["path"]) != f["sha256"]:
                why = f"file {k} sha256 differs from the protocol"
    if why:
        sys.exit("REFUSED: " + why)
    return commit


# ------------------------------------------------------------------ models
def load_l2(proto, dev):
    ms = []
    for s, v in sorted(proto["models"]["l2"]["checkpoints"].items()):
        import torch

        ck = torch.load(v["path"], map_location="cpu")
        m = L2.make_model(
            len(ck["g_mean"]),
            ck["g_mean"].numpy(),
            ck["g_std"].numpy(),
            pretrained=False,
        )
        m.load_state_dict(ck["state"])
        ms.append(m.to(dev).eval())
    return ms


def l2_predict(b, crops, P, models, dev, onnx_sess=None):
    """Z of L2 (mean of the seeds' r_hat) and, when onnx_sess is given, of the seed-17 int8 ONNX (deploy form)."""
    import torch

    a = {k: b[k].to_numpy(float) for k in L2.KEYS}
    a["cls"] = b.cls.to_numpy()
    g, z = L2.geom_v12(a, P, "D4")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    img = (
        (torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255.0) - mean
    ) / std  # crop 128 = stored size, no resize
    rs = []
    with torch.no_grad():
        for m in models:
            out = []
            for s0 in range(0, len(g), 256):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m(
                        img[s0 : s0 + 256].to(dev),
                        torch.from_numpy(g[s0 : s0 + 256]).to(dev),
                    )
                out.append(o.float().cpu().numpy()[:, 0])
            rs.append(np.concatenate(out))
    res = dict(L2=HD.apply_residual(z, np.mean(rs, 0)))
    if onnx_sess is not None:
        res["L2-int8"] = HD.apply_residual(
            z, T93.ort_predict(onnx_sess, img.numpy(), g)[:, 0]
        )
    return res


def l1_predict(b, crops, fitd, cfg, models, dev):
    """v11 FUc and FUc+R (3-seed ensemble, locked v11 checkpoints) of the boxes b."""
    z = T93.zfuc(fitd, cfg, b[["x1", "y1", "x2", "y2", "cls"]], b.fy, b.cy, b.img_h)
    geom = HD.geom_vector(
        b.x1, b.y1, b.x2, b.y2, b.cls, b.fx, b.fy, b.cx, b.cy, b.img_w, b.img_h, z
    )
    r, _, _ = E94.ens_predict(models["main"], crops, geom, dev)
    return z, HD.apply_residual(z, r)


def make_crops(b, key_col, load_rgb):
    box = b[["x1", "y1", "x2", "y2"]].to_numpy(float)
    crops = np.zeros((len(b), HD.CROP_STORE, HD.CROP_STORE, 3), np.uint8)
    for k, idx in b.reset_index(drop=True).groupby(key_col, sort=False).indices.items():
        img = load_rgb(k)
        for i in idx:
            crops[i] = HD.crop_box(img, box[i])
    return crops


# ------------------------------------------------------------------ scoring of depth predictions
def score_condition(preds, gt, clusters, comps, mask=None):
    """preds {rung: array}, gt array, clusters array; comps [(new, base)]. Metrics + CI per rung, paired deltas per comparison."""
    res = dict(rungs={}, paired={})
    gt = np.asarray(gt, float)
    mk = np.ones(len(gt), bool) if mask is None else mask
    for r, p in preds.items():
        m = mk & np.isfinite(p) & (p > 0) & np.isfinite(gt) & (gt > 0)
        if m.sum() < 5:
            continue
        res["rungs"][r] = dict(
            n=int(m.sum()),
            metrics=B.point_metrics(p[m], gt[m]),
            ci=B.cluster_ci(p[m], gt[m], clusters[m], N_BOOT, SEED),
            n_clusters=int(len(np.unique(clusters[m]))),
        )
    for new, base in comps:
        if new not in preds or base not in preds:
            continue
        x, y = preds[new], preds[base]
        m = (
            mk
            & np.isfinite(x)
            & np.isfinite(y)
            & (x > 0)
            & (y > 0)
            & np.isfinite(gt)
            & (gt > 0)
        )
        if m.sum() < 5:
            continue
        res["paired"][f"{new}-{base}"] = dict(
            n=int(m.sum()),
            n_clusters=int(len(np.unique(clusters[m]))),
            **B.paired_ci(
                x[m],
                y[m],
                gt[m],
                clusters[m],
                N_BOOT,
                SEED,
                metrics=("abs_rel", "rmse"),
            ),
        )
    return res


def depth_comps(proto):
    return [(c["new"], c["base"]) for c in proto["comparisons"] if c["kind"] == "depth"]


# ------------------------------------------------------------------ nuScenes data
class Nusc:
    """Loaded tables of one split: objects (GT), tracks (GT TTC), images, cached detections / lanes."""

    def __init__(self, proto, split, scenes_limit=0):
        npr = proto["data"]["nuscenes"]
        self.root = Path(
            os.environ.get(
                "NUSC_ROOT",
                json.loads((PROJECT_DIR / npr["gt_run"] / "summary.json").read_text())["root"],
            )
        )
        gt, ca = PROJECT_DIR / npr["gt_run"], PROJECT_DIR / npr["cache_run"]
        self.split = split
        img = pd.read_csv(ca / "images.csv")
        img = img[img.split == split]
        sc = sorted(img.scene.unique())
        if scenes_limit:  # debug only: round-robin over the camera rigs so that every rig is exercised
            ob = pd.read_csv(gt / "objects.csv", usecols=["scene", "fx"]).drop_duplicates()
            rig = dict(zip(ob.scene, ob.fx))
            byrig = {}
            for s_ in sc:
                byrig.setdefault(rig.get(s_), []).append(s_)
            pick = []
            while len(pick) < scenes_limit and any(byrig.values()):
                for k in byrig:
                    if byrig[k] and len(pick) < scenes_limit:
                        pick.append(byrig[k].pop(0))
            sc = sorted(pick)
        self.scenes = sc
        self.img = (
            img[img.scene.isin(sc)]
            .sort_values(["scene", "timestamp"])
            .reset_index(drop=True)
        )
        self.file_of = dict(zip(self.img.sd_token, self.img.file))
        sd_of = dict(zip(self.img.file, self.img.sd_token))
        o = pd.read_csv(gt / "objects.csv")
        o = o[(o.split == split) & o.scene.isin(sc)].copy()
        o["frame"] = o.image.map(sd_of)
        assert o.frame.notna().all(), "object image without cached detection image"
        t = pd.read_csv(gt / "tracks.csv")[["ann_token", "ttc_gt", "z_near_smooth"]]
        self.obj = o.merge(t, on="ann_token", how="left")
        det = pd.read_csv(ca / "det.csv")
        det = det[
            det.sd_token.isin(set(self.img.sd_token)) & (det.conf >= MIN_DET_CONF)
        ].copy()
        det["name"] = det.cls
        det["cls"] = det.name.map(MIO.D1_TO_PRIOR)
        self.det_all = det.reset_index(
            drop=True
        )  # conf >= 0.25, all 10 BDD classes (the tracker sees all of them as in the pipeline)
        dk = (
            det[det.cls.notna()]
            .rename(columns={"sd_token": "frame"})
            .reset_index(drop=True)
        )
        dk["det_idx"] = dk.groupby("frame").cumcount()
        self.det = dk
        self.lanes = {}
        keep = set(self.img.sd_token)
        for line in open(ca / "lanes.jsonl"):
            r = json.loads(line)
            if r["sd_token"] in keep:
                self.lanes[r["sd_token"]] = [
                    np.asarray(l["pts"], float) for l in r["lanes"]
                ]
        # amendment A1: nuScenes CAM_FRONT has two intrinsics rigs (per scene), not one
        cols = ["fx", "fy", "cx", "cy", "img_w", "img_h"]
        per = o.groupby("scene")[cols].nunique()
        assert (per.to_numpy() == 1).all(), "intrinsics vary inside a scene"
        first = o.groupby("scene")[cols].first()
        self.cam_of = {sc: {k: float(first.loc[sc, k]) for k in cols} for sc in first.index}
        self.scene_of = dict(zip(self.img.sd_token, self.img.scene))
        sizes = o[["img_w", "img_h"]].drop_duplicates()
        assert len(sizes) == 1, "several image sizes in the split"
        self.cam = {k: float(sizes[k].iloc[0]) for k in sizes.columns}  # image size (W, H)

    def rgb(self, sd):
        return cv2.cvtColor(
            cv2.imread(str(self.root / self.file_of[sd])), cv2.COLOR_BGR2RGB
        )

    def with_cam(self, b, frames=None):
        """add fx, fy, cx, cy, img_w, img_h of the rig of each row's scene; frames = sd_token per row (default column 'frame')."""
        fr = b["frame"] if frames is None else frames
        sc = [self.scene_of[f] for f in fr]
        for k in ("fx", "fy", "cx", "cy", "img_w", "img_h"):
            b[k] = np.array([self.cam_of[s_][k] for s_ in sc], float)
        return b


def vp_of_frames(frames, lanes, W, H, d3):
    p = dict(
        HZ.DEFAULT, vp_lo=d3["vp_lo"], vp_hi=d3["vp_hi"], min_quality=d3["min_quality"]
    )
    out = {}
    for f in frames:
        r = HZ.vp_row(lanes.get(f, []), W, H, p)
        out[f] = r["y_vp"] if r["ok"] else np.nan
    return pd.Series(out)


def lprior_from_kitti(S):
    tr = S["df"][S["df"].split == "train"]
    return {
        c: float(tr[tr.type == c].dim_l.median())
        for c in ("Car", "Pedestrian", "Cyclist", "Truck", "Van", "Tram")
    }


# ------------------------------------------------------------------ depth: nuScenes
def nusc_depth(ND, P, proto, ctx):
    cfg, dev = ctx["cfg"], ctx["dev"]
    comps = depth_comps(proto)
    W, H = ND.cam["img_w"], ND.cam["img_h"]
    d3 = P["d3"]
    hz = vp_of_frames(
        ND.img.sd_token, ND.lanes, W, H, d3
    )  # label-free VP per image (keys + sweeps)
    dd = ND.det.copy()
    dd = ND.with_cam(dd)
    dd["horizon_row"] = dd.frame.map(hz).to_numpy()
    n_dets = int(len(dd))
    Pn = LD.self_calibrate(P, dd)
    selfcal = dict(
        n_detections=n_dets,
        n_images=int(len(ND.img)),
        guard=LD.MIN_DETS_PER_CAMERA,
        camera_key=sorted(set(map(str, LD.camera_key(dd.fy, dd.cy))))
        if hasattr(LD, "camera_key")
        else None,
        offsets={m: Pn["modes"][m]["offsets"] for m in Pn["modes"]},
        offsets_train_fit={m: P["modes"][m]["offsets"] for m in P["modes"]},
        frames_with_vp=float(hz.notna().mean()),
    )
    # ---- population
    o = ND.obj[ND.obj.kitti_cls.isin(NUSC_TO_PRIOR)].copy()
    o = o[
        (o.x2 - o.x1 >= 1) & (o.y2 - o.y1 >= 1) & (o.z_near > Z_MIN) & (o.df_exact > 0)
    ].reset_index(drop=True)
    o["type"] = o.kitti_cls.map(NUSC_TO_PRIOR)
    cl = o.scene.to_numpy()
    prim = o.type.isin(PRIMARY).to_numpy()
    pop_info = dict(
        n=int(len(o)),
        n_primary=int(prim.sum()),
        n_scenes=int(o.scene.nunique()),
        by_class=o.kitti_cls.value_counts().to_dict(),
        filter="class in Car/Pedestrian/Cyclist/Truck/Bus, in-image projected box, z_near > 0.5 m, df_exact > 0 (>= 1 LiDAR point in the box); no truncation / visibility / lidar-count filter",
        n_all_projected_val_objects=int(len(ND.obj)),
    )
    mt = match_dets(o, ND.det, cfg["yolo"]["match_iou"])
    mk = mt.matched.to_numpy()
    pop_info["yolo_matched"] = int(mk.sum())
    pop_info["yolo_match_rate_primary"] = float(mk[prim].mean())
    # ---- boxes + predictions
    L = lprior_from_kitti(ctx["S"])
    gtb = ND.with_cam(o[["frame", "x1", "y1", "x2", "y2"]].copy())
    gtb["cls"] = o.type.to_numpy()
    gtb["horizon_row"] = gtb.frame.map(hz).to_numpy()
    yb = ND.with_cam(
        pd.DataFrame(dict(frame=mt.frame, x1=mt.yx1, y1=mt.yy1, x2=mt.yx2, y2=mt.yy2))
    )
    yb["cls"] = mt.ycls.to_numpy()
    yb["horizon_row"] = yb.frame.map(hz).to_numpy()
    fitd = ctx["fitd_nusc"](ND, dd)
    preds = {}
    for tag, b, valid in (("gt", gtb, np.ones(len(gtb), bool)), ("yolo", yb, mk)):
        bv = b[valid].reset_index(drop=True)
        res = {
            r: np.full(len(b), np.nan)
            for r in ("D0", "D1", "D2", "D3", "D4", "FUc", "L1", "L2", "L2-int8")
        }
        if len(bv):
            out = LD.depth_rungs(bv, Pn)
            for r, (z, _) in out.items():
                res[r][valid] = z
            crops = make_crops(bv, "frame", ND.rgb)
            zf, l1 = l1_predict(bv, crops, fitd, cfg, ctx["models_l1"], dev)
            res["FUc"][valid], res["L1"][valid] = zf, l1
            l2 = l2_predict(bv, crops, Pn, ctx["models_l2"], dev, ctx["onnx_l2"])
            for k, v in l2.items():
                res[k][valid] = v
        preds[tag] = res
        tick(f"nuScenes depth predictions {tag}: {len(bv)} boxes")
    clsof = dict(gt=o.type.to_numpy(), yolo=mt.ycls.to_numpy())
    out = {}
    for box in ("yolo", "gt"):
        for gname, g in (
            ("z_near", o.z_near.to_numpy(float)),
            ("df_exact", o.df_exact.to_numpy(float)),
            ("z_center", o.z_center.to_numpy(float)),
        ):
            pr = preds[box]
            if (
                gname == "z_center"
            ):  # paper protocol: GT = camera z of the 3D box centre; prediction = near-face estimate + 1/2 class length prior
                half = 0.5 * np.array([L.get(c, np.nan) for c in clsof[box]], float)
                pr = {r: v + half for r, v in pr.items()}
            for cname, mask in (
                ("primary", prim),
                ("all", np.ones(len(o), bool)),
                ("car", (o.type == "Car").to_numpy()),
                ("ped", (o.type == "Pedestrian").to_numpy()),
            ):
                out[f"{box}|{gname}|{cname}"] = score_condition(pr, g, cl, comps, mask)
    return Pn, selfcal, pop_info, out, dict(o=o, mt=mt, preds=preds, hz=hz, dd=dd, L=L)


# ------------------------------------------------------------------ depth: KITTI Object
def kitti_depth(P, proto, ctx, split):
    S, cfg, dev = ctx["S"], ctx["cfg"], ctx["dev"]
    comps = depth_comps(proto)
    pop = T93.head_pop(S["df"][S["df"].split == split].reset_index(drop=True))
    pop = pop[pop.z_near > Z_MIN].reset_index(drop=True)
    cl = pop.frame.map(S["cl"][split]).to_numpy()
    frames = set(pop.frame)
    det = pd.read_csv(CACHE / "object_det.csv", dtype={"key": str}).rename(
        columns={"key": "frame"}
    )
    det = det[det.frame.isin(frames)].reset_index(drop=True)
    lanes = {}
    for line in open(CACHE / "object_lane.jsonl"):
        r = json.loads(line)
        if r["key"] in frames:
            lanes[r["key"]] = [np.asarray(l, float) for l in r["lanes"]]
    ft = pop.drop_duplicates("frame").set_index("frame")
    hz = pd.Series(
        {
            f: (lambda r: r["y_vp"] if r["ok"] else np.nan)(
                HZ.vp_row(
                    lanes.get(f, []),
                    ft.img_w[f],
                    ft.img_h[f],
                    dict(
                        HZ.DEFAULT,
                        vp_lo=P["d3"]["vp_lo"],
                        vp_hi=P["d3"]["vp_hi"],
                        min_quality=P["d3"]["min_quality"],
                    ),
                )
            )
            for f in ft.index
        }
    )
    mt = match_dets(pop, det, cfg["yolo"]["match_iou"])
    mk = mt.matched.to_numpy()
    cols = ["frame", "fx", "fy", "cx", "cy", "img_w", "img_h"]
    gtb = pop[["frame", "x1", "y1", "x2", "y2"] + cols[1:]].copy()
    gtb["cls"] = pop.type.to_numpy()
    gtb["horizon_row"] = gtb.frame.map(hz).to_numpy()
    yb = mt[["frame", "fx", "fy", "cx", "cy", "img_w", "img_h"]].copy()
    for k in ("x1", "y1", "x2", "y2"):
        yb[k] = mt["y" + k].to_numpy()
    yb["cls"] = mt.ycls.to_numpy()
    yb["horizon_row"] = yb.frame.map(hz).to_numpy()
    fitd = dict(near=ctx["fuc_fit"])
    load = lambda f: T93.read_rgb(S["obj_dir"], f)  # noqa: E731
    preds = {}
    for tag, b, valid in (("gt", gtb, np.ones(len(gtb), bool)), ("yolo", yb, mk)):
        bv = b[valid].reset_index(drop=True)
        res = {
            r: np.full(len(b), np.nan)
            for r in ("D0", "D1", "D2", "D3", "D4", "FUc", "L1", "L2", "L2-int8")
        }
        out = LD.depth_rungs(bv, P)
        for r, (z, _) in out.items():
            res[r][valid] = z
        crops = make_crops(bv, "frame", load)
        zf, l1 = l1_predict(bv, crops, fitd, cfg, ctx["models_l1"], dev)
        res["FUc"][valid], res["L1"][valid] = zf, l1
        for k, v in l2_predict(
            bv, crops, P, ctx["models_l2"], dev, ctx["onnx_l2"]
        ).items():
            res[k][valid] = v
        preds[tag] = res
        tick(f"KITTI Object {split} depth predictions {tag}: {len(bv)} boxes")
    cls_masks = {
        "all6": np.ones(len(pop), bool),
        "car": (pop.type == "Car").to_numpy(),
        "car_ped_cyc": pop.type.isin(PRIMARY).to_numpy(),
    }
    out = {}
    for box in ("yolo", "gt"):
        for gname in ("z_near", "df_exact"):
            for cname, mask in cls_masks.items():
                out[f"{box}|{gname}|{cname}"] = score_condition(
                    preds[box], pop[gname].to_numpy(float), cl, comps, mask
                )
    info = dict(
        split=split,
        n=int(len(pop)),
        n_clusters=int(len(np.unique(cl))),
        yolo_matched=int(mk.sum()),
        by_class=pop.type.value_counts().to_dict(),
    )
    return info, out


# ------------------------------------------------------------------ TTC: nuScenes
def klt_scene(args):
    """worker: KLT scale cue (gap 1) of every track row of ONE scene. rows: list of (fidx, id, box_prev(4), fidx_prev); files: fidx -> path."""
    files, rows = args
    cv2.setNumThreads(1)
    gray, out = {}, {}

    def g(f):
        if f not in gray:
            gray[f] = cv2.cvtColor(cv2.imread(files[f]), cv2.COLOR_BGR2GRAY)
            for old in [k for k in gray if k < f - 3]:
                del gray[old]
        return gray[f]

    for fidx, tid, box, f0 in rows:
        o = KS.klt_scale(g(f0), g(fidx), box)
        out[(fidx, tid)] = (KS.logtau_of(o) if o["ok"] else np.nan, o["sd"])
    return out


def nusc_ttc(ND, Pn, proto, ctx, ox_ck):
    cfg, dev = ctx["cfg"], ctx["dev"]
    tcfg, kfp = cfg["ttc"], cfg["v8"]["kf"]
    ekf_p = S95.ekf_params(cfg)
    prio = json.loads((PROJECT_DIR / "protocols" / "priors_near_v2m.json").read_text())[
        "priors"
    ]
    id2name = {
        i: n
        for i, n in enumerate(
            [
                "pedestrian",
                "rider",
                "car",
                "truck",
                "bus",
                "train",
                "motorcycle",
                "bicycle",
                "traffic light",
                "traffic sign",
            ]
        )
    }
    t0 = ND.img.timestamp.groupby(ND.img.scene).transform("min")
    ND.img["t"] = (ND.img.timestamp - t0) / 1e6
    dtm = ND.img.groupby("scene").t.diff().dropna()
    fps_nom = float(1.0 / dtm.median())
    # ---- tracks (ByteTrack on the cached detections, one fresh tracker per scene)
    trk = []
    da = ND.det_all.groupby("sd_token")
    for sc, gi in ND.img.groupby("scene"):
        frames = []
        for sd in gi.sd_token:
            d = da.get_group(sd) if sd in da.groups else None
            if d is None:
                frames.append((sd, np.zeros((0, 4)), np.zeros(0), np.zeros(0)))
            else:
                frames.append(
                    (
                        sd,
                        d[["x1", "y1", "x2", "y2"]].to_numpy(float),
                        d.conf.to_numpy(float),
                        d.cls_id.to_numpy(float),
                    )
                )
        tt = EK.track_frames(frames)
        tt["scene"] = sc
        trk.append(tt)
    trk = pd.concat(trk, ignore_index=True)
    trk["name"] = trk.cls_id.map(id2name)
    trk["cls"] = trk.name.map(MIO.D1_TO_PRIOR)
    trk = trk[
        trk.cls.notna()
    ].copy()  # drop traffic light / sign / train after tracking (pipeline keep_classes)
    trk = trk.merge(
        ND.img[["sd_token", "t", "file"]].rename(columns={"sd_token": "key"}), on="key"
    )
    trk["tid"] = trk.scene + "_" + trk.id.astype(str)
    trk = trk.sort_values(["tid", "fidx"]).reset_index(drop=True)
    tick(
        f"tracks: {len(trk)} rows, {trk.tid.nunique()} tracks, fps_nominal {fps_nom:.2f}"
    )
    # ---- depth of every track row (D4) for T4 / D5
    b = ND.with_cam(trk[["x1", "y1", "x2", "y2", "cls"]].copy(), trk.key)
    b["horizon_row"] = np.nan
    z4, s4 = LD.depth_rungs(b, Pn, ("D4",))["D4"]
    trk["z4"], trk["s4"] = z4, s4
    trk["logz"] = np.log(z4)
    trk["sig"] = s4
    # ---- KLT cue (gap 1) per track row with a previous row of the same track
    key_prev = {(r.tid, r.fidx): (r.x1, r.y1, r.x2, r.y2) for r in trk.itertuples()}
    jobs = []
    for sc, g in trk.groupby("scene"):
        fi = ND.img[ND.img.scene == sc].reset_index(drop=True)
        files = {i: str(ND.root / f) for i, f in enumerate(fi.file)}
        rows = [
            (int(r.fidx), r.tid, key_prev[(r.tid, r.fidx - 1)], int(r.fidx) - 1)
            for r in g.itertuples()
            if (r.tid, r.fidx - 1) in key_prev
        ]
        jobs.append((files, rows))
    with ProcessPoolExecutor(max_workers=min(10, len(jobs))) as ex:
        res = list(ex.map(klt_scene, jobs))
    klt = {}
    for r in res:
        for (fidx, tid), v in r.items():
            klt[(tid, fidx, 1)] = v
    tick(
        f"KLT cue: {len(klt)} pairs, ok {int(sum(np.isfinite(v[0]) for v in klt.values()))}"
    )
    # ---- OX-M cue (k = 1, 2)
    oxm = ctx["oxm_cue"](ND, trk, ox_ck, dev) if ox_ck is not None else {}
    tick(f"OX-M cue: {len(oxm)} pairs")
    # ---- filters per track
    t3, t4, oxs = proto["rungs"]["T3"], proto["rungs"]["T4"], proto["rungs"]["OXM"]
    specs = {
        "T0": dict(kind="box_ratio"),
        "T1": dict(kind="ls", n=5),
        "T2": dict(kind="ekf", p=ekf_p),
        "T3": dict(
            kind="multi",
            p=ekf_p,
            cue="klt",
            sigma_scale=t3["sigma_scale"],
            sigma_floor=t3["sigma_floor"],
            gaps=t3["gaps"],
        ),
        "T4": dict(
            kind="hybrid",
            p=dict(ekf_p, alpha_dt=1.0 / fps_nom),
            kappa=t4["kappa"],
            floor=t4["floor"],
        ),
    }
    if ox_ck is not None:
        specs["OX-M"] = dict(
            kind="multi",
            p=ekf_p,
            cue="oxm",
            sigma_scale=oxs["sigma_scale"],
            sigma_floor=oxs["sigma_floor"],
            gaps=oxs["gaps"],
        )
    gate = cfg["v10"]["cue"]["gate_nis"]
    r_all = {m: np.full(len(trk), np.nan) for m in specs}
    d5 = np.full(len(trk), np.nan)
    d5p = proto["rungs"]["D5"]
    ti = trk.groupby("tid").indices
    for tid, idx in ti.items():
        g = trk.iloc[idx]
        fy = ND.cam_of[g.scene.iloc[0]]["fy"]
        cu = {
            "klt": {
                (int(f), 1): klt[(tid, int(f), 1)]
                for f in g.fidx
                if (tid, int(f), 1) in klt
            }
        }
        if ox_ck is not None:
            cu["oxm"] = {
                (int(f), k): oxm[(tid, int(f), k)]
                for f in g.fidx
                for k in (1, 2)
                if (tid, int(f), k) in oxm
            }
        out = EK.run_track_methods(
            g, specs, ekf_p, fy, prio, cu, kfp["min_age"], fps_nom, gate
        )
        for m in specs:
            r_all[m][idx] = out[m]
        f5 = LD.TrackDepth(ekf_p, d5p["kappa"], d5p["floor"], alpha_dt=1.0 / fps_nom)
        zs = []
        for r in g.itertuples():
            o = f5.step(
                r.t,
                max(r.x2 - r.x1, 1.0),
                max(r.y2 - r.y1, 1.0),
                fy * prio.get(r.cls, 1.6) / max(r.y2 - r.y1, 1.0),
                r.z4,
                r.s4,
            )
            zs.append(o["z"])
        d5[idx] = zs
    trk["z5"] = d5
    for m in specs:
        trk[f"r_{m}"] = r_all[m]
    tick("filters done")
    # ---- GT association at keyframes
    og = ND.obj[
        ND.obj.kitti_cls.isin(NUSC_TO_PRIOR)
        & (ND.obj.x2 - ND.obj.x1 >= 1)
        & (ND.obj.y2 - ND.obj.y1 >= 1)
    ].reset_index(drop=True)
    og["type"] = og.kitti_cls.map(NUSC_TO_PRIOR)
    td = trk.rename(columns={"key": "frame"}).reset_index(drop=True)
    td["det_idx"] = td.index
    mt = match_dets(
        og,
        td[["frame", "det_idx", "x1", "y1", "x2", "y2", "cls"]],
        cfg["yolo"]["match_iou"],
    )
    mt = mt[mt.matched]
    tr_rows = trk.iloc[mt.det_idx.to_numpy()].reset_index(drop=True)
    tab = pd.concat(
        [
            mt.reset_index(drop=True)[
                [
                    "scene",
                    "instance_token",
                    "type",
                    "z_near",
                    "df_exact",
                    "ttc_gt",
                    "visibility",
                ]
            ],
            tr_rows[["tid", "fidx", "z4", "z5", "t"] + [f"r_{m}" for m in specs]],
        ],
        axis=1,
    )
    tab["cl"] = tab.scene
    tab["primary"] = tab.type.isin(PRIMARY)
    meta = dict(
        fps_nominal=fps_nom,
        n_track_rows=int(len(trk)),
        n_tracks=int(trk.tid.nunique()),
        n_matched_keyframe_rows=int(len(tab)),
        n_with_ttc=int(tab.ttc_gt.notna().sum()),
        tracker="ultralytics BYTETracker, bytetrack.yaml defaults (track_buffer 30), fed with the cached D1 (ONNX) detections conf >= 0.25 (all 10 classes), one tracker per scene over keyframes + sweeps in time order",
        klt_pairs=len(klt),
        oxm_pairs=len(oxm),
    )
    return trk, tab, specs, meta


def oxm_cue(ND, trk, ck, dev):
    """OX-M outputs (logtau, sd) for pairs (t-k, t), k in v10.gaps, of every track; later box = box at t, earlier box = box at t-k."""
    import torch
    from torch.utils.data import DataLoader

    from dtt.ttcnet.data import RealPairs
    from dtt.ttcnet.model import ScaleNet

    cfg = ctx_cfg()
    n = ck["net"]
    model = ScaleNet(ck["backbone"], pretrained=False)
    model.load_state_dict(ck["state"])
    model = model.to(dev).eval()
    box = {(r.tid, r.fidx): r for r in trk.itertuples()}
    rows = []
    for r in trk.itertuples():
        for k in cfg["v10"]["gaps"]:
            e = box.get((r.tid, r.fidx - k))
            if e is None or (r.y2 - r.y1) < cfg["v10"]["net"]["min_box_px"]:
                continue
            rows.append(
                dict(
                    tid=r.tid,
                    fidx=int(r.fidx),
                    k=k,
                    img_e=str(ND.root / e.file),
                    img_l=str(ND.root / r.file),
                    ex1=e.x1,
                    ey1=e.y1,
                    ex2=e.x2,
                    ey2=e.y2,
                    lx1=r.x1,
                    ly1=r.y1,
                    lx2=r.x2,
                    ly2=r.y2,
                    logtau=np.nan,
                )
            )
    df = pd.DataFrame(rows)
    ld = DataLoader(RealPairs(df, n), batch_size=256, shuffle=False, num_workers=6)
    outs = []
    with torch.no_grad():
        for a, b_, _ in ld:
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=str(dev).startswith("cuda")
            ):
                outs.append(model(a.to(dev), b_.to(dev)).float().cpu().numpy())
    o = np.concatenate(outs)
    med, sd = o[:, 0], np.exp(o[:, 1]) * ck["sigma_scale"]
    return {
        (t, f, k): (float(m), float(s))
        for t, f, k, m, s in zip(df.tid, df.fidx, df.k, med, sd)
    }


def ctx_cfg():
    return load_config()


def ttc_table(tab, specs, subset=None):
    """{method: DataFrame(key cols + ttc, r_raw, cl)} of the scored table."""
    t = tab if subset is None else tab[subset]
    t = t[t.ttc_gt.notna()]
    out = {}
    for m in specs:
        out[m] = pd.DataFrame(
            dict(
                tid=t.tid.to_numpy(),
                fidx=t.fidx.to_numpy(),
                ttc=t.ttc_gt.to_numpy(float),
                r_raw=t[f"r_{m}"].to_numpy(float),
                cl=t.cl.to_numpy(),
            )
        )
    return out


def ttc_report(tabs, comps, max_ttc, key):
    res = dict(
        methods={
            m: EK.ttc_summary(t, max_ttc, n_boot=N_BOOT, seed=SEED)
            for m, t in tabs.items()
        },
        paired={},
    )
    for new, base in comps:
        if new in tabs and base in tabs:
            res["paired"][f"{new}-{base}"] = EK.paired_mid(
                tabs[new], tabs[base], key, max_ttc, n_boot=N_BOOT, seed=SEED
            )
    return res


def nusc_d5(tab, proto):
    """D5 vs D4 on the tracked boxes matched to GT objects (z_near > 0.5, df_exact > 0 as the depth population), bootstrap over scenes."""
    t = tab[(tab.z_near > Z_MIN) & (tab.df_exact > 0) & tab.z5.notna() & (tab.z4 > 0)]
    out = {}
    for cname, mk in (
        ("primary", t.primary.to_numpy()),
        ("all", np.ones(len(t), bool)),
    ):
        s = t[mk]
        if len(s) < 5:
            continue
        g = s.z_near.to_numpy(float)
        out[cname] = dict(
            n=int(len(s)),
            D4=B.point_metrics(s.z4.to_numpy(), g),
            D5=B.point_metrics(s.z5.to_numpy(), g),
            **{
                "D5-D4": B.paired_ci(
                    s.z5.to_numpy(),
                    s.z4.to_numpy(),
                    g,
                    s.cl.to_numpy(),
                    N_BOOT,
                    SEED,
                    metrics=("abs_rel", "rmse"),
                )
            },
            n_clusters=int(s.cl.nunique()),
        )
    return out


# ------------------------------------------------------------------ KITTI Tracking (B1-eval)
def kitti_b1(seqs, P, proto, ctx):
    cfg = ctx["cfg"]
    tcfg, kf = cfg["ttc"], cfg["v8"]["kf"]
    ekf_p = S95.ekf_params(cfg)
    t3, t4, oxs, d5p = (
        proto["rungs"]["T3"],
        proto["rungs"]["T4"],
        proto["rungs"]["OXM"],
        proto["rungs"]["D5"],
    )
    methods = M80.base_methods(ekf_p)
    methods["T3"] = dict(
        kind="multi",
        p=ekf_p,
        cue="klt",
        sigma_scale=t3["sigma_scale"],
        sigma_floor=t3["sigma_floor"],
        gaps=t3["gaps"],
    )
    pt = json.loads((PROJECT_DIR / "protocols" / "protocol_v10_ttc.json").read_text())
    methods["OX-M"] = dict(
        kind="multi",
        p=ekf_p,
        cue="oxm",
        sigma_scale=oxs["sigma_scale"],
        sigma_floor=oxs["sigma_floor"],
        gaps=oxs["gaps"],
    )
    kl = pd.read_csv(CACHE / "tracking_klt.csv", dtype={"seq": str})
    kl = kl[np.isfinite(kl.logtau) & np.isfinite(kl.sd) & kl.seq.isin(seqs)]
    cues = {
        "klt": {
            (r.seq, int(r.frame), int(r.id), int(r.k)): (float(r.logtau), float(r.sd))
            for r in kl.itertuples()
        },
        "oxm": M80.load_cue(PROJECT_DIR / pt["cue_runs"]["oxm"]),
    }
    tabs, hours = M80.build(cfg, seqs, methods, cues)
    allseq = kf["dev_sequences"] + kf["eval_sequences"]
    calib = {}
    for s in allseq:
        c = S95.tracking_calib(s)
        W, H = v8.img_wh(s)
        calib[s] = dict(c, W=W, H=H)
    hz, _ = S114.horizon_series(
        allseq,
        S114.load_lanes(),
        calib,
        P["d3"],
        proto["rungs"]["D3"]["temporal_window_frames"],
    )
    Q = S114.adapt_params(P, S114.build_det_table(allseq, calib, hz))
    trk = {s: S95.yolo_boxes(s) for s in seqs}
    bq = pd.concat(
        [S114.rows_with_geometry(trk[s], s, calib, hz) for s in seqs], ignore_index=True
    )
    out_d = LD.depth_rungs(bq, Q)
    dt = 1.0 / tcfg["fps"]
    for r, (z, _) in out_d.items():
        bq[f"z_{r}"] = z
    bq["z0"] = (
        bq.fy * bq.cls.map(P["H1"]).to_numpy(float) / (bq.y2 - bq.y1).clip(lower=1.0)
    )
    z5 = np.full(len(bq), np.nan)
    for (s, tid), g in bq.sort_values("frame").groupby(["seq", "id"]):
        f = LD.TrackDepth(ekf_p, d5p["kappa"], d5p["floor"], alpha_dt=dt)
        for i, r in zip(g.index, g.itertuples()):
            z5[i] = f.step(
                r.frame * dt,
                max(r.x2 - r.x1, 1.0),
                max(r.y2 - r.y1, 1.0),
                r.z0,
                r.z_D4,
                out_d["D4"][1][i],
            )["z"]
    bq["z_D5"] = z5
    hd = bq.assign(logz=np.log(bq.z_D4), sig=out_d["D4"][1])[
        ["seq", "frame", "id", "cls", "x1", "y1", "x2", "y2", "logz", "sig"]
    ]
    near = S95.near_table(seqs)
    specs = S95.specs_for(
        ekf_p, dt, hybrid={"T4": dict(kappa=t4["kappa"], floor=t4["floor"])}
    )
    tabs4, _ = S95.build_tabs(hd, seqs, specs, cfg, near, "yolo_id")
    tabs["T4"] = tabs4["T4"]
    nm = {
        "P0-box-ratio": "T0",
        "LS5": "T1",
        "EKF-h": "T2",
        "T3": "T3",
        "T4": "T4",
        "OX-M": "OX-M",
    }
    gen = {}
    for m, t in tabs.items():
        gen[nm[m]] = pd.DataFrame(
            dict(
                seq=t.seq.to_numpy(),
                track_id=t.track_id.to_numpy(),
                frame=t.frame.to_numpy(),
                ttc=t.ttc_gt_near.to_numpy(float),
                r_raw=t.r_raw.to_numpy(float),
                cl=(t.seq + "_" + t.track_id.astype(str)).to_numpy(),
            )
        )
    comps = [(c["new"], c["base"]) for c in proto["comparisons"] if c["kind"] == "ttc"]
    rep = ttc_report(gen, comps, tcfg["max_ttc_s"], ["seq", "track_id", "frame"])
    rep["v8_metrics"] = {
        nm[m]: dict(
            mid_mean=r["mid_mean"],
            coverage=r["coverage"],
            false_events_per_hour=r["hyst"]["false_events_per_hour"],
            onset_delay_warning_median_s=r["hyst"]["onset_delay_warning_median_s"],
            by_bin=r["by_bin"],
        )
        for m, t in tabs.items()
        for r in [v8.metrics(t, tcfg, kf, hours)]
    }
    rep["hours"] = hours
    # depth of tracked boxes vs near-face GT (D0..D5), paired D5 - D4 over tracks
    nt = near[["seq", "frame", "track_id", "yolo_id", "z_near"]].merge(
        bq[["seq", "frame", "id"] + [f"z_D{i}" for i in range(6)]].rename(
            columns={"id": "yolo_id"}
        ),
        on=["seq", "frame", "yolo_id"],
        how="left",
    )
    cl = (nt.seq + "_" + nt.track_id.astype(str)).to_numpy()
    g = nt.z_near.to_numpy(float)
    dres = score_condition(
        {f"D{i}": nt[f"z_D{i}"].to_numpy(float) for i in range(6)},
        g,
        cl,
        [("D5", "D4"), ("D4", "D2"), ("D2", "D1"), ("D1", "D0")],
    )
    rep["depth_tracks"] = dres
    rep["sequences"] = seqs
    return rep


# ------------------------------------------------------------------ decisions
def decisions(proto, nd, nd5, nt, kd):
    rule = proto["rule"]
    rows = []
    for c in proto["comparisons"]:
        name = f"{c['new']}-{c['base']}"
        ev = c["kitti_evidence"]
        row = dict(name=name, kind=c["kind"], kitti=ev)
        if c["kind"] == "depth":
            margin = rule["margin_abs_rel"]
            if name == "D5-D4":
                nu = (nd5.get("primary") or {}).get("D5-D4", {}).get("abs_rel")
                nu_all = (nd5.get("all") or {}).get("D5-D4", {}).get("abs_rel")
            else:
                nu = nd["yolo|z_near|primary"]["paired"].get(name, {}).get("abs_rel")
                nu_all = nd["yolo|z_near|all"]["paired"].get(name, {}).get("abs_rel")
            alts = {
                "gt_boxes_z_near": nd["gt|z_near|primary"]["paired"]
                .get(name, {})
                .get("abs_rel"),
                "yolo_df_exact": nd["yolo|df_exact|primary"]["paired"]
                .get(name, {})
                .get("abs_rel"),
                "yolo_z_near_all_classes": nu_all,
            }
        else:
            margin = rule["margin_mid"]
            nu = nt["primary"]["paired"].get(name)
            alts = {"all_classes": nt["all"]["paired"].get(name)}
        row["margin"] = margin
        row["nusc"] = nu
        row["decision"] = EK.decide(ev["hi"], None if nu is None else nu["hi"], margin)
        row["alt_nusc"] = {
            k: (
                None
                if v is None
                else dict(
                    est=v["est"],
                    lo=v["lo"],
                    hi=v["hi"],
                    decision=EK.decide(ev["hi"], v["hi"], margin)["label"],
                )
            )
            for k, v in alts.items()
        }
        if "kitti_evidence_sensitivity" in c:
            row["alt_kitti_sensitivity"] = {
                k: dict(
                    hi=v["hi"],
                    decision=EK.decide(
                        v["hi"], None if nu is None else nu["hi"], margin
                    )["label"],
                )
                for k, v in c["kitti_evidence_sensitivity"].items()
            }
        rows.append(row)
    return rows


# ------------------------------------------------------------------ markdown
def f4(c, nd=4):
    return f"{c['est']:+.{nd}f} [{c['lo']:+.{nd}f}, {c['hi']:+.{nd}f}]"


def g4(c, nd=4):
    return f"{c['est']:.{nd}f} [{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


def render(o):
    L = [f"# v12 part C: locked evaluation ({o['meta']['mode']})", ""]
    m = o["meta"]
    L += [
        f"Run {m['utc']}, code commit `{m['head']}`, protocol commit `{m['protocol_commit']}`, wall {m['wall_s']} s.",
        "",
    ]
    L += [
        "## Decision table (rule of protocol_v12.json, applied mechanically)",
        "",
        "| comparison | KITTI evidence (hi of CI95) | nuScenes primary delta [CI95] | margin | label | adopted |",
        "|---|---|---|---|---|---|",
    ]
    for r in o["decisions"]:
        nu = r["nusc"]
        L.append(
            f"| {r['name']} | {r['kitti']['est']:+.4g} [{r['kitti']['lo']:+.4g}, {r['kitti']['hi']:+.4g}] | "
            + (f4(nu, 4 if r["kind"] == "depth" else 2) if nu else "n/a")
            + f" | {r['margin']} | {r['decision']['label']} | {r['decision']['adopted']} |"
        )
    L.append("")
    for tag, cond in (
        ("nuScenes val", o["nusc_depth"]["conditions"]),
        (
            "KITTI Object " + o["kitti_depth"]["info"]["split"],
            o["kitti_depth"]["conditions"],
        ),
    ):
        for key in (
            [
                "yolo|z_near|primary",
                "gt|z_near|primary",
                "yolo|df_exact|primary",
                "gt|df_exact|primary",
                "gt|z_center|primary",
                "yolo|z_near|all",
            ]
            if "nuScenes" in tag
            else [
                "yolo|z_near|all6",
                "gt|z_near|all6",
                "yolo|df_exact|all6",
                "gt|df_exact|all6",
                "gt|df_exact|car",
            ]
        ):
            c = cond.get(key)
            if not c:
                continue
            L += [
                f"### Depth, {tag}, condition `{key}`",
                "",
                "| rung | n | AbsRel [CI95] | SqRel | RMSE | delta1 | median AbsRel |",
                "|---|---|---|---|---|---|---|",
            ]
            for r, v in c["rungs"].items():
                pm = v["metrics"]
                L.append(
                    f"| {r} | {v['n']} | {g4(v['ci']['abs_rel'])} | {pm['sq_rel']:.3f} | {pm['rmse']:.3f} | {pm['d1']:.3f} | {pm['med_abs_rel']:.4f} |"
                )
            L.append("")
    for tag, c in (
        ("nuScenes val", o["nusc_ttc"]),
        (
            "KITTI Tracking "
            + ("B1-eval" if o["meta"]["mode"] == "locked" else "DEV (debug)"),
            o["kitti_b1"],
        ),
    ):
        blocks = (
            [("primary classes", c["primary"]), ("all mapped classes", c["all"])]
            if "nuScenes" in tag
            else [("all", c)]
        )
        for nm, cc in blocks:
            L += [
                f"### TTC, {tag}, {nm}",
                "",
                "| method | n | MiD x1e4 [CI95] | median | coverage | RTE med % | bin 0-3 | bin 3-6 | bin 6-20 |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for mth, v in cc["methods"].items():
                bn = v["bins"]
                bs = [
                    f"{bn[k]['mid_mean']:.1f} (n={bn[k]['n']})" if k in bn else "-"
                    for k in ("0-3", "3-6", "6-20")
                ]
                L.append(
                    f"| {mth} | {v['n']} | "
                    + (g4(v["mid"], 1) if v["mid"] else "-")
                    + f" | {v['mid_median'] if v['mid_median'] is None else round(v['mid_median'], 1)} | {v['coverage']:.3f} | {v['rte_median_pct'] if v['rte_median_pct'] is None else round(v['rte_median_pct'], 1)} | "
                    + " | ".join(bs)
                    + " |"
                )
            L += [
                "",
                "Paired MiD delta: "
                + "; ".join(
                    f"{k} {f4(v, 2)} (n={v['n']})" for k, v in cc["paired"].items()
                ),
                "",
            ]
    return "\n".join(L)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["locked", "debug"], required=True)
    ap.add_argument(
        "--scenes",
        type=int,
        default=0,
        help="debug only: number of nuScenes train scenes",
    )
    ap.add_argument("--no-oxm", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    proto = (
        json.loads(PROTO.read_text(encoding="utf-8"))
        if PROTO.exists()
        else json.loads(
            (PROJECT_DIR / "protocols" / "protocol_v12_debug.json").read_text()
        )
    )
    locked = a.mode == "locked"
    commit = preflight(proto) if locked else "debug"
    cfg = load_config()
    dev = "cuda"
    split_n, split_k = ("val", "val") if locked else ("train", "train")
    P = json.loads((PROJECT_DIR / proto["ladder_params"]["path"]).read_text())
    S = T93.setup(need_fit=False)
    tick("KITTI setup done")
    fuc_fit = S95.load_fuc_fit(S)
    p2, models_l1 = S95.load_heads(dev)
    models_l2 = load_l2(proto, dev)
    onnx_l2 = T93.ort_session(proto["models"]["l2"]["onnx"]["int8"])  # seed-17 int8 ONNX (deploy form of L2), extra row "L2-int8"

    def fitd_nusc(ND, dd):
        offs, prov = S95.tracking_offsets(
            fuc_fit, dd.assign(img_h=ND.cam["img_h"]), cfg
        )
        ctx["l1_offsets_provenance"] = prov
        return dict(
            near=dict(H=fuc_fit["H"], offsets=offs, cue_params=fuc_fit["cue_params"])
        )

    ctx = dict(
        cfg=cfg,
        dev=dev,
        S=S,
        fuc_fit=fuc_fit,
        models_l1=models_l1,
        models_l2=models_l2,
        onnx_l2=onnx_l2,
        fitd_nusc=fitd_nusc,
        oxm_cue=oxm_cue,
    )
    res = dict(
        meta=dict(
            mode=a.mode,
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            head=M91.git("rev-parse", "HEAD").strip(),
            protocol_commit=commit,
            n_boot=N_BOOT,
            seed=SEED,
        )
    )
    # ---- nuScenes
    ND = Nusc(proto, split_n, a.scenes)
    tick(
        f"nuScenes {split_n}: {len(ND.scenes)} scenes, {len(ND.img)} images, {len(ND.obj)} objects"
    )
    Pn, selfcal, pop_info, nd, keep = nusc_depth(ND, P, proto, ctx)
    selfcal["l1_offsets_provenance"] = ctx.get("l1_offsets_provenance")
    res["nusc_depth"] = dict(
        population=pop_info,
        selfcal=selfcal,
        conditions=nd,
        l_prior_kitti_train=keep["L"],
    )
    ox_ck = None
    if not a.no_oxm:
        import torch

        ox_ck = torch.load(
            PROJECT_DIR / proto["rungs"]["OXM"]["weights"],
            map_location="cpu",
            weights_only=False,
        )
    trk, tab, specs, tmeta = nusc_ttc(ND, Pn, proto, ctx, ox_ck)
    comps = [(c["new"], c["base"]) for c in proto["comparisons"] if c["kind"] == "ttc"]
    max_ttc = cfg["ttc"]["max_ttc_s"]
    nt = dict(
        meta=tmeta,
        hysteresis_false_alerts="omitted: nuScenes GT is 2 Hz keyframes, no continuous GT warning events can be defined",
    )
    for cname, sub in (("primary", tab.primary.to_numpy()), ("all", None)):
        nt[cname] = ttc_report(
            ttc_table(tab, specs, sub), comps, max_ttc, ["tid", "fidx"]
        )
    nt["n_scored_rows_primary"] = int((tab.primary & tab.ttc_gt.notna()).sum())
    res["nusc_ttc"] = nt
    res["nusc_d5"] = nusc_d5(tab, proto)
    tick("nuScenes done")
    # ---- KITTI
    info, kd = kitti_depth(P, proto, ctx, split_k)
    res["kitti_depth"] = dict(info=info, conditions=kd)
    seqs = (
        cfg["v8"]["kf"]["eval_sequences"]
        if locked
        else cfg["v8"]["kf"]["dev_sequences"]
    )
    res["kitti_b1"] = kitti_b1(seqs, P, proto, ctx)
    tick("KITTI done")
    res["decisions"] = decisions(proto, nd, res["nusc_d5"], nt, kd)
    res["latency_ms_cpu_1thread"] = proto.get("latency_ms_cpu_1thread")
    res["meta"]["wall_s"] = round(time.time() - t_start, 1)
    run = out_dir(cfg, "v12_locked" if locked else "v12_locked_DEBUG")
    dump(run / "results.json", res)
    (run / "results.md").write_text(render(res), encoding="utf-8")
    trk.to_csv(run / "nusc_tracks.csv.gz", index=False)
    tab.to_csv(run / "nusc_ttc_rows.csv.gz", index=False)
    print("written", run)
    for r in res["decisions"]:
        print(r["name"], r["decision"], r["nusc"] and round(r["nusc"]["hi"], 4))


if __name__ == "__main__":
    main()
