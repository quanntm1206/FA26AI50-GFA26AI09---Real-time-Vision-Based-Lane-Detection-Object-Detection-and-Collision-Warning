"""v11 step 3a: TTC from depth (FUc+R) - DepthEKF and HybridEKF vs EKF-h on B1 (KITTI Tracking, YOLO tracks and GT boxes) and K-40.

  PY=/d/adas_work/.venv/Scripts/python.exe
  $PY scripts/95_v11_ttc_depth.py --phase leakage     # dHash audit KITTI Object TRAIN vs B1 frames and K-40 frames
  $PY scripts/95_v11_ttc_depth.py --phase dev         # tune q / sigma floor on Tracking DEV sequences only (leakage-free DEV tracks)
  $PY scripts/95_v11_ttc_depth.py --phase latency     # per-frame CPU cost, 1 thread (DEV images)
  $PY scripts/95_v11_ttc_depth.py --phase lock        # writes protocols/protocol_v11_ttc_depth.json from the dev / leakage / latency runs
  $PY scripts/95_v11_ttc_depth.py --phase eval        # ONE run after the lock + VAL_OPENED_v11_ttc_depth.json are committed

Never touches B1-eval or K-40 labels before the lock. Conventions: MiD = |ln(alpha_hat) - ln(alpha_gt)| x 1e4 with alpha = Z_{t+dt}/Z_t
(scripts/75_ttc_kf.py metrics for B1: ln(1 - dt r); scripts/81_sf15_object.py score() for K-40: ln tau)."""

import argparse
import hashlib
import importlib.util
import itertools
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root
from dtt.sf15_io import SceneFlow15, k40_ids, k160_ids, read_flow
from dtt.split import _POPCOUNT, dhash
from dtt.ttc_kf import HEIGHT_ONLY_CLASSES, ScaleEKF
from dtt.v6 import camera_key, fuc_one
from dtt.v11 import baselines as B
from dtt.v11 import head as HD
from dtt.v11.ttc_depth import DepthEKF, HybridEKF, meas_sigma

PROTO = PROJECT_DIR / "protocols" / "protocol_v11_ttc_depth.json"
LOCK = PROJECT_DIR / "VAL_OPENED_v11_ttc_depth.json"
LEAK_MANIFEST = PROJECT_DIR / "protocols" / "v11_manifests" / "ttc_depth_leakage.json"
STEP2 = PROJECT_DIR / "protocols" / "protocol_v11_step2.json"
CACHE = PROJECT_DIR / "outputs" / "_cache_v11_ttcdepth"
GT_LEAK_RUN = PROJECT_DIR / "outputs" / "20261112T134657Z_v11_gt"
HAMMING_MAX = 4  # as scripts/90_v11_gt.py (cfg dup_check.hamming_max)
MARGIN = 10  # frames around a matched frame excluded (as protocol_v10 sensitivity_margin_frames)
KAPPA = 0.3  # B5: sigma_meas = hypot(KAPPA * sigma_head, floor); sigma_head is a per-frame absolute error, mostly shared by consecutive frames
DEPTH_GRID = dict(
    sigma_a=[1.0, 3.0, 10.0, 30.0], floor=[0.003, 0.01, 0.03]
)  # 12 configs
HYBRID_GRID = dict(
    kappa=[0.3, 1.0, 3.0], floor=[0.01, 0.03, 0.1]
)  # 9 configs, sigma_a / sigma_e = EKF-h locked values
LAT_WARM, LAT_RUN = 50, 300
N_BOOT, SEED = 2000, 17  # as v10 (scripts/75_ttc_kf.py)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


M91 = _load("script_91", "91_v11_baselines.py")
T93 = _load("script_93", "93_v11_head_train.py")
E94 = _load("script_94", "94_v11_step2_eval.py")
M80 = _load("script_80", "80_ttc_v10.py")
S81 = _load("script_81", "81_sf15_object.py")
v8 = M80.v8
TRK = root() / v8.TRACKING


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=1, default=jd, allow_nan=True), encoding="utf-8"
    )


def git(*a):
    return subprocess.run(
        ["git", *a], cwd=PROJECT_DIR, capture_output=True, text=True, check=True
    ).stdout


# ------------------------------------------------------------------ models / fits
def verify_weights(p2):
    for grp in ("checkpoints", "onnx"):
        for k, v in p2[grp].items():
            got = sha256(PROJECT_DIR / v["path"])
            assert got == v["sha256"], (
                f"{grp}/{k} sha256 differs from protocol_v11_step2.json"
            )


def load_fuc_fit(S):
    """Near-face FUc fit of step 2 (H, train camera offsets, cue params): same calls as scripts/91 fit_all, without the DisNet part."""
    f = CACHE / "fuc_fit_near.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    cfg, old = S["cfg"], S["old"]
    mp = old["methods"]
    tr, det_tr = S["tr"], S["det_tr"]
    pop = M91.fit_population(tr, cfg, "near")
    H = B.fit_class_height(pop, "z_near", M91.FIT_CLASSES)
    off = B.gp_offsets(
        det_tr, H, cfg, mp["FUc"]["min_dets_per_camera"], mp["FUc"]["min_box_h_px"]
    )
    mt = M91.match_dets(pop, det_tr, cfg["yolo"]["match_iou"])
    mt = mt[mt.matched].reset_index(drop=True)
    ybox = pd.DataFrame(
        dict(
            x1=mt.yx1,
            y1=mt.yy1,
            x2=mt.yx2,
            y2=mt.yy2,
            cls=mt.ycls,
            fy=mt.fy,
            cy=mt.cy,
            img_h=mt.img_h,
        )
    )
    P = B.fit_fuc(ybox, mt["z_near"].to_numpy(), H, off, cfg)
    fit = dict(
        H=H,
        offsets=off,
        cue_params=P,
        min_dets=mp["FUc"]["min_dets_per_camera"],
        min_box_h=mp["FUc"]["min_box_h_px"],
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(fit))
    return fit


def check_fuc_fit(S, fit):
    """Reproduce the DEV fold-0 FUc AbsRel locked in protocol_v11_step2.json (dev_g3.fuc) with the cached fit."""
    cfg = S["cfg"]
    pop = T93.head_pop(S["df"][S["df"].split == "train"].reset_index(drop=True))
    clusters = pop.frame.map(S["cl"]["train"]).to_numpy()
    fold = HD.cluster_folds(clusters, 5, 17)
    d = pop[fold == 0]
    box = pd.DataFrame(dict(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2, cls=d.type))
    z = T93.zfuc(dict(near=fit), cfg, box, d.fy, d.cy, d.img_h)
    return T93.abs_rel(z, d.df_exact.to_numpy(float)), int(len(d))


def load_heads(dev="cuda"):
    p2 = json.loads(STEP2.read_text(encoding="utf-8"))
    verify_weights(p2)
    return p2, E94.load_models(p2, dev)


# ------------------------------------------------------------------ tracking data
def tracking_calib(seq):
    for line in (TRK / "calib" / f"{seq}.txt").read_text().splitlines():
        if line.startswith("P2:"):
            p = [float(x) for x in line.split()[1:]]
            return dict(fx=p[0], cx=p[2], fy=p[5], cy=p[6])
    raise ValueError(seq)


def near_table(seqs):
    return pd.read_csv(
        root() / v8.ROWS / "frames_near_V2M.csv", dtype={"seq": str}
    ).query("seq in @seqs")


def yolo_boxes(seq):
    d = pd.read_csv(next((root() / v8.CACHE).glob(f"yolo_tracks_{seq}_*.csv")))
    d = d.rename(columns={"yolo_id": "id"})
    d["seq"] = seq
    return d[["seq", "frame", "id", "cls", "x1", "y1", "x2", "y2"]].reset_index(
        drop=True
    )


def gt_boxes(seq, track_ids):
    """KITTI Tracking label_02 boxes of the GT tracks that carry B1 rows (all their frames, frame order)."""
    d = pd.read_csv(
        TRK / "label_02" / f"{seq}.txt",
        sep=" ",
        header=None,
        usecols=[0, 1, 2, 6, 7, 8, 9],
    )
    d.columns = ["frame", "id", "cls", "x1", "y1", "x2", "y2"]
    d = d[d.id.isin(set(track_ids)) & d.cls.isin(HD.CLASSES)].copy()
    d["seq"] = seq
    return (
        d[["seq", "frame", "id", "cls", "x1", "y1", "x2", "y2"]]
        .sort_values(["id", "frame"])
        .reset_index(drop=True)
    )


def tracking_offsets(fit, det_all, cfg):
    """Camera offsets of the GP cue for Tracking cameras: train-fitted offset where the (fy, cy) camera exists in KITTI Object train
    (used=True), else self-calibrated from the label-free YOLO detections of that camera over the Tracking sequences with the same
    guard (>= min_dets usable detections, else 0)."""
    own = B.gp_offsets(det_all, fit["H"], cfg, fit["min_dets"], fit["min_box_h"])
    out, prov = {}, {}
    for k, v in own.items():
        t = fit["offsets"].get(k)
        if t is not None and t["used"]:
            out[k], prov[k] = (
                t,
                dict(
                    source="train-fitted",
                    offset=t["offset"],
                    n_train=t["n"],
                    tracking_self=v,
                ),
            )
        else:
            out[k], prov[k] = (
                v,
                dict(
                    source="self-calibrated (tracking detections)",
                    offset=v["offset"],
                    n=v["n"],
                    used=v["used"],
                ),
            )
    for k, v in fit["offsets"].items():
        out.setdefault(k, v)
    return out, prov


def compute_head(df, load_rgb, fitd, models, cfg, dev="cuda"):
    """df: key, x1..y2, cls, fx, fy, cx, cy, img_w, img_h per row -> + z_fuc, r_hat, sig, logz (FUc+R, 3-seed ensemble)."""
    df = df.reset_index(drop=True)
    box = df[["x1", "y1", "x2", "y2"]].to_numpy(float)
    z = T93.zfuc(fitd, cfg, df[["x1", "y1", "x2", "y2", "cls"]], df.fy, df.cy, df.img_h)
    geom = HD.geom_vector(
        df.x1,
        df.y1,
        df.x2,
        df.y2,
        df.cls,
        df.fx,
        df.fy,
        df.cx,
        df.cy,
        df.img_w,
        df.img_h,
        z,
    )
    crops = np.zeros((len(df), HD.CROP_STORE, HD.CROP_STORE, 3), np.uint8)
    for k, idx in df.groupby("key", sort=False).indices.items():
        img = load_rgb(k)
        for i in idx:
            crops[i] = HD.crop_box(img, box[i])
    r, sg, _ = E94.ens_predict(models["main"], crops, geom, dev)
    out = df.copy()
    out["z_fuc"], out["r_hat"], out["sig"] = z, r, sg
    out["logz"] = np.log(z) + r
    return out


def head_tracking(src, seqs, fitd, models, cfg, near, cache_tag):
    f = CACHE / f"head_{src}_{cache_tag}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    outs = []
    for s in seqs:
        t0 = time.time()
        b = (
            yolo_boxes(s)
            if src == "yolo"
            else gt_boxes(s, near[near.seq == s].track_id.unique())
        )
        c = tracking_calib(s)
        W, H = v8.img_wh(s)
        b = b.assign(
            key=b.frame,
            fx=c["fx"],
            fy=c["fy"],
            cx=c["cx"],
            cy=c["cy"],
            img_w=W,
            img_h=H,
        )
        load = lambda fr, s=s: cv2.cvtColor(
            cv2.imread(str(TRK / "image_02" / s / f"{int(fr):06d}.png")),
            cv2.COLOR_BGR2RGB,
        )  # noqa: E731
        o = compute_head(b, load, fitd, models, cfg)
        outs.append(o)
        print(f"  head {src} {s}: {len(o)} boxes {time.time() - t0:.1f}s", flush=True)
    d = pd.concat(outs, ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(d))
    return d


# ------------------------------------------------------------------ filters over tracks
def specs_for(ekf_p, dt, depth=None, hybrid=None, extra=None):
    """Method specs. depth / hybrid: dict name -> dict(sigma_a, kappa, floor)."""
    sp = {"EKF-h": dict(kind="ekf", p=ekf_p)}
    for n, c in (depth or {}).items():
        sp[n] = dict(
            kind="depth",
            p=dict(ekf_p, sigma_a=c["sigma_a"], alpha_dt=dt),
            kappa=c["kappa"],
            floor=c["floor"],
        )
    for n, c in (hybrid or {}).items():
        sp[n] = dict(
            kind="hybrid",
            p=dict(ekf_p, alpha_dt=dt),
            kappa=c["kappa"],
            floor=c["floor"],
        )
    return sp


def run_seq(headdf, seq, specs, tcfg, kfp, priors, idcol):
    d = headdf[headdf.seq == seq]
    c = tracking_calib(seq)
    W, Himg = v8.img_wh(seq)
    dt = 1.0 / tcfg["fps"]
    out = {m: [] for m in specs}
    for tid, g in d.sort_values("frame").groupby("id"):
        st = {m: None for m in specs}
        for r in g.itertuples():
            h, w = max(r.y2 - r.y1, 1.0), max(r.x2 - r.x1, 1.0)
            z = c["fy"] * priors.get(r.cls, 1.6) / h
            t = r.frame * dt
            for m, sp in specs.items():
                kind = sp["kind"]
                if st[m] is None:
                    st[m] = {"ekf": ScaleEKF, "depth": DepthEKF, "hybrid": HybridEKF}[
                        kind
                    ](sp["p"])
                if kind == "ekf":
                    o = st[m].step(
                        t, w, h, z, True
                    )  # EKF-h: height only for every class (as scripts/80)
                else:
                    sg = meas_sigma(r.sig, sp["kappa"], sp["floor"])
                    o = (
                        st[m].step(t, r.logz, sg, z)
                        if kind == "depth"
                        else st[m].step(t, w, h, z, True, r.logz, sg)
                    )
                rr = o["r"] if o["age"] >= kfp["min_age"] else np.nan
                raw = rr
                if not np.isnan(rr) and rr * z <= tcfg["min_closing_mps"]:
                    rr = 0.0
                out[m].append((r.frame, tid, raw, rr))
    return {
        m: pd.DataFrame(v, columns=["frame", idcol, "r_raw", "r"])
        for m, v in out.items()
    }


def build_tabs(headdf, seqs, specs, cfg, near, idcol):
    tcfg, kfp = cfg["ttc"], cfg["v8"]["kf"]
    old = pd.read_csv(
        root() / v8.ROWS / "frames_old_H_eff_center.csv", dtype={"seq": str}
    )
    full = pd.read_csv(root() / v8.ROWS / "frames_near_V2M.csv", dtype={"seq": str})
    full["lateral_old"] = old.lateral_hat
    full = full[full.seq.isin(seqs)]
    priors = json.loads(
        (PROJECT_DIR / "protocols" / "priors_near_v2m.json").read_text()
    )["priors"]
    tabs = {m: [] for m in specs}
    for s in seqs:
        rs = run_seq(headdf, s, specs, tcfg, kfp, priors, idcol)
        rows = full[full.seq == s]
        for m, df in rs.items():
            tabs[m].append(rows.merge(df, on=["frame", idcol], how="left"))
    frames = sum(len(list((TRK / "image_02" / s).glob("*.png"))) for s in seqs)
    return {
        m: pd.concat(v).sort_values(["seq", "track_id", "frame"]).reset_index(drop=True)
        for m, v in tabs.items()
    }, frames / tcfg["fps"] / 3600


def mid_mean_fast(tab, tcfg):
    """Same population and formula as v8.metrics mid_mean (RAW rate, approaching GT TTC in (dt, max_ttc_s])."""
    dt = 1.0 / tcfg["fps"]
    a = tab[
        (tab.ttc_gt_near > dt)
        & (tab.ttc_gt_near <= tcfg["max_ttc_s"])
        & tab.r_raw.notna()
        & (tab.r_raw * dt < 0.95)
    ]
    mid = np.abs(np.log(1 - dt * a.r_raw) - np.log(1 - dt / a.ttc_gt_near)) * 1e4
    return float(mid.mean()), int(len(a))


def evaluate(tabs, cfg, hours, ref="EKF-h"):
    tcfg, kfp = cfg["ttc"], cfg["v8"]["kf"]
    res = {}
    for m, t in tabs.items():
        r = dict(v8.metrics(t, tcfg, kfp, hours), tsttc_bins=M80.ttc_bins(t, tcfg))
        if m != ref:
            r["paired_mid_minus_EKF-h"] = v8.paired_mid(t, tabs[ref], cfg)
        res[m] = r
    return res


# ------------------------------------------------------------------ leakage
def tracking_files():
    seqs = sorted(p.name for p in (TRK / "image_02").iterdir() if p.is_dir())
    return [(s, f) for s in seqs for f in sorted((TRK / "image_02" / s).glob("*.png"))]


def hamming_matches(h_query, h_ref, hmax=HAMMING_MAX, chunk=128):
    """(query idx, ref idx, distance) for all pairs with Hamming <= hmax."""
    out = []
    for s in range(0, len(h_query), chunk):
        d = _POPCOUNT[h_query[s : s + chunk, None, :] ^ h_ref[None, :, :]].sum(axis=2)
        out += [
            (s + int(k), int(j), int(d[k, j])) for k, j in zip(*np.nonzero(d <= hmax))
        ]
    return out


def audit(cfg):
    cfgv = cfg["v10"]
    ht = np.load(GT_LEAK_RUN / "dhash_object_train.npy")
    th = np.load(GT_LEAK_RUN / "dhash_tracking.npy")
    files = tracking_files()
    assert len(files) == len(th)
    m = hamming_matches(th, ht)
    pairs = pd.DataFrame(
        [(files[i][0], int(files[i][1].stem), j, d) for i, j, d in m],
        columns=["seq", "frame", "train_idx", "hamming"],
    )
    # cross-check against the step-0 audit file (same hashes, same threshold)
    ref = pd.read_csv(GT_LEAK_RUN / "leakage_pairs.csv", dtype={"tracking_seq": str})
    ref_n = int((ref.split == "train").sum())
    ids = (PROJECT_DIR / "protocols" / "split_3dop" / "train.txt").read_text().split()
    pairs["object_image"] = [ids[j] for j in pairs.train_idx]
    matched = sorted({(s, f) for s, f in zip(pairs.seq, pairs.frame)})
    excl = expand(matched)
    near = pd.read_csv(root() / v8.ROWS / "frames_near_V2M.csv", dtype={"seq": str})
    kf = cfg["v8"]["kf"]
    tcfg = cfg["ttc"]
    dt = 1.0 / tcfg["fps"]
    near["app"] = (near.ttc_gt_near > dt) & (near.ttc_gt_near <= tcfg["max_ttc_s"])
    near["bad_frame"] = [(s, f) in excl for s, f in zip(near.seq, near.frame)]
    near["bad_track"] = near.groupby(["seq", "track_id"]).bad_frame.transform("any")
    per = {}
    for name, seqs in (("dev", kf["dev_sequences"]), ("eval", kf["eval_sequences"])):
        q = near[near.seq.isin(seqs)]
        nfr = {s: len(list((TRK / "image_02" / s).glob("*.png"))) for s in seqs}
        per[name] = dict(
            sequences=seqs,
            n_tracking_frames=int(sum(nfr.values())),
            n_matched_frames=int(sum(1 for s, f in matched if s in seqs)),
            matched_frames_per_seq={
                s: int(sum(1 for a, f in matched if a == s)) for s in seqs
            },
            n_frames_excluded_margin=int(
                sum(1 for s, f in excl if s in seqs and f < nfr[s])
            ),
            rows=int(len(q)),
            rows_approach=int(q.app.sum()),
            rows_in_excluded_frames=int(q.bad_frame.sum()),
            rows_approach_in_excluded_frames=int((q.app & q.bad_frame).sum()),
            tracks=int(q.groupby(["seq", "track_id"]).ngroups),
            tracks_leaky=int(q[q.bad_track].groupby(["seq", "track_id"]).ngroups),
            rows_clean=int((~q.bad_track).sum()),
            rows_approach_clean=int((q.app & ~q.bad_track).sum()),
            tracks_clean=int(q[~q.bad_track].groupby(["seq", "track_id"]).ngroups),
        )
        per[name]["hours_clean"] = float(
            sum(1 for s in seqs for f in range(nfr[s]) if (s, f) not in excl)
            / tcfg["fps"]
            / 3600
        )
        per[name]["hours_all"] = float(sum(nfr.values()) / tcfg["fps"] / 3600)
    # K-40: both frames of each scene vs object train
    sf = SceneFlow15(root() / cfgv["sf15_dir"])
    sh = np.stack([dhash(sf.image_path(i, t)) for i in k40_ids() for t in (10, 11)])
    km = hamming_matches(sh, ht)
    kp = [(k40_ids()[a // 2], 10 + a % 2, ids[j], d) for a, j, d in km]
    leaky_scenes = sorted({p[0] for p in kp})
    objs = S81.gt_objects(sf, k40_ids())
    k40 = dict(
        n_scenes=40,
        n_frames=80,
        n_pairs=len(kp),
        scenes_leaky=leaky_scenes,
        n_scenes_leaky=len(leaky_scenes),
        pairs=[
            dict(scene=a, t=b, object_train_image=c, hamming=d) for a, b, c, d in kp
        ],
        n_objects=len(objs),
        n_objects_leaky=int(sum(o["scene"] in set(leaky_scenes) for o in objs)),
        n_objects_clean=int(sum(o["scene"] not in set(leaky_scenes) for o in objs)),
    )
    return dict(
        hamming_max=HAMMING_MAX,
        margin_frames=MARGIN,
        n_train_images=len(ids),
        n_tracking_images=len(files),
        n_tracking_pairs=int(len(pairs)),
        n_tracking_pairs_step0_file=ref_n,
        n_tracking_matched_frames=len(matched),
        matched_tracking_frames={
            s: sorted(f for a, f in matched if a == s)
            for s in sorted({a for a, _ in matched})
        },
        b1=per,
        k40=k40,
        rule="leakage-free B1 = GT tracks with NO row within +-margin frames of a tracking frame that is a dHash near-duplicate (Hamming <= hamming_max) of a KITTI Object TRAIN image; leakage-free K-40 = objects of scenes whose frame 10 and frame 11 have no such match",
    )


def expand(matched, margin=MARGIN):
    return {(s, f + d) for s, f in matched for d in range(-margin, margin + 1)}


def clean_tabs(tabs, excl, seqs, tcfg, nfr_cache={}):
    """Tables restricted to leakage-free GT tracks + hours of non-excluded frames."""
    out = {}
    for m, t in tabs.items():
        bad = np.array([(s, f) in excl for s, f in zip(t.seq, t.frame)])
        tb = pd.Series(bad, index=t.index).groupby([t.seq, t.track_id]).transform("any")
        out[m] = t[~tb.to_numpy()]
    n = sum(
        len(list((TRK / "image_02" / s).glob("*.png")))
        - sum(
            1
            for f in range(len(list((TRK / "image_02" / s).glob("*.png"))))
            if (s, f) in excl
        )
        for s in seqs
    )
    return out, n / tcfg["fps"] / 3600


# ------------------------------------------------------------------ phases
def setup_all(cfg):
    S = T93.setup(need_fit=False)
    fit = load_fuc_fit(S)
    return S, fit


def common(cfg, S, fit, seqs_for_offsets):
    det_all = []
    for s in seqs_for_offsets:
        b = yolo_boxes(s)
        c = tracking_calib(s)
        W, H = v8.img_wh(s)
        det_all.append(b.assign(fy=c["fy"], cy=c["cy"], img_h=H))
    det_all = pd.concat(det_all, ignore_index=True)
    offs, prov = tracking_offsets(fit, det_all, cfg)
    fitd = dict(near=dict(H=fit["H"], offsets=offs, cue_params=fit["cue_params"]))
    return fitd, prov


def ekf_params(cfg):
    kfp = cfg["v8"]["kf"]
    return dict(
        kfp,
        **json.loads((PROJECT_DIR / cfg["v8"]["protocol_ttc_kf"]).read_text())[
            "ekf_params"
        ],
    )


def phase_leakage(cfg):
    res = audit(cfg)
    run = out_dir(cfg, "v11_ttc_depth_leakage")
    dump(run / "leakage.json", res)
    LEAK_MANIFEST.parent.mkdir(exist_ok=True)
    dump(LEAK_MANIFEST, res)
    print(
        json.dumps(
            {k: v for k, v in res.items() if k not in ("matched_tracking_frames",)},
            indent=1,
            default=jd,
        )[:6000]
    )
    print("wrote", run, LEAK_MANIFEST)


def phase_dev(cfg):
    kf = cfg["v8"]["kf"]
    tcfg = cfg["ttc"]
    dt = 1.0 / tcfg["fps"]
    leak = json.loads(LEAK_MANIFEST.read_text())
    excl = expand(
        {(s, f) for s, fl in leak["matched_tracking_frames"].items() for f in fl}
    )
    S, fit = setup_all(cfg)
    ar, n = check_fuc_fit(S, fit)
    print(
        f"FUc fold-0 AbsRel {ar:.10f} (n {n}) vs locked dev_g3.fuc 0.12971648641532793",
        flush=True,
    )
    p2, models = load_heads()
    all_seqs = kf["dev_sequences"] + kf["eval_sequences"]
    fitd, prov = common(cfg, S, fit, all_seqs)
    near = near_table(kf["dev_sequences"])
    hd = head_tracking("yolo", kf["dev_sequences"], fitd, models, cfg, near, "dev")
    ekf_p = ekf_params(cfg)
    depth = {
        f"D_a{a}_f{f}": dict(sigma_a=a, kappa=KAPPA, floor=f)
        for a, f in itertools.product(DEPTH_GRID["sigma_a"], DEPTH_GRID["floor"])
    }
    hybrid = {
        f"H_k{k}_f{f}": dict(kappa=k, floor=f)
        for k, f in itertools.product(HYBRID_GRID["kappa"], HYBRID_GRID["floor"])
    }
    specs = specs_for(ekf_p, dt, depth, hybrid)
    tabs, hours = build_tabs(hd, kf["dev_sequences"], specs, cfg, near, "yolo_id")
    ctabs, chours = clean_tabs(tabs, excl, kf["dev_sequences"], tcfg)
    rows = {}
    for m in specs:
        a, na = mid_mean_fast(tabs[m], tcfg)
        c, nc = mid_mean_fast(ctabs[m], tcfg)
        rows[m] = dict(
            mid_all=a,
            n_all=na,
            mid_clean=c,
            n_clean=nc,
            cov_clean=float(
                nc
                / max(
                    (
                        (ctabs[m].ttc_gt_near > dt)
                        & (ctabs[m].ttc_gt_near <= tcfg["max_ttc_s"])
                    ).sum(),
                    1,
                )
            ),
        )
        print(f"{m:16s} all {a:8.1f} (n {na})  clean {c:8.1f} (n {nc})", flush=True)
    ref = v8.metrics(tabs["EKF-h"], tcfg, kf, hours)
    sel = {}
    for fam, pref in (("depth", "D_"), ("hybrid", "H_")):
        names = [m for m in specs if m.startswith(pref)]
        best = min(names, key=lambda m: rows[m]["mid_clean"])
        cfgs = depth if fam == "depth" else hybrid
        sel[fam] = dict(
            name=best,
            **cfgs[best],
            mid_clean=rows[best]["mid_clean"],
            mid_all=rows[best]["mid_all"],
        )
    run = out_dir(cfg, "v11_ttc_depth_dev")
    dump(
        run / "dev.json",
        dict(
            rows=rows,
            selected=sel,
            ekf_h_reference_all_frames=dict(
                mid_mean=ref["mid_mean"],
                n_approach=ref["n_approach"],
                coverage=ref["coverage"],
            ),
            fuc_fold0_abs_rel=ar,
            offsets_provenance=prov,
            hours=hours,
            hours_clean=chours,
            grids=dict(depth=DEPTH_GRID, hybrid=HYBRID_GRID, kappa_depth=KAPPA),
            rule="lowest MiD on leakage-free DEV tracks (YOLO tracks), per family",
        ),
    )
    print(
        "selected",
        json.dumps(sel, default=jd),
        "EKF-h dev all-frames MiD",
        ref["mid_mean"],
        "wrote",
        run,
    )


def phase_latency(cfg):
    """Per detection CPU cost, 1 thread: crop + geometry + FUc + head (ONNX int8, ONE network) + EKF steps."""
    import onnxruntime  # noqa: F401

    cv2.setNumThreads(1)
    kf = cfg["v8"]["kf"]
    p2 = json.loads(STEP2.read_text(encoding="utf-8"))
    verify_weights(p2)
    S, fit = setup_all(cfg)
    fitd, _ = common(cfg, S, fit, kf["dev_sequences"] + kf["eval_sequences"])
    nd = fitd["near"]
    seq = "0000"
    b = yolo_boxes(seq).sort_values(["id", "frame"])
    b = b[(b.y2 - b.y1 >= 25)].head(LAT_WARM + LAT_RUN).reset_index(drop=True)
    c = tracking_calib(seq)
    W, H = v8.img_wh(seq)
    imgs = {
        fr: cv2.cvtColor(
            cv2.imread(str(TRK / "image_02" / seq / f"{int(fr):06d}.png")),
            cv2.COLOR_BGR2RGB,
        )
        for fr in b.frame.unique()
    }
    sess = T93.ort_session(PROJECT_DIR / p2["onnx"]["final_s17_int8"]["path"])
    size = p2["config"]["crop"]
    mean, std = (
        np.array([0.485, 0.456, 0.406], np.float32),
        np.array([0.229, 0.224, 0.225], np.float32),
    )
    ekf_p = ekf_params(cfg)
    dt = 1.0 / cfg["ttc"]["fps"]
    f_h = ScaleEKF(ekf_p)
    f_d = DepthEKF(dict(ekf_p, sigma_a=10.0, alpha_dt=dt))
    f_y = HybridEKF(dict(ekf_p, alpha_dt=dt))
    P = nd["cue_params"]
    stages = {
        k: []
        for k in (
            "crop_geom_fuc",
            "head_int8_s17",
            "ekf_depth",
            "ekf_hybrid",
            "ekf_h",
            "total",
        )
    }
    maxdiff = 0.0
    for i, r in enumerate(b.itertuples()):
        t0 = time.perf_counter()
        img = imgs[r.frame]
        cr = HD.crop_box(img, (r.x1, r.y1, r.x2, r.y2))
        gp_off = nd["offsets"][
            str(camera_key(np.array([c["fy"]]), np.array([c["cy"]]))[0])
        ]["offset"]
        z = (
            fuc_one(
                c["fy"],
                c["cy"],
                # GP cue is invalid when the box bottom touches the image bottom (dtt.v6.gp_z rule; fuc_one has no such check)
                r.y2 if r.y2 < H - cfg["v6"]["gp_bottom_edge_px"] else c["cy"] + cfg["horizon_offset_px"],
                r.y2 - r.y1,
                nd["H"][r.cls],
                gp_off,
                cfg["camera_height_m"],
                cfg["horizon_offset_px"],
                cfg["gp_min_px"],
                P,
            )
            if r.y2 - r.y1 >= 1
            else 1.0
        )
        g = HD.geom_vector(
            [r.x1],
            [r.y1],
            [r.x2],
            [r.y2],
            np.array([r.cls]),
            [c["fx"]],
            [c["fy"]],
            [c["cx"]],
            [c["cy"]],
            [W],
            [H],
            [z],
        )
        x = ((cr.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
        t1 = time.perf_counter()
        o = sess.run(None, {"img": x, "geom": g.astype(np.float32)})[0][0]
        t2 = time.perf_counter()
        lz, sg = (
            np.log(z) + o[0],
            float(np.exp(np.clip(o[1], HD.LOGSIG_MIN, HD.LOGSIG_MAX))),
        )
        s_m = meas_sigma(sg, KAPPA, 0.01)
        h, w, tt = r.y2 - r.y1, r.x2 - r.x1, r.frame * dt
        zh = c["fy"] * 1.6 / h
        t3 = time.perf_counter()
        f_d.step(tt, lz, s_m, zh)
        t4 = time.perf_counter()
        f_y.step(tt, w, h, zh, True, lz, s_m)
        t5 = time.perf_counter()
        f_h.step(tt, w, h, zh, True)
        t6 = time.perf_counter()
        if i >= LAT_WARM:
            for k, v in zip(
                stages, (t1 - t0, t2 - t1, t4 - t3, t5 - t4, t6 - t5, t6 - t0)
            ):
                stages[k].append(v * 1e3)
        zb = T93.zfuc(
            fitd,
            cfg,
            pd.DataFrame(dict(x1=[r.x1], y1=[r.y1], x2=[r.x2], y2=[r.y2], cls=[r.cls])),
            [c["fy"]],
            [c["cy"]],
            [H],
        )[0]
        maxdiff = max(maxdiff, abs(z / zb - 1))
    res = {
        k: dict(
            mean_ms=float(np.mean(v)),
            median_ms=float(np.median(v)),
            p95_ms=float(np.percentile(v, 95)),
        )
        for k, v in stages.items()
    }
    res["n"], res["threads"], res["fuc_one_vs_batch_max_rel_diff"] = (
        LAT_RUN,
        1,
        float(maxdiff),
    )
    res["note"] = (
        "one network (seed 17 int8) per detection; the locked 3-seed ensemble head costs ~3x head_int8_s17; total does not include image decode or YOLO"
    )
    res["total_ensemble3_est_mean_ms"] = (
        res["total"]["mean_ms"] + 2 * res["head_int8_s17"]["mean_ms"]
    )
    run = out_dir(cfg, "v11_ttc_depth_latency")
    dump(run / "latency.json", res)
    print(json.dumps(res, indent=1), "wrote", run)


def code_hashes():
    rel = [
        "scripts/95_v11_ttc_depth.py",
        "src/dtt/v11/ttc_depth.py",
        "src/dtt/ttc_kf.py",
        "scripts/80_ttc_v10.py",
        "scripts/75_ttc_kf.py",
        "scripts/94_v11_step2_eval.py",
        "scripts/93_v11_head_train.py",
        "src/dtt/v11/head.py",
        "src/dtt/v11/baselines.py",
        "scripts/81_sf15_object.py",
    ]
    return {r: sha256(PROJECT_DIR / r) for r in rel}


def latest(name):
    runs = sorted((PROJECT_DIR / "outputs").glob(f"*_{name}"))
    return runs[-1]


def phase_lock(cfg):
    dev = json.loads((latest("v11_ttc_depth_dev") / "dev.json").read_text())
    lat = json.loads((latest("v11_ttc_depth_latency") / "latency.json").read_text())
    leak = json.loads(LEAK_MANIFEST.read_text())
    p2 = json.loads(STEP2.read_text(encoding="utf-8"))
    sel = dev["selected"]
    proto = dict(
        name="v11 step 3a: TTC from depth (FUc+R) - DepthEKF / HybridEKF vs EKF-h on B1 (YOLO tracks primary, GT boxes secondary) and K-40",
        date_utc=time.strftime("%Y-%m-%d", time.gmtime()),
        inputs=dict(
            head="locked in protocols/protocol_v11_step2.json (3-seed ensemble torch = FUc+R; weights re-hashed by scripts/95 before use)",
            checkpoint_sha256={k: v["sha256"] for k, v in p2["checkpoints"].items()},
            onnx_sha256={k: v["sha256"] for k, v in p2["onnx"].items()},
            step2_protocol_sha256=sha256(STEP2),
            fuc="near-face FUc of step 2 re-fitted on TRAIN by the same calls as scripts/91 fit_all (no DisNet); dev fold-0 AbsRel reproduced = %.12f (locked dev_g3.fuc 0.12971648641532793)"
            % dev["fuc_fold0_abs_rel"],
            fuc_offsets_tracking="train-fitted camera offset when the (fy, cy) camera exists in KITTI Object train (used=True); otherwise self-calibrated, label-free, from the YOLO detections of that camera over all 16 Tracking dev+eval sequences with the same guard (>= 200 usable detections with box_h >= 25 px, else 0). Offline median (non-causal; a camera constant)",
            fuc_offsets_k40="train-fitted offset when the (fy, cy) camera of the scene exists in KITTI Object train, else 0 (2 frames per scene cannot self-calibrate; no YOLO on SF2015); all K-40 objects are given class Car (SF2015 obj_map has no class)",
            offsets_provenance=dev["offsets_provenance"],
            b1=dict(
                dev_sequences=cfg["v8"]["kf"]["dev_sequences"],
                eval_sequences=cfg["v8"]["kf"]["eval_sequences"],
                source="same rows / GT (nearest-face TTC) as scripts/80_ttc_v10.py (frames_near_V2M.csv) and YOLO tracks of ADAS_Pipeline_v1 E1; EKF-h = locked v8 params (sigma_e 1.5, sigma_a 10), hysteresis and alert thresholds unchanged (config ttc / v8.kf)",
            ),
            gt_box_variant="KITTI Tracking label_02 boxes of the GT tracks that carry B1 rows (all frames of the track), GT class; same filters; merged to the same GT rows on (seq, track_id, frame)",
        ),
        leakage=dict(
            manifest="protocols/v11_manifests/ttc_depth_leakage.json",
            manifest_sha256=sha256(LEAK_MANIFEST),
            hamming_max=leak["hamming_max"],
            margin_frames=leak["margin_frames"],
            counts=dict(
                b1=leak["b1"],
                k40={k: v for k, v in leak["k40"].items() if k != "pairs"},
            ),
            primary="leakage-free subset; 'all frames' is reported next to it",
        ),
        model=dict(
            DepthEKF="state [ln Z, d ln Z/dt]; measurement ln Z of FUc+R; R = hypot(kappa * sigma_head, floor)^2; process noise sa = clip(sigma_a / Z_prior, sa_min, sa_max) (config v8.kf); TTC = -1/rho; alpha_hat = exp(dt rho); r = (1 - alpha_hat)/dt feeds the same MiD / hysteresis code as EKF-h",
            HybridEKF="EKF-h state [ln box height, 1/TTC] (ScaleEKF transition, Q, gate) + nuisance offset c with ln Z = c - l; second measurement ln Z of FUc+R; deviation from the brief ('same state as DepthEKF'): a constant-velocity [ln Z, rho] state cannot take the box-height cue as a level measurement without an offset, and the ScaleEKF [l, r] state is the one EKF-h is validated on. With the depth measurement off it equals EKF-h exactly (unit test)",
            kappa_depth=KAPPA,
        ),
        tuning=dict(
            data="Tracking DEV sequences only, YOLO tracks, leakage-free DEV tracks (metric) - the head and the FUc fit were trained on KITTI Object train, whose near-duplicate frames would make the depth noise look smaller on DEV",
            grids=dev["grids"],
            n_configs=dict(depth=12, hybrid=9),
            selected=sel,
            rule=dev["rule"],
            dev_run=str(latest("v11_ttc_depth_dev").relative_to(PROJECT_DIR)).replace(
                "\\", "/"
            ),
            dev_rows=dev["rows"],
            ekf_h_dev_reference=dev["ekf_h_reference_all_frames"],
            not_retuned="hysteresis thresholds, warn/critical times, min_age, gates, EKF-h parameters",
        ),
        latency_dev=dict(
            run=str(latest("v11_ttc_depth_latency").relative_to(PROJECT_DIR)).replace(
                "\\", "/"
            ),
            **lat,
        ),
        metrics=dict(
            B1="v8.metrics / v8.paired_mid (scripts/75_ttc_kf.py): MiD = |ln(1 - dt r) - ln(1 - dt/TTC_gt_near)| x 1e4 on raw r, GT TTC in (dt, 10 s]; paired MiD over matched frames, bootstrap unit = GT track (seq, track_id), seed 17, 2000 resamples; TTC bins 0-3, 3-6, 6-20 s (scripts/80 ttc_bins); coverage; false events / hour from the hysteresis levels",
            K40="MiD = |ln tau_hat - ln tau_gt| x 1e4 per object (scripts/81 score), tau_hat = Z_t1/Z_t0 (FUc+R) on the oracle boxes of scripts/81 (frame-10 box from the mask, frame-11 box = mask warped by the GT flow): variant 'robust' = percentile 1-99 extents (box10/box11 of gt_objects), variant 'tight' = min/max extents; baselines: TPCV original mask 59.4 / box 71.5 (per-object predictions of results/v11_tpcv/objects.csv of the exp/v11-tpcv worktree, re-scored), box-ratio tau = h10/h11 of the same boxes, FUc (no residual); paired CI over objects with bootstrap unit = scene (S81.boot_ci, seed 17, 2000)",
            leakage_free_hours="frames of the eval sequences not within +-margin of a matched frame / fps / 3600",
        ),
        decision_rules=dict(
            D1="descriptive (B1-eval already used twice): DepthEKF - EKF-h paired MiD (est, CI95) on leakage-free tracks, YOLO tracks primary; all-frames and GT-box variant reported",
            D2="same for HybridEKF - EKF-h",
            D3="false events / hour (hysteresis) of DepthEKF / HybridEKF vs EKF-h, leakage-free and all frames; 'not worse' = value <= EKF-h; counts are tiny, descriptive",
            K1="K-40 objects: tau_hat = Z_t1/Z_t0 from FUc+R vs TPCV original (mask 59.4 / box 71.5), box-ratio and FUc; descriptive (K-40 used before)",
            claim_wording="'better than TPCV' only if the paired CI95 upper bound < 0 on the leakage-free K-40 objects; 'better than EKF-h' only if the paired CI95 upper bound < 0 on leakage-free B1-eval tracks AND false events / hour not worse; otherwise 'not shown'",
        ),
        code_sha256=code_hashes(),
        opening_rule="scripts/95 --phase eval runs once after this file and VAL_OPENED_v11_ttc_depth.json are committed and the tree is clean; nothing is retuned after the lock; negative results are kept",
    )
    dump(PROTO, proto)
    print("wrote", PROTO)


# ------------------------------------------------------------------ K-40
def k40_predictions(cfg, fit_off, fitd, models, ids):
    sf = SceneFlow15(root() / cfg["v10"]["sf15_dir"])
    objs = S81.gt_objects(sf, ids)
    rows, vkeys = [], {}
    calib = {}
    for i in ids:
        for line in (
            (sf.root / "training" / "calib_cam_to_cam" / f"{i:06d}.txt")
            .read_text()
            .splitlines()
        ):
            if line.startswith("P_rect_02:"):
                p = [float(x) for x in line.split()[1:]]
                calib[i] = dict(fx=p[0], cx=p[2], fy=p[5], cy=p[6])
    shapes = {i: sf.image(i, 10).shape[:2] for i in ids}
    boxes_tight = {}
    for o in objs:
        i = o["scene"]
        m = sf.obj_map(i) == o["obj"]
        fu, fw, fv = read_flow(sf.tr / "flow_occ" / f"{i:06d}_10.png")
        ys, xs = np.nonzero(m & fv)
        x2, y2 = xs + fu[ys, xs], ys + fw[ys, xs]
        boxes_tight[(i, o["obj"])] = (
            (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
            (x2.min(), y2.min(), x2.max() + 1, y2.max() + 1),
        )
    for j, o in enumerate(objs):
        i = o["scene"]
        Hh, Ww = shapes[i]
        for var, (b10, b11) in (
            ("robust", (o["box10"], o["box11"])),
            ("tight", boxes_tight[(i, o["obj"])]),
        ):
            for t, b in ((10, b10), (11, b11)):
                x1, y1, x2, y2 = (float(v) for v in b)
                x1, x2 = np.clip([x1, x2], 0, Ww)
                y1, y2 = np.clip([y1, y2], 0, Hh)
                rows.append(
                    dict(
                        j=j,
                        scene=i,
                        var=var,
                        t=t,
                        key=(i, t),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        cls="Car",
                        img_w=Ww,
                        img_h=Hh,
                        **calib[i],
                    )
                )
    df = pd.DataFrame(rows)
    load = lambda k: cv2.cvtColor(sf.image(*k), cv2.COLOR_BGR2RGB)  # noqa: E731
    hd = compute_head(df, load, fitd, models, cfg)
    cams = {
        i: str(camera_key(np.array([calib[i]["fy"]]), np.array([calib[i]["cy"]]))[0])
        for i in ids
    }
    return objs, hd, cams


def k40_score(cfg, objs, hd, cams, fit_off, leaky_scenes, ids, debug=False):
    gt = np.array([o["gt"] for o in objs])
    scenes = np.array([o["scene"] for o in objs])
    if debug:  # code-path debug on K-160 scenes: no TPCV per-object predictions exist there
        wt = pd.DataFrame(dict(scene=[o["scene"] for o in objs], obj=[o["obj"] for o in objs], gt=gt, original_mask=np.nan, original_box=np.nan))
    else:
        wt = pd.read_csv(tpcv_objects_csv())
    key = {(r.scene, r.obj): r for r in wt.itertuples()}
    tp = {
        m: np.array(
            [getattr(key[(o["scene"], o["obj"])], f"original_{m}") for o in objs]
        )
        for m in ("mask", "box")
    }
    gt_chk = float(
        np.max(np.abs(np.array([key[(o["scene"], o["obj"])].gt for o in objs]) - gt))
    )
    preds = {"TPCV-orig-mask": tp["mask"], "TPCV-orig-box": tp["box"]}
    for var in ("robust", "tight"):
        d = hd[hd["var"] == var]
        a, b = d[d.t == 10].sort_values("j"), d[d.t == 11].sort_values("j")
        preds[f"FUc+R-{var}"] = b.logz.to_numpy() - a.logz.to_numpy()
        preds[f"FUc-{var}"] = np.log(b.z_fuc.to_numpy()) - np.log(a.z_fuc.to_numpy())
        h10, h11 = (a.y2 - a.y1).to_numpy(), (b.y2 - b.y1).to_numpy()
        preds[f"box-ratio-{var}"] = np.log(h10 / h11)
    clean = ~np.isin(scenes, list(leaky_scenes))
    res, paired = {}, {}
    for subset, msk in (("all", np.ones(len(objs), bool)), ("clean", clean)):
        res[subset] = {m: S81.score(p[msk], gt[msk]) for m, p in preds.items()}
        for a in ("FUc+R-robust", "FUc+R-tight"):
            for b in (
                "TPCV-orig-mask",
                "TPCV-orig-box",
                "box-ratio-robust",
                "box-ratio-tight",
                "FUc-robust",
                "FUc-tight",
            ):
                if not np.isfinite(preds[b][msk]).any():  # debug only (no TPCV predictions on K-160)
                    continue
                paired[f"{subset}:{a}_minus_{b}"] = S81.boot_ci(
                    preds[a][msk], preds[b][msk], gt[msk], scenes[msk], N_BOOT, SEED
                )
    cam_info = {
        str(i): dict(
            camera=cams[i],
            train_offset=(fit_off.get(cams[i], {}) or {}).get("offset"),
            in_train=cams[i] in fit_off,
        )
        for i in ids
    }
    off_obj = {
        "objects_with_train_offset": int(
            sum(cam_info[str(o["scene"])]["in_train"] for o in objs)
        ),
        "objects": len(objs),
    }
    return dict(
        results=res,
        paired=paired,
        n_objects=len(objs),
        n_clean=int(clean.sum()),
        tpcv_gt_max_abs_diff=gt_chk,
        offsets=off_obj,
        cameras=cam_info,
    ), preds


def tpcv_objects_csv():
    """Per-object K-40 predictions of the original TPCV checkpoint: the worktree of branch exp/v11-tpcv (env DTT_TPCV_OBJECTS overrides)."""
    import os

    if os.environ.get("DTT_TPCV_OBJECTS"):
        return Path(os.environ["DTT_TPCV_OBJECTS"])
    wt = None
    for line in git("worktree", "list", "--porcelain").splitlines():
        if line.startswith("worktree "):
            wt = line[9:]
        if line.strip() == "branch refs/heads/exp/v11-tpcv":
            return Path(wt) / "results" / "v11_tpcv" / "objects.csv"
    raise FileNotFoundError("no worktree on exp/v11-tpcv; set DTT_TPCV_OBJECTS")


def md_table(rows, head):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        + ["| " + " | ".join(r) + " |" for r in rows]
    )


def phase_eval(cfg, debug=False):
    if debug:
        dv = json.loads((latest("v11_ttc_depth_dev") / "dev.json").read_text())
        proto = dict(tuning=dict(selected=dv["selected"]), inputs=dict(offsets_provenance=dv["offsets_provenance"]), code_sha256={}, leakage=dict(manifest_sha256=sha256(LEAK_MANIFEST)), latency_dev=json.loads((latest("v11_ttc_depth_latency") / "latency.json").read_text()))
    else:
        proto = json.loads(PROTO.read_text())
    why = None
    if not LOCK.exists():
        why = "VAL_OPENED_v11_ttc_depth.json missing"
    dirty = [
        l
        for l in git("status", "--porcelain").splitlines()
        if l.strip() and not l.startswith("?? .claude/")
    ]
    if not why and dirty:
        why = "working tree not clean: " + "; ".join(dirty)
    for f in (LOCK, PROTO):
        if (
            not why
            and not git(
                "log", "-1", "--format=%H", "--", str(f.relative_to(PROJECT_DIR))
            ).strip()
        ):
            why = f"{f.name} not committed"
    if not why:
        for rel, h in proto["code_sha256"].items():
            if sha256(PROJECT_DIR / rel) != h:
                why = f"{rel} changed since the lock"
        if sha256(LEAK_MANIFEST) != proto["leakage"]["manifest_sha256"]:
            why = "leakage manifest changed since the lock"
    if why and not debug:
        sys.exit("REFUSED: " + why)
    t0 = time.time()
    kf, tcfg = cfg["v8"]["kf"], cfg["ttc"]
    eseqs = kf["dev_sequences"] if debug else kf["eval_sequences"]  # debug = code-path check on DEV sequences + K-160 scenes
    tag = "dev_dbg" if debug else "eval"
    dt = 1.0 / tcfg["fps"]
    leak = json.loads(LEAK_MANIFEST.read_text())
    excl = expand(
        {(s, f) for s, fl in leak["matched_tracking_frames"].items() for f in fl}
    )
    S, fit = setup_all(cfg)
    p2, models = load_heads()
    fitd, prov = common(cfg, S, fit, kf["dev_sequences"] + kf["eval_sequences"])
    got = {k: v["offset"] for k, v in prov.items()}
    want = {k: v["offset"] for k, v in proto["inputs"]["offsets_provenance"].items()}
    assert got.keys() == want.keys() and all(abs(got[k] - want[k]) < 1e-9 for k in got), f"tracking offsets differ from the lock: {got} vs {want}"
    sel = proto["tuning"]["selected"]
    ekf_p = ekf_params(cfg)
    specs = specs_for(
        ekf_p, dt, {"DepthEKF": sel["depth"]}, {"HybridEKF": sel["hybrid"]}
    )
    near = near_table(eseqs)
    out = dict(
        protocol_commit=git(
            "log", "-1", "--format=%H", "--", "protocols/protocol_v11_ttc_depth.json"
        ).strip(),
        B1={},
    )
    for src, idcol in (("yolo", "yolo_id"), ("gt", "track_id")):
        hd = head_tracking(src, eseqs, fitd, models, cfg, near, tag)
        tabs, hours = build_tabs(hd, eseqs, specs, cfg, near, idcol)
        ctabs, chours = clean_tabs(tabs, excl, eseqs, tcfg)
        out["B1"][src] = dict(
            hours=hours,
            hours_clean=chours,
            all_frames=evaluate(tabs, cfg, hours),
            leakage_free=evaluate(ctabs, cfg, chours),
            head_stats=dict(
                n_boxes=int(len(hd)),
                sigma_head_median=float(hd.sig.median()),
                r_hat_abs_median=float(hd.r_hat.abs().median()),
            ),
        )
        print(f"B1 {src}: done {time.time() - t0:.0f}s", flush=True)
    # K-40
    fit_off = fit["offsets"]
    kids = k160_ids()[:20] if debug else k40_ids()
    objs, hk, cams = k40_predictions(
        cfg,
        fit_off,
        dict(near=dict(H=fit["H"], offsets=fit_off, cue_params=fit["cue_params"])),
        models,
        kids,
    )
    k40, preds = k40_score(
        cfg,
        objs,
        hk,
        cams,
        {k: v for k, v in fit_off.items() if v["used"]},
        set() if debug else set(leak["k40"]["scenes_leaky"]),
        kids,
        debug,
    )
    out["K40"] = k40
    out["decision"] = decide(out)
    out["selected_config"] = sel
    out["latency_dev"] = proto.get("latency_dev")
    out["leakage_counts"] = dict(b1=leak["b1"], k40={k: v for k, v in leak["k40"].items() if k != "pairs"})
    run = out_dir(cfg, "v11_ttc_depth_DEBUG_dev" if debug else "v11_ttc_depth")
    pd.DataFrame(
        dict(
            scene=[o["scene"] for o in objs],
            obj=[o["obj"] for o in objs],
            gt=[o["gt"] for o in objs],
            **preds,
        )
    ).to_csv(run / "k40_objects.csv", index=False)
    out["_meta"] = dict(
        argv=sys.argv,
        git=git("rev-parse", "HEAD").strip(),
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seconds=time.time() - t0,
        config_sha256=cfg["_sha256"],
    )
    dump(run / "results.json", out)
    (run / "results.md").write_text(render_md(out), encoding="utf-8")
    print(render_md(out))
    print("wrote", run)


def decide(out):
    d = {}
    for src in ("yolo", "gt"):
        for sub in ("leakage_free", "all_frames"):
            r = out["B1"][src][sub]
            for m, key in (("DepthEKF", "D1"), ("HybridEKF", "D2")):
                p = r[m]["paired_mid_minus_EKF-h"]
                fa, ref = (
                    r[m]["hyst"]["false_events_per_hour"],
                    r["EKF-h"]["hyst"]["false_events_per_hour"],
                )
                d[f"{key}:{src}:{sub}"] = dict(
                    est=p["est"],
                    ci95=p["ci95"],
                    ci_upper_below_0=bool(p["ci95"][1] < 0),
                    n=p["n"],
                    n_tracks=p["n_tracks"],
                    false_events_per_hour=fa,
                    ekf_h_false_events_per_hour=ref,
                    fa_not_worse=bool(fa <= ref),
                )
    for sub in ("clean", "all"):
        for v in ("robust", "tight"):
            for b in ("TPCV-orig-mask", "TPCV-orig-box"):
                p = out["K40"]["paired"].get(f"{sub}:FUc+R-{v}_minus_{b}")
                if p is None:  # debug only
                    continue
                d[f"K1:{sub}:FUc+R-{v}_minus_{b}"] = dict(
                    est=p["est"],
                    ci95=p["ci95"],
                    ci_upper_below_0=bool(p["ci95"][1] < 0),
                    n=p["n"],
                )
    return d


def render_md(o):
    L = [
        "# v11 step 3a: TTC from depth (FUc+R)",
        "",
        f"protocol commit {o['protocol_commit']}",
        "",
    ]
    for src in ("yolo", "gt"):
        for sub in ("leakage_free", "all_frames"):
            r = o["B1"][src][sub]
            L += [
                f"## B1-eval, {src} boxes, {sub.replace('_', ' ')} (hours {o['B1'][src]['hours_clean' if sub == 'leakage_free' else 'hours']:.4f})",
                "",
            ]
            rows = []
            for m, v in r.items():
                p = v.get("paired_mid_minus_EKF-h")
                bins = v["tsttc_bins"]
                rows.append(
                    [
                        m,
                        f"{v['mid_mean']:.1f}",
                        f"{v['mid_median']:.1f}",
                        f"{v['coverage']:.3f}",
                        str(v["n_approach"]),
                        f"{p['est']:.1f} [{p['ci95'][0]:.1f}, {p['ci95'][1]:.1f}]"
                        if p
                        else "-",
                        " / ".join(
                            f"{b}:{bins[b]['mid_mean']:.0f}(n{bins[b]['n']})"
                            for b in bins
                        ),
                        f"{v['jitter_sd_dr']:.3f}",
                        f"{v['hyst']['false_events_per_hour']:.1f}",
                        f"{v['hyst']['detected_windowed']}/{v['hyst']['gt_events']}",
                        str(v["hyst"]["onset_delay_warning_median_s"]),
                    ]
                )
            L += [
                md_table(
                    rows,
                    [
                        "method",
                        "MiD",
                        "MiD med",
                        "cov",
                        "n appr",
                        "paired dMiD vs EKF-h [CI95]",
                        "MiD by TTC bin",
                        "jitter",
                        "FA/h",
                        "events",
                        "warn delay s",
                    ],
                ),
                "",
            ]
    k = o["K40"]
    for sub in ("clean", "all"):
        L += [
            f"## K-40 objects ({sub}: n = {k['n_clean'] if sub == 'clean' else k['n_objects']})",
            "",
        ]
        rows = [
            [
                m,
                f"{v['mid_mean']:.1f}",
                f"{v['mid_median']:.1f}",
                " / ".join(
                    f"{b}:{x['mid_mean']:.0f}(n{x['n']})"
                    for b, x in v["by_ttc_bin"].items()
                ),
            ]
            for m, v in k["results"][sub].items()
        ]
        L += [md_table(rows, ["method", "MiD", "median", "by TTC bin"]), ""]
        rows = [
            [
                n.split(":", 1)[1],
                f"{p['est']:.1f} [{p['ci95'][0]:.1f}, {p['ci95'][1]:.1f}]",
                str(p["n"]),
            ]
            for n, p in k["paired"].items()
            if n.startswith(sub + ":")
        ]
        L += [md_table(rows, ["paired (a - b)", "dMiD [CI95]", "n"]), ""]
    lat = o.get("latency_dev")
    if lat:
        L += ["## Latency (1 CPU thread, DEV images, per detection)", "", md_table([[k, f"{lat[k]['mean_ms']:.3f}", f"{lat[k]['median_ms']:.3f}", f"{lat[k]['p95_ms']:.3f}"] for k in ("crop_geom_fuc", "head_int8_s17", "ekf_depth", "ekf_hybrid", "ekf_h", "total")], ["stage", "mean ms", "median ms", "p95 ms"]), "", f"3-seed ensemble head estimate (total + 2 x head_int8_s17): {lat['total_ensemble3_est_mean_ms']:.3f} ms", ""]
    L += [
        "## Decision flags",
        "",
        "```",
        json.dumps(o["decision"], indent=1, default=jd),
        "```",
        "",
    ]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase", choices=["leakage", "dev", "latency", "lock", "eval"], required=True
    )
    ap.add_argument("--debug-dev", action="store_true", help="eval code-path check on DEV sequences + 20 K-160 scenes (no B1-eval / K-40 label is read)")
    a = ap.parse_args()
    cfg = load_config()
    if a.debug_dev:
        assert a.phase == "eval"
        return phase_eval(cfg, debug=True)
    {
        "leakage": phase_leakage,
        "dev": phase_dev,
        "latency": phase_latency,
        "lock": phase_lock,
        "eval": phase_eval,
    }[a.phase](cfg)


if __name__ == "__main__":
    main()
