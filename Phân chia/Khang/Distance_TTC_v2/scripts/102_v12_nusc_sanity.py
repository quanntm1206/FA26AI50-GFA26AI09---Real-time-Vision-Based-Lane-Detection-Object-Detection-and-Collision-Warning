"""v12 part A step 6: sanity checks of the nuScenes GT (NO method is evaluated): GT-vs-GT gaps by class and distance bin,
empty-LiDAR fraction, TTC-GT noise (smoothed vs finite difference, ego-speed cross-checks) and overlay images.

  python scripts/102_v12_nusc_sanity.py --gt outputs/<utc>_v12_nusc_gt [--n-overlays 20]
Output: <gt>/sanity.json, <gt>/overlays/*.png"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.v12 import nusc  # noqa: E402
from dtt.v11.gt_lidar import df_points_in_hull  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NUSC_ROOT = os.environ.get("NUSC_ROOT", str(REPO.parent / "data" / "nuScenes"))
BINS = [0, 10, 20, 30, 50, 1e9]  # B5: distance bins (m) on z_center
BIN_NAMES = ["0-10", "10-20", "20-30", "30-50", "50+"]
CLS_EVAL = list(nusc.DISTFORMER_CLASSES)
STATIC_SPEED = 0.3  # m/s: instance counted as static for the ego-speed cross-check
OVERLAY_COLORS = {
    "Car": (0, 200, 0),
    "Truck": (0, 160, 255),
    "Bus": (0, 160, 255),
    "Pedestrian": (0, 0, 255),
    "Cyclist": (255, 0, 255),
}


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else None


def gap_table(o):
    """signed gaps: a-c = z_center - z_near, b-c = df_exact - z_near (LiDAR-nonempty rows); by class x distance bin."""
    o = o.assign(
        bin=pd.cut(o.z_center, BINS, labels=BIN_NAMES, right=False),
        a_c=o.z_center - o.z_near,
        b_c=o.df_exact - o.z_near,
        b_a=o.df_exact - o.z_center,
    )
    ne = o[o.df_exact > 0]
    out = {}
    for name, g in [("ALL", o)] + [
        (c, o[o.kitti_cls == c]) for c in CLS_EVAL + ["Truck", "Bus"]
    ]:
        for b in BIN_NAMES + ["all"]:
            gg = g if b == "all" else g[g.bin == b]
            gn = gg[gg.df_exact > 0]
            if len(gg) == 0:
                continue
            out[f"{name}/{b}"] = dict(
                n=int(len(gg)),
                frac_empty_lidar=float((gg.df_exact <= 0).mean()),
                a_minus_c_median=q(gg.a_c, 50),
                a_minus_c_p90=q(gg.a_c, 90),
                b_minus_c_median=q(gn.b_c, 50),
                b_minus_c_p90=q(gn.b_c, 90),
                b_minus_a_median=q(gn.b_a, 50),
                b_minus_a_p10=q(gn.b_a, 10),
                b_minus_a_p90=q(gn.b_a, 90),
                rel_gap_a_vs_b_median=q(
                    (gn.z_center - gn.df_exact).abs() / gn.df_exact, 50
                ),
            )
    return out


def track_noise(t):
    t = t.copy()
    out = dict(
        n=int(len(t)),
        ttc_defined=int(t.ttc_gt.notna().sum()),
        by_fit_n={int(k): int(v) for k, v in t.fit_n.value_counts().items()},
    )
    st = t[
        (t.obj_speed < STATIC_SPEED)
        & t.dzdt_smooth.notna()
        & t.ego_speed_pose.notna()
        & (t.fit_n >= 5)
    ]
    for nm in ("dzdt_smooth", "dzdt_cent", "dzdt_back"):
        s = st[st[nm].notna()]
        out[f"static_{nm}_closing_minus_ego_speed_median_abs"] = q(
            (-s[nm] - s.ego_speed_pose).abs(), 50
        )
        out[f"static_{nm}_closing_minus_ego_speed_p90_abs"] = q(
            (-s[nm] - s.ego_speed_pose).abs(), 90
        )
    out["static_n"] = int(len(st))
    both = t[t.ttc_gt.notna() & t.ttc_cent.notna()]
    out["ttc_smooth_vs_central_fd_rel_diff_median"] = q(
        (both.ttc_gt - both.ttc_cent).abs() / both.ttc_gt, 50
    )
    out["ttc_smooth_vs_central_fd_rel_diff_p90"] = q(
        (both.ttc_gt - both.ttc_cent).abs() / both.ttc_gt, 90
    )
    out["ttc_defined_back"] = int(t.ttc_back.notna().sum())
    out["ttc_defined_cent"] = int(t.ttc_cent.notna().sum())
    # consistency between consecutive keyframes of the same instance: |dTTC| / TTC of the smoothed vs central-difference series
    for nm in ("ttc_gt", "ttc_cent", "ttc_back"):
        tt = t.sort_values(["instance_token", "timestamp"])
        d = tt.groupby("instance_token")[nm].diff().abs() / tt[nm]
        out[f"jitter_{nm}_median_rel_step"] = q(d, 50)
        out[f"jitter_{nm}_p90_rel_step"] = q(d, 90)
    out["ttc_gt_pctl_5_25_50_75_95"] = [q(t.ttc_gt, p) for p in (5, 25, 50, 75, 95)]
    out["frac_ttc_le_3s_of_defined"] = (
        float((t.ttc_gt.dropna() <= 3).mean()) if t.ttc_gt.notna().any() else None
    )
    e = t.drop_duplicates("sample_token")
    out["ego_speed_pose_vs_vm_median_abs"] = q(
        (e.ego_speed_pose - e.ego_speed_vm).abs(), 50
    )
    out["ego_speed_pose_vs_diff_median_abs"] = q(
        (e.ego_speed_pose - e.ego_speed_diff).abs(), 50
    )
    out["ego_speed_pose_missing_frac_keyframes"] = float(e.ego_speed_pose.isna().mean())
    return out


def render(meta, o_s, path):
    sd = meta.d["samples"][o_s.sample_token.iloc[0]]
    img = cv2.imread(str(Path(meta.root) / o_s.image.iloc[0]))
    K = meta.K(sd["cam_sd"])
    T = meta.T_cam_from_global(sd["cam_sd"])
    g_e, e_l = meta.T_ego_from_sd(sd["lid_sd"])
    pts_w = nusc.apply_T(
        g_e @ e_l,
        nusc.read_lidar(Path(meta.root) / meta.d["sd"][sd["lid_sd"]]["file"])[:, :3],
    )
    pc = nusc.apply_T(T, pts_w)
    ok = pc[:, 2] > 1.0
    proj = (K @ pc[ok].T).T
    uv = proj[:, :2] / proj[:, 2:3]
    for (u, v), z in zip(uv, pc[ok][:, 2]):
        if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
            c = cv2.applyColorMap(np.uint8([[min(255, z * 4)]]), cv2.COLORMAP_JET)[
                0, 0
            ].tolist()
            cv2.circle(img, (int(u), int(v)), 1, c, -1)
    for r in o_s.itertuples(index=False):
        a = meta.d["anns"][r.ann_token]
        cw = nusc.box_corners(a["t"], a["size"], a["r"])
        col = OVERLAY_COLORS.get(r.kitti_cls, (160, 160, 160))
        cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 2)
        inb = df_points_in_hull(pts_w, cw)
        pb = nusc.apply_T(T, pts_w[inb])
        pb = pb[pb[:, 2] > 0.5]
        if len(pb):
            uvb = (K @ pb.T).T
            uvb = uvb[:, :2] / uvb[:, 2:3]
            for u, v in uvb:
                cv2.circle(img, (int(u), int(v)), 3, (255, 255, 255), 1)
        if r.z_center < 45:
            txt = f"c{r.z_center:.1f} n{r.z_near:.1f} d{r.df_exact:.1f}"
            cv2.putText(
                img,
                txt,
                (int(r.x1), max(12, int(r.y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                col,
                1,
                cv2.LINE_AA,
            )
    cv2.putText(
        img,
        f"{sd['scene']} {o_s.split.iloc[0]}  c=z_center n=z_near d=df_exact (m); white rings = in-box LiDAR; colour = depth",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--root", default=NUSC_ROOT)
    ap.add_argument("--n-overlays", type=int, default=20)
    a = ap.parse_args()
    gt = Path(a.gt)
    o = pd.read_csv(gt / "objects.csv")
    t = pd.read_csv(gt / "tracks.csv")
    slim = json.loads((gt / "slim_meta.json").read_text(encoding="utf-8"))
    meta = nusc.Meta(slim, a.root)
    res = dict(
        n_objects=int(len(o)),
        n_keyframes_with_rows=int(o.sample_token.nunique()),
        n_objects_by_split_cls={
            f"{k[0]}/{k[1]}": int(v)
            for k, v in o.groupby(["split", "kitti_cls"]).size().items()
        },
        n_objects_det10_by_split=o[o.det10.notna()].groupby("split").size().to_dict(),
        n_objects_eval_cls_by_split=o[o.kitti_cls.isin(CLS_EVAL)]
        .groupby("split")
        .size()
        .to_dict(),
        trunc_gt_0_5_frac=float((o.trunc > 0.5).mean()),
        trunc_gt_0_frac=float((o.trunc > 0).mean()),
        z_center_nonpositive=int((o.z_center <= 0).sum()),
        z_near_nonpositive=int((o.z_near <= 0).sum()),
        z_center_minus_lidartime_median_abs=q(
            (o.z_center - o.z_center_lidartime).abs(), 50
        ),
        z_center_minus_lidartime_p90_abs=q(
            (o.z_center - o.z_center_lidartime).abs(), 90
        ),
        camera_height_m=dict(
            unique=sorted(o.cam_height.round(3).unique().tolist())[:20],
            n_unique=int(o.cam_height.nunique()),
            median=float(o.cam_height.median()),
        ),
        horizon_row=dict(
            median=float(o.horizon_row.median()),
            min=float(o.horizon_row.min()),
            max=float(o.horizon_row.max()),
        ),
        cy_median=float(o.cy.median()),
        fx_median=float(o.fx.median()),
        gaps_all_rows=gap_table(o[o.z_center > 0]),
        gaps_eval_subset_trunc_lt_0_3=gap_table(
            o[(o.z_center > 0) & (o.trunc < 0.3) & o.kitti_cls.isin(CLS_EVAL)]
        ),
        tracks=track_noise(t),
    )
    (gt / "sanity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    od = gt / "overlays"
    od.mkdir(exist_ok=True)
    rng = np.random.default_rng(17)
    pick = []
    for spl, n in (
        ("val", a.n_overlays // 2),
        ("train", a.n_overlays - a.n_overlays // 2),
    ):
        cand = (
            o[(o.split == spl) & (o.kitti_cls.isin(CLS_EVAL)) & (o.z_center < 40)]
            .groupby("sample_token")
            .size()
        )
        cand = cand[cand >= 3].index.to_numpy()
        pick += list(rng.choice(cand, size=min(n, len(cand)), replace=False))
    for i, st in enumerate(pick):
        render(
            meta,
            o[o.sample_token == st],
            od
            / f"{i:02d}_{o[o.sample_token == st].split.iloc[0]}_{slim['samples'][st]['scene']}_{st[:8]}.png",
        )
    print(
        json.dumps({k: v for k, v in res.items() if not k.startswith("gaps")}, indent=1)
    )
    print("gaps ALL/all", json.dumps(res["gaps_all_rows"]["ALL/all"]))
    print("overlays", len(pick), "->", od)


if __name__ == "__main__":
    main()
