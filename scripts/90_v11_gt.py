"""v11 step 0: LiDAR GT (DistFormer style) + near-face GT of every KITTI Object label, split table, and the
leakage audit (dHash of 3DOP val images vs KITTI Tracking training images).

  /d/adas_work/.venv/Scripts/python.exe scripts/90_v11_gt.py [--skip-leakage]
Output: outputs/<utc>_v11_gt/{objects.csv, summary.json, leakage.json, leakage_pairs.csv, dhash_*.npy}"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of, write_json
from dtt.confirm import dhash_gray  # noqa: F401  (same arithmetic as split.dhash)
from dtt.split import _POPCOUNT, dhash
from dtt.v11.gt_lidar import DISTFORMER_CLASSES, N_MIN, df_filter_masks, distformer_mask, frame_objects, rel_gap

SPLIT_DIR = PROJECT_DIR / "protocols" / "split_3dop"
Q = (0.5, 0.95)
PAPER_QUOTES = {
    "classes": "pedestrians, cars, and cyclists, are present.  (Sec. 4.1)",
    "gt_distance": "n-th depth point where n=0.1⋅(number of points)  (App. C)",
    "dontcare": "remove objects marked with the Don't Care class  (App. C)",
    "negative": "objects with a negative distance from the training set  (App. C)",
    "not_stated": "no occlusion/truncation/difficulty filter, no distance cutoff, no minimum LiDAR point count found in the text",
}


def stats(s: pd.Series) -> dict:
    s = s.dropna()
    return dict(n=int(len(s)), median=float(s.median()) if len(s) else None, p95=float(s.quantile(0.95)) if len(s) else None)


def leakage(cfg, val_ids, train_ids, obj_dir, trk_dir, run) -> dict:
    hmax = cfg["dup_check"]["hamming_max"]
    seqs = sorted(p.name for p in (trk_dir / "image_02").iterdir() if p.is_dir())
    trk_files = [(s, f) for s in seqs for f in sorted((trk_dir / "image_02" / s).glob("*.png"))]
    th = np.stack([dhash(f) for _, f in trk_files])
    np.save(run / "dhash_tracking.npy", th)
    out = {"hamming_max": hmax, "n_tracking_images": len(trk_files), "tracking_sequences": seqs}
    pairs = []
    for name, ids in (("val", val_ids), ("train", train_ids)):
        h = np.stack([dhash(obj_dir / "image_2" / f"{i}.png") for i in ids])
        np.save(run / f"dhash_object_{name}.npy", h)
        hit = {}
        for s in range(0, len(h), 128):
            d = _POPCOUNT[h[s : s + 128, None, :] ^ th[None, :, :]].sum(axis=2)   # (c, M)
            for k, j in zip(*np.nonzero(d <= hmax)):
                pairs.append((name, ids[s + k], trk_files[j][0], trk_files[j][1].stem, int(d[k, j])))
                hit[ids[s + k]] = True
        sub = [p for p in pairs if p[0] == name]
        out[name] = dict(n_images=len(ids), n_with_near_duplicate=len(hit), n_pairs=len(sub),
                         sequences=sorted({p[2] for p in sub}),
                         images_per_sequence={s: len({p[1] for p in sub if p[2] == s}) for s in sorted({p[2] for p in sub})})
    pd.DataFrame(pairs, columns=["split", "object_image", "tracking_seq", "tracking_frame", "hamming"]).to_csv(run / "leakage_pairs.csv", index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-leakage", action="store_true")
    ap.add_argument("--name", default="v11_gt", help="output folder suffix (A1 re-run: v11_gt_A1)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames only")
    a = ap.parse_args()
    cfg = load_config()
    obj_dir, trk_dir = path_of(cfg, "kitti_object_v11"), path_of(cfg, "kitti_tracking_v11")
    ids = {s: (SPLIT_DIR / f"{s}.txt").read_text().split() for s in ("train", "val")}
    split_of = {i: s for s, L in ids.items() for i in L}
    frames = sorted(p.stem for p in (obj_dir / "label_2").glob("*.txt"))
    if a.limit:
        frames = frames[: a.limit]
    run = out_dir(cfg, a.name)
    rows = []
    for k, fr in enumerate(frames):
        rows += frame_objects(fr, obj_dir)
        if k % 500 == 0:
            print(k, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["split"] = df.image_id.map(split_of).fillna("none")
    df["gap_rel"] = rel_gap(df)
    df["flag_few_points"] = df.n_points < N_MIN
    df["distformer"] = distformer_mask(df)
    for k, v in df_filter_masks(df).items():          # amendment A1 filters on df_exact
        df[k] = v
    df.to_csv(run / "objects.csv", index=False)

    summ = dict(
        n_frames=len(frames), n_objects=len(df), n_min_points=N_MIN, percentile=10,
        frames_in_split=dict(train=len(ids["train"]), val=len(ids["val"]), in_neither=int(sum(f not in split_of for f in frames))),
        counts_per_class_per_split={s: df[df.split == s].type.value_counts().to_dict() for s in ("train", "val", "none")},
        flagged_lt_nmin=dict(total=int(df.flag_few_points.sum()), per_split=df[df.flag_few_points].split.value_counts().to_dict(),
                             per_class=df[df.flag_few_points].type.value_counts().to_dict(), zero_points=int((df.n_points == 0).sum())),
        distformer_filter=dict(classes=DISTFORMER_CLASSES, quotes_from_paper=PAPER_QUOTES, source="https://ar5iv.labs.arxiv.org/html/2401.03191",
                               implemented="type in {Car,Pedestrian,Cyclist}; n_points>=1; lidar_p10>0; box-centre z>0; no occlusion/truncation/range/min-point rule (none stated; "
                                           f"N_MIN={N_MIN} is only a flag)",
                               inferred="n_points>=1 (cannot have a LiDAR GT without points); p10 via np.percentile (paper: n=0.1*N-th sorted depth; lidar_nth column has that variant)",
                               counts_per_class_per_split={s: df[(df.split == s) & df.distformer].type.value_counts().to_dict() for s in ("train", "val")}),
    )
    both = df[(df.df_exact > 0) & (df.lidar_p10 > 0)]
    summ["df_exact"] = dict(
        n_positive=int((df.df_exact > 0).sum()), n_empty=int((df.df_exact == -1).sum()), n_nonpositive_nonempty=int(((df.df_exact <= 0) & (df.df_exact != -1)).sum()),
        counts_per_class_per_split={k: {s: df[(df.split == s) & df[k]].type.value_counts().to_dict() for s in ("train", "val")} for k in ("df_code", "df_paper3", "car_only")},
        rel_diff_vs_lidar_p10=stats((both.df_exact - both.lidar_p10).abs() / both.lidar_p10),
        signed_median_df_minus_p10_m=float((both.df_exact - both.lidar_p10).median()),
        n_points_df_equals_n_points=float((df.n_points_df == df.n_points).mean()))
    good = df[(df.n_points >= N_MIN) & (df.z_near > 0)]
    summ["lidar_p10_vs_near_face_rel_gap"] = dict(
        definition=f"|lidar_p10 - z_near| / z_near over objects with n_points>={N_MIN}",
        all=stats(good.gap_rel), per_class={c: stats(g.gap_rel) for c, g in good.groupby("type")},
        per_split={s: stats(g.gap_rel) for s, g in good.groupby("split")},
        distformer_val=stats(good[good.distformer & (good.split == "val")].gap_rel),
        signed_median_lidar_minus_near_m=float((good.lidar_p10 - good.z_near).median()),
        signed_median_lidar_minus_center_m=float((good.lidar_p10 - good.z_center).median()))
    if not a.skip_leakage:
        summ["leakage"] = leakage(cfg, ids["val"], ids["train"], obj_dir, trk_dir, run)
        (run / "leakage.json").write_text(json.dumps(summ["leakage"], indent=2))
    write_json(run / "summary.json", summ, cfg, n_samples=len(df))
    print(run)
    print(json.dumps({k: v for k, v in summ.items() if k != "distformer_filter"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
