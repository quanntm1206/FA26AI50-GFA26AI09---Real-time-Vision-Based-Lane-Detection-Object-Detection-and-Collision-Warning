"""v13: Argoverse 2 ground truth in the v12 nuScenes table format (src/dtt/v13/av2.py). NO distance/TTC method is evaluated here.

  python scripts/134_v13_av2_gt.py [--n-overlays 12]

Input: protocols/v13_av2_logs.json (scripts/133). Output: outputs/<utc>_v13_av2_gt/{objects.csv, tracks.csv, slim_meta.json,
splits.json, summary.json, overlays/*.jpg}. slim_meta.json / splits.json feed scripts/101_v12_nusc_cache.py (detector + lane cache):
  python scripts/101_v12_nusc_cache.py --slim <gt>/slim_meta.json --splits val --splits-file <gt>/splits.json --root <av2 val root>"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of  # noqa: E402
from dtt.v13 import av2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-overlays", type=int, default=12)
    a = ap.parse_args()
    cfg = load_config()
    root = path_of(cfg, "argoverse2") / "sensor" / "val"
    logs = json.loads((PROJECT_DIR / "protocols" / "v13_av2_logs.json").read_text())[
        "logs"
    ]
    out = out_dir(cfg, "v13_av2_gt")
    objs, slim = [], dict(scenes={}, samples={}, sd={}, sweeps={})
    for lg in logs:
        rows, ims = av2.log_tables(root / lg, lg)
        objs += rows
        keys = [r for r in ims if r[2] == "key"]
        slim["scenes"][lg] = dict(samples=[f"S_{r[0]}" for r in keys])
        for r in keys:
            slim["samples"][f"S_{r[0]}"] = dict(cam_sd=r[0])
        slim["sweeps"][lg] = [r[0] for r in ims if r[2] == "sweep"]
        for r in ims:
            slim["sd"][r[0]] = dict(file=r[1], ts=r[3] // 1000)
        print(
            f"{lg}: {len(rows)} objects, {len(keys)} keyframes, {len(ims)} images",
            flush=True,
        )
    o = pd.DataFrame(objs)
    t = av2.track_rows(o)
    o.to_csv(out / "objects.csv", index=False)
    o[
        [
            "ann_token",
            "instance_token",
            "sample_token",
            "scene",
            "split",
            "timestamp",
            "kitti_cls",
            "z_near",
        ]
    ].merge(t, on="ann_token").to_csv(out / "tracks.csv", index=False)
    (out / "slim_meta.json").write_text(json.dumps(slim))
    (out / "splits.json").write_text(json.dumps({"val": logs}))
    summ = dict(
        root=str(root),
        n_logs=len(logs),
        n_objects=int(len(o)),
        by_class=o.kitti_cls.value_counts().to_dict(),
        n_keyframes=int(sum(len(v["samples"]) for v in slim["scenes"].values())),
        n_images=len(slim["sd"]),
        n_with_ttc=int(t.ttc_gt.notna().sum()),
        image_size=sorted(set(zip(o.img_w, o.img_h))),
        intrinsics=o.groupby("scene")[["fx", "cx", "cy"]]
        .first()
        .describe()
        .loc[["min", "max"]]
        .to_dict(),
        z_near_median=float(o.z_near.median()),
        frac_lidar_support=float((o.n_pts_box > 0).mean()),
        note="df_exact column = z_near if num_interior_pts > 0 else 0 (no LiDAR downloaded); only a support flag",
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    ov = out / "overlays"
    ov.mkdir()
    rng = np.random.default_rng(17)
    for img in rng.choice(
        o.image.unique(), size=min(a.n_overlays, o.image.nunique()), replace=False
    ):
        im = cv2.imread(str(root / img))
        for r in o[o.image == img].itertuples():
            c = (0, 255, 0) if r.n_pts_box > 0 else (0, 0, 255)
            cv2.rectangle(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 3)
            cv2.putText(
                im,
                f"{r.kitti_cls[:3]} {r.z_near:.1f}",
                (int(r.x1), max(int(r.y1) - 6, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                c,
                2,
            )
        cv2.imwrite(
            str(ov / (Path(img).stem + ".jpg")), cv2.resize(im, None, fx=0.5, fy=0.5)
        )
    print(json.dumps(summ, indent=1, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
