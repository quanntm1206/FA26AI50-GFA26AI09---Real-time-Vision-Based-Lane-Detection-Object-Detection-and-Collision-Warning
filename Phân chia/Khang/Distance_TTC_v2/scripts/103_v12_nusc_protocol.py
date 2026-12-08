"""v12 part A step 7: write protocols/v12_nusc_scenes.json (scene lists, split source, file counts, sha256 of the GT / cache files).

  python scripts/103_v12_nusc_protocol.py --gt outputs/<utc>_v12_nusc_gt --cache outputs/<utc>_v12_nusc_cache [--devkit-version 1.2.0]
Pure bookkeeping: reads objects.csv / tracks.csv / sanity.json / cache summary; computes no method error."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "protocols" / "v12_nusc_scenes.json"
DEVKIT_REFS = {  # nuscenes-devkit 1.2.0, site-packages/nuscenes/...
    "scripts/export_kitti.py": {
        "default_camera": "L59 cam_name='CAM_FRONT' (one camera only); lidar_name='LIDAR_TOP' L60; image size hard-coded (1600, 900) L92",
        "gt_transform": "L117-136 boxes taken from the LIDAR_TOP sample_data (get_sample_data(lidar_token, BoxVisibility.NONE) L212): "
        "global -> ego pose AT LIDAR TIME -> lidar frame; then velo_to_cam = ego_to_cam(cam calibrated_sensor) @ lid_to_ego "
        "(L128-136) -> the camera/LiDAR timestamp offset is ignored; R0_rect = identity",
        "label_filters": "L223-226 keep only the 10 nuScenes detection classes (category_to_detection_name); "
        "L216-220 truncated=0.0 and occluded=0 for ALL objects ('cannot be exactly reproduced'); NO visibility filter, "
        "NO min-LiDAR-points filter; L234-235 drop a box only if project_kitti_box_to_image returns None",
        "gt_distance": "KITTI label location Z = box.center[2] of the box in the (unrectified == rectified) camera frame (utils/kitti.py L121-152, "
        "box_to_string L408-412): Z of the 3D box centre (bottom-centre shift is along y only, Z unchanged)",
    },
    "utils/kitti.py": {
        "box_nuscenes_to_kitti": "L121-152 (rotate by kitti_to_nu_lidar_inv, velo_to_cam rot/trans, +h/2 along y)",
        "project_kitti_box_to_image": "L155-192: corners with Z>0 only (L173; no clipping at the camera plane), tight min/max of projected corners, "
        "crop to image (L182-186; note the y1 crop uses imsize[0], a devkit typo), None if the cropped box is empty",
    },
    "eval/detection/utils.py": {
        "category_to_detection_name": "L7-34: barrier, bicycle, bus (bendy+rigid), car, construction_vehicle, motorcycle, pedestrian "
        "(adult/child/construction_worker/police_officer), traffic_cone, trailer, truck; everything else -> None",
    },
}


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    gt, ca = Path(a.gt).resolve(), Path(a.cache).resolve()
    sp = json.loads(
        (REPO / "protocols" / "v12_nusc_splits_official.json").read_text(
            encoding="utf-8"
        )
    )
    slim = json.loads((gt / "slim_meta.json").read_text(encoding="utf-8"))
    summ = json.loads((gt / "summary.json").read_text(encoding="utf-8"))
    san = json.loads((gt / "sanity.json").read_text(encoding="utf-8"))
    csum = json.loads((ca / "summary.json").read_text(encoding="utf-8"))
    o = pd.read_csv(gt / "objects.csv")
    t = pd.read_csv(gt / "tracks.csv")
    im = pd.read_csv(ca / "images.csv")

    def scene_rows(names):
        rows = []
        for n in names:
            oo = o[o.scene == n]
            rows.append(
                dict(
                    scene=n,
                    location=slim["scenes"][n]["location"],
                    log=slim["scenes"][n]["log"],
                    n_keyframes=len(slim["scenes"][n]["samples"]),
                    n_sweeps=len(slim["sweeps"][n]),
                    n_objects=int(len(oo)),
                    n_objects_car_ped_cyc=int(
                        oo.kitti_cls.isin(["Car", "Pedestrian", "Cyclist"]).sum()
                    ),
                )
            )
        return rows

    split_of = {n: s for s in ("train", "val") for n in summ["scenes"][s]}
    doc = dict(
        schema="v12-nusc-scenes-v1",
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        status="PREPARED, NOT OPENED: no distance/TTC method has been scored on val scenes",
        use=dict(
            val="external test set (KITTI -> nuScenes); opened once under the locked protocol_v12.json",
            train="debug only (loader / pipeline checks), never used to tune",
        ),
        split_source=dict(
            file="protocols/v12_nusc_splits_official.json",
            function="nuscenes.utils.splits.create_splits_scenes",
            devkit="nuscenes-devkit",
            devkit_version=sp["devkit_version"],
            n_scenes_official=dict(train=len(sp["train"]), val=len(sp["val"])),
            availability_rule="a scene is used iff ALL its CAM_FRONT keyframes exist on disk (existence-based; only blob 01 extracted)",
            sha256_splits_file=sha256(
                REPO / "protocols" / "v12_nusc_splits_official.json"
            ),
        ),
        counts=dict(
            val=dict(
                n_scenes=len(summ["scenes"]["val"]),
                n_keyframes=summ["n_keyframes"]["val"],
                n_objects_projected_in_cam_front=summ["n_objects_by_split"]["val"],
                n_objects_car_ped_cyc=san["n_objects_eval_cls_by_split"]["val"],
                n_cam_sweeps=int(
                    sum(len(slim["sweeps"][n]) for n in summ["scenes"]["val"])
                ),
                n_tracks_rows=int((t.split == "val").sum()),
                n_ttc_defined=int(t[t.split == "val"].ttc_gt.notna().sum()),
            ),
            train=dict(
                n_scenes=len(summ["scenes"]["train"]),
                n_keyframes=summ["n_keyframes"]["train"],
                n_objects_projected_in_cam_front=summ["n_objects_by_split"]["train"],
                n_objects_car_ped_cyc=san["n_objects_eval_cls_by_split"]["train"],
                n_cam_sweeps=int(
                    sum(len(slim["sweeps"][n]) for n in summ["scenes"]["train"])
                ),
                n_tracks_rows=int((t.split == "train").sum()),
                n_ttc_defined=int(t[t.split == "train"].ttc_gt.notna().sum()),
            ),
        ),
        val_scenes=scene_rows(summ["scenes"]["val"]),
        train_scenes_debug_only=scene_rows(summ["scenes"]["train"]),
        files=dict(
            gt_dir=str(gt.relative_to(REPO)),
            cache_dir=str(ca.relative_to(REPO)),
            objects_csv=dict(
                path=str((gt / "objects.csv").relative_to(REPO)),
                rows=int(len(o)),
                sha256=sha256(gt / "objects.csv"),
            ),
            tracks_csv=dict(
                path=str((gt / "tracks.csv").relative_to(REPO)),
                rows=int(len(t)),
                sha256=sha256(gt / "tracks.csv"),
            ),
            slim_meta_json=dict(sha256=sha256(gt / "slim_meta.json")),
            sanity_json=dict(sha256=sha256(gt / "sanity.json")),
            cache=csum["sha256"],
            cache_images=int(len(im)),
            cache_images_by_split_kind=csum["by_kind_split"],
        ),
        models=dict(yolo=csum["yolo"], lane=csum["lane"]),
        class_mapping=dict(
            note="KITTI has no Van/Tram counterpart in nuScenes (vans/SUVs are vehicle.car); DistFormer classes = Car, Pedestrian, Cyclist",
            nuscenes_to_kitti_like={
                "vehicle.car": "Car",
                "vehicle.truck": "Truck",
                "vehicle.bus.*": "Bus",
                "vehicle.trailer": "Trailer",
                "vehicle.construction": "ConstrVeh",
                "human.pedestrian.{adult,child,construction_worker,police_officer}": "Pedestrian",
                "vehicle.bicycle, vehicle.motorcycle": "Cyclist (the vehicle box; attribute cycle.with_rider kept in objects.csv attrs)",
                "movable_object.barrier, traffic_cone, other categories": "Other",
            },
            bdd_to_kitti_like=csum["yolo"]["bdd_to_kitti"],
        ),
        gt_definitions=dict(
            camera="CAM_FRONT, image 1600x900, intrinsics per calibrated_sensor",
            rows="one per annotation whose 3D box projects into the image with positive clipped area",
            z_center="camera Z of the 3D box centre, camera frame at CAM_FRONT time (paper protocol: Li et al. 2022 via export_kitti.py)",
            z_center_lidartime="same but exactly the export_kitti convention (LiDAR-time ego pose + camera extrinsics)",
            df_exact="DistFormer-style: keyframe LIDAR_TOP points inside the 3D box (convex hull of 8 corners, as dtt.v11.gt_lidar), ascending global height, "
            "index int(0.1*N), camera Z of that point at CAM_FRONT time; -1 if empty",
            z_near="min over the 8 corners of camera Z (near face)",
            trunc="1 - clipped/unclipped area of the tight 2D box (box edges clipped at Z=0.1 m)",
            ttc_gt="Z_near_smooth / closing speed; Z_near_j taken in the camera frame of keyframe j; local LS fit over <=5 consecutive keyframes (quadratic if 5, "
            "linear if 3-4); defined only if closing speed >= 0.5 m/s and every near-face Z in the window > 0.1 m",
            ego_speed="can_bus pose |vel| (50 Hz) interpolated; cross-checks vehicle_monitor (km/h) and ego_pose finite difference",
        ),
        camera=dict(
            camera_height_m=san["camera_height_m"],
            horizon_row_median_px=san["horizon_row"],
            cy_median_px=san["cy_median"],
            fx_median_px=san["fx_median"],
        ),
        devkit_reference=DEVKIT_REFS,
        sanity=dict(
            frac_empty_lidar_all=san["gaps_all_rows"]["ALL/all"]["frac_empty_lidar"],
            z_center_minus_lidartime_median_abs_m=san[
                "z_center_minus_lidartime_median_abs"
            ],
            tracks={
                k: v
                for k, v in san["tracks"].items()
                if k.startswith("static_dzdt_smooth") or k.startswith("ttc_smooth_vs")
            },
        ),
    )
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(
        "wrote",
        a.out,
        "val scenes",
        doc["counts"]["val"]["n_scenes"],
        "train scenes",
        doc["counts"]["train"]["n_scenes"],
    )


if __name__ == "__main__":
    main()
