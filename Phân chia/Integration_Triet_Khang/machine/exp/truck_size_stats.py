"""nuScenes per-instance H/W/L stats and merged vs split truck size priors (study E1).

Reads only metadata JSON (category, instance, sample_annotation). Does not open images.
nuScenes ``size`` is ``[width, length, height]`` metres (official wlh).
Priors are instance-weighted: one size per ``instance_token`` (median over its annotations).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CATEGORIES = (
    "vehicle.truck",
    "vehicle.trailer",
    "vehicle.construction",
    "vehicle.bus.rigid",
    "vehicle.bus.bendy",
    "vehicle.car",
)
# box_truck = vehicle.truck. container_rig = vehicle.trailer.
# nuScenes labels the tractor unit separately as vehicle.truck, not as part of the trailer.
GROUPS = {
    "box_truck": ("vehicle.truck",),
    "container_rig": ("vehicle.trailer",),
}
P0_CATEGORIES = ("vehicle.truck", "vehicle.trailer")

# Annotation-level mean [length, width, height] published as PointPillars nuScenes anchors.
# https://github.com/open-mmlab/mmdetection3d/blob/main/configs/pointpillars/pointpillars_hv_secfpn_sbn-all_8xb4-2x_nus-3d.py
PUBLISHED_MMDET3D_LWH = {
    "vehicle.car": (4.60718145, 1.95017717, 1.72270761),
    "vehicle.truck": (6.73778078, 2.4560939, 2.73004906),
    "vehicle.trailer": (12.01320693, 2.87427237, 3.81509561),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _dim_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("empty dimension sample")
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "mean": float(arr.mean()),
        "std": std,
        "p10": float(np.quantile(arr, 0.10)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def _size_stats(triples: list[tuple[float, float, float]]) -> dict:
    width = [row[0] for row in triples]
    length = [row[1] for row in triples]
    height = [row[2] for row in triples]
    return {"height_m": _dim_stats(height), "width_m": _dim_stats(width), "length_m": _dim_stats(length)}


def _bias_summary(heights: list[float], prior_h: float) -> dict:
    if prior_h <= 0:
        raise ValueError("prior height must be positive")
    bias = np.asarray(heights, dtype=float) / float(prior_h) - 1.0
    return {
        "n": int(bias.size),
        "prior_height_m": float(prior_h),
        "median": float(np.median(bias)),
        "p10": float(np.quantile(bias, 0.10)),
        "p90": float(np.quantile(bias, 0.90)),
    }


def _prior_from_triples(triples: list[tuple[float, float, float]]) -> dict:
    stats = _size_stats(triples)
    return {
        "n_instances": stats["height_m"]["n"],
        "length_m": stats["length_m"]["mean"],
        "width_m": stats["width_m"]["mean"],
        "height_m": stats["height_m"]["mean"],
        "sigma_m": stats["height_m"]["std"],
        "height_median_m": stats["height_m"]["median"],
        "width_std_m": stats["width_m"]["std"],
        "length_std_m": stats["length_m"]["std"],
    }


def load_instance_sizes(nuscenes_root: Path) -> dict:
    """Return per-instance median (w, l, h) and per-annotation rows for the study categories."""
    root = Path(nuscenes_root)
    categories = json.loads((root / "category.json").read_text(encoding="utf-8"))
    instances = json.loads((root / "instance.json").read_text(encoding="utf-8"))
    annotations = json.loads((root / "sample_annotation.json").read_text(encoding="utf-8"))
    name_of = {row["token"]: row["name"] for row in categories}
    category_of = {}
    for row in instances:
        name = name_of.get(row["category_token"])
        if name in CATEGORIES:
            category_of[row["token"]] = name
    by_instance: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    ann_by_cat: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    ann_lidar_by_cat: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    n_ann = 0
    for row in annotations:
        name = category_of.get(row["instance_token"])
        if name is None:
            continue
        size = row["size"]
        triple = (float(size[0]), float(size[1]), float(size[2]))
        by_instance[row["instance_token"]].append(triple)
        ann_by_cat[name].append(triple)
        if int(row.get("num_lidar_pts") or 0) > 0:
            ann_lidar_by_cat[name].append(triple)
        n_ann += 1
    per_instance: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for token, triples in by_instance.items():
        arr = np.asarray(triples, dtype=float)
        median = tuple(float(v) for v in np.median(arr, axis=0))
        per_instance[category_of[token]].append(median)
    return {
        "per_instance": per_instance,
        "per_annotation": ann_by_cat,
        "per_annotation_lidar": ann_lidar_by_cat,
        "n_annotations_kept": n_ann,
    }


def build_report(loaded: dict) -> dict:
    per_instance: dict[str, list] = loaded["per_instance"]
    categories = {}
    for name in CATEGORIES:
        triples = per_instance.get(name) or []
        if not triples:
            raise ValueError(f"no instances for {name}")
        categories[name] = _size_stats(triples)
    car_h = categories["vehicle.car"]["height_m"]["median"]
    car_l = categories["vehicle.car"]["length_m"]["median"]
    if not (1.2 <= car_h <= 2.2 and car_l > car_h):
        raise SystemExit(
            f"nuScenes size axis check failed (car median height {car_h}, length {car_l}); expected wlh"
        )
    group_triples = {
        group: [triple for name in names for triple in per_instance[name]]
        for group, names in GROUPS.items()
    }
    p0_triples = [triple for name in P0_CATEGORIES for triple in per_instance[name]]
    p0 = _prior_from_triples(p0_triples)
    p1 = {group: _prior_from_triples(triples) for group, triples in group_triples.items()}
    bias = {}
    for group, triples in group_triples.items():
        heights = [row[2] for row in triples]
        bias[group] = {
            "P0": _bias_summary(heights, p0["height_m"]),
            "P1": _bias_summary(heights, p1[group]["height_m"]),
        }
    cross = {}
    lidar_rows = loaded["per_annotation_lidar"]
    for name, published in PUBLISHED_MMDET3D_LWH.items():
        rows = lidar_rows.get(name) or []
        if not rows:
            continue
        arr = np.asarray(rows, dtype=float)
        # stored w, l, h; published l, w, h
        ours = (float(arr[:, 1].mean()), float(arr[:, 0].mean()), float(arr[:, 2].mean()))
        cross[name] = {
            "filter": "num_lidar_pts > 0, per annotation",
            "n": int(arr.shape[0]),
            "ours_lwh_mean": ours,
            "published_lwh_mean": published,
            "abs_delta_m": [abs(a - b) for a, b in zip(ours, published)],
            "source": "mmdetection3d pointpillars_hv_secfpn_sbn-all_8xb4-2x_nus-3d.py anchor sizes",
        }
    return {
        "schema": "truck-prior-v1",
        "size_order": "nuScenes sample_annotation.size = [width_m, length_m, height_m]",
        "aggregation": "per instance median over annotations; priors use that one sample per instance",
        "note": "container_rig is vehicle.trailer. nuScenes labels the tractor separately as vehicle.truck.",
        "n_annotations_in_categories": loaded["n_annotations_kept"],
        "categories_per_instance": categories,
        "groups": {group: _size_stats(triples) for group, triples in group_triples.items()},
        "priors": {"P0": p0, "P1": p1},
        "bias_h_true_over_h_prior_minus_1": bias,
        "published_crosscheck": cross,
    }


def write_report(nuscenes_root: Path, out_path: Path) -> dict:
    root = Path(nuscenes_root)
    out = Path(out_path)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    inputs = {
        name: sha256_file(root / name)
        for name in ("category.json", "instance.json", "sample_annotation.json")
    }
    loaded = load_instance_sizes(root)
    report = build_report(loaded)
    report["input_sha256"] = inputs
    report["nuscenes_root"] = str(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuscenes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = write_report(args.nuscenes, args.out)
    p0 = report["priors"]["P0"]
    print(
        f"instances truck={report['categories_per_instance']['vehicle.truck']['height_m']['n']} "
        f"trailer={report['categories_per_instance']['vehicle.trailer']['height_m']['n']} "
        f"P0_H={p0['height_m']:.4f} wrote {args.out}"
    )


if __name__ == "__main__":
    main()
