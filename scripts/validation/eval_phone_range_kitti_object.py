#!/usr/bin/env python3
"""Phone size-prior range vs PC size cue on KITTI Object g1 val GT boxes (validation_protocol_v1 depth.phone_range).

Same boxes for every method: KITTI Object g1 val ids (adas-geodepth day_split, from dav2_size_v1/split_ids.json "test"),
objects Car/Van/Truck, truncated <= 0.3, occluded <= 1, box height >= 25 px, GT range 2-80 m (dav2_input_size protocol filters),
GT = camera-z of the nearest bottom corner of the 3D box (LiDAR-annotated).

Methods:
- phone_cam:   app RangeSizePrior (python port), bumper offset 0 (camera-relative, comparable with KITTI GT)
- phone_app:   same with the app default bumper offset 1.6 m (what the A73 app displays; biased on KITTI by design)
- pc_size_cue: runtime fusion hook FusionEngine._size_cue (size_prior_v1 + residual b_shape_ens_48, no vehicle type)
- pc_class_prior: same hook without residual (geometric class prior only)

Gate (protocol): AbsRel p50(phone_cam) <= AbsRel p50(pc_size_cue) + 0.02.
Run with PYTHONPATH="<adas-geodepth>/src:<wt_khang_proto>/src". Offline research analysis; not a safety system.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PROTO_ROOT = HERE.parents[2]
NOTE = "offline research analysis; not a real-vehicle safety system"
CLASS_MAP = {"Car": "car", "Van": "car", "Truck": "truck"}
BINS = [(0, 10), (10, 20), (20, 40), (40, 80)]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_p2(calib_text: str) -> tuple[float, float, float, float]:
    for line in calib_text.splitlines():
        if line.startswith("P2:"):
            v = [float(x) for x in line.split()[1:13]]
            return v[0], v[5], v[2], v[6]
    raise ValueError("P2 missing")


def png_size(path: Path) -> tuple[int, int]:
    # PNG IHDR: width/height big-endian at bytes 16..24 (header only, image not decoded)
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def metrics(pred: list[float], gt: list[float]) -> dict:
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    ok = np.isfinite(p) & (p > 0)
    if not ok.any():
        return {"n": 0, "coverage": 0.0}
    ar = np.abs(p[ok] - g[ok]) / g[ok]
    ratio = np.maximum(p[ok] / g[ok], g[ok] / p[ok])
    out = {
        "n": int(ok.sum()),
        "coverage": float(ok.mean()),
        "absrel_p50": float(np.median(ar)),
        "absrel_p90": float(np.percentile(ar, 90)),
        "absrel_mean": float(ar.mean()),
        "delta1": float((ratio < 1.25).mean()),
        "signed_median_log_ratio": float(np.median(np.log(p[ok] / g[ok]))),
        "mae_m": float(np.mean(np.abs(p[ok] - g[ok]))),
        "by_bin_absrel_p50": {},
    }
    for lo, hi in BINS:
        m = (g[ok] >= lo) & (g[ok] < hi) if hi != 80 else (g[ok] >= lo) & (g[ok] <= hi)
        out["by_bin_absrel_p50"][f"{lo}-{hi}"] = float(np.median(ar[m])) if m.any() else None
    return out


def camera_profile(cp_cls, fx, fy, cx, cy, w, h):
    return cp_cls(
        camera_id="kitti_object_p2", image_width=w, image_height=h, fx=fx, fy=fy, cx=cx, cy=cy,
        distortion_coefficients=(0.0, 0.0, 0.0, 0.0, 0.0), camera_height_m=1.65, camera_pitch_deg=0.0,
        camera_yaw_deg=0.0, camera_roll_deg=0.0, camera_offset_from_vehicle_center_m=0.0,
        calibration_method="kitti_calib_p2", calibration_error=0.0,
    )


def run(args) -> dict:
    from adas_baselines.lane.intrusion import CameraProfile
    from geodepth.integration.handoff_hook import FusionEngine, HookConfig, ResidualRuntime

    dav2 = _load_module("dav2_input_size_eval", Path(args.dav2_script))
    rsp = _load_module("range_size_prior", PROTO_ROOT / "src/adas_baselines/app/range_size_prior.py")
    phone = rsp.RangeSizePrior.from_path(args.phone_prior)
    pc_prior = json.loads(Path(args.pc_size_prior).read_text(encoding="utf-8"))
    residual = ResidualRuntime(json.loads(Path(args.pc_residual).read_text(encoding="utf-8")))
    cfg = HookConfig()

    ids = json.loads(Path(args.split_ids).read_text(encoding="utf-8"))["test"]
    root = Path(args.object_root)
    rows = []
    for sid in ids:
        img = root / "image_2" / f"{sid}.png"
        if not img.is_file():
            continue
        w, h = png_size(img)
        fx, fy, cx, cy = parse_p2((root / "calib" / f"{sid}.txt").read_text(encoding="utf-8"))
        cam = camera_profile(CameraProfile, fx, fy, cx, cy, w, h)
        eng_res = FusionEngine(pc_prior, cam, True, residual, None, cfg)
        eng_geo = FusionEngine(pc_prior, cam, True, None, None, cfg)
        for obj in dav2.load_eligible_objects(root / "label_2" / f"{sid}.txt"):
            cls = CLASS_MAP[obj["type"]]
            x1, y1, x2, y2 = obj["bbox"]
            det = {"broad_class": cls, "bbox_xyxy_px": [x1, y1, x2, y2]}
            pc = eng_res._size_cue(det, (w, h), 0)[0]
            geo = eng_geo._size_cue(det, (w, h), 0)[0]
            e0 = phone.estimate(cls, y2 - y1, fy, bumper_offset_m=0.0)
            e1 = phone.estimate(cls, y2 - y1, fy)
            rows.append({
                "id": sid, "type": obj["type"], "gt": float(obj["gt_longitudinal_m"]), "box_h": float(y2 - y1),
                "phone_cam": e0.range_m if e0 else float("nan"),
                "phone_app": e1.range_m if e1 else float("nan"),
                "pc_size_cue": float(pc.longitudinal_m) if pc.valid else float("nan"),
                "pc_class_prior": float(geo.longitudinal_m) if geo.valid else float("nan"),
            })
    gt = [r["gt"] for r in rows]
    methods = {m: metrics([r[m] for r in rows], gt) for m in ("phone_cam", "phone_app", "pc_size_cue", "pc_class_prior")}
    for m in methods:
        methods[m]["by_class_absrel_p50"] = {}
        for t in ("Car", "Van", "Truck"):
            sel = [r for r in rows if r["type"] == t]
            methods[m]["by_class_absrel_p50"][t] = metrics([r[m] for r in sel], [r["gt"] for r in sel]).get("absrel_p50")
    thr = methods["pc_size_cue"]["absrel_p50"] + 0.02
    gate = {"value": methods["phone_cam"]["absrel_p50"], "threshold": thr, "pass": methods["phone_cam"]["absrel_p50"] <= thr,
            "rule": "phone_cam AbsRel p50 <= pc_size_cue AbsRel p50 + 0.02 (same boxes)"}
    proto = Path(args.protocol)
    payload = {
        "schema": "validation-phone-range-kitti-object-v1",
        "protocol": str(proto), "protocol_sha256": hashlib.sha256(proto.read_bytes()).hexdigest(),
        "git_commit": args.git_commit, "split": "KITTI Object g1 val (day_split seed 17, test list)",
        "n_images": len({r["id"] for r in rows}), "n_objects": len(rows), "methods": methods, "gate": gate, "note": NOTE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phone_range_kitti_object.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}) + "\n")
    lines = ["# Phone range vs PC size cue — KITTI Object g1 val", "", f"Gate: **{'PASS' if gate['pass'] else 'FAIL'}** — {gate['rule']}: "
             f"{gate['value']:.4f} vs {gate['threshold']:.4f}", "", f"n_images {payload['n_images']}, n_objects {payload['n_objects']}", "",
             "| method | n | AbsRel p50 | p90 | δ1 | signed log | MAE m | 0-10 | 10-20 | 20-40 | 40-80 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, v in methods.items():
        b = v["by_bin_absrel_p50"]
        lines.append(f"| {m} | {v['n']} | {v['absrel_p50']:.4f} | {v['absrel_p90']:.4f} | {v['delta1']:.3f} | {v['signed_median_log_ratio']:+.3f} | {v['mae_m']:.2f} | "
                     + " | ".join("-" if b[k] is None else f"{b[k]:.3f}" for k in b) + " |")
    lines += ["", f"_{NOTE}_"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--object-root", required=True)
    ap.add_argument("--split-ids", required=True)
    ap.add_argument("--dav2-script", required=True, help="scripts/risk/dav2_input_size_eval.py (label parser + filters)")
    ap.add_argument("--phone-prior", required=True)
    ap.add_argument("--pc-size-prior", required=True)
    ap.add_argument("--pc-residual", required=True)
    ap.add_argument("--protocol", default=str(PROTO_ROOT / "configs/validation/validation_protocol_v1.json"))
    ap.add_argument("--git-commit", default=None)
    ap.add_argument("--out", required=True)
    p = run(ap.parse_args(argv))
    print(json.dumps({"gate": p["gate"], "n_objects": p["n_objects"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
