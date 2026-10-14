#!/usr/bin/env python3
"""Vehicle-type phone range eval (CARLA / KITTI) + gates G1-G3 + vtype bench manifest.

Protocol: configs/validation/phone_vehicle_type_protocol_v1.json.
Offline research analysis; not a real-vehicle safety system.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
PROTO_ROOT = HERE.parents[2]
NOTE = "offline research analysis; not a real-vehicle safety system"
PROTOCOL_DEFAULT = PROTO_ROOT / "configs/validation/phone_vehicle_type_protocol_v1.json"
BINS = {"0-20": (0, 20), "20-40": (20, 40), "0-40": (0, 40), "40-80": (40, 80)}
PC_OFFSET_M = 1.625
CLASS_MAP = {"Car": "car", "Van": "car", "Truck": "truck"}


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bin_metrics(pred: list[float | None], gt: list[float]) -> dict:
    out: dict[str, Any] = {}
    g_all = np.asarray(gt, float)
    p_all = np.asarray([np.nan if p is None else p for p in pred], float)
    for name, (lo, hi) in BINS.items():
        m = (g_all >= lo) & (g_all < hi) if hi != 80 else (g_all >= lo) & (g_all <= hi)
        n = int(m.sum())
        if n == 0:
            out[name] = {"n": 0}
            continue
        p, g = p_all[m], g_all[m]
        ok = np.isfinite(p) & (p > 0)
        ar = np.abs(p[ok] - g[ok]) / g[ok] if ok.any() else np.asarray([])
        out[name] = {
            "n": n,
            "coverage": float(ok.mean()),
            "absrel_p50": float(np.median(ar)) if ok.any() else None,
            "absrel_p95": float(np.percentile(ar, 95)) if ok.any() else None,
            "signed_median_rel": float(np.median((p[ok] - g[ok]) / g[ok])) if ok.any() else None,
        }
    return out


def load_boxes(runs_root: Path) -> dict[tuple[str, str], tuple[list[float], str]]:
    boxes: dict[tuple[str, str], tuple[list[float], str]] = {}
    for f in sorted(Path(runs_root).glob("*/track_frames.jsonl*")):
        with _open(f) as fh:
            for line in fh:
                row = json.loads(line)
                for det in row.get("detections") or []:
                    boxes[(row["frame_id"], str(det["track_id"]))] = (
                        list(det["bbox_xyxy_px"]),
                        det.get("broad_class") or det.get("label"),
                    )
    return boxes


def load_lead_blueprints(capture_dir: Path) -> dict[str, str]:
    """frame_id -> lead_blueprint from frames.jsonl or capture_report.json."""
    out: dict[str, str] = {}
    frames = Path(capture_dir) / "frames.jsonl"
    if frames.is_file():
        with open(frames, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                bp = row.get("lead_blueprint") or row.get("lead_vehicle_blueprint")
                fid = row.get("frame_id") or row.get("id")
                if fid is not None and bp is not None:
                    out[str(fid)] = str(bp)
    report = Path(capture_dir) / "capture_report.json"
    if report.is_file():
        doc = json.loads(report.read_text(encoding="utf-8"))
        frames_list = doc.get("frames")
        for row in frames_list if isinstance(frames_list, list) else []:  # capture_report "frames" is a count
            bp = row.get("lead_blueprint") or row.get("lead_vehicle_blueprint")
            fid = row.get("frame_id") or row.get("id")
            if fid is not None and bp is not None:
                out.setdefault(str(fid), str(bp))
        if "lead_blueprint_by_frame" in doc:
            for k, v in doc["lead_blueprint_by_frame"].items():
                out.setdefault(str(k), str(v))
    return out


_FRAME_FILES: dict[str, dict[str, str]] = {}


def _frame_files(capture_dir: Path) -> dict[str, str]:
    """frame_id -> frame_file (relative) from the capture frames.jsonl (CARLA safe-gap captures)."""
    key = str(capture_dir)
    if key not in _FRAME_FILES:
        m: dict[str, str] = {}
        p = Path(capture_dir) / "frames.jsonl"
        if p.is_file():
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        if r.get("frame_id") and r.get("frame_file"):
                            m[str(r["frame_id"])] = str(r["frame_file"])
        _FRAME_FILES[key] = m
    return _FRAME_FILES[key]


def find_frame_image(capture_dir: Path, frame_id: str) -> Path | None:
    rel = _frame_files(Path(capture_dir)).get(str(frame_id))
    if rel is not None:
        p = Path(capture_dir) / rel
        return p if p.is_file() else None
    for sub in ("frames", "rgb", "images", "."):
        d = Path(capture_dir) / sub
        if not d.is_dir() and sub != ".":
            continue
        for ext in (".png", ".jpg", ".jpeg"):
            p = d / f"{frame_id}{ext}"
            if p.is_file():
                return p
            # sometimes zero-padded
            for cand in d.glob(f"*{frame_id}*{ext}"):
                return cand
    return None


def load_rgb(path: Path) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def summarize_methods(rows: list[dict], method_keys: list[str]) -> dict:
    gt = [float(r["gt"]) for r in rows]
    adverse = [bool(r.get("adverse")) for r in rows]
    blueprints = [r.get("blueprint") or "unknown" for r in rows]
    result: dict[str, Any] = {}
    for m in method_keys:
        pred = [r.get(m) for r in rows]
        result[m] = {"all": bin_metrics(pred, gt)}
        for flag, name in ((False, "clear"), (True, "adverse")):
            idx = [i for i, a in enumerate(adverse) if a == flag]
            result[m][name] = bin_metrics([pred[i] for i in idx], [gt[i] for i in idx])
        by_bp: dict[str, Any] = {}
        for bp in sorted(set(blueprints)):
            idx = [i for i, b in enumerate(blueprints) if b == bp]
            by_bp[bp] = bin_metrics([pred[i] for i in idx], [gt[i] for i in idx])
        result[m]["by_blueprint"] = by_bp
    return result


def classifier_stats(rows: list[dict]) -> dict:
    by_bp: dict[str, Any] = {}
    for bp in sorted({r.get("blueprint") or "unknown" for r in rows}):
        sel = [r for r in rows if (r.get("blueprint") or "unknown") == bp]
        decided = [r for r in sel if r.get("vt_label")]
        hist = Counter(r["vt_label"] for r in decided)
        by_bp[bp] = {
            "n": len(sel),
            "decision_rate": float(len(decided) / len(sel)) if sel else 0.0,
            "label_histogram": dict(hist),
        }
    return by_bp


def run_carla(args) -> dict:
    from adas_baselines.app.range_size_prior import RangeSizePrior
    from adas_baselines.app.vehicle_type import TrackVoter, VehicleTypeOnnx

    prior = RangeSizePrior.from_path(args.phone_prior)
    cam = json.loads(Path(args.camera).read_text(encoding="utf-8")) if args.camera else {"fy": args.fy}
    fy = float(cam["fy"])
    boxes = load_boxes(Path(args.runs_root))
    blueprints = load_lead_blueprints(Path(args.capture))
    episodes = [json.loads(l) for l in open(args.episodes, encoding="utf-8") if l.strip()]
    vt = VehicleTypeOnnx.from_manifest(Path(args.vt_manifest), Path(args.vt_models) if args.vt_models else None)

    # group by episode id for voter continuity
    by_ep: dict[str, list[dict]] = defaultdict(list)
    for r in episodes:
        by_ep[str(r.get("episode_id") or r.get("episode") or "all")].append(r)

    rows: list[dict] = []
    missing_box = 0
    missing_img = 0
    for _ep, ep_rows in by_ep.items():
        voter = TrackVoter(vt)
        for r in ep_rows:
            if r.get("gt_gap_m") is None:
                continue
            tid = r.get("lead_track_id")
            fid = str(r["frame_id"])
            gt = float(r["gt_gap_m"])
            adverse = bool(r.get("weather_adverse"))
            # captures v2-v5 had one fixed lead (vehicle.audi.tt hard-coded in the capture script) and no field
            bp = blueprints.get(fid) or r.get("lead_blueprint") or ("vehicle.audi.tt" if not blueprints else "unknown")
            pc_fused = r.get("pred_range_m")
            sc = r.get("lead_size_cue_m")
            pc_size = None if sc is None else float(sc) - PC_OFFSET_M
            phone_class = phone_type = None
            vt_label = None
            vt_conf = None
            if tid is not None:
                hit = boxes.get((r["frame_id"], str(tid)))
                if hit is None:
                    missing_box += 1
                else:
                    box, cls = hit
                    img_path = find_frame_image(Path(args.capture), fid)
                    img = None
                    if img_path is None:
                        missing_img += 1
                        fields = [None]
                    else:
                        img = load_rgb(img_path)
                        fields = voter.classify_frame(img, [(cls, box, str(tid))])
                    decision = fields[0]
                    if decision:
                        vt_label, vt_conf = decision["label"], float(decision["confidence"])
                    e0 = prior.estimate(cls, box[3] - box[1], fy, bumper_offset_m=PC_OFFSET_M)
                    phone_class = e0.range_m if e0 else None
                    e1 = prior.estimate_with_type(
                        cls,
                        box[3] - box[1],
                        fy,
                        (vt_label, vt_conf) if vt_label is not None else None,
                        bumper_offset_m=PC_OFFSET_M,
                        box_xyxy=box,
                        image_wh=(img.shape[1], img.shape[0]) if img is not None else None,
                    )
                    phone_type = e1.range_m if e1 else None
            rows.append({
                "frame_id": fid,
                "gt": gt,
                "adverse": adverse,
                "blueprint": bp,
                "phone_class_prior": phone_class,
                "phone_type": phone_type,
                "pc_size_cue": pc_size,
                "pc_fused": pc_fused,
                "vt_label": vt_label,
                "vt_conf": vt_conf,
            })

    methods = summarize_methods(rows, ["phone_class_prior", "phone_type", "pc_size_cue", "pc_fused"])
    payload = {
        "schema": "validation-phone-type-range-carla-v1",
        "domain": "carla",
        "n_frames": len(rows),
        "lead_box_missing": missing_box,
        "frame_image_missing": missing_img,
        "fy": fy,
        "methods": methods,
        "classifier_by_blueprint": classifier_stats(rows),
        "note": NOTE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phone_type_range_carla.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    _write_domain_summary(out / "summary.md", "CARLA", payload)
    return payload


def run_kitti(args) -> dict:
    from adas_baselines.lane.intrusion import CameraProfile
    from adas_baselines.app.range_size_prior import RangeSizePrior
    from adas_baselines.app.vehicle_type import VehicleTypeOnnx
    from geodepth.integration.handoff_hook import FusionEngine, HookConfig, ResidualRuntime

    dav2 = _load_module("dav2_input_size_eval", Path(args.dav2_script))
    phone = RangeSizePrior.from_path(args.phone_prior)
    pc_prior = json.loads(Path(args.pc_size_prior).read_text(encoding="utf-8"))
    residual = ResidualRuntime(json.loads(Path(args.pc_residual).read_text(encoding="utf-8"))) if args.pc_residual else None
    cfg = HookConfig()
    vt = VehicleTypeOnnx.from_manifest(Path(args.vt_manifest), Path(args.vt_models) if args.vt_models else None)

    which = args.which
    ids = json.loads(Path(args.split_ids).read_text(encoding="utf-8"))[which]
    root = Path(args.object_root)
    kitti_mod = _load_module("eval_phone_range_kitti_object", HERE.parent / "eval_phone_range_kitti_object.py")

    rows: list[dict] = []
    for sid in ids:
        img_path = root / "image_2" / f"{sid}.png"
        if not img_path.is_file():
            continue
        w, h = kitti_mod.png_size(img_path)
        fx, fy, cx, cy = kitti_mod.parse_p2((root / "calib" / f"{sid}.txt").read_text(encoding="utf-8"))
        cam = kitti_mod.camera_profile(CameraProfile, fx, fy, cx, cy, w, h)
        eng = FusionEngine(pc_prior, cam, True, residual, None, cfg)
        eng_no = FusionEngine(pc_prior, cam, True, residual, None, cfg)
        img = load_rgb(img_path)
        for obj in dav2.load_eligible_objects(root / "label_2" / f"{sid}.txt"):
            cls = CLASS_MAP[obj["type"]]
            x1, y1, x2, y2 = obj["bbox"]
            box = [x1, y1, x2, y2]
            decision = vt.classify_box(img, box, cls)
            vt_label = decision["label"] if decision else None
            vt_conf = float(decision["confidence"]) if decision else None
            e0 = phone.estimate(cls, y2 - y1, fy, bumper_offset_m=0.0)
            e1 = phone.estimate_with_type(
                cls,
                y2 - y1,
                fy,
                (vt_label, vt_conf) if vt_label is not None else None,
                bumper_offset_m=0.0,
                box_xyxy=box,
                image_wh=(w, h),
            )
            det_typed = {"broad_class": cls, "bbox_xyxy_px": box}
            if decision:
                det_typed["vehicle_type"] = {"label": vt_label, "confidence": vt_conf}
            det_plain = {"broad_class": cls, "bbox_xyxy_px": box}
            pc = eng._size_cue(det_typed, (w, h), 0)[0]
            pc_nt = eng_no._size_cue(det_plain, (w, h), 0)[0]
            rows.append({
                "id": sid,
                "type": obj["type"],
                "gt": float(obj["gt_longitudinal_m"]),
                "blueprint": obj["type"],
                "adverse": False,
                "phone_class_prior": e0.range_m if e0 else None,
                "phone_type": e1.range_m if e1 else None,
                "pc_size_cue": float(pc.longitudinal_m) if pc.valid else None,
                "pc_size_cue_no_type": float(pc_nt.longitudinal_m) if pc_nt.valid else None,
                "vt_label": vt_label,
                "vt_conf": vt_conf,
            })

    methods = summarize_methods(
        rows, ["phone_class_prior", "phone_type", "pc_size_cue", "pc_size_cue_no_type"]
    )
    payload = {
        "schema": "validation-phone-type-range-kitti-v1",
        "domain": "kitti",
        "which": which,
        "n_images": len({r["id"] for r in rows}),
        "n_objects": len(rows),
        "methods": methods,
        "classifier_by_blueprint": classifier_stats(rows),
        "note": NOTE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phone_type_range_kitti.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    _write_domain_summary(out / "summary.md", f"KITTI {which}", payload)
    return payload


def _write_domain_summary(path: Path, title: str, payload: dict) -> None:
    lines = [f"# Phone type range — {title}", "", f"n={payload.get('n_frames') or payload.get('n_objects')}", ""]
    lines += [
        "| method | split | bin | n | AbsRel p50 | p95 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for m, d in payload["methods"].items():
        for split in ("all", "clear", "adverse"):
            if split not in d:
                continue
            for b, v in d[split].items():
                if v.get("n"):
                    a = "-" if v.get("absrel_p50") is None else f"{v['absrel_p50']:.4f}"
                    p = "-" if v.get("absrel_p95") is None else f"{v['absrel_p95']:.4f}"
                    lines.append(f"| {m} | {split} | {b} | {v['n']} | {a} | {p} |")
    lines += ["", f"_{NOTE}_", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _absrel_p50(payload: dict, method: str, bin_name: str = "0-40") -> float | None:
    return payload["methods"][method]["all"][bin_name].get("absrel_p50")


def run_gates(args) -> dict:
    proto = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    carla = json.loads(Path(args.carla).read_text(encoding="utf-8"))
    kitti = json.loads(Path(args.kitti).read_text(encoding="utf-8"))
    g1_phone_t = _absrel_p50(carla, "phone_type", "0-40")
    g1_phone_c = _absrel_p50(carla, "phone_class_prior", "0-40")
    g2_pc = _absrel_p50(carla, "pc_size_cue", "0-40")
    g3_phone_t = _absrel_p50(kitti, "phone_type", "0-40") if "0-40" in kitti["methods"]["phone_type"]["all"] else (
        kitti["methods"]["phone_type"]["all"].get("0-40") or {}
    ).get("absrel_p50")
    # KITTI bins in summarize use same BINS; also accept overall from all bins via 0-40
    if g3_phone_t is None:
        # fall back: median over objects already stored; use any available bin mean of absrel — prefer 0-40 else reconstruct
        g3_phone_t = _absrel_p50(kitti, "phone_type", "0-40")
    g3_phone_c = _absrel_p50(kitti, "phone_class_prior", "0-40")

    gates = {
        "G1_carla_better_than_v1": {
            "pass": g1_phone_t is not None and g1_phone_c is not None and g1_phone_t < g1_phone_c,
            "phone_type": g1_phone_t,
            "phone_class_prior": g1_phone_c,
            "rule": proto["gates_test"]["G1_carla_better_than_v1"],
        },
        "G2_carla_close_to_pc": {
            "pass": (
                g1_phone_t is not None
                and g2_pc is not None
                and g1_phone_t <= g2_pc + 0.02
            ),
            "phone_type": g1_phone_t,
            "pc_size_cue": g2_pc,
            "threshold": (g2_pc + 0.02) if g2_pc is not None else None,
            "rule": proto["gates_test"]["G2_carla_close_to_pc"],
        },
        "G3_kitti_no_regression": {
            "pass": (
                g3_phone_t is not None
                and g3_phone_c is not None
                and g3_phone_t <= g3_phone_c + 0.005
            ),
            "phone_type": g3_phone_t,
            "phone_class_prior": g3_phone_c,
            "threshold": (g3_phone_c + 0.005) if g3_phone_c is not None else None,
            "rule": proto["gates_test"]["G3_kitti_no_regression"],
        },
        "G4_on_device_parity": {
            "pass": None,
            "rule": proto["gates_test"]["G4_on_device_parity"],
            "note": "evaluated by phone bench vtype_parity / parity tool",
        },
    }
    decision = {
        "schema": "phone-vehicle-type-gates-v1",
        "protocol": str(args.protocol),
        "protocol_sha256": sha256_file(Path(args.protocol)),
        "gates": gates,
        "overall_pass": all(gates[g]["pass"] for g in ("G1_carla_better_than_v1", "G2_carla_close_to_pc", "G3_kitti_no_regression")),
        "note": NOTE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    lines = ["# Phone vehicle-type gates G1–G3", ""]
    for name, g in gates.items():
        status = "PENDING" if g["pass"] is None else ("PASS" if g["pass"] else "FAIL")
        lines.append(f"- **{name}**: {status}")
    lines += ["", f"_{NOTE}_", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    _write_charts(out, carla, kitti)
    return decision


def _write_charts(out: Path, carla: dict, kitti: dict) -> None:
    """Minimal SVG bar charts by blueprint / bin (no matplotlib dep)."""

    def bars(path: Path, title: str, series: list[tuple[str, float]]):
        w, h = 480, 240
        if not series:
            path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><text x="10" y="20">{title}: empty</text></svg>\n')
            return
        mx = max(v for _, v in series) or 1.0
        bw = max(8, (w - 40) // max(len(series), 1) - 4)
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">', f'<text x="10" y="18">{title}</text>']
        for i, (lab, val) in enumerate(series):
            bh = int((h - 50) * (val / mx))
            x = 20 + i * (bw + 4)
            y = h - 20 - bh
            parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="#336"/>')
            parts.append(f'<text x="{x}" y="{h - 6}" font-size="8">{lab[:8]}</text>')
        parts.append("</svg>")
        path.write_text("\n".join(parts) + "\n", encoding="utf-8")

    series = []
    for bp, bdat in (carla.get("methods", {}).get("phone_type", {}).get("by_blueprint") or {}).items():
        v = (bdat.get("0-40") or {}).get("absrel_p50")
        if v is not None:
            series.append((bp, float(v)))
    bars(out / "chart_carla_blueprint_absrel.svg", "CARLA phone_type AbsRel p50 by blueprint (0-40)", series)
    series2 = []
    for bname, bdat in (carla.get("methods", {}).get("phone_type", {}).get("all") or {}).items():
        v = bdat.get("absrel_p50")
        if v is not None:
            series2.append((bname, float(v)))
    bars(out / "chart_carla_bin_absrel.svg", "CARLA phone_type AbsRel p50 by bin", series2)
    series3 = []
    for bname, bdat in (kitti.get("methods", {}).get("phone_type", {}).get("all") or {}).items():
        v = bdat.get("absrel_p50")
        if v is not None:
            series3.append((bname, float(v)))
    bars(out / "chart_kitti_bin_absrel.svg", "KITTI phone_type AbsRel p50 by bin", series3)


def run_make_bench(args) -> dict:
    """Build phone bench `vtype` manifest (+ optional vtype_parity compare)."""
    from adas_baselines.app.vehicle_type import VehicleTypeOnnx, crop_v1

    out = Path(args.make_bench)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))
    items: list[dict] = []
    replica_rows: list[dict] = []

    # CARLA samples
    n_c = int(args.n_carla)
    if args.capture and args.episodes and args.runs_root:
        boxes = load_boxes(Path(args.runs_root))
        episodes = [json.loads(l) for l in open(args.episodes, encoding="utf-8") if l.strip()]
        cand = []
        for r in episodes:
            tid = r.get("lead_track_id")
            if tid is None or r.get("gt_gap_m") is None:
                continue
            hit = boxes.get((r["frame_id"], str(tid)))
            if hit is None:
                continue
            img_path = find_frame_image(Path(args.capture), str(r["frame_id"]))
            if img_path is None:
                continue
            cand.append((r, hit, img_path))
        if len(cand) > n_c:
            idx = rng.choice(len(cand), size=n_c, replace=False)
            cand = [cand[int(i)] for i in sorted(idx)]
        img_dir = out / "img"
        img_dir.mkdir(exist_ok=True)
        vt = None
        if args.vt_manifest:
            vt = VehicleTypeOnnx.from_manifest(Path(args.vt_manifest), Path(args.vt_models) if args.vt_models else None)
        for r, (box, cls), img_path in cand[:n_c]:
            fid = f"carla_{r['frame_id']}"
            ext = img_path.suffix or ".png"
            dest = img_dir / f"{fid}{ext}"
            if not dest.exists():
                shutil.copy2(img_path, dest)
            item = {
                "id": fid,
                "file": f"img/{fid}{ext}",
                "tasks": ["vtype"],
                "fy": float(json.loads(Path(args.camera).read_text(encoding="utf-8"))["fy"]) if args.camera else None,
                "vt_boxes": [{"cls": cls, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}],
            }
            items.append(item)
            if vt is not None:
                img = load_rgb(dest)
                top1 = conf = None
                probs = None
                crop = crop_v1(img, box)
                accepted = crop is not None
                if accepted and cls in ("car", "truck"):
                    top1, conf, probs_arr = vt.infer_probs(cls, crop)
                    probs = {vt.classes[cls][i]: float(probs_arr[i]) for i in range(len(probs_arr))}
                decision = vt.classify_box(img, box, cls)
                replica_rows.append({
                    "id": fid,
                    "box_i": 0,
                    "crop_accepted": accepted,
                    "top1": top1,
                    "conf": conf,
                    "probs": probs,
                    "decide": decision,
                })

    # KITTI samples (ids only listed when object-root given)
    n_k = int(args.n_kitti)
    if args.object_root and args.split_ids and args.dav2_script:
        dav2 = _load_module("dav2_input_size_eval", Path(args.dav2_script))
        kitti_mod = _load_module("eval_phone_range_kitti_object", HERE.parent / "eval_phone_range_kitti_object.py")
        which = args.which or "test"
        ids = json.loads(Path(args.split_ids).read_text(encoding="utf-8"))[which]
        root = Path(args.object_root)
        cand_k = []
        for sid in ids:
            img_path = root / "image_2" / f"{sid}.png"
            lab = root / "label_2" / f"{sid}.txt"
            if not img_path.is_file() or not lab.is_file():
                continue
            objs = list(dav2.load_eligible_objects(lab))
            if objs:
                cand_k.append((sid, img_path, objs))
        if len(cand_k) > n_k:
            idx = rng.choice(len(cand_k), size=n_k, replace=False)
            cand_k = [cand_k[int(i)] for i in sorted(idx)]
        img_dir = out / "img"
        img_dir.mkdir(exist_ok=True)
        vt = None
        if args.vt_manifest:
            vt = VehicleTypeOnnx.from_manifest(Path(args.vt_manifest), Path(args.vt_models) if args.vt_models else None)
        for sid, img_path, objs in cand_k[:n_k]:
            fid = f"kitti_{sid}"
            dest = img_dir / f"{fid}.png"
            if not dest.exists():
                shutil.copy2(img_path, dest)
            vt_boxes = []
            for obj in objs:
                cls = CLASS_MAP[obj["type"]]
                x1, y1, x2, y2 = obj["bbox"]
                vt_boxes.append({"cls": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            fy = kitti_mod.parse_p2((root / "calib" / f"{sid}.txt").read_text(encoding="utf-8"))[1]
            items.append({"id": fid, "file": f"img/{fid}.png", "tasks": ["vtype"], "fy": fy, "vt_boxes": vt_boxes})
            if vt is not None:
                img = load_rgb(dest)
                for bi, vb in enumerate(vt_boxes):
                    box = [vb["x1"], vb["y1"], vb["x2"], vb["y2"]]
                    crop = crop_v1(img, box)
                    accepted = crop is not None
                    top1 = conf = probs = None
                    if accepted and vb["cls"] in ("car", "truck"):
                        top1, conf, probs_arr = vt.infer_probs(vb["cls"], crop)
                        probs = {vt.classes[vb["cls"]][i]: float(probs_arr[i]) for i in range(len(probs_arr))}
                    decision = vt.classify_box(img, box, vb["cls"])
                    replica_rows.append({
                        "id": fid,
                        "box_i": bi,
                        "crop_accepted": accepted,
                        "top1": top1,
                        "conf": conf,
                        "probs": probs,
                        "decide": decision,
                    })

    manifest = {
        "schema": "phone-bench-vtype-manifest-v1",
        "task": "vtype",
        "compare_mode": "vtype_parity",
        "items": items,
        "n_carla": sum(1 for i in items if i["id"].startswith("carla_")),
        "n_kitti": sum(1 for i in items if i["id"].startswith("kitti_")),
        "seed": int(args.seed),
        "note": NOTE,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if replica_rows:
        (out / "pc_replica_vtype.json").write_text(json.dumps({"items": replica_rows}, indent=2) + "\n", encoding="utf-8")
    return manifest


def compare_vtype_parity(phone_results: Path, pc_replica: Path) -> dict:
    phone = json.loads(Path(phone_results).read_text(encoding="utf-8"))
    pc = json.loads(Path(pc_replica).read_text(encoding="utf-8"))
    phone_items = phone.get("items") or phone.get("results") or []
    pc_items = {(r["id"], r["box_i"]): r for r in pc.get("items") or []}
    same = 0
    n = 0
    conf_diffs: list[float] = []
    # The app bench writes one row per item with vtype.boxes[] (index = box_i, conf in top1_conf);
    # flat rows with box_i/conf are accepted too. Boxes the phone skips (< min box height) are counted.
    phone_rows: list[dict] = []
    for pr in phone_items:
        boxes = (pr.get("vtype") or {}).get("boxes")
        if boxes is None:
            phone_rows.append(pr)
            continue
        for bi, b in enumerate(boxes):
            phone_rows.append({"id": pr["id"], "box_i": bi, "top1": b.get("top1"),
                               "conf": b.get("top1_conf", b.get("conf"))})
    skipped = 0
    for pr in phone_rows:
        key = (pr["id"], int(pr.get("box_i", 0)))
        cr = pc_items.get(key)
        if cr is None:
            continue
        if pr.get("top1") is None or cr.get("top1") is None:
            skipped += 1
            continue
        n += 1
        if pr["top1"] == cr["top1"]:
            same += 1
        conf_diffs.append(abs(float(pr.get("conf") or 0) - float(cr.get("conf") or 0)))
    conf_arr = np.asarray(conf_diffs, float) if conf_diffs else np.asarray([0.0])
    return {
        "schema": "vtype-parity-compare-v1",
        "n": n,
        "skipped_one_side": skipped,
        "top1_identical_rate": float(same / n) if n else None,
        "conf_abs_diff_p95": float(np.percentile(conf_arr, 95)),
        "gate_G4": {
            "pass": (n > 0 and (same / n) >= 0.98 and float(np.percentile(conf_arr, 95)) <= 0.02),
            "rule": "top-1 identical >= 0.98 and |conf diff| p95 <= 0.02",
        },
        "note": NOTE,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", choices=("carla", "kitti"), default=None)
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--make-bench", default=None, help="output dir for phone bench vtype manifest")
    ap.add_argument("--compare-vtype-parity", nargs=2, metavar=("PHONE", "PC"), default=None)
    # shared
    ap.add_argument("--out", default=None)
    ap.add_argument("--phone-prior", default=str(PROTO_ROOT / "apps/android/app/src/proto/assets/size_prior_v1.json"))
    ap.add_argument("--vt-manifest", default=None)
    ap.add_argument("--vt-models", default=None)
    ap.add_argument("--protocol", default=str(PROTOCOL_DEFAULT))
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--camera", default=None)
    # carla
    ap.add_argument("--capture", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--episodes", default=None)
    # kitti
    ap.add_argument("--object-root", default=None)
    ap.add_argument("--split-ids", default=None)
    ap.add_argument("--which", choices=("dev", "test"), default="test")
    ap.add_argument("--dav2-script", default=None)
    ap.add_argument("--pc-size-prior", default=None)
    ap.add_argument("--pc-residual", default=None)
    # gates inputs
    ap.add_argument("--carla", default=None, help="phone_type_range_carla.json for --gates")
    ap.add_argument("--kitti", default=None, help="phone_type_range_kitti.json for --gates")
    # bench
    ap.add_argument("--n-carla", type=int, default=100)
    ap.add_argument("--n-kitti", type=int, default=100)
    ap.add_argument("--seed", type=int, default=17)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.compare_vtype_parity:
        phone, pc = args.compare_vtype_parity
        payload = compare_vtype_parity(Path(phone), Path(pc))
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / "vtype_parity.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0
    if args.make_bench:
        payload = run_make_bench(args)
        print(json.dumps({"n_items": len(payload["items"]), "n_carla": payload["n_carla"], "n_kitti": payload["n_kitti"]}))
        return 0
    if args.gates:
        if not args.carla or not args.kitti or not args.out:
            raise SystemExit("--gates requires --carla --kitti --out")
        payload = run_gates(args)
        print(json.dumps({"overall_pass": payload["overall_pass"], "gates": {k: v["pass"] for k, v in payload["gates"].items()}}))
        return 0
    if args.domain == "carla":
        if not args.out or not args.capture or not args.runs_root or not args.episodes or not args.vt_manifest:
            raise SystemExit("carla requires --capture --runs-root --episodes --vt-manifest --out")
        payload = run_carla(args)
        print(json.dumps({"n_frames": payload["n_frames"], "lead_box_missing": payload["lead_box_missing"]}))
        return 0
    if args.domain == "kitti":
        need = (args.out, args.object_root, args.split_ids, args.dav2_script, args.vt_manifest, args.pc_size_prior)
        if not all(need):
            raise SystemExit("kitti requires --object-root --split-ids --dav2-script --vt-manifest --pc-size-prior --out")
        payload = run_kitti(args)
        print(json.dumps({"n_objects": payload["n_objects"], "n_images": payload["n_images"]}))
        return 0
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
