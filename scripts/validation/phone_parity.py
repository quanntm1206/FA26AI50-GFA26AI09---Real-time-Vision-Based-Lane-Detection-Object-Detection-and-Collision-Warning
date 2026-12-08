#!/usr/bin/env python3
"""Phone↔PC parity tooling (protocol phone_on_device_parity).

Subcommands:
  prepare  — sample images + write E10 manifest.json (copy2, no decode)
  replica  — PC replica results.json schema for the same set
  compare  — parity.json / parity.md / latency chart vs phone results

Offline research only — not a safety system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adas_baselines.app.phone_yolo import (  # noqa: E402
    DEFAULT_CONF,
    DEFAULT_IOU,
    DetBox,
    box_iou,
    percentile,
)
from adas_baselines.app.range_size_prior import RangeSizePrior  # noqa: E402
from object_common import write_json  # noqa: E402

NOTE = "offline research analysis; not a real-vehicle safety system"
PROTOCOL_PATH = REPO_ROOT / "configs" / "validation" / "validation_protocol_v1.json"

SETS = ("culane_test", "bdd_val", "kitti_object")
SET_TASKS = {
    "culane_test": ["lane_clrnet", "lane_ufld"],
    "bdd_val": ["object"],
    "kitti_object": ["range"],
}
BDD_CLASS_NAMES = [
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
KITTI_RANGE_MAP = {"Car": "car", "Van": "car", "Truck": "truck", "Pedestrian": "pedestrian"}
OBJECT_IOU_MATCH = 0.9
LANE_MATCH_PX = 2.0
LANE_Y_STEP = 10
LANE_MIN_ROWS = 5
RANGE_REL_TOL = 0.01
GATE_OBJECT = 0.95
GATE_LANE = 0.95


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    # Worktrees created on Windows keep a Windows gitdir path that WSL git cannot resolve.
    override = os.environ.get("ADAS_GIT_COMMIT", "").strip()
    if override:
        return override
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def flat_id(rel_path: str) -> str:
    """Rel path with `/` → `__`, no extension."""
    p = Path(rel_path.replace("\\", "/"))
    stem_path = str(p.with_suffix("")).replace("\\", "/")
    return stem_path.replace("/", "__")


def deterministic_sample(candidates: list[str], n: int, seed: int) -> list[str]:
    """Sort candidates, sample n without replacement, return sorted selection."""
    ids = sorted(candidates)
    if not ids:
        return []
    take = min(int(n), len(ids))
    if take <= 0:
        return []
    if take == len(ids):
        return ids
    rng = np.random.default_rng(int(seed))
    chosen_idx = rng.choice(len(ids), size=take, replace=False)
    return sorted(ids[int(i)] for i in chosen_idx)


def parse_kitti_object_fy(calib_text: str) -> float | None:
    """P2[1][1] from a KITTI calib file (3x4 P2 row-major → index 5)."""
    for line in calib_text.splitlines():
        if not line.startswith("P2:"):
            continue
        vals = line.split(":", 1)[1].split()
        if len(vals) < 12:
            return None
        return float(vals[5])
    return None


def parse_kitti_object_range_boxes(label_text: str) -> list[dict[str, Any]]:
    """Filter Object label_2 lines → range_boxes (protocol mapping + trunc/occ/h)."""
    boxes: list[dict[str, Any]] = []
    for line in label_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 8:
            continue
        typ = parts[0]
        mapped = KITTI_RANGE_MAP.get(typ)
        if mapped is None:
            continue
        truncated = float(parts[1])
        occluded = int(float(parts[2]))
        x1, y1, x2, y2 = map(float, parts[4:8])
        height = y2 - y1
        if truncated > 0.3 or occluded > 1 or height < 25.0:
            continue
        boxes.append({"cls": mapped, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return boxes


def box_dict_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    da = DetBox(float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"]), 1.0, 0, "")
    db = DetBox(float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]), 1.0, 0, "")
    return box_iou(da, db)


def match_object_boxes(
    replica_boxes: list[dict[str, Any]],
    phone_boxes: list[dict[str, Any]],
    iou_thresh: float = OBJECT_IOU_MATCH,
) -> dict[str, Any]:
    """Greedy: for each replica box, best unmatched phone same class; match if IoU >= thresh."""
    phone_used = [False] * len(phone_boxes)
    matched = 0
    score_abs_diffs: list[float] = []
    for rb in replica_boxes:
        best_j = -1
        best_iou = -1.0
        rcls = str(rb.get("cls", ""))
        for j, pb in enumerate(phone_boxes):
            if phone_used[j]:
                continue
            if str(pb.get("cls", "")) != rcls:
                continue
            iou = box_dict_iou(rb, pb)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_thresh:
            phone_used[best_j] = True
            matched += 1
            rs = float(rb.get("score", 0.0))
            ps = float(phone_boxes[best_j].get("score", 0.0))
            score_abs_diffs.append(abs(rs - ps))
    phone_extra = sum(1 for u in phone_used if not u)
    n_rep = len(replica_boxes)
    return {
        "matched": matched,
        "replica_boxes": n_rep,
        "phone_boxes": len(phone_boxes),
        "phone_extra": phone_extra,
        "match_rate": (matched / n_rep) if n_rep else 1.0,
        "score_abs_diff_p50": percentile(score_abs_diffs, 0.50),
        "score_abs_diff_p95": percentile(score_abs_diffs, 0.95),
        "score_abs_diffs": score_abs_diffs,
    }


def _lane_x_at_y(points: list[list[float]], y: float) -> float | None:
    if len(points) < 2:
        return None
    pts = sorted(((float(p[0]), float(p[1])) for p in points), key=lambda t: t[1])
    ys = [p[1] for p in pts]
    if y < ys[0] or y > ys[-1]:
        return None
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if (y0 <= y <= y1) or (y1 <= y <= y0):
            if y1 == y0:
                return x0
            t = (y - y0) / (y1 - y0)
            return x0 + t * (x1 - x0)
    return None


def lane_pair_cost(phone_lane: list[list[float]], replica_lane: list[list[float]]) -> float:
    """Mean |Δx| over shared y rows every 10 px; < 5 common rows → inf."""
    if not phone_lane or not replica_lane:
        return float("inf")
    pys = [float(p[1]) for p in phone_lane]
    rys = [float(p[1]) for p in replica_lane]
    y_lo = max(min(pys), min(rys))
    y_hi = min(max(pys), max(rys))
    if y_hi < y_lo:
        return float("inf")
    # sample y every 10 px within overlap
    start = int(math.ceil(y_lo / LANE_Y_STEP) * LANE_Y_STEP)
    diffs: list[float] = []
    y = start
    while y <= y_hi + 1e-9:
        xp = _lane_x_at_y(phone_lane, float(y))
        xr = _lane_x_at_y(replica_lane, float(y))
        if xp is not None and xr is not None:
            diffs.append(abs(xp - xr))
        y += LANE_Y_STEP
    if len(diffs) < LANE_MIN_ROWS:
        return float("inf")
    return float(sum(diffs) / len(diffs))


def match_lanes(
    phone_lanes: list[list[list[float]]],
    replica_lanes: list[list[list[float]]],
    match_px: float = LANE_MATCH_PX,
) -> dict[str, Any]:
    """Hungarian matching on mean |Δx|; matched if cost ≤ match_px."""
    from scipy.optimize import linear_sum_assignment

    n_p, n_r = len(phone_lanes), len(replica_lanes)
    mean_dxs: list[float] = []
    matched = 0
    if n_r == 0:
        return {
            "matched": 0,
            "replica_lanes": 0,
            "phone_lanes": n_p,
            "match_rate": 1.0,
            "count_mismatch": n_p != n_r,
            "mean_abs_dx": mean_dxs,
            "mean_abs_dx_p50": None,
            "mean_abs_dx_p95": None,
        }
    if n_p == 0:
        return {
            "matched": 0,
            "replica_lanes": n_r,
            "phone_lanes": 0,
            "match_rate": 0.0,
            "count_mismatch": True,
            "mean_abs_dx": mean_dxs,
            "mean_abs_dx_p50": None,
            "mean_abs_dx_p95": None,
        }

    cost = np.full((n_p, n_r), 1e9, dtype=np.float64)
    for i in range(n_p):
        for j in range(n_r):
            c = lane_pair_cost(phone_lanes[i], replica_lanes[j])
            cost[i, j] = c if math.isfinite(c) else 1e9
    ri, cj = linear_sum_assignment(cost)
    for i, j in zip(ri, cj):
        c = float(cost[i, j])
        if c <= match_px:
            matched += 1
            mean_dxs.append(c)
    return {
        "matched": matched,
        "replica_lanes": n_r,
        "phone_lanes": n_p,
        "match_rate": matched / n_r,
        "count_mismatch": n_p != n_r,
        "mean_abs_dx": mean_dxs,
        "mean_abs_dx_p50": percentile(mean_dxs, 0.50),
        "mean_abs_dx_p95": percentile(mean_dxs, 0.95),
    }


def compare_range_estimates(
    phone_estimates: list[dict[str, Any]],
    replica_estimates: list[dict[str, Any]],
    rel_tol: float = RANGE_REL_TOL,
) -> dict[str, Any]:
    """Per-box |phone-replica|/replica (replica>0); fraction ≤ tol and max."""
    n = min(len(phone_estimates), len(replica_estimates))
    rels: list[float] = []
    within = 0
    for i in range(n):
        pr = phone_estimates[i].get("range_m")
        rr = replica_estimates[i].get("range_m")
        if pr is None or rr is None:
            continue
        rr_f = float(rr)
        if rr_f <= 0.0:
            continue
        rel = abs(float(pr) - rr_f) / rr_f
        rels.append(rel)
        if rel <= rel_tol:
            within += 1
    n_ok = len(rels)
    return {
        "n": n_ok,
        "within_tol": within,
        "fraction_within": (within / n_ok) if n_ok else 1.0,
        "max_rel": max(rels) if rels else 0.0,
        "all_within": (max(rels) <= rel_tol) if rels else True,
        "rels": rels,
    }


def evaluate_parity_gates(
    object_rate: float | None,
    lane_rates: dict[str, float] | None,
    range_all_within: bool | None,
) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    overall = True
    if object_rate is not None:
        ok = object_rate >= GATE_OBJECT
        gates["object"] = {"rate": object_rate, "threshold": GATE_OBJECT, "pass": ok}
        overall = overall and ok
    if lane_rates:
        for name, rate in lane_rates.items():
            ok = rate >= GATE_LANE
            gates[name] = {"rate": rate, "threshold": GATE_LANE, "pass": ok}
            overall = overall and ok
    if range_all_within is not None:
        ok = bool(range_all_within)
        gates["range"] = {"all_within_1pct": ok, "pass": ok}
        overall = overall and ok
    gates["overall"] = "PASS" if overall else "FAIL"
    return gates


def summarize_latency(items: list[dict[str, Any]], tasks: list[str]) -> dict[str, Any]:
    """Per-task infer_ms/total_ms p50/p95; thermal hist; battery min/max; paused_s total."""
    out: dict[str, Any] = {"tasks": {}, "thermal_status_hist": {}, "battery_temp_c": {}, "paused_s_total": 0.0}
    thermal = Counter()
    bat: list[float] = []
    paused = 0.0
    for it in items:
        ts = it.get("thermal_status")
        if ts is not None:
            thermal[int(ts)] += 1
        bt = it.get("battery_temp_c")
        if bt is not None:
            bat.append(float(bt))
        paused += float(it.get("paused_s") or 0.0)
        for task in tasks:
            block = it.get(task)
            if not isinstance(block, dict):
                continue
            bucket = out["tasks"].setdefault(task, {"infer_ms": [], "total_ms": []})
            if block.get("infer_ms") is not None:
                bucket["infer_ms"].append(float(block["infer_ms"]))
            if block.get("total_ms") is not None:
                bucket["total_ms"].append(float(block["total_ms"]))
    out["thermal_status_hist"] = {str(k): int(v) for k, v in sorted(thermal.items())}
    out["battery_temp_c"] = {
        "min": min(bat) if bat else None,
        "max": max(bat) if bat else None,
    }
    out["paused_s_total"] = paused
    summary_tasks: dict[str, Any] = {}
    for task, vals in out["tasks"].items():
        summary_tasks[task] = {
            "infer_ms_p50": percentile(vals["infer_ms"], 0.50),
            "infer_ms_p95": percentile(vals["infer_ms"], 0.95),
            "total_ms_p50": percentile(vals["total_ms"], 0.50),
            "total_ms_p95": percentile(vals["total_ms"], 0.95),
            "n": len(vals["infer_ms"]),
        }
    out["tasks"] = summary_tasks
    return out


def read_culane_lines(path: Path) -> list[list[list[float]]]:
    """CULane .lines.txt → list of lanes, each a list of [x,y]."""
    lanes: list[list[list[float]]] = []
    if not path.is_file():
        raise FileNotFoundError(str(path))
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        nums = [float(x) for x in parts]
        pts = [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]
        if len(pts) >= 2:
            lanes.append(pts)
    return lanes


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def _copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def prepare_set(
    set_name: str,
    n: int,
    seed: int,
    out_dir: Path,
    *,
    culane_root: Path | None = None,
    bdd_images: Path | None = None,
    kitti_object_root: Path | None = None,
    kitti_ids: Path | None = None,
) -> dict[str, Any]:
    set_dir = out_dir / set_name
    img_dir = set_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(SET_TASKS[set_name])
    items: list[dict[str, Any]] = []
    sample_ids: dict[str, str] = {}

    if set_name == "culane_test":
        if culane_root is None:
            raise ValueError("--culane-root required for culane_test")
        list_file = culane_root / "list" / "test.txt"
        lines = [ln.strip().replace("\\", "/") for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # strip leading slash; candidates are relative paths
        candidates = [ln.lstrip("/") for ln in lines]
        selected = deterministic_sample(candidates, n, seed)
        for rel in selected:
            src = culane_root / rel
            fid = flat_id(rel)
            ext = Path(rel).suffix or ".jpg"
            dest_rel = f"img/{fid}{ext}"
            _copy_image(src, set_dir / dest_rel)
            sample_ids[fid] = rel
            items.append({"id": fid, "file": dest_rel, "tasks": list(tasks)})

    elif set_name == "bdd_val":
        if bdd_images is None:
            raise ValueError("--bdd-images required for bdd_val")
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = sorted(p for p in bdd_images.rglob("*") if p.suffix.lower() in exts)
        # candidate id = path relative to bdd_images (posix)
        rels = [str(p.relative_to(bdd_images)).replace("\\", "/") for p in files]
        selected = deterministic_sample(rels, n, seed)
        for rel in selected:
            src = bdd_images / rel
            fid = flat_id(rel)
            ext = Path(rel).suffix
            dest_rel = f"img/{fid}{ext}"
            _copy_image(src, set_dir / dest_rel)
            sample_ids[fid] = rel
            items.append({"id": fid, "file": dest_rel, "tasks": list(tasks)})

    elif set_name == "kitti_object":
        if kitti_object_root is None or kitti_ids is None:
            raise ValueError("--kitti-object-root and --kitti-ids required for kitti_object")
        ids_payload = json.loads(kitti_ids.read_text(encoding="utf-8"))
        test_ids = [str(x) for x in ids_payload.get("test", [])]
        candidates: list[str] = []
        for iid in test_ids:
            img = kitti_object_root / "image_2" / f"{iid}.png"
            if img.is_file():
                candidates.append(iid)
        selected = deterministic_sample(candidates, n, seed)
        for iid in selected:
            src = kitti_object_root / "image_2" / f"{iid}.png"
            fid = flat_id(iid)
            dest_rel = f"img/{fid}.png"
            _copy_image(src, set_dir / dest_rel)
            sample_ids[fid] = f"image_2/{iid}.png"
            calib_path = kitti_object_root / "calib" / f"{iid}.txt"
            label_path = kitti_object_root / "label_2" / f"{iid}.txt"
            fy = parse_kitti_object_fy(calib_path.read_text(encoding="utf-8")) if calib_path.is_file() else None
            boxes = (
                parse_kitti_object_range_boxes(label_path.read_text(encoding="utf-8"))
                if label_path.is_file()
                else []
            )
            item: dict[str, Any] = {
                "id": fid,
                "file": dest_rel,
                "tasks": list(tasks),
                "fy": fy,
                "range_boxes": boxes,
            }
            items.append(item)
    else:
        raise ValueError(f"unknown set {set_name}")

    manifest = {"set": set_name, "items": items}
    write_json(set_dir / "manifest.json", manifest)
    write_json(set_dir / "sample_ids.json", sample_ids)
    return manifest


# ---------------------------------------------------------------------------
# replica
# ---------------------------------------------------------------------------


def _load_manifest(set_dir: Path) -> dict[str, Any]:
    return json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))


def _load_sample_ids(set_dir: Path) -> dict[str, str]:
    p = set_dir / "sample_ids.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def replica_object_item(
    image_path: Path,
    onnx: Path,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    import time

    import cv2
    from eval_kitti_cross_domain import predict_onnx

    names = class_names or list(BDD_CLASS_NAMES)
    t0 = time.perf_counter()
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise RuntimeError(f"failed to read image {image_path}")
    t_decode = time.perf_counter()
    dets = predict_onnx(onnx, bgr, names, imgsz=320, conf_thresh=DEFAULT_CONF, iou_thresh=DEFAULT_IOU)
    t1 = time.perf_counter()
    boxes = [
        {"cls": d.class_name, "score": float(d.score), "x1": float(d.x1), "y1": float(d.y1), "x2": float(d.x2), "y2": float(d.y2)}
        for d in dets
    ]
    return {
        "boxes": boxes,
        "infer_ms": (t1 - t_decode) * 1000.0,
        "total_ms": (t1 - t0) * 1000.0,
    }


def replica_range_item(
    range_boxes: list[dict[str, Any]],
    fy: float,
    prior: RangeSizePrior,
) -> dict[str, Any]:
    estimates: list[dict[str, Any]] = []
    for b in range_boxes:
        h = float(b["y2"]) - float(b["y1"])
        est = prior.estimate(str(b["cls"]), h, float(fy))
        estimates.append(
            {
                "cls": b["cls"],
                "range_m": None if est is None else est.range_m,
                "sigma_m": None if est is None else est.sigma_m,
            }
        )
    return {"estimates": estimates, "infer_ms": 0.0, "total_ms": 0.0}


def replica_lane_item(
    pred_root: Path | None,
    orig_rel: str,
    task: str,
) -> dict[str, Any]:
    if pred_root is None:
        return {"lanes": [], "infer_ms": 0.0, "total_ms": 0.0, "error": f"missing --{task.replace('lane_', '')}-pred"}
    # orig_rel like a/b/c.jpg → a/b/c.lines.txt
    rel = orig_rel.replace("\\", "/")
    stem = str(Path(rel).with_suffix("")).replace("\\", "/")
    lines_path = pred_root / f"{stem}.lines.txt"
    if not lines_path.is_file():
        return {"lanes": [], "infer_ms": 0.0, "total_ms": 0.0, "error": f"missing prediction {lines_path}"}
    lanes = read_culane_lines(lines_path)
    return {"lanes": lanes, "infer_ms": 0.0, "total_ms": 0.0}


def run_replica(
    set_name: str,
    out_dir: Path,
    *,
    onnx: Path | None = None,
    size_prior: Path | None = None,
    clrnet_pred: Path | None = None,
    ufld_pred: Path | None = None,
) -> dict[str, Any]:
    set_dir = out_dir / set_name
    manifest = _load_manifest(set_dir)
    sample_ids = _load_sample_ids(set_dir)
    prior = RangeSizePrior.from_path(size_prior) if size_prior else None
    items_out: list[dict[str, Any]] = []

    for it in manifest.get("items") or []:
        item: dict[str, Any] = {
            "id": it["id"],
            "file": it["file"],
            "tasks": list(it.get("tasks") or []),
            "thermal_status": None,
            "battery_temp_c": None,
            "timestamp": None,
            "paused_s": 0.0,
            "error": None,
        }
        errors: list[str] = []
        for task in item["tasks"]:
            try:
                if task == "object":
                    if onnx is None:
                        raise ValueError("--onnx required for object replica")
                    item["object"] = replica_object_item(set_dir / it["file"], onnx)
                elif task == "range":
                    if prior is None:
                        raise ValueError("--size-prior required for range replica")
                    fy = it.get("fy")
                    if fy is None:
                        raise ValueError(f"missing fy for {it['id']}")
                    item["range"] = replica_range_item(it.get("range_boxes") or [], float(fy), prior)
                elif task in ("lane_clrnet", "lane_ufld"):
                    orig = sample_ids.get(it["id"], it["id"])
                    pred = clrnet_pred if task == "lane_clrnet" else ufld_pred
                    block = replica_lane_item(pred, orig, task)
                    item[task] = block
                    if block.get("error"):
                        errors.append(str(block["error"]))
                else:
                    errors.append(f"unknown task {task}")
            except Exception as exc:  # noqa: BLE001 — batch must continue
                errors.append(f"{task}: {exc}")
        if errors:
            item["error"] = "; ".join(errors)
        items_out.append(item)

    payload = {"set": set_name, "source": "pc_replica", "items": items_out, "note": NOTE}
    write_json(set_dir / "replica.json", payload)
    return payload


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


def _index_by_id(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(it["id"]): it for it in items if "id" in it}


def run_compare(
    set_name: str,
    out_dir: Path,
    phone_path: Path,
    *,
    protocol_path: Path = PROTOCOL_PATH,
) -> dict[str, Any]:
    set_dir = out_dir / set_name
    replica = json.loads((set_dir / "replica.json").read_text(encoding="utf-8"))
    phone = json.loads(phone_path.read_text(encoding="utf-8"))
    rep_items = replica.get("items") or []
    phone_items = phone.get("items") or []
    phone_by_id = _index_by_id(phone_items)

    obj_matched = obj_total = 0
    obj_phone_extra = 0
    score_diffs: list[float] = []
    lane_stats: dict[str, dict[str, Any]] = {
        "lane_clrnet": {"matched": 0, "replica": 0, "count_mismatch_images": 0, "dx": []},
        "lane_ufld": {"matched": 0, "replica": 0, "count_mismatch_images": 0, "dx": []},
    }
    range_rels: list[float] = []
    range_within = 0
    range_n = 0

    for rit in rep_items:
        pid = str(rit["id"])
        pit = phone_by_id.get(pid)
        if pit is None:
            continue
        if "object" in (rit.get("tasks") or []) and isinstance(rit.get("object"), dict) and isinstance(pit.get("object"), dict):
            m = match_object_boxes(rit["object"].get("boxes") or [], pit["object"].get("boxes") or [])
            obj_matched += m["matched"]
            obj_total += m["replica_boxes"]
            obj_phone_extra += m["phone_extra"]
            score_diffs.extend(m["score_abs_diffs"])
        for lane_task in ("lane_clrnet", "lane_ufld"):
            if lane_task not in (rit.get("tasks") or []):
                continue
            rb = rit.get(lane_task) or {}
            pb = pit.get(lane_task) or {}
            if not isinstance(rb, dict) or not isinstance(pb, dict):
                continue
            m = match_lanes(pb.get("lanes") or [], rb.get("lanes") or [])
            st = lane_stats[lane_task]
            st["matched"] += m["matched"]
            st["replica"] += m["replica_lanes"]
            if m["count_mismatch"]:
                st["count_mismatch_images"] += 1
            st["dx"].extend(m["mean_abs_dx"])
        if "range" in (rit.get("tasks") or []) and isinstance(rit.get("range"), dict) and isinstance(pit.get("range"), dict):
            cr = compare_range_estimates(pit["range"].get("estimates") or [], rit["range"].get("estimates") or [])
            range_rels.extend(cr["rels"])
            range_within += cr["within_tol"]
            range_n += cr["n"]

    object_rate = (obj_matched / obj_total) if obj_total else None
    if set_name != "bdd_val":
        # only report object when the set involves it; still fine if None
        pass
    if set_name == "bdd_val" and object_rate is None:
        object_rate = 1.0 if obj_total == 0 else object_rate

    lane_rates: dict[str, float] = {}
    lane_detail: dict[str, Any] = {}
    for name, st in lane_stats.items():
        if set_name != "culane_test" and st["replica"] == 0:
            continue
        rate = (st["matched"] / st["replica"]) if st["replica"] else 1.0
        if set_name == "culane_test" or st["replica"] > 0:
            lane_rates[name] = rate
            lane_detail[name] = {
                "match_rate": rate,
                "matched": st["matched"],
                "replica_lanes": st["replica"],
                "count_mismatch_images": st["count_mismatch_images"],
                "mean_abs_dx_p50": percentile(st["dx"], 0.50),
                "mean_abs_dx_p95": percentile(st["dx"], 0.95),
            }

    range_all_within: bool | None = None
    range_detail: dict[str, Any] | None = None
    if set_name == "kitti_object" or range_n > 0:
        range_all_within = (max(range_rels) <= RANGE_REL_TOL) if range_rels else True
        range_detail = {
            "fraction_within_1pct": (range_within / range_n) if range_n else 1.0,
            "max_rel": max(range_rels) if range_rels else 0.0,
            "n": range_n,
            "all_within_1pct": range_all_within,
        }

    # Gate inputs: only for metrics that apply to this set
    gate_object = object_rate if set_name == "bdd_val" else None
    gate_lanes = lane_rates if set_name == "culane_test" else None
    gate_range = range_all_within if set_name == "kitti_object" else None
    gates = evaluate_parity_gates(gate_object, gate_lanes, gate_range)

    tasks_for_latency = list(SET_TASKS.get(set_name, []))
    latency = summarize_latency(phone_items, tasks_for_latency)

    parity: dict[str, Any] = {
        "schema": "phone-parity-v1",
        "set": set_name,
        "protocol_sha256": sha256_file(protocol_path) if protocol_path.is_file() else None,
        "git_commit": git_commit(),
        "gates": gates,
        "object": {
            "match_rate": object_rate,
            "matched": obj_matched,
            "replica_boxes": obj_total,
            "phone_extra": obj_phone_extra,
            "score_abs_diff_p50": percentile(score_diffs, 0.50),
            "score_abs_diff_p95": percentile(score_diffs, 0.95),
        }
        if set_name == "bdd_val" or obj_total > 0
        else None,
        "lanes": lane_detail or None,
        "range": range_detail,
        "latency_phone": latency,
        "note": NOTE,
    }
    # drop null tops for cleanliness
    parity = {k: v for k, v in parity.items() if v is not None}

    write_json(set_dir / "parity.json", parity)
    _write_parity_md(set_dir / "parity.md", parity)
    _write_latency_chart(set_dir / f"latency_{set_name}.png", latency, set_name)
    return parity


def _write_parity_md(path: Path, parity: dict[str, Any]) -> None:
    lines = [
        f"# Phone parity — `{parity.get('set')}`",
        "",
        f"Overall: **{parity.get('gates', {}).get('overall', '?')}**",
        "",
        f"- protocol sha256: `{parity.get('protocol_sha256')}`",
        f"- git commit: `{parity.get('git_commit')}`",
        "",
    ]
    gates = parity.get("gates") or {}
    lines.append("## Gates")
    lines.append("")
    for k, v in gates.items():
        if k == "overall":
            continue
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    if parity.get("object"):
        lines.append("## Object")
        lines.append("")
        for k, v in parity["object"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    if parity.get("lanes"):
        lines.append("## Lanes")
        lines.append("")
        for name, detail in parity["lanes"].items():
            lines.append(f"### {name}")
            for k, v in detail.items():
                lines.append(f"- {k}: {v}")
            lines.append("")
    if parity.get("range"):
        lines.append("## Range")
        lines.append("")
        for k, v in parity["range"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    lat = parity.get("latency_phone") or {}
    lines.append("## Latency (phone)")
    lines.append("")
    for task, s in (lat.get("tasks") or {}).items():
        lines.append(f"- `{task}`: infer p50/p95={s.get('infer_ms_p50')}/{s.get('infer_ms_p95')} ms; total p50/p95={s.get('total_ms_p50')}/{s.get('total_ms_p95')} ms")
    lines.append(f"- thermal_status_hist: {lat.get('thermal_status_hist')}")
    lines.append(f"- battery_temp_c: {lat.get('battery_temp_c')}")
    lines.append(f"- paused_s_total: {lat.get('paused_s_total')}")
    lines.append("")
    lines.append(f"_{NOTE}_")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_latency_chart(path: Path, latency: dict[str, Any], set_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = latency.get("tasks") or {}
    names = list(tasks.keys())
    if not names:
        # empty chart placeholder
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.set_title(f"latency_{set_name} (no data)")
        ax.set_xlabel("task")
        ax.set_ylabel("ms")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
        return

    x = np.arange(len(names))
    infer_p50 = [tasks[n].get("infer_ms_p50") or 0.0 for n in names]
    infer_p95 = [tasks[n].get("infer_ms_p95") or 0.0 for n in names]
    total_p50 = [tasks[n].get("total_ms_p50") or 0.0 for n in names]
    total_p95 = [tasks[n].get("total_ms_p95") or 0.0 for n in names]
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 1.5 * width, infer_p50, width, label="infer p50")
    ax.bar(x - 0.5 * width, infer_p95, width, label="infer p95")
    ax.bar(x + 0.5 * width, total_p50, width, label="total p50")
    ax.bar(x + 1.5 * width, total_p95, width, label="total p95")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("ms")
    ax.set_title(f"Phone latency — {set_name}")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phone↔PC parity tooling (phone_on_device_parity)")
    sub = p.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Sample images and write E10 manifest")
    prep.add_argument("--set", dest="set_name", required=True, choices=SETS)
    prep.add_argument("--n", type=int, default=200)
    prep.add_argument("--seed", type=int, default=17)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--culane-root", type=Path, default=None)
    prep.add_argument("--bdd-images", type=Path, default=None)
    prep.add_argument("--kitti-object-root", type=Path, default=None)
    prep.add_argument("--kitti-ids", type=Path, default=None)

    rep = sub.add_parser("replica", help="Write PC replica.json")
    rep.add_argument("--set", dest="set_name", required=True, choices=SETS)
    rep.add_argument("--dir", dest="out_dir", type=Path, required=True)
    rep.add_argument("--onnx", type=Path, default=None)
    rep.add_argument("--size-prior", type=Path, default=None)
    rep.add_argument("--clrnet-pred", type=Path, default=None)
    rep.add_argument("--ufld-pred", type=Path, default=None)

    cmp_ = sub.add_parser("compare", help="Compare phone results vs replica")
    cmp_.add_argument("--set", dest="set_name", required=True, choices=SETS)
    cmp_.add_argument("--dir", dest="out_dir", type=Path, required=True)
    cmp_.add_argument("--phone", type=Path, required=True)
    cmp_.add_argument("--out", type=Path, default=None, help="Unused; writes under <dir>/<set>/")
    cmp_.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # --help contains non-ASCII; a cp1252 Windows console cannot print it
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        prepare_set(
            args.set_name,
            args.n,
            args.seed,
            args.out,
            culane_root=args.culane_root,
            bdd_images=args.bdd_images,
            kitti_object_root=args.kitti_object_root,
            kitti_ids=args.kitti_ids,
        )
        return 0
    if args.cmd == "replica":
        run_replica(
            args.set_name,
            args.out_dir,
            onnx=args.onnx,
            size_prior=args.size_prior,
            clrnet_pred=args.clrnet_pred,
            ufld_pred=args.ufld_pred,
        )
        return 0
    if args.cmd == "compare":
        run_compare(args.set_name, args.out_dir, args.phone, protocol_path=args.protocol)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
