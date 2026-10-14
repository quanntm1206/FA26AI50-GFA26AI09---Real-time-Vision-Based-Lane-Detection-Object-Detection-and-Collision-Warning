"""DAv2 input-size evaluation on KITTI Object (protocol dav2_input_size_protocol_v1).

Offline research only — not a real-vehicle safety system.

  python scripts/risk/dav2_input_size_eval.py \\
    --object-root D:/kitti_object/training \\
    --protocol configs/risk/dav2_input_size_protocol_v1.json \\
    --phase {split,dev,test} --out <dir> [--sizes WxH ...] [--device cuda]

Do not open licensed KITTI imagery/labels from agent sessions; tests use synthetics.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

NOTE = "offline research analysis; not a real-vehicle safety system"
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "risk" / "dav2_input_size_protocol_v1.json"
DEFAULT_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
GEODEPTH_SRC = (
    Path(r"E:/wt_khang_proto") / "Phân chia" / "Khang" / "adas-geodepth" / "src"
)
VEHICLE_TYPES = frozenset({"Car", "Van", "Truck"})
MAX_TRUNCATION = 0.3
MAX_OCCLUSION = 1
MIN_BOX_HEIGHT_PX = 25.0
GT_RANGE_MIN_M = 2.0
GT_RANGE_MAX_M = 80.0
DIST_BINS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0))
WARMUP_FRAMES = 20
LATENCY_BUDGET_MULT = 1.5
DELTA1_SLACK = 0.01
ABSREL_IMPROVE_THRESH = 0.20
SPLIT_SEED = 17
SPLIT_HOLDOUT = 0.1


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


kre = _load_module("kitti_range_eval", REPO_ROOT / "scripts" / "risk" / "kitti_range_eval.py")
bottom_corners_camera = kre.bottom_corners_camera
gt_longitudinal_m = kre.gt_longitudinal_m


def load_protocol(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().replace("*", "x").split("x")
    return int(w), int(h)


def size_key(wh: tuple[int, int] | list[int]) -> str:
    return f"{int(wh[0])}x{int(wh[1])}"


def pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 6) if xs else None


def mean_or_none(xs: list[float]) -> float | None:
    return round(float(np.mean(xs)), 6) if xs else None


def read_calib_fx_key(path: Path) -> tuple[float, str]:
    """Parse KITTI calib file → (fx from P2, calib_key of joined raw values)."""
    values: dict[str, list[float]] = {}
    raw: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        raw.append(rest.strip())
        values[name.strip()] = [float(v) for v in rest.split()]
    if "P2" not in values or len(values["P2"]) < 12:
        raise ValueError(f"missing P2 in {path}")
    p2 = np.asarray(values["P2"], dtype=np.float64).reshape(3, 4)
    return float(p2[0, 0]), "|".join(raw)


def parse_object_label_line(line: str) -> dict | None:
    """Parse one KITTI Object label_2 line (no frame/track columns)."""
    fields = line.split()
    if not fields:
        return None
    if fields[0] == "DontCare":
        return None
    if len(fields) < 15:
        raise ValueError(f"KITTI Object label needs >=15 fields, got {len(fields)}")
    obj_type = fields[0]
    truncated = float(fields[1])
    occluded = int(float(fields[2]))
    alpha = float(fields[3])
    x1, y1, x2, y2 = (float(fields[4]), float(fields[5]), float(fields[6]), float(fields[7]))
    h, w, length = float(fields[8]), float(fields[9]), float(fields[10])
    x, y, z = float(fields[11]), float(fields[12]), float(fields[13])
    ry = float(fields[14])
    long_m = gt_longitudinal_m(h, w, length, x, y, z, ry)
    return {
        "type": obj_type,
        "truncated": truncated,
        "occluded": occluded,
        "alpha": alpha,
        "bbox": (x1, y1, x2, y2),
        "h": h,
        "w": w,
        "l": length,
        "x": x,
        "y": y,
        "z": z,
        "ry": ry,
        "gt_longitudinal_m": long_m,
        "box_h": y2 - y1,
        "box_w": x2 - x1,
    }


def is_eligible(obj: dict) -> bool:
    """Protocol object filters for DAv2 input-size eval."""
    if obj["type"] not in VEHICLE_TYPES:
        return False
    if obj["truncated"] > MAX_TRUNCATION:
        return False
    if obj["occluded"] > MAX_OCCLUSION:
        return False
    if obj["box_h"] < MIN_BOX_HEIGHT_PX:
        return False
    r = float(obj["gt_longitudinal_m"])
    if not (GT_RANGE_MIN_M <= r <= GT_RANGE_MAX_M):
        return False
    return True


def core_bbox(bbox: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Central 50% (width and height) of a 2D box as inclusive-exclusive integer slices."""
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    cx1 = x1 + 0.25 * bw
    cx2 = x2 - 0.25 * bw
    cy1 = y1 + 0.25 * bh
    cy2 = y2 - 0.25 * bh
    ix1 = int(math.floor(cx1))
    iy1 = int(math.floor(cy1))
    ix2 = int(math.ceil(cx2))
    iy2 = int(math.ceil(cy2))
    return ix1, iy1, ix2, iy2


def box_core_median(depth: np.ndarray, bbox: tuple[float, float, float, float]) -> float | None:
    """Median predicted depth inside the central 50% of the GT 2D box."""
    h, w = depth.shape[:2]
    ix1, iy1, ix2, iy2 = core_bbox(bbox)
    ix1 = max(0, min(w, ix1))
    ix2 = max(0, min(w, ix2))
    iy1 = max(0, min(h, iy1))
    iy2 = max(0, min(h, iy2))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    patch = depth[iy1:iy2, ix1:ix2]
    vals = patch[np.isfinite(patch) & (patch > 0)]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def bin_key(range_m: float) -> str | None:
    last_hi = DIST_BINS[-1][1]
    for lo, hi in DIST_BINS:
        if hi == last_hi:
            if lo <= range_m <= hi:
                return f"[{int(lo)},{int(hi)}]"
        elif lo <= range_m < hi:
            return f"[{int(lo)},{int(hi)})"
    return None


def import_day_split() -> Callable[..., dict[str, tuple[str, str]]]:
    src = os.environ.get("KHANG_GEODEPTH_SRC", str(GEODEPTH_SRC))
    if src not in sys.path:
        sys.path.insert(0, src)
    from geodepth.data.splits import day_split  # type: ignore[import-not-found]

    return day_split


def day_split_from_calib_rows(
    rows: list[dict],
    *,
    seed: int = SPLIT_SEED,
    holdout_fraction: float = SPLIT_HOLDOUT,
    day_split_fn: Callable[..., dict[str, tuple[str, str]]] | None = None,
) -> dict:
    """Wrap geodepth day_split → protocol {dev, test, groups, counts}."""
    fn = day_split_fn or import_day_split()
    mapping = fn(rows, seed=seed, holdout_fraction=holdout_fraction)
    # Rebuild group fx/counts from rows + mapping.
    sid_to_fx = {r["sample_id"]: float(r["fx"]) for r in rows}
    sid_to_key = {r["sample_id"]: r["calib_key"] for r in rows}
    group_sids: dict[str, list[str]] = defaultdict(list)
    group_fx: dict[str, float] = {}
    for sid, (split, group) in mapping.items():
        group_sids[group].append(sid)
        group_fx[group] = sid_to_fx[sid]
    # g0 = largest calib group (ordered[0]); holdout → dev
    # g1 = second; val → test
    dev = sorted(sid for sid, (sp, _) in mapping.items() if sp == "holdout")
    test = sorted(sid for sid, (sp, _) in mapping.items() if sp == "val")
    groups = {
        g: {
            "fx": group_fx[g],
            "count": len(group_sids[g]),
            "calib_key": sid_to_key[group_sids[g][0]],
        }
        for g in sorted(group_sids)
    }
    return {
        "dev": dev,
        "test": test,
        "groups": groups,
        "counts": {"dev": len(dev), "test": len(test)},
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "mapping": {sid: {"split": sp, "group": g} for sid, (sp, g) in mapping.items()},
    }


def collect_calib_rows(object_root: Path) -> list[dict]:
    calib_dir = object_root / "calib"
    if not calib_dir.is_dir():
        raise SystemExit(f"missing calib dir: {calib_dir}")
    rows: list[dict] = []
    for path in sorted(calib_dir.glob("*.txt")):
        fx, key = read_calib_fx_key(path)
        rows.append({"sample_id": path.stem, "calib_key": key, "fx": fx})
    if not rows:
        raise SystemExit(f"no calib files under {calib_dir}")
    return rows


def phase_split(object_root: Path, out: Path) -> dict:
    rows = collect_calib_rows(object_root)
    result = day_split_from_calib_rows(rows)
    out.mkdir(parents=True, exist_ok=True)
    split_path = out / "split_ids.json"
    payload = {k: v for k, v in result.items() if k != "mapping"}
    # Keep a compact mapping optionally useful for debugging without bloating? Task asks
    # for lists + groups + counts; omit full mapping from disk for clarity.
    split_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    needed = sorted(set(result["dev"]) | set(result["test"]))
    needed_path = out / "needed_ids.txt"
    needed_path.write_text("\n".join(needed) + ("\n" if needed else ""), encoding="utf-8")
    print(f"needed_ids ({len(needed)}):")
    for sid in needed:
        print(sid)
    return result


def import_make_depth_backend() -> Callable[..., Any] | None:
    runtime_dir = os.environ.get("KHANG_RUNTIME_DIR")
    candidates: list[Path] = []
    if runtime_dir:
        candidates.append(Path(runtime_dir))
    candidates.append(
        Path(r"E:/wt_khang_proto") / "Phân chia" / "Integration_Triet_Khang" / "runtime"
    )
    for d in candidates:
        mod_path = d / "parallel_perception.py"
        if not mod_path.is_file():
            continue
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        try:
            spec = importlib.util.spec_from_file_location("parallel_perception", mod_path)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            fn = getattr(mod, "make_depth_backend", None)
            if callable(fn):
                return fn
        except Exception:  # noqa: BLE001
            continue
    return None


def build_predict_fn(
    *,
    device: str,
    depth_size: tuple[int, int],
    model_id: str,
    predict_override: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[Callable[[np.ndarray], np.ndarray], dict]:
    if predict_override is not None:
        return predict_override, {"model_id": model_id, "backend": "override"}

    make_backend = import_make_depth_backend()
    if make_backend is None:
        raise SystemExit(
            "make_depth_backend not importable; set KHANG_RUNTIME_DIR to "
            "Integration_Triet_Khang/runtime"
        )
    dev_arg = device
    if device.startswith("cuda"):
        parts = device.split(":")
        dev_arg = parts[1] if len(parts) > 1 else "0"
    backend = make_backend(model_id, dev_arg, depth_size, id_map={0: "kitti_object"})
    info = dict(getattr(backend, "info", {}) or {})
    info["backend"] = "make_depth_backend"

    def predict(img_rgb: np.ndarray) -> np.ndarray:
        infer = getattr(backend, "_infer_frame", None)
        if infer is not None:

            class _Fr:
                pass

            fr = _Fr()
            fr.image = img_rgb  # RGB as required by runtime / ImageNet norm
            fr.frame_id = 0
            payload = infer(fr)
            depth = payload["map"] if isinstance(payload, dict) else payload
        else:
            depth = backend.infer(img_rgb)
        return np.asarray(depth, dtype=np.float32)

    return predict, info


def resize_depth_bilinear(pred: np.ndarray, height: int, width: int) -> np.ndarray:
    import cv2

    return cv2.resize(pred, (width, height), interpolation=cv2.INTER_LINEAR)


def load_split_ids(out: Path) -> dict:
    path = out / "split_ids.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run --phase split first")
    return json.loads(path.read_text(encoding="utf-8"))


def load_eligible_objects(label_path: Path) -> list[dict]:
    objs: list[dict] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = parse_object_label_line(line)
        if row is not None and is_eligible(row):
            objs.append(row)
    return objs


def _bin_labels() -> list[str]:
    labels: list[str] = []
    last_hi = DIST_BINS[-1][1]
    for lo, hi in DIST_BINS:
        if hi == last_hi:
            labels.append(f"[{int(lo)},{int(hi)}]")
        else:
            labels.append(f"[{int(lo)},{int(hi)})")
    return labels


def compute_metrics(pairs: list[dict]) -> dict:
    """Aggregate AbsRel / δ1 / signed log ratio from {pred, gt, type} rows."""
    absrels: list[float] = []
    log_ratios: list[float] = []
    delta1_flags: list[float] = []
    by_bin: dict[str, list[float]] = {k: [] for k in _bin_labels()}
    by_bin_d1: dict[str, list[float]] = {k: [] for k in _bin_labels()}
    by_class: dict[str, list[float]] = defaultdict(list)
    by_class_d1: dict[str, list[float]] = defaultdict(list)

    for row in pairs:
        pred = float(row["pred"])
        gt = float(row["gt"])
        if not (math.isfinite(pred) and math.isfinite(gt) and pred > 0 and gt > 0):
            continue
        absrel = abs(pred - gt) / gt
        ratio = max(pred / gt, gt / pred)
        d1 = 1.0 if ratio < 1.25 else 0.0
        absrels.append(absrel)
        log_ratios.append(math.log(pred / gt))
        delta1_flags.append(d1)
        bk = bin_key(gt)
        cls = str(row["type"])
        if bk is not None and bk in by_bin:
            by_bin[bk].append(absrel)
            by_bin_d1[bk].append(d1)
        by_class[cls].append(absrel)
        by_class_d1[cls].append(d1)

    def _summ(vals: list[float], d1s: list[float]) -> dict:
        return {
            "n": len(vals),
            "absrel_p50": pct(vals, 50),
            "absrel_p90": pct(vals, 90),
            "absrel_mean": mean_or_none(vals),
            "delta1": mean_or_none(d1s),
        }

    return {
        "n": len(absrels),
        "absrel_p50": pct(absrels, 50),
        "absrel_p90": pct(absrels, 90),
        "absrel_mean": mean_or_none(absrels),
        "delta1": mean_or_none(delta1_flags),
        "signed_median_log_ratio": pct(log_ratios, 50),
        "by_bin": {k: _summ(by_bin[k], by_bin_d1[k]) for k in _bin_labels()},
        "by_class": {
            cls: _summ(by_class[cls], by_class_d1[cls]) for cls in sorted(by_class)
        },
    }


def select_size(
    candidates: list[tuple[int, int]],
    metrics_by_size: dict[str, dict],
    *,
    baseline_wh: tuple[int, int],
    latency_mult: float = LATENCY_BUDGET_MULT,
) -> dict:
    """Lowest AbsRel p50 among candidates with latency_p50 <= mult * baseline; ties → lower latency."""
    base_key = size_key(baseline_wh)
    if base_key not in metrics_by_size:
        raise ValueError(f"baseline {base_key} missing from metrics")
    base_lat = metrics_by_size[base_key].get("latency_p50")
    if base_lat is None:
        raise ValueError("baseline latency_p50 is None")
    budget = float(base_lat) * float(latency_mult)
    table: list[dict] = []
    eligible: list[tuple[float, float, str]] = []
    for wh in candidates:
        sk = size_key(wh)
        row = metrics_by_size[sk]
        lat = row.get("latency_p50")
        absrel = row.get("absrel_p50")
        ok = lat is not None and absrel is not None and float(lat) <= budget
        entry = {
            "size": sk,
            "absrel_p50": absrel,
            "latency_p50": lat,
            "eligible": bool(ok),
        }
        table.append(entry)
        if ok:
            eligible.append((float(absrel), float(lat), sk))
    if not eligible:
        raise ValueError("no candidate meets latency budget vs baseline")
    eligible.sort(key=lambda t: (t[0], t[1], t[2]))
    selected = eligible[0][2]
    return {
        "selected": selected,
        "baseline": base_key,
        "latency_budget": round(budget, 6),
        "latency_mult": latency_mult,
        "table": table,
    }


def relative_improvement(baseline: float, selected: float) -> float:
    if baseline == 0:
        return 0.0 if selected == 0 else float("inf")
    return (baseline - selected) / baseline


def evaluate_gate(
    baseline_metrics: dict,
    selected_metrics: dict,
    *,
    absrel_improve_thresh: float = ABSREL_IMPROVE_THRESH,
    delta1_slack: float = DELTA1_SLACK,
) -> dict:
    b_abs = baseline_metrics.get("absrel_p50")
    s_abs = selected_metrics.get("absrel_p50")
    b_d1 = baseline_metrics.get("delta1")
    s_d1 = selected_metrics.get("delta1")
    if None in (b_abs, s_abs, b_d1, s_d1):
        return {
            "decision": "NO-GO",
            "reason": "missing_metrics",
            "absrel_p50_relative_improvement": None,
            "delta1_ok": False,
        }
    improve = relative_improvement(float(b_abs), float(s_abs))
    absrel_ok = improve >= absrel_improve_thresh
    delta1_ok = float(s_d1) >= float(b_d1) - delta1_slack
    decision = "GO" if (absrel_ok and delta1_ok) else "NO-GO"
    return {
        "decision": decision,
        "absrel_p50_relative_improvement": round(improve, 6),
        "absrel_improve_thresh": absrel_improve_thresh,
        "absrel_ok": absrel_ok,
        "delta1_baseline": b_d1,
        "delta1_selected": s_d1,
        "delta1_slack": delta1_slack,
        "delta1_ok": delta1_ok,
        "baseline_absrel_p50": b_abs,
        "selected_absrel_p50": s_abs,
    }


def measure_latencies_ms(
    predict: Callable[[np.ndarray], np.ndarray],
    frames: list[np.ndarray],
    *,
    warmup: int = WARMUP_FRAMES,
    use_cuda: bool = False,
) -> list[float]:
    """GPU latency per frame in ms (I/O excluded; optional cuda synchronize)."""
    if not frames:
        return []
    import torch

    n = len(frames)
    for i in range(warmup):
        predict(frames[i % n])
    if use_cuda:
        torch.cuda.synchronize()
    times: list[float] = []
    for img in frames:
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = predict(img)
        if use_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def evaluate_size_on_ids(
    object_root: Path,
    sample_ids: list[str],
    *,
    predict: Callable[[np.ndarray], np.ndarray],
    measure_latency: bool = True,
    device: str = "cuda",
    preloaded: dict[str, tuple[np.ndarray, list[dict]]] | None = None,
) -> dict:
    """Run depth on sample_ids; return metrics + optional latency."""
    import cv2

    pairs: list[dict] = []
    rgb_frames: list[np.ndarray] = []
    for sid in sample_ids:
        if preloaded is not None:
            img_rgb, objs = preloaded[sid]
        else:
            img_path = object_root / "image_2" / f"{sid}.png"
            label_path = object_root / "label_2" / f"{sid}.txt"
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit(f"failed to read image: {img_path}")
            img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            objs = load_eligible_objects(label_path)
        if measure_latency:
            rgb_frames.append(img_rgb)
        pred = predict(img_rgb)
        pred_r = resize_depth_bilinear(pred, img_rgb.shape[0], img_rgb.shape[1])
        for obj in objs:
            med = box_core_median(pred_r, obj["bbox"])
            if med is None:
                continue
            pairs.append(
                {
                    "pred": med,
                    "gt": float(obj["gt_longitudinal_m"]),
                    "type": obj["type"],
                    "gt_longitudinal_m": float(obj["gt_longitudinal_m"]),
                    "sample_id": sid,
                }
            )

    metrics = compute_metrics(pairs)
    use_cuda = device.startswith("cuda")
    if measure_latency and rgb_frames:
        lats = measure_latencies_ms(predict, rgb_frames, use_cuda=use_cuda)
        metrics["latency_p50"] = pct(lats, 50)
        metrics["latency_p95"] = pct(lats, 95)
        metrics["latency_n"] = len(lats)
    else:
        metrics["latency_p50"] = None
        metrics["latency_p95"] = None
        metrics["latency_n"] = 0
    metrics["n_images"] = len(sample_ids)
    return metrics


def write_charts(out: Path, metrics_by_size: dict[str, dict], selected: str | None = None) -> None:
    sizes = list(metrics_by_size.keys())
    absrels = [metrics_by_size[s].get("absrel_p50") or 0.0 for s in sizes]
    lats = [metrics_by_size[s].get("latency_p50") or 0.0 for s in sizes]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#2E86AB" if s != selected else "#E94F37" for s in sizes]
    ax.bar(sizes, absrels, color=colors)
    ax.set_ylabel("AbsRel p50")
    ax.set_title("box_core AbsRel by input size")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "absrel_by_size.png", dpi=120)
    plt.close(fig)

    # AbsRel by bin for selected (or first size)
    focus = selected if selected in metrics_by_size else sizes[0]
    by_bin = metrics_by_size[focus].get("by_bin") or {}
    labels = list(by_bin.keys())
    vals = [by_bin[k].get("absrel_p50") or 0.0 for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, vals, color="#4C78A8")
    ax.set_ylabel("AbsRel p50")
    ax.set_title(f"AbsRel by range bin ({focus})")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "absrel_by_bin.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(sizes, lats, color="#F58518")
    ax.set_ylabel("GPU latency p50 (ms)")
    ax.set_title("Latency by input size")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "latency_by_size.png", dpi=120)
    plt.close(fig)


def write_summary_md(
    path: Path,
    *,
    phase: str,
    metrics_by_size: dict[str, dict],
    selection: dict | None = None,
    gate: dict | None = None,
) -> None:
    lines = [
        "# DAv2 input-size evaluation",
        "",
        NOTE,
        "",
        f"- phase: `{phase}`",
    ]
    if selection:
        lines.append(f"- selected: `{selection.get('selected')}` (baseline `{selection.get('baseline')}`)")
        lines.append(f"- latency budget: {selection.get('latency_budget')} ms "
                     f"(≤ {selection.get('latency_mult')}× baseline)")
    if gate:
        lines.append(f"- test gate: **{gate.get('decision')}** "
                     f"(AbsRel improve={gate.get('absrel_p50_relative_improvement')}, "
                     f"δ1_ok={gate.get('delta1_ok')})")
    lines += ["", "## Per size", ""]
    for sk, m in metrics_by_size.items():
        lines.append(
            f"- `{sk}`: n={m.get('n')} AbsRel p50={m.get('absrel_p50')} "
            f"p90={m.get('absrel_p90')} mean={m.get('absrel_mean')} "
            f"δ1={m.get('delta1')} signed_med_log={m.get('signed_median_log_ratio')} "
            f"lat_p50={m.get('latency_p50')} lat_p95={m.get('latency_p95')}"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _candidate_sizes(protocol: dict, sizes_cli: list[str] | None, phase: str) -> list[tuple[int, int]]:
    baseline = tuple(protocol["baseline_wh"])
    if phase == "dev":
        return [tuple(wh) for wh in protocol["candidates_wh"]]
    # test: baseline + --sizes
    out: list[tuple[int, int]] = [tuple(baseline)]
    seen = {size_key(baseline)}
    for s in sizes_cli or []:
        wh = parse_size(s)
        sk = size_key(wh)
        if sk not in seen:
            out.append(wh)
            seen.add(sk)
    return out


def phase_dev_or_test(
    *,
    phase: str,
    object_root: Path,
    out: Path,
    protocol: dict,
    sizes_cli: list[str] | None,
    device: str,
    model_id: str,
    predict_factory: Callable[..., tuple[Callable[[np.ndarray], np.ndarray], dict]] | None = None,
) -> dict:
    if phase == "test":
        result_path = out / "test_result.json"
        if result_path.exists():
            raise SystemExit(f"refusing to run test twice; exists: {result_path}")

    split = load_split_ids(out)
    sample_ids = list(split["dev"] if phase == "dev" else split["test"])
    if not sample_ids:
        raise SystemExit(f"empty {phase} split in split_ids.json")

    candidates = _candidate_sizes(protocol, sizes_cli, phase)
    baseline = tuple(protocol["baseline_wh"])
    factory = predict_factory or (
        lambda depth_size: build_predict_fn(
            device=device, depth_size=depth_size, model_id=model_id
        )
    )

    metrics_by_size: dict[str, dict] = {}
    for wh in candidates:
        sk = size_key(wh)
        predict, _info = factory(wh)
        metrics_by_size[sk] = evaluate_size_on_ids(
            object_root,
            sample_ids,
            predict=predict,
            measure_latency=True,
            device=device,
        )

    selection = None
    gate = None
    if phase == "dev":
        selection = select_size(candidates, metrics_by_size, baseline_wh=baseline)
        (out / "dev_selection.json").write_text(
            json.dumps({"note": NOTE, **selection, "metrics": metrics_by_size}, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        # Load selected from prior dev_selection.json if present, else --sizes first non-baseline
        sel_path = out / "dev_selection.json"
        if sel_path.is_file():
            selection = json.loads(sel_path.read_text(encoding="utf-8"))
            selected_key = selection["selected"]
        else:
            non_base = [size_key(wh) for wh in candidates if size_key(wh) != size_key(baseline)]
            if not non_base:
                raise SystemExit("test phase needs selected size via --sizes or dev_selection.json")
            selected_key = non_base[0]
            selection = {"selected": selected_key, "baseline": size_key(baseline)}
        gate = evaluate_gate(metrics_by_size[size_key(baseline)], metrics_by_size[selected_key])
        payload = {
            "note": NOTE,
            "decision": gate["decision"],
            "gate": gate,
            "baseline": size_key(baseline),
            "selected": selected_key,
            "metrics": metrics_by_size,
        }
        (out / "test_result.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    selected_key = selection["selected"] if selection else None
    write_charts(out, metrics_by_size, selected=selected_key)
    write_summary_md(
        out / "summary.md",
        phase=phase,
        metrics_by_size=metrics_by_size,
        selection=selection,
        gate=gate,
    )
    return {"metrics": metrics_by_size, "selection": selection, "gate": gate}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--object-root", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--phase", choices=("split", "dev", "test"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", nargs="*", default=None, help="WxH sizes for test phase")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--model-id", type=str, default=None)
    args = ap.parse_args(argv)

    protocol = load_protocol(args.protocol) if args.protocol.is_file() else {}
    model_id = args.model_id or DEFAULT_MODEL_ID

    if args.phase == "split":
        phase_split(args.object_root, args.out)
        return 0

    if not protocol:
        raise SystemExit(f"protocol not found: {args.protocol}")
    phase_dev_or_test(
        phase=args.phase,
        object_root=args.object_root,
        out=args.out,
        protocol=protocol,
        sizes_cli=args.sizes,
        device=args.device,
        model_id=model_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
