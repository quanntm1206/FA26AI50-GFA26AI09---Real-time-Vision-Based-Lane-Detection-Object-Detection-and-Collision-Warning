#!/usr/bin/env python3
"""Phone CLRNet + UFLD on BDD100K val lane polylines (CULane-style F1, report only).

Reuses sessions / preprocess / decode / .lines.txt / evaluator parse / chart helpers from
``phone_lane_culane_eval`` (import, do not copy). Live crop matches the Android app
``CropSpec`` (default top fraction 0.17) on 1280x720 BDD frames.

  python scripts/lane/phone_lane_bdd_eval.py \\
    --bdd-labels bdd100k_labels_images_val.json \\
    --bdd-images images/100k/val \\
    --evaluator path/to/evaluate \\
    --out artifacts/lane/phone_lane_bdd \\
    [--clrnet C.onnx] [--ufld U.onnx] [--max-images N] [--provider cuda|cpu]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
_LANE_SCRIPTS = Path(__file__).resolve().parent
if str(_LANE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_LANE_SCRIPTS))

from adas_baselines.lane.app_crop import (  # noqa: E402
    DEFAULT_CROP_TOP_FRACTION,
    CropSpec,
)
from adas_baselines.lane.culane import parse_culane_evaluator_output  # noqa: E402
from adas_baselines.lane.laneatt_finalize import (  # noqa: E402
    build_culane_evaluator_command_sized,
)
from adas_baselines.lane.rv2.bdd_stream import iter_images  # noqa: E402
from phone_lane_culane_eval import (  # noqa: E402
    DEFAULT_CLRNET,
    DEFAULT_EVALUATOR,
    DEFAULT_UFLD,
    _percentile,
    lanes_to_lines_txt,
    make_session,
    prediction_path,
    select_providers,
    write_image_only_list,
    write_lines_txt,
)
from phone_pipeline_pc import clrnet_lanes, ufld_lanes  # noqa: E402

BDD_W, BDD_H = 1280, 720
DROP_CATEGORIES = frozenset({"lane/crosswalk", "lane/road curb"})
MERGE_MEAN_ABS_DX_PX = 20.0
Y_SAMPLE_STEP = 10
BEZIER_SAMPLES_PER_SEGMENT = 20

# ---------------------------------------------------------------------------
# GT: filter, bezier densify, y-resample, parallel-edge merge
# ---------------------------------------------------------------------------


def normalize_timeofday(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if raw in ("dawn/dusk", "dawn-dusk", "dawndusk"):
        return "dawn-dusk"
    return raw


def normalize_weather(value: str | None) -> str:
    return (value or "").strip().lower()


def keep_lane_label(label: dict[str, Any]) -> bool:
    """Keep parallel lane/* markings; drop crosswalk and road curb."""
    cat = str(label.get("category") or "")
    attrs = label.get("attributes") or {}
    # bdd100k_labels_images_*.json (v1 format): category "lane", marking kind in attributes.laneType
    # ("single white", "road curb", "crosswalk", ...); newer format: category "lane/<kind>".
    if cat == "lane":
        cat = "lane/" + str(attrs.get("laneType") or "")
    if not cat.startswith("lane/"):
        return False
    if cat in DROP_CATEGORIES:
        return False
    direction = attrs.get("laneDirection") or attrs.get("direction")
    return direction == "parallel"


def _types_chars(types: Any, n_vertices: int) -> list[str]:
    if isinstance(types, str):
        chars = list(types)
    elif isinstance(types, (list, tuple)):
        chars = [str(t) for t in types]
    else:
        chars = ["L"] * n_vertices
    if len(chars) < n_vertices:
        chars.extend(["L"] * (n_vertices - len(chars)))
    return chars[:n_vertices]


def cubic_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int) -> np.ndarray:
    """Evaluate cubic Bezier at ``n`` samples in [0, 1] inclusive."""
    s = np.linspace(0.0, 1.0, n)[:, None]
    return (
        ((1 - s) ** 3) * p0
        + 3 * ((1 - s) ** 2) * s * p1
        + 3 * (1 - s) * (s**2) * p2
        + (s**3) * p3
    )


def densify_poly2d(poly: dict[str, Any], *, samples_per_segment: int = BEZIER_SAMPLES_PER_SEGMENT) -> np.ndarray:
    """BDD poly2d vertices + C control types → dense polyline.

    Cubic segments (L, C, C, L): ``samples_per_segment`` samples per segment (default 20).
    Linear segments: dense enough for later 10 px y sampling.
    """
    vertices = np.asarray(poly["vertices"], dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    types = _types_chars(poly.get("types", "L" * len(vertices)), len(vertices))
    pts: list[np.ndarray] = [vertices[0]]
    i = 0
    while i < len(vertices) - 1:
        if (
            i + 3 < len(vertices)
            and types[i + 1] == "C"
            and types[i + 2] == "C"
        ):
            curve = cubic_bezier(
                vertices[i],
                vertices[i + 1],
                vertices[i + 2],
                vertices[i + 3],
                samples_per_segment,
            )
            pts.extend(curve[1:])  # skip duplicate start
            i += 3
        else:
            # linear: sample so consecutive points are < Y_SAMPLE_STEP/2 apart in y when possible
            a, b = vertices[i], vertices[i + 1]
            dist = float(np.linalg.norm(b - a))
            n = max(2, int(math.ceil(dist / max(Y_SAMPLE_STEP / 2.0, 1.0))) + 1)
            seg = np.linspace(a, b, n)[1:]
            pts.extend(seg)
            i += 1
    return np.asarray(pts, dtype=np.float64)


def sample_polyline_every_y(
    pts: np.ndarray,
    *,
    height: int,
    y_step: int = Y_SAMPLE_STEP,
) -> np.ndarray:
    """Interpolate x at every ``y_step`` row within the image and the polyline's y span."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=np.float64)
    order = np.argsort(pts[:, 1])
    ys = pts[order, 1]
    xs = pts[order, 0]
    yu, idx = np.unique(ys, return_index=True)
    xu = xs[idx]
    if len(yu) < 2:
        return np.zeros((0, 2), dtype=np.float64)
    y_lo = max(0.0, float(yu.min()))
    y_hi = min(float(height - 1), float(yu.max()))
    if y_hi < y_lo:
        return np.zeros((0, 2), dtype=np.float64)
    first = int(math.ceil(y_lo / y_step)) * y_step
    last = int(math.floor(y_hi / y_step)) * y_step
    if last < first:
        return np.zeros((0, 2), dtype=np.float64)
    rows = np.arange(first, last + 1, y_step, dtype=np.float64)
    # clamp to polyline range for interp
    rows_clamped = np.clip(rows, yu[0], yu[-1])
    x_at = np.interp(rows_clamped, yu, xu)
    return np.stack([x_at, rows], axis=1)


def _x_at_ys(pts: np.ndarray, ys: np.ndarray) -> np.ndarray:
    order = np.argsort(pts[:, 1])
    yy, xx = pts[order, 1], pts[order, 0]
    yu, idx = np.unique(yy, return_index=True)
    return np.interp(ys, yu, xx[idx])


def mean_abs_dx_over_common_y(
    a: np.ndarray,
    b: np.ndarray,
    *,
    y_step: int = Y_SAMPLE_STEP,
) -> float | None:
    """Mean |Δx| over common y range sampled every ``y_step`` px; None if no overlap."""
    lo = max(float(a[:, 1].min()), float(b[:, 1].min()))
    hi = min(float(a[:, 1].max()), float(b[:, 1].max()))
    if hi - lo < y_step:
        return None
    first = int(math.ceil(lo / y_step)) * y_step
    last = int(math.floor(hi / y_step)) * y_step
    if last < first:
        return None
    ys = np.arange(first, last + 1, y_step, dtype=np.float64)
    if len(ys) == 0:
        return None
    return float(np.mean(np.abs(_x_at_ys(a, ys) - _x_at_ys(b, ys))))


def merge_parallel_edge_pairs(
    lanes: Sequence[np.ndarray],
    *,
    threshold_px: float = MERGE_MEAN_ABS_DX_PX,
    y_step: int = Y_SAMPLE_STEP,
) -> tuple[list[np.ndarray], int]:
    """Merge near-parallel edge pairs into their average centre line.

    Rule (documented): BDD often draws one painted marking as two near-parallel
    polylines (both edges). Merge a pair when the mean absolute horizontal gap
    ``mean_y |x_a(y) - x_b(y)|`` over their common y-range (sampled every
    ``y_step`` px) is strictly less than ``threshold_px`` (default 20). The merged
    lane is the average ``(x_a+x_b)/2`` at those sample rows. Greedy nearest-pair
    matching; each lane merges at most once. Returns ``(lanes, n_merges)``.
    """
    remaining = [np.asarray(ln, dtype=np.float64) for ln in lanes if len(ln) >= 2]
    out: list[np.ndarray] = []
    merges = 0
    used: set[int] = set()
    for i, a in enumerate(remaining):
        if i in used:
            continue
        best: tuple[float, int] | None = None
        for j in range(i + 1, len(remaining)):
            if j in used:
                continue
            mad = mean_abs_dx_over_common_y(a, remaining[j], y_step=y_step)
            if mad is None or mad >= threshold_px:
                continue
            if best is None or mad < best[0]:
                best = (mad, j)
        if best is None:
            out.append(a)
            continue
        j = best[1]
        used.add(j)
        b = remaining[j]
        lo = max(float(a[:, 1].min()), float(b[:, 1].min()))
        hi = min(float(a[:, 1].max()), float(b[:, 1].max()))
        first = int(math.ceil(lo / y_step)) * y_step
        last = int(math.floor(hi / y_step)) * y_step
        ys = np.arange(first, last + 1, y_step, dtype=np.float64)
        if len(ys) < 2:
            out.append(a)
            continue
        xs = (_x_at_ys(a, ys) + _x_at_ys(b, ys)) / 2.0
        out.append(np.stack([xs, ys], axis=1))
        merges += 1
    return out, merges


def labels_to_gt_lanes(
    frame: dict[str, Any],
    *,
    height: int = BDD_H,
) -> tuple[list[np.ndarray], int]:
    """Filter + densify + y-sample + merge edge pairs for one BDD frame."""
    raw: list[np.ndarray] = []
    for label in frame.get("labels") or []:
        if not keep_lane_label(label):
            continue
        for poly in label.get("poly2d") or []:
            dense = densify_poly2d(poly)
            sampled = sample_polyline_every_y(dense, height=height)
            if len(sampled) >= 2:
                raw.append(sampled)
    return merge_parallel_edge_pairs(raw)


def frame_image_name(frame: dict[str, Any]) -> str:
    name = frame.get("name") or frame.get("image") or ""
    name = str(name).replace("\\", "/").lstrip("/")
    if name and not Path(name).suffix:
        name = f"{name}.jpg"
    return name


# ---------------------------------------------------------------------------
# Groups / evaluator / charts
# ---------------------------------------------------------------------------


def group_key_slug(kind: str, value: str) -> str:
    safe = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return f"{kind}_{safe}"


def build_group_lists(
    entries: Sequence[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Path]:
    """Write per-group image lists keyed by timeofday / weather. Returns path map."""
    buckets: dict[str, list[str]] = {}
    for e in entries:
        name = e["name"]
        tod = e.get("timeofday") or ""
        weather = e.get("weather") or ""
        if tod:
            buckets.setdefault(group_key_slug("timeofday", tod), []).append(name)
        if weather:
            buckets.setdefault(group_key_slug("weather", weather), []).append(name)
    paths: dict[str, Path] = {}
    groups_dir = out_dir / "lists"
    for key, names in sorted(buckets.items()):
        path = groups_dir / f"{key}.txt"
        write_image_only_list(names, path)
        paths[key] = path
    return paths


def run_official_evaluator_sized(
    *,
    evaluator: Path,
    anno_dir: Path,
    image_dir: Path,
    pred_root: Path,
    list_path: Path,
    output_file: Path,
    width: int,
    height: int,
    lane_width: int = 30,
) -> dict[str, Any]:
    import subprocess

    output_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_culane_evaluator_command_sized(
        executable=evaluator,
        anno_dir=anno_dir,
        predictions=pred_root,
        image_dir=image_dir,
        split_file=list_path,
        output_file=output_file,
        width=width,
        height=height,
        lane_width=lane_width,
    )
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    text = (
        output_file.read_text(encoding="utf-8")
        if output_file.is_file()
        else (completed.stdout + completed.stderr)
    )
    return parse_culane_evaluator_output(text).to_dict()


def detect_lanes_bdd(
    model: str,
    sess: Any,
    img: np.ndarray,
    *,
    crop_top_fraction: float = DEFAULT_CROP_TOP_FRACTION,
) -> list[np.ndarray]:
    """Run phone CLRNet/UFLD on the app CropSpec window; pts in full-image pixels."""
    h, w = img.shape[:2]
    crop = CropSpec(w, h, crop_top_fraction)
    top, ch = crop.top, crop.crop_height
    if model == "clrnet":
        raw = clrnet_lanes(sess, img, top, ch)
    elif model == "ufld":
        raw = ufld_lanes(sess, img, top, ch)
    else:
        raise ValueError(model)
    return [np.asarray(item["pts"], dtype=np.float64) for item in raw]


def _imread(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        # Windows non-ASCII paths
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if img is None:
        raise FileNotFoundError(f"failed to decode image: {path}")
    return img


def run_predictions_for_model(
    *,
    model: str,
    model_path: Path,
    providers: Sequence[str],
    images_root: Path,
    fields: Sequence[str],
    pred_root: Path,
    workers: int,
    crop_top_fraction: float,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    lock = threading.Lock()
    thread_local = threading.local()

    def session_for_thread():
        sess = getattr(thread_local, "sess", None)
        if sess is None:
            sess = make_session(model_path, providers)
            thread_local.sess = sess
        return sess

    def one(field: str) -> float:
        img = _imread(images_root / Path(field.lstrip("/\\")))
        sess = session_for_thread()
        t0 = time.perf_counter()
        lanes = detect_lanes_bdd(model, sess, img, crop_top_fraction=crop_top_fraction)
        dt = (time.perf_counter() - t0) * 1000.0
        write_lines_txt(prediction_path(pred_root, field), lanes)
        return dt

    n_workers = max(1, int(workers))
    if n_workers == 1:
        sess = make_session(model_path, providers)
        for field in fields:
            img = _imread(images_root / Path(field.lstrip("/\\")))
            t0 = time.perf_counter()
            lanes = detect_lanes_bdd(model, sess, img, crop_top_fraction=crop_top_fraction)
            dt = (time.perf_counter() - t0) * 1000.0
            write_lines_txt(prediction_path(pred_root, field), lanes)
            latencies_ms.append(dt)
        active = list(sess.get_providers())
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(one, field) for field in fields]
            for fut in as_completed(futs):
                with lock:
                    latencies_ms.append(fut.result())
        active = list(make_session(model_path, providers).get_providers())

    return {
        "n_images": len(fields),
        "latency_ms_p50": _percentile(latencies_ms, 50),
        "latency_ms_p95": _percentile(latencies_ms, 95),
        "provider": active[0] if active else None,
        "providers": active,
        "predictions_root": str(pred_root),
    }


def write_f1_by_group_chart(path: Path, report: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: list[str] = []
    seen: set[str] = set()
    for name in ("clrnet", "ufld"):
        for g in (report.get("models", {}).get(name, {}).get("groups") or {}):
            if g not in seen:
                seen.add(g)
                groups.append(g)
    if not groups:
        groups = ["overall"]

    clr = []
    ufl = []
    for g in groups:
        if g == "overall":
            c = (report.get("models", {}).get("clrnet", {}).get("overall") or {}).get("f_measure")
            u = (report.get("models", {}).get("ufld", {}).get("overall") or {}).get("f_measure")
        else:
            c = (report.get("models", {}).get("clrnet", {}).get("groups") or {}).get(g, {}).get("f_measure")
            u = (report.get("models", {}).get("ufld", {}).get("groups") or {}).get(g, {}).get("f_measure")
        clr.append(c)
        ufl.append(u)

    x = np.arange(len(groups))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(10, len(groups) * 0.9), 4.5))
    c_vals = [0.0 if v is None else float(v) for v in clr]
    u_vals = [0.0 if v is None else float(v) for v in ufl]
    ax.bar(x - width / 2, c_vals, width, label="phone CLRNet", color="#1f4e79")
    ax.bar(x + width / 2, u_vals, width, label="phone UFLD", color="#2e7d32")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=35, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Phone lane F1 by BDD timeofday / weather group")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_summary_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Phone lane BDD100K evaluation (CULane-style F1)",
        "",
        f"- n_images: {report.get('n_images')}",
        f"- n_merges: {report.get('n_merges')}",
        f"- crop: `{report.get('crop')}`",
        f"- git_commit: `{report.get('git_commit')}`",
        "",
        "## Parallel-edge merge rule",
        "",
        "BDD often labels both edges of one painted marking. Pairs whose mean "
        f"|Δx| over their common y-range (every {Y_SAMPLE_STEP} px) is < "
        f"{MERGE_MEAN_ABS_DX_PX:g} px are averaged into one centre line.",
        "",
        "## Models",
        "",
    ]
    for name in ("clrnet", "ufld"):
        m = report.get("models", {}).get(name)
        if not m:
            continue
        overall = m.get("overall") or {}
        sens = m.get("sensitivity_lane_width_15") or {}
        lines.append(f"### {name}")
        lines.append(f"- provider: {m.get('provider')}")
        lines.append(f"- latency p50/p95 ms: {m.get('latency_ms_p50')} / {m.get('latency_ms_p95')}")
        lines.append(
            f"- overall F1/P/R (w=30): {overall.get('f_measure')} / "
            f"{overall.get('precision')} / {overall.get('recall')}"
        )
        lines.append(
            f"- sensitivity F1/P/R (w=15): {sens.get('f_measure')} / "
            f"{sens.get('precision')} / {sens.get('recall')}"
        )
        lines.append("")
        lines.append("| group | F1 | P | R | n |")
        lines.append("|---|---:|---:|---:|---:|")
        for g, s in sorted((m.get("groups") or {}).items()):
            lines.append(
                f"| {g} | {s.get('f_measure')} | {s.get('precision')} | "
                f"{s.get('recall')} | {s.get('n_images')} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolve_git_commit() -> str | None:
    """Read-only commit id from env (no git ops)."""
    for key in ("ADAS_GIT_COMMIT", "GIT_COMMIT", "GITHUB_SHA"):
        val = os.environ.get(key)
        if val:
            return val.strip()
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phone CLRNet/UFLD BDD100K val lane eval (CULane-style F1, report only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--bdd-labels", type=Path, required=True)
    ap.add_argument("--bdd-images", type=Path, required=True)
    ap.add_argument("--evaluator", type=Path, default=DEFAULT_EVALUATOR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clrnet", type=Path, default=DEFAULT_CLRNET)
    ap.add_argument("--ufld", type=Path, default=DEFAULT_UFLD)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument(
        "--provider",
        choices=("AUTO", "CPU", "CUDA", "auto", "cpu", "cuda"),
        default="AUTO",
    )
    ap.add_argument("--models", choices=("both", "clrnet", "ufld"), default="both")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--crop-top-fraction", type=float, default=DEFAULT_CROP_TOP_FRACTION)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-chart", action="store_true")
    return ap


def prepare_gt_and_list(
    *,
    labels_path: Path,
    out_dir: Path,
    max_images: int | None,
    height: int = BDD_H,
) -> tuple[list[dict[str, Any]], int, Path]:
    """Stream BDD labels → GT .lines.txt under out/gt/; write overall list.txt."""
    gt_root = out_dir / "gt"
    gt_root.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    n_merges = 0
    for frame in iter_images(labels_path, limit=max_images):
        name = frame_image_name(frame)
        if not name:
            continue
        attrs = frame.get("attributes") or {}
        lanes, merges = labels_to_gt_lanes(frame, height=height)
        n_merges += merges
        write_lines_txt(prediction_path(gt_root, name), lanes)
        entries.append(
            {
                "name": name,
                "timeofday": normalize_timeofday(attrs.get("timeofday")),
                "weather": normalize_weather(attrs.get("weather")),
                "n_lanes": len(lanes),
            }
        )
    list_path = write_image_only_list([e["name"] for e in entries], out_dir / "list.txt")
    return entries, n_merges, list_path


def evaluate_model_lists(
    *,
    evaluator: Path,
    anno_dir: Path,
    image_dir: Path,
    pred_root: Path,
    overall_list: Path,
    group_lists: dict[str, Path],
    eval_dir: Path,
    width: int = BDD_W,
    height: int = BDD_H,
) -> dict[str, Any]:
    overall = run_official_evaluator_sized(
        evaluator=evaluator,
        anno_dir=anno_dir,
        image_dir=image_dir,
        pred_root=pred_root,
        list_path=overall_list,
        output_file=eval_dir / "overall_w30.txt",
        width=width,
        height=height,
        lane_width=30,
    )
    sens = run_official_evaluator_sized(
        evaluator=evaluator,
        anno_dir=anno_dir,
        image_dir=image_dir,
        pred_root=pred_root,
        list_path=overall_list,
        output_file=eval_dir / "overall_w15.txt",
        width=width,
        height=height,
        lane_width=15,
    )
    groups: dict[str, Any] = {}
    for key, list_path in group_lists.items():
        names = [
            ln.strip().split()[0]
            for ln in list_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        metrics = run_official_evaluator_sized(
            evaluator=evaluator,
            anno_dir=anno_dir,
            image_dir=image_dir,
            pred_root=pred_root,
            list_path=list_path,
            output_file=eval_dir / f"{key}.txt",
            width=width,
            height=height,
            lane_width=30,
        )
        groups[key] = {"n_images": len(names), **metrics}
    return {
        "overall": overall,
        "sensitivity_lane_width_15": sens,
        "groups": groups,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    images_root = args.bdd_images.resolve()
    providers = select_providers(args.provider)
    crop_frac = float(args.crop_top_fraction)

    entries, n_merges, overall_list = prepare_gt_and_list(
        labels_path=args.bdd_labels,
        out_dir=out_dir,
        max_images=args.max_images,
        height=BDD_H,
    )
    group_lists = build_group_lists(entries, out_dir)
    fields = [e["name"] for e in entries]
    crop_example = CropSpec(BDD_W, BDD_H, crop_frac)

    wanted = ("clrnet", "ufld") if args.models == "both" else (args.models,)
    model_paths = {"clrnet": args.clrnet.resolve(), "ufld": args.ufld.resolve()}
    report: dict[str, Any] = {
        "schema": "quan-phone-lane-bdd-v1",
        "n_images": len(fields),
        "n_merges": n_merges,
        "n_gt_lanes_total": sum(e["n_lanes"] for e in entries),
        "crop": crop_example.as_dict(),
        "crop_top_fraction": crop_frac,
        "provider_request": args.provider.upper(),
        "providers": providers,
        "git_commit": resolve_git_commit(),
        "bdd_labels": str(args.bdd_labels),
        "bdd_images": str(images_root),
        "image_size": {"width": BDD_W, "height": BDD_H},
        "evaluator": {
            "iou": 0.5,
            "lane_width_primary": 30,
            "lane_width_sensitivity": 15,
            "c": BDD_W,
            "r": BDD_H,
        },
        "merge_rule": {
            "mean_abs_dx_threshold_px": MERGE_MEAN_ABS_DX_PX,
            "y_sample_step_px": Y_SAMPLE_STEP,
            "description": (
                "Merge parallel edge pairs when mean |Δx| over common y "
                f"(every {Y_SAMPLE_STEP} px) < {MERGE_MEAN_ABS_DX_PX:g} px; "
                "output average centre line."
            ),
        },
        "models": {},
        "group_lists": {k: str(v) for k, v in group_lists.items()},
    }

    for name in wanted:
        path = model_paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        pred_root = out_dir / "predictions" / name
        runtime = run_predictions_for_model(
            model=name,
            model_path=path,
            providers=providers,
            images_root=images_root,
            fields=fields,
            pred_root=pred_root,
            workers=args.workers,
            crop_top_fraction=crop_frac,
        )
        entry: dict[str, Any] = {
            "model_path": str(path),
            **runtime,
            "overall": None,
            "sensitivity_lane_width_15": None,
            "groups": {},
        }
        if not args.skip_eval:
            if not args.evaluator.is_file():
                raise FileNotFoundError(args.evaluator)
            ev = evaluate_model_lists(
                evaluator=args.evaluator,
                anno_dir=out_dir / "gt",
                image_dir=images_root,
                pred_root=pred_root,
                overall_list=overall_list,
                group_lists=group_lists,
                eval_dir=out_dir / "eval" / name,
            )
            entry["overall"] = ev["overall"]
            entry["sensitivity_lane_width_15"] = ev["sensitivity_lane_width_15"]
            entry["groups"] = ev["groups"]
        report["models"][name] = entry

    json_path = out_dir / "bdd_lane_eval.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_summary_md(out_dir / "summary.md", report)
    if not args.skip_chart:
        write_f1_by_group_chart(out_dir / "f1_by_group.png", report)

    print(
        json.dumps(
            {
                "out": str(json_path),
                "n_images": len(fields),
                "n_merges": n_merges,
                "models": {
                    k: {
                        "f1": (v.get("overall") or {}).get("f_measure"),
                        "f1_w15": (v.get("sensitivity_lane_width_15") or {}).get("f_measure"),
                        "provider": v.get("provider"),
                        "p50_ms": v.get("latency_ms_p50"),
                    }
                    for k, v in report["models"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
