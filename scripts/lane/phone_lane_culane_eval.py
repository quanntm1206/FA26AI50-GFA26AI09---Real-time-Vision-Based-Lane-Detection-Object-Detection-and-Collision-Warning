#!/usr/bin/env python3
"""Phone CLRNet + UFLD lane path on CULane (app pre/post), official evaluator.

Pre/post matches Android:
  ClrnetLaneRuntime.kt / ClrnetDecoder.kt  <->  phone_pipeline_pc.clrnet_lanes + rv3.clrnet_decode
  UfldLaneRuntime.kt / UfldLaneDecoder    <->  phone_pipeline_pc.ufld_lanes
Verified against Kotlin: same resize/norm, conf 0.4 / NMS 50 / top-4 (CLRNet), ImageNet UFLD
decode + modelToOriginal. CULane frames are already 1640x590 so crop = full frame (top=0, ch=H).

Difference note: Kotlin Bitmap BGR plane packing vs OpenCV BGR ndarray — same channel order after
/255. NMS uses float32 distance sum in both. Math.rint / Python round both banker's-round.

Protocol gate (lane.gate_phone_vs_pc): phone CLRNet F1 >= 0.7906-0.01 and >= 0.7162;
phone UFLD F1 >= 0.6935-0.01 and >= 0.6156.

Smoke (Claude runs; do not open CULane images in the Cursor agent):
  python scripts/lane/phone_lane_culane_eval.py \\
    --culane-root \"$ADAS_DATA_ROOT/canonical/CULane\" \\
    --out-dir artifacts/lane/phone_lane_culane \\
    --split val --max-images 20 --provider CPU --workers 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
_LANE_SCRIPTS = Path(__file__).resolve().parent
if str(_LANE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_LANE_SCRIPTS))

from adas_baselines.lane.culane import (  # noqa: E402
    CULANE_OFFICIAL_TEST_SPLITS,
    CULaneManifest,
    parse_culane_evaluator_output,
)
from adas_baselines.lane.laneatt_finalize import build_culane_evaluator_command  # noqa: E402
from adas_baselines.lane.rv3 import clrnet_decode as CD  # noqa: E402
from phone_pipeline_pc import clrnet_lanes, ufld_decode_logits, ufld_lanes  # noqa: E402

# Protocol lane.pc_recorded_culane_test / floors_pc / gate_phone_vs_pc
PC_RECORDED_F1 = {"clrnet": 0.7906, "ufld": 0.6935}
PC_FLOOR_F1 = {"clrnet": 0.7162, "ufld": 0.6156}
GATE_DELTA = 0.01

DEFAULT_CLRNET = Path(
    "E:/wt_cursor_android/apps/android/app/src/marking2/assets/models/clrnet-r18.onnx"
)
DEFAULT_UFLD = Path(
    "E:/wt_cursor_android/apps/android/app/src/main/assets/models/lane_detector.onnx"
)
DEFAULT_EVALUATOR = ROOT / "external" / "lane" / "ufld" / "evaluation" / "culane" / "evaluate"

CULANE_W, CULANE_H = 1640, 590
SCENARIO_ORDER = (
    "normal",
    "crowd",
    "highlight",
    "shadow",
    "no_line",
    "arrow",
    "curve",
    "crossroad",
    "night",
)


# ---------------------------------------------------------------------------
# lines.txt writer (CULane official format)
# ---------------------------------------------------------------------------


def lanes_to_lines_txt(lanes: Sequence[np.ndarray | Sequence[Sequence[float]]]) -> str:
    """One lane per line: space-separated x y pairs (official .lines.txt)."""
    lines: list[str] = []
    for lane in lanes:
        pts = np.asarray(lane, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            continue
        parts: list[str] = []
        for x, y in pts:
            if not (math.isfinite(float(x)) and math.isfinite(float(y))):
                continue
            parts.append(f"{float(x):.3f}")
            parts.append(f"{float(y):.3f}")
        if len(parts) >= 4:
            lines.append(" ".join(parts))
    return ("\n".join(lines) + "\n") if lines else ""


def write_lines_txt(path: Path, lanes: Sequence[np.ndarray | Sequence[Sequence[float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lanes_to_lines_txt(lanes), encoding="utf-8")


def prediction_path(pred_root: Path, image_field: str) -> Path:
    relative = Path(image_field.lstrip("/\\"))
    return pred_root / relative.with_suffix(".lines.txt")


# ---------------------------------------------------------------------------
# Kotlin-faithful decode ports (parity tests; production uses phone_pipeline_pc)
# ---------------------------------------------------------------------------


def kotlin_clrnet_decode(pred: np.ndarray) -> list[np.ndarray]:
    """Line-faithful port of ClrnetDecoder.kt (same constants / NMS / head filter)."""
    pred = np.asarray(pred, dtype=np.float32)
    if pred.ndim == 1:
        pred = pred.reshape(-1, CD.N_OFFSETS + 6)
    n, row = pred.shape
    assert row == 78
    cands: list[tuple[int, float]] = []
    for i in range(n):
        l0 = float(pred[i, 0])
        l1 = float(pred[i, 1])
        m = max(l0, l1)
        s = float(math.exp(l1 - m) / (math.exp(l0 - m) + math.exp(l1 - m)))
        if s >= CD.CONF_THRESHOLD:
            cands.append((i, s))
    if not cands:
        return []
    rows: dict[int, np.ndarray] = {}
    for idx, _ in cands:
        r = np.zeros(5 + CD.N_OFFSETS, dtype=np.float32)
        r[:4] = pred[idx, :4]
        r[4] = pred[idx, 5] * CD.N_STRIPS
        r[5:] = pred[idx, 6:] * (CD.IMG_W - 1)
        rows[idx] = r

    def close(a: np.ndarray, b: np.ndarray, thr: float) -> bool:
        start_a = int(a[2] * CD.N_STRIPS + 0.5)
        start_b = int(b[2] * CD.N_STRIPS + 0.5)
        start = max(start_a, start_b)
        end_a = int(start_a + a[4] - 1 + 0.5 - (1 if (a[4] - 1) < 0 else 0))
        end_b = int(start_b + b[4] - 1 + 0.5 - (1 if (b[4] - 1) < 0 else 0))
        end = min(min(end_a, end_b), CD.N_OFFSETS - 1)
        if end < start:
            return False
        dist = float(np.abs(a[5 + start : 5 + end + 1] - b[5 + start : 5 + end + 1]).sum())
        return dist < thr * (end - start + 1)

    order = sorted(cands, key=lambda c: (-c[1], c[0]))  # score desc; stable idx
    removed = [False] * len(order)
    keep: list[int] = []
    for ii in range(len(order)):
        if removed[ii]:
            continue
        keep.append(order[ii][0])
        if len(keep) == CD.MAX_LANES:
            break
        for jj in range(ii + 1, len(order)):
            if not removed[jj] and close(rows[order[ii][0]], rows[order[jj][0]], CD.NMS_THRES):
                removed[jj] = True

    prior_ys = np.array([1.0 - i / (CD.N_OFFSETS - 1.0) for i in range(CD.N_OFFSETS)])
    lanes: list[np.ndarray] = []
    for idx in keep:
        xs = pred[idx, 6:].astype(np.float64).copy()
        start = min(max(0, int(round(float(pred[idx, 2]) * CD.N_STRIPS))), CD.N_STRIPS)
        length = int(round(round(float(pred[idx, 5]) * CD.N_STRIPS)))
        end = min(start + length - 1, CD.N_OFFSETS - 1)
        run = True
        for k in range(start - 1, -1, -1):
            run = run and xs[k] >= 0.0 and xs[k] <= 1.0
            if not run:
                xs[k] = -2.0
        xs[end + 1 :] = -2.0
        pts: list[tuple[float, float]] = []
        for k in range(CD.N_OFFSETS - 1, -1, -1):
            if xs[k] < 0:
                continue
            y = (prior_ys[k] * (CD.ORI_H - CD.CUT) + CD.CUT) / CD.ORI_H
            pts.append((float(xs[k] * CD.ORI_W), float(y * CD.ORI_H)))
        if len(pts) > 1:
            lanes.append(np.asarray(pts, dtype=np.float64))
    return lanes


def kotlin_ufld_decode(
    logits: np.ndarray,
    *,
    source_w: int = CULANE_W,
    source_h: int = CULANE_H,
    crop_left: int = 0,
    crop_top: int = 0,
    crop_right: int | None = None,
    crop_bottom: int | None = None,
    model_w: int = 800,
    model_h: int = 288,
) -> list[np.ndarray]:
    """Line-faithful port of UfldLaneDecoder.decode + CameraFrameGeometry.modelToOriginal (rot=0)."""
    grid, rows, lanes_n = 200, 18, 4
    classes = grid + 1
    crop_right = source_w if crop_right is None else crop_right
    crop_bottom = source_h if crop_bottom is None else crop_bottom
    flat = np.asarray(logits, dtype=np.float32).reshape(-1)
    assert flat.size == classes * rows * lanes_n

    def index(g: int, r: int, ln: int) -> int:
        return (g * rows + r) * lanes_n + ln

    locations = np.zeros((rows, lanes_n), dtype=np.float64)
    for output_row in range(rows):
        source_row = rows - 1 - output_row
        for ln in range(lanes_n):
            winner, winner_v = 0, float("-inf")
            for g in range(classes):
                v = float(flat[index(g, source_row, ln)])
                if v > winner_v:
                    winner, winner_v = g, v
            if winner == grid:
                continue
            maximum = max(float(flat[index(g, source_row, ln)]) for g in range(grid))
            denom = 0.0
            numer = 0.0
            for g in range(grid):
                p = math.exp(float(flat[index(g, source_row, ln)]) - maximum)
                denom += p
                numer += p * (g + 1)
            locations[output_row, ln] = numer / denom

    crop_w = crop_right - crop_left
    crop_h = crop_bottom - crop_top
    column_step = 799.0 / (grid - 1.0)
    out: list[np.ndarray] = []
    for ln in range(lanes_n):
        if int((locations[:, ln] > 0).sum()) <= 2:
            continue
        pts: list[tuple[float, float]] = []
        for r in range(rows):
            loc = locations[r, ln]
            if loc <= 0:
                continue
            culane_x = loc * column_step * 1640.0 / 800.0 - 1.0
            culane_y = 590.0 - r * 20.0 - 1.0
            mx = culane_x / 1640.0 * (model_w - 1.0)
            my = culane_y / 590.0 * (model_h - 1.0)
            # modelToOriginal rotation=0
            ox = mx * (crop_w - 1.0) / (model_w - 1.0) + crop_left
            oy = my * (crop_h - 1.0) / (model_h - 1.0) + crop_top
            pts.append((ox, oy))
        if pts:
            out.append(np.asarray(pts, dtype=np.float64))
    return out


def phone_ufld_decode_from_logits(
    logits: np.ndarray,
    *,
    width: int = CULANE_W,
    height: int = CULANE_H,
    top: int = 0,
    ch: int | None = None,
    decode: str = "full",
) -> list[np.ndarray]:
    """Same maths as phone_pipeline_pc.ufld_lanes post-ONNX (for parity vs kotlin_ufld_decode)."""
    ch = height if ch is None else ch
    raw = ufld_decode_logits(logits, decode, top, ch, width)
    return [np.asarray(item["pts"], dtype=np.float64) for item in raw]


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


def evaluate_gate_phone_vs_pc(
    *,
    clrnet_f1: float | None,
    ufld_f1: float | None,
    pc_recorded: dict[str, float] | None = None,
    floors: dict[str, float] | None = None,
    delta: float = GATE_DELTA,
) -> dict[str, Any]:
    """Protocol lane.gate_phone_vs_pc."""
    recorded = dict(PC_RECORDED_F1 if pc_recorded is None else pc_recorded)
    floor = dict(PC_FLOOR_F1 if floors is None else floors)
    models: dict[str, Any] = {}
    for name, f1 in (("clrnet", clrnet_f1), ("ufld", ufld_f1)):
        thr_pc = recorded[name] - delta
        thr_floor = floor[name]
        thr = max(thr_pc, thr_floor)
        ok = f1 is not None and float(f1) >= thr
        models[name] = {
            "f1": f1,
            "threshold_pc_minus_delta": thr_pc,
            "threshold_floor": thr_floor,
            "threshold": thr,
            "pc_recorded": recorded[name],
            "pass": ok,
        }
    overall = all(m["pass"] for m in models.values())
    return {"schema": "quan-lane-gate-phone-vs-pc-v1", "pass": overall, "models": models}


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    arr = np.asarray(sorted(values), dtype=np.float64)
    if len(arr) == 1:
        return float(arr[0])
    pos = (len(arr) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(arr[lo])
    return float(arr[lo] * (hi - pos) + arr[hi] * (pos - lo))


def resolve_culane_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    env = os.environ.get("ADAS_DATA_ROOT")
    if env:
        return (Path(env) / "canonical" / "CULane").resolve()
    raise ValueError("provide --culane-root or set ADAS_DATA_ROOT")


def split_list_path(culane_root: Path, split: str) -> Path:
    if split == "test":
        path = culane_root / "list" / "test.txt"
    elif split == "val":
        path = culane_root / "list" / "val.txt"
    else:
        raise ValueError(f"unsupported split: {split}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def image_fields_from_list(list_path: Path, max_images: int | None) -> list[str]:
    fields: list[str] = []
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields.append(stripped.split()[0])
        if max_images is not None and len(fields) >= max_images:
            break
    if not fields:
        raise ValueError(f"empty list: {list_path}")
    return fields


def write_image_only_list(fields: Sequence[str], target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(fields) + "\n", encoding="utf-8")
    return target


def select_providers(requested: str) -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    req = requested.upper()
    if req == "AUTO":
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if req == "CUDA":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDAExecutionProvider unavailable: {available}")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if req == "CPU":
        return ["CPUExecutionProvider"]
    raise ValueError(f"unknown provider request: {requested}")


def make_session(model_path: Path, providers: Sequence[str]):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=so, providers=list(providers))


def ufld_pred_dirname(ufld_decode: str = "full") -> str:
    """Default ``full`` keeps historical ``ufld`` path; others include the decode name."""
    if ufld_decode == "full":
        return "ufld"
    return "ufld_" + ufld_decode.replace(":", "_")


def detect_lanes(
    model: str,
    sess,
    img: np.ndarray,
    *,
    ufld_decode: str = "full",
) -> list[np.ndarray]:
    """Full-frame CULane crop (1640x590 aspect already)."""
    h, _w = img.shape[:2]
    top, ch = 0, h
    if model == "clrnet":
        raw = clrnet_lanes(sess, img, top, ch)
    elif model == "ufld":
        raw = ufld_lanes(sess, img, top, ch, decode=ufld_decode)
    else:
        raise ValueError(model)
    return [np.asarray(item["pts"], dtype=np.float64) for item in raw]


def _imread(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"failed to decode image: {path}")
    return img


def run_predictions_for_model(
    *,
    model: str,
    model_path: Path,
    providers: Sequence[str],
    culane_root: Path,
    fields: Sequence[str],
    pred_root: Path,
    workers: int,
    ufld_decode: str = "full",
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
        img = _imread(culane_root / Path(field.lstrip("/\\")))
        sess = session_for_thread()
        t0 = time.perf_counter()
        lanes = detect_lanes(model, sess, img, ufld_decode=ufld_decode)
        dt = (time.perf_counter() - t0) * 1000.0
        write_lines_txt(prediction_path(pred_root, field), lanes)
        return dt

    n_workers = max(1, int(workers))
    if n_workers == 1:
        sess = make_session(model_path, providers)
        for field in fields:
            img = _imread(culane_root / Path(field.lstrip("/\\")))
            t0 = time.perf_counter()
            lanes = detect_lanes(model, sess, img, ufld_decode=ufld_decode)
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
        "ufld_decode": ufld_decode if model == "ufld" else None,
    }


def compare_prediction_trees(a_root: Path, b_root: Path, fields: Sequence[str], *, atol: float = 1e-3) -> dict[str, Any]:
    mismatches = 0
    checked = 0
    for field in fields:
        pa = prediction_path(a_root, field)
        pb = prediction_path(b_root, field)
        ta = pa.read_text(encoding="utf-8") if pa.is_file() else ""
        tb = pb.read_text(encoding="utf-8") if pb.is_file() else ""
        checked += 1
        if ta == tb:
            continue
        # numeric compare if formatting differs
        def parse(text: str) -> list[np.ndarray]:
            lanes = []
            for line in text.splitlines():
                vals = [float(x) for x in line.split()]
                if len(vals) < 4:
                    continue
                pts = np.asarray(vals, dtype=np.float64).reshape(-1, 2)
                lanes.append(pts)
            return lanes

        la, lb = parse(ta), parse(tb)
        if len(la) != len(lb):
            mismatches += 1
            continue
        bad = False
        for xa, xb in zip(la, lb):
            if xa.shape != xb.shape or not np.allclose(xa, xb, atol=atol, rtol=0.0):
                bad = True
                break
        if bad:
            mismatches += 1
    return {
        "n_compared": checked,
        "n_mismatch": mismatches,
        "pass": mismatches == 0,
        "atol": atol,
    }


def provider_equivalence_check(
    *,
    model: str,
    model_path: Path,
    culane_root: Path,
    fields: Sequence[str],
    out_dir: Path,
    workers: int,
    n: int = 50,
    ufld_decode: str = "full",
) -> dict[str, Any]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        return {
            "status": "skipped",
            "reason": "CUDAExecutionProvider unavailable",
            "available_providers": available,
        }
    subset = list(fields[:n])
    cpu_root = out_dir / f"equiv_{model}_cpu"
    cuda_root = out_dir / f"equiv_{model}_cuda"
    run_predictions_for_model(
        model=model,
        model_path=model_path,
        providers=["CPUExecutionProvider"],
        culane_root=culane_root,
        fields=subset,
        pred_root=cpu_root,
        workers=workers,
        ufld_decode=ufld_decode,
    )
    run_predictions_for_model(
        model=model,
        model_path=model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        culane_root=culane_root,
        fields=subset,
        pred_root=cuda_root,
        workers=workers,
        ufld_decode=ufld_decode,
    )
    cmp = compare_prediction_trees(cpu_root, cuda_root, subset)
    return {"status": "ran", "n": len(subset), **cmp}


def run_official_evaluator(
    *,
    evaluator: Path,
    culane_root: Path,
    pred_root: Path,
    list_path: Path,
    output_file: Path,
) -> dict[str, Any]:
    import subprocess

    output_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_culane_evaluator_command(
        executable=evaluator,
        culane_root=culane_root,
        predictions=pred_root,
        split_file=list_path,
        output_file=output_file,
    )
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    text = output_file.read_text(encoding="utf-8") if output_file.is_file() else (completed.stdout + completed.stderr)
    return parse_culane_evaluator_output(text).to_dict()


def evaluate_all_lists(
    *,
    evaluator: Path,
    culane_root: Path,
    pred_root: Path,
    overall_list: Path,
    out_dir: Path,
    fields_set: set[str] | None,
) -> dict[str, Any]:
    official_dir = out_dir / "official"
    overall = run_official_evaluator(
        evaluator=evaluator,
        culane_root=culane_root,
        pred_root=pred_root,
        list_path=overall_list,
        output_file=official_dir / "aggregate.txt",
    )
    scenarios: dict[str, Any] = {}
    for name in SCENARIO_ORDER:
        rel = CULANE_OFFICIAL_TEST_SPLITS[name]
        src = culane_root / rel
        if not src.is_file():
            scenarios[name] = {"status": "missing_list", "path": str(src)}
            continue
        scen_fields = image_fields_from_list(src, None)
        if fields_set is not None:
            scen_fields = [f for f in scen_fields if f in fields_set]
        if not scen_fields:
            scenarios[name] = {"status": "empty_after_filter", "n_images": 0}
            continue
        list_path = official_dir / f"list_{name}.txt"
        write_image_only_list(scen_fields, list_path)
        metrics = run_official_evaluator(
            evaluator=evaluator,
            culane_root=culane_root,
            pred_root=pred_root,
            list_path=list_path,
            output_file=official_dir / f"{name}.txt",
        )
        scenarios[name] = {"n_images": len(scen_fields), **metrics}
    return {"overall": overall, "scenarios": scenarios}


def write_f1_chart(path: Path, report: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = list(SCENARIO_ORDER)
    clr = []
    ufl = []
    for name in scenarios:
        c = report.get("models", {}).get("clrnet", {}).get("scenarios", {}).get(name, {})
        u = report.get("models", {}).get("ufld", {}).get("scenarios", {}).get(name, {})
        clr.append(c.get("f_measure"))
        ufl.append(u.get("f_measure"))

    x = np.arange(len(scenarios))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 4.5))
    c_vals = [0.0 if v is None else float(v) for v in clr]
    u_vals = [0.0 if v is None else float(v) for v in ufl]
    ax.bar(x - width / 2, c_vals, width, label="phone CLRNet", color="#1f4e79")
    ax.bar(x + width / 2, u_vals, width, label="phone UFLD", color="#2e7d32")
    ax.axhline(PC_RECORDED_F1["clrnet"], color="#1f4e79", linestyle="--", linewidth=1.2, label="PC CLRNet recorded")
    ax.axhline(PC_RECORDED_F1["ufld"], color="#2e7d32", linestyle=":", linewidth=1.2, label="PC UFLD recorded")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=30, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Phone lane F1 by CULane scenario vs PC recorded overall")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_summary_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Phone lane CULane evaluation",
        "",
        f"- Split: `{report.get('split')}`",
        f"- Gate pass: **{report.get('gate', {}).get('pass')}**",
        "",
        "## Models",
        "",
    ]
    for name in ("clrnet", "ufld"):
        m = report.get("models", {}).get(name, {})
        overall = m.get("overall") or {}
        lines.append(f"### {name}")
        lines.append(f"- n_images: {m.get('n_images')}")
        lines.append(f"- provider: {m.get('provider')}")
        lines.append(f"- latency p50/p95 ms: {m.get('latency_ms_p50')} / {m.get('latency_ms_p95')}")
        lines.append(
            f"- overall F1/P/R: {overall.get('f_measure')} / {overall.get('precision')} / {overall.get('recall')}"
        )
        lines.append(f"- gate: {report.get('gate', {}).get('models', {}).get(name, {})}")
        lines.append("")
        lines.append("| scenario | F1 | P | R | n |")
        lines.append("|---|---:|---:|---:|---:|")
        for scen in SCENARIO_ORDER:
            s = m.get("scenarios", {}).get(scen, {})
            lines.append(
                f"| {scen} | {s.get('f_measure')} | {s.get('precision')} | {s.get('recall')} | {s.get('n_images')} |"
            )
        lines.append("")
    lines.append("## PC recorded (protocol)")
    lines.append("")
    lines.append(f"- CLRNet-R18: {PC_RECORDED_F1['clrnet']}")
    lines.append(f"- UFLD-R18: {PC_RECORDED_F1['ufld']}")
    lines.append("")
    lines.append("## Provider equivalence")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(report.get("provider_equivalence", {}), indent=2))
    lines.append("```")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phone CLRNet/UFLD CULane eval with app pre/post + official evaluator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Smoke (Claude):\n"
            "  python scripts/lane/phone_lane_culane_eval.py "
            "--culane-root $ADAS_DATA_ROOT/canonical/CULane "
            "--out-dir artifacts/lane/phone_lane_culane "
            "--split val --max-images 20 --provider CPU --workers 1\n"
        ),
    )
    ap.add_argument("--culane-root", type=Path, default=None)
    ap.add_argument("--clrnet", type=Path, default=DEFAULT_CLRNET)
    ap.add_argument("--ufld", type=Path, default=DEFAULT_UFLD)
    ap.add_argument("--evaluator", type=Path, default=DEFAULT_EVALUATOR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument(
        "--ufld-decode",
        default="full",
        help="UFLD decode: full (default) | local1 | gate:<tau>. Included in UFLD output paths.",
    )
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--provider", choices=("AUTO", "CPU", "CUDA", "auto", "cpu", "cuda"), default="AUTO")
    ap.add_argument("--models", choices=("both", "clrnet", "ufld"), default="both")
    ap.add_argument("--skip-eval", action="store_true", help="Write predictions only (no official evaluator).")
    ap.add_argument("--equivalence-n", type=int, default=50, help="CPU vs CUDA compare size (0 to skip).")
    ap.add_argument("--skip-chart", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    culane_root = resolve_culane_root(args.culane_root)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    providers = select_providers(args.provider)
    list_path = split_list_path(culane_root, args.split)
    fields = image_fields_from_list(list_path, args.max_images)
    overall_list = write_image_only_list(fields, out_dir / f"{args.split}_images.txt")
    fields_set = set(fields)
    ufld_decode = str(args.ufld_decode)

    wanted = ("clrnet", "ufld") if args.models == "both" else (args.models,)
    model_paths = {"clrnet": args.clrnet.resolve(), "ufld": args.ufld.resolve()}
    report: dict[str, Any] = {
        "schema": "quan-phone-lane-culane-v1",
        "split": args.split,
        "ufld_decode": ufld_decode,
        "culane_root": str(culane_root),
        "n_images": len(fields),
        "provider_request": args.provider.upper(),
        "providers": providers,
        "models": {},
        "pc_recorded": PC_RECORDED_F1,
        "floors": PC_FLOOR_F1,
        "kotlin_parity_notes": (
            "phone_pipeline_pc.ufld_lanes / clrnet_lanes match UfldLaneDecoder.kt and "
            "ClrnetDecoder.kt on CULane-aspect full-frame crop; kotlin_*_decode ports used in tests."
        ),
    }

    equiv: dict[str, Any] = {}
    for name in wanted:
        path = model_paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        pred_name = ufld_pred_dirname(ufld_decode) if name == "ufld" else name
        pred_root = out_dir / "predictions" / pred_name
        runtime = run_predictions_for_model(
            model=name,
            model_path=path,
            providers=providers,
            culane_root=culane_root,
            fields=fields,
            pred_root=pred_root,
            workers=args.workers,
            ufld_decode=ufld_decode,
        )
        entry: dict[str, Any] = {
            "model_path": str(path),
            **runtime,
            "overall": None,
            "scenarios": {},
        }
        if not args.skip_eval:
            if not args.evaluator.is_file():
                raise FileNotFoundError(args.evaluator)
            ev = evaluate_all_lists(
                evaluator=args.evaluator,
                culane_root=culane_root,
                pred_root=pred_root,
                overall_list=overall_list,
                out_dir=out_dir / "eval" / pred_name,
                fields_set=fields_set if args.max_images is not None else None,
            )
            entry["overall"] = ev["overall"]
            entry["scenarios"] = ev["scenarios"]
        report["models"][name] = entry
        if args.equivalence_n > 0:
            equiv[name] = provider_equivalence_check(
                model=name,
                model_path=path,
                culane_root=culane_root,
                fields=fields,
                out_dir=out_dir / "equivalence",
                workers=args.workers,
                n=args.equivalence_n,
                ufld_decode=ufld_decode,
            )

    report["provider_equivalence"] = equiv
    clr_f1 = (report["models"].get("clrnet") or {}).get("overall") or {}
    ufl_f1 = (report["models"].get("ufld") or {}).get("overall") or {}
    report["gate"] = evaluate_gate_phone_vs_pc(
        clrnet_f1=clr_f1.get("f_measure") if isinstance(clr_f1, dict) else None,
        ufld_f1=ufl_f1.get("f_measure") if isinstance(ufl_f1, dict) else None,
    )

    json_path = out_dir / "phone_lane_culane.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_summary_md(out_dir / "summary.md", report)
    if not args.skip_chart:
        write_f1_chart(out_dir / "f1_by_scenario.png", report)

    print(
        json.dumps(
            {
                "out": str(json_path),
                "gate_pass": report["gate"]["pass"],
                "n_images": len(fields),
                "models": {
                    k: {
                        "f1": (v.get("overall") or {}).get("f_measure"),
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
