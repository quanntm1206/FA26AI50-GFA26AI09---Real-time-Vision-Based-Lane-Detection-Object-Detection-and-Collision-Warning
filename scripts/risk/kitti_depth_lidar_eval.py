"""KITTI Depth val_selection_cropped LiDAR-grounded metric-depth eval (G-D1).

Builds the depth model the same way as Khang runtime `make_depth_backend`
(when `KHANG_RUNTIME_DIR` is on sys.path). Offline research only.

  python scripts/risk/kitti_depth_lidar_eval.py \\
    --depth-root <val_selection_cropped> --out <dir> [--max-images N] [--device cuda]

Do not open licensed KITTI imagery from agent sessions; tests use synthetic arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.depth.kitti import discover_kitti_selection  # noqa: E402

NOTE = "offline research analysis; not a real-vehicle safety system"
DEFAULT_DEPTH_SIZE = (644, 364)
DEFAULT_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "risk" / "kitti_full_protocol_v1.json"
DIST_BINS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0))
VIZ_INDICES = (0, 500, 999)
MAX_DEPTH_M = 80.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def load_intrinsics_k(path: Path) -> np.ndarray:
    """Load a 3x3 camera matrix from a whitespace / comma text file."""
    text = path.read_text(encoding="utf-8").strip()
    nums: list[float] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        nums.extend(float(x) for x in parts)
    if len(nums) < 9:
        raise ValueError(f"intrinsics need 9 numbers in {path}")
    return np.asarray(nums[:9], dtype=np.float64).reshape(3, 3)


def camera_profile_from_intrinsics(k: np.ndarray, width: int, height: int) -> dict:
    """Minimal camera profile if a backend needs K + image size."""
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    return {
        "width": int(width),
        "height": int(height),
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "K": k.tolist(),
    }


def resolve_depth_model_id() -> str:
    """Prefer adas-geodepth kitti_tracking.yaml runtime.depth_model_id when present."""
    candidates = [
        Path(os.environ["KHANG_GEODEPTH_CONFIG"])
        if os.environ.get("KHANG_GEODEPTH_CONFIG")
        else None,
        Path(r"E:/wt_khang_proto")
        / "Phân chia"
        / "Khang"
        / "adas-geodepth"
        / "configs"
        / "data"
        / "kitti_tracking.yaml",
    ]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            if "depth_model_id" in line:
                # depth_model_id: foo/bar
                parts = line.split(":", 1)
                if len(parts) == 2:
                    return parts[1].strip().strip("\"'")
    return DEFAULT_MODEL_ID


def import_make_depth_backend() -> Callable[..., Any] | None:
    """Import runtime make_depth_backend via KHANG_RUNTIME_DIR when available."""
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
        except Exception:  # noqa: BLE001 — fall back to local stub path
            continue
    return None


def read_gt_depth_m(path: Path) -> np.ndarray:
    """KITTI groundtruth_depth: uint16 / 256.0 metres; 0 = invalid."""
    import cv2

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"failed to read depth: {path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    return np.asarray(raw, dtype=np.float32) / 256.0


def resize_depth_bilinear(pred: np.ndarray, height: int, width: int) -> np.ndarray:
    import cv2

    return cv2.resize(pred, (width, height), interpolation=cv2.INTER_LINEAR)


def valid_mask(gt: np.ndarray, *, max_m: float = MAX_DEPTH_M) -> np.ndarray:
    return (gt > 0.0) & (gt <= float(max_m)) & np.isfinite(gt)


def depth_metrics_arrays(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    max_m: float = MAX_DEPTH_M,
) -> dict[str, float | int | None]:
    """Pixel metrics with protocol validity: 0 < gt <= max_m; no median scaling."""
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch pred={pred.shape} gt={gt.shape}")
    mask = valid_mask(gt, max_m=max_m) & np.isfinite(pred) & (pred > 0)
    n = int(mask.sum())
    if n == 0:
        return {
            "n": 0,
            "absrel": None,
            "sqrel": None,
            "rmse": None,
            "rmselog": None,
            "delta1": None,
            "delta2": None,
            "delta3": None,
        }
    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    abs_err = np.abs(p - g)
    thresh = np.maximum(p / g, g / p)
    return {
        "n": n,
        "absrel": float(np.mean(abs_err / g)),
        "sqrel": float(np.mean(((p - g) ** 2) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "rmselog": float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2))),
        "delta1": float(np.mean(thresh < 1.25)),
        "delta2": float(np.mean(thresh < 1.25**2)),
        "delta3": float(np.mean(thresh < 1.25**3)),
    }


def depth_metrics_by_bin(pred: np.ndarray, gt: np.ndarray) -> dict[str, dict]:
    out: dict[str, dict] = {}
    last_hi = DIST_BINS[-1][1]
    for lo, hi in DIST_BINS:
        key = f"[{int(lo)},{int(hi)})"
        # Last bin includes MAX_DEPTH_M (== hi) so gt==80 is counted.
        upper = (gt <= hi) if hi == last_hi else (gt < hi)
        mask = valid_mask(gt) & np.isfinite(pred) & (pred > 0) & (gt >= lo) & upper
        n = int(mask.sum())
        if n == 0:
            out[key] = {"n": 0, "absrel": None, "delta1": None}
            continue
        p = pred[mask].astype(np.float64)
        g = gt[mask].astype(np.float64)
        abs_err = np.abs(p - g)
        thresh = np.maximum(p / g, g / p)
        out[key] = {
            "n": n,
            "absrel": float(np.mean(abs_err / g)),
            "delta1": float(np.mean(thresh < 1.25)),
        }
    return out


def pool_metrics(
    per_image: list[dict],
    *,
    pixel_counts: list[int],
) -> dict:
    """Pixel-weighted and image-mean pools for scalar metrics."""
    keys = ("absrel", "sqrel", "rmse", "rmselog", "delta1", "delta2", "delta3")
    image_mean: dict[str, float | None] = {}
    pixel_weighted: dict[str, float | None] = {}
    for key in keys:
        vals = []
        weights = []
        for row, n in zip(per_image, pixel_counts):
            v = row.get(key)
            if v is None or n <= 0:
                continue
            vals.append(float(v))
            weights.append(int(n))
        if not vals:
            image_mean[key] = None
            pixel_weighted[key] = None
            continue
        image_mean[key] = float(np.mean(vals))
        w = np.asarray(weights, dtype=np.float64)
        v = np.asarray(vals, dtype=np.float64)
        pixel_weighted[key] = float(np.sum(v * w) / np.sum(w))
    return {
        "image_mean": image_mean,
        "pixel_weighted": pixel_weighted,
        "n_images": len(per_image),
        "n_pixels": int(sum(pixel_counts)),
    }


def evaluate_gates(pooled: dict, protocol: dict) -> dict:
    depth_gate = (protocol.get("depth_gate") or {}).get("G-D1") or {}
    absrel_spec = depth_gate.get("absrel") or {"threshold": 0.12, "op": "<="}
    delta_spec = depth_gate.get("delta1") or {"threshold": 0.85, "op": ">="}
    # Gate on pixel-weighted AbsRel / δ1 (official-style).
    pw = pooled.get("pixel_weighted") or {}
    absrel = pw.get("absrel")
    delta1 = pw.get("delta1")

    def _pass(value: float | None, thr: float, op: str) -> bool:
        if value is None or not math.isfinite(float(value)):
            return False
        v = float(value)
        if op == "<=":
            return v <= thr
        if op == ">=":
            return v >= thr
        if op == "<":
            return v < thr
        if op == ">":
            return v > thr
        raise ValueError(op)

    a_ok = _pass(absrel, float(absrel_spec["threshold"]), str(absrel_spec["op"]))
    d_ok = _pass(delta1, float(delta_spec["threshold"]), str(delta_spec["op"]))
    return {
        "G-D1_absrel": {
            "value": absrel,
            "threshold": float(absrel_spec["threshold"]),
            "op": absrel_spec["op"],
            "pass": a_ok,
        },
        "G-D1_delta1": {
            "value": delta1,
            "threshold": float(delta_spec["threshold"]),
            "op": delta_spec["op"],
            "pass": d_ok,
        },
        "overall": "GO" if (a_ok and d_ok) else "NO-GO",
    }


def plot_absrel_by_bin(by_bin: dict, path: Path) -> None:
    labels = list(by_bin.keys())
    vals = [by_bin[k]["absrel"] if by_bin[k].get("absrel") is not None else 0.0 for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, vals, color="#4C78A8")
    ax.set_ylabel("AbsRel")
    ax.set_xlabel("GT depth bin (m)")
    ax.set_title("Depth AbsRel by GT range bin")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_error_viz(pred: np.ndarray, gt: np.ndarray, path: Path) -> None:
    mask = valid_mask(gt) & np.isfinite(pred)
    err = np.zeros_like(gt, dtype=np.float32)
    err[mask] = np.abs(pred[mask] - gt[mask])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    im0 = axes[0].imshow(pred, cmap="plasma")
    axes[0].set_title("pred")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(np.where(gt > 0, gt, np.nan), cmap="plasma")
    axes[1].set_title("GT")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(err, cmap="magma")
    axes[2].set_title("|pred-GT|")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_summary_md(result: dict, path: Path) -> None:
    pw = (result.get("pooled") or {}).get("pixel_weighted") or {}
    im = (result.get("pooled") or {}).get("image_mean") or {}
    gates = result.get("gates") or {}
    lines = [
        "# KITTI depth LiDAR evaluation",
        "",
        NOTE,
        "",
        f"- model: `{result.get('model_id')}`",
        f"- depth size: {result.get('depth_size')}",
        f"- protocol sha256: `{result.get('protocol_sha256')}`",
        f"- git commit: `{result.get('git_commit')}`",
        "",
        "## Pooled (pixel-weighted)",
        f"- AbsRel={pw.get('absrel')} SqRel={pw.get('sqrel')} RMSE={pw.get('rmse')} "
        f"RMSElog={pw.get('rmselog')}",
        f"- δ1={pw.get('delta1')} δ2={pw.get('delta2')} δ3={pw.get('delta3')}",
        "",
        "## Pooled (image-mean)",
        f"- AbsRel={im.get('absrel')} δ1={im.get('delta1')}",
        "",
        "## Gates",
        f"- overall: **{gates.get('overall')}**",
    ]
    for k, v in gates.items():
        if k == "overall":
            continue
        lines.append(f"- {k}: value={v.get('value')} threshold={v.get('threshold')} pass={v.get('pass')}")
    lines.append("")
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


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
            "Integration_Triet_Khang/runtime (or pass a test override)"
        )
    # device: runtime expects digit for cuda index, else cpu
    dev_arg = device
    if device.startswith("cuda"):
        # "cuda" / "cuda:0" -> "0"
        parts = device.split(":")
        dev_arg = parts[1] if len(parts) > 1 else "0"
    # the backend reports id_map[frame_id] in its payload; one synthetic frame id is enough here
    backend = make_backend(model_id, dev_arg, depth_size, id_map={0: "kitti_depth_val"})
    info = dict(getattr(backend, "info", {}) or {})
    info["backend"] = "make_depth_backend"

    def predict(img_bgr: np.ndarray) -> np.ndarray:
        import cv2

        infer = getattr(backend, "_infer_frame", None)
        if infer is not None:
            # Build a minimal frame-like object
            class _Fr:
                pass

            fr = _Fr()
            # runtime frames are RGB (parallel_perception converts BGR->RGB before backends; the model
            # normalises with ImageNet RGB mean/std) -> feeding BGR would bias the depth
            fr.image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            fr.frame_id = 0
            payload = infer(fr)
            depth = payload["map"] if isinstance(payload, dict) else payload
        else:
            depth = backend.infer(img_bgr)
        return np.asarray(depth, dtype=np.float32)

    return predict, info


def evaluate_depth_root(
    depth_root: Path,
    *,
    predict: Callable[[np.ndarray], np.ndarray],
    max_images: int | None = None,
    protocol: dict | None = None,
    save_viz_dir: Path | None = None,
) -> dict:
    import cv2

    samples = list(discover_kitti_selection(depth_root))
    if max_images is not None:
        samples = samples[: int(max_images)]
    if not samples:
        raise SystemExit(f"no samples under {depth_root}")

    per_image: list[dict] = []
    pixel_counts: list[int] = []
    bin_abs_num: dict[str, float] = {f"[{int(lo)},{int(hi)})": 0.0 for lo, hi in DIST_BINS}
    bin_abs_den: dict[str, int] = {k: 0 for k in bin_abs_num}
    bin_d1_num: dict[str, float] = {k: 0.0 for k in bin_abs_num}

    intrinsics_dir = depth_root / "intrinsics"
    for i, sample in enumerate(samples):
        img_path = depth_root / sample.image_path
        gt_path = depth_root / sample.ground_truth_path
        # Load RGB for inference only when predict is invoked (tests inject arrays).
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"failed to read image: {img_path}")
        gt = read_gt_depth_m(gt_path)
        # Optional camera profile from matching intrinsics stem.
        if intrinsics_dir.is_dir():
            for cand in (
                intrinsics_dir / f"{Path(sample.image_path).stem}.txt",
                intrinsics_dir / f"{sample.sample_id}.txt",
            ):
                if cand.is_file():
                    k = load_intrinsics_k(cand)
                    _ = camera_profile_from_intrinsics(k, gt.shape[1], gt.shape[0])
                    break
        pred = predict(img)
        pred_r = resize_depth_bilinear(pred, gt.shape[0], gt.shape[1])
        metrics = depth_metrics_arrays(pred_r, gt)
        per_image.append(
            {
                "sample_id": sample.sample_id,
                "image_path": sample.image_path,
                **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()},
            }
        )
        n = int(metrics["n"] or 0)
        pixel_counts.append(n)
        by_bin = depth_metrics_by_bin(pred_r, gt)
        for bk, row in by_bin.items():
            bn = int(row["n"])
            if bn and row["absrel"] is not None:
                bin_abs_num[bk] += float(row["absrel"]) * bn
                bin_abs_den[bk] += bn
            if bn and row["delta1"] is not None:
                bin_d1_num[bk] += float(row["delta1"]) * bn

        if save_viz_dir is not None and i in VIZ_INDICES:
            save_error_viz(pred_r, gt, save_viz_dir / f"viz_{i:04d}.png")

    pooled = pool_metrics(per_image, pixel_counts=pixel_counts)
    by_bin = {
        bk: {
            "n": bin_abs_den[bk],
            "absrel": (bin_abs_num[bk] / bin_abs_den[bk]) if bin_abs_den[bk] else None,
            "delta1": (bin_d1_num[bk] / bin_abs_den[bk]) if bin_abs_den[bk] else None,
        }
        for bk in bin_abs_num
    }
    proto = protocol or {}
    gates = evaluate_gates(pooled, proto)
    return {
        "note": NOTE,
        "n_images": len(per_image),
        "per_image": per_image,
        "pooled": pooled,
        "by_bin": by_bin,
        "gates": gates,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depth-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--depth-size", type=str, default="644x364")
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--model-id", type=str, default=None)
    args = ap.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "kitti_depth_eval.json"
    md_path = out / "summary.md"
    chart = out / "absrel_by_bin.png"
    if json_path.exists() or md_path.exists() or chart.exists():
        raise SystemExit(f"refusing to overwrite outputs under {out}")

    w, h = (int(x) for x in args.depth_size.lower().split("x"))
    model_id = args.model_id or resolve_depth_model_id()
    protocol = {}
    if args.protocol.is_file():
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))

    predict, backend_info = build_predict_fn(
        device=args.device,
        depth_size=(w, h),
        model_id=model_id,
    )
    result = evaluate_depth_root(
        args.depth_root,
        predict=predict,
        max_images=args.max_images,
        protocol=protocol,
        save_viz_dir=out,
    )
    plot_absrel_by_bin(result["by_bin"], chart)
    result["model_id"] = model_id
    result["depth_size"] = [w, h]
    result["backend_info"] = backend_info
    result["protocol_sha256"] = sha256_file(args.protocol) if args.protocol.is_file() else None
    result["git_commit"] = git_commit()
    result["protocol_path"] = str(args.protocol)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    write_summary_md(result, md_path)
    print(
        json.dumps(
            {
                "out": str(out),
                "gates_overall": result["gates"]["overall"],
                "n_images": result["n_images"],
                "note": NOTE,
            },
            indent=1,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
