"""BDD100K yellow-centre-line lane labels for the lane student (amendment 57 step 3).

  python scripts/lane/bdd_lane_labels.py --out E:/week_runs/a57/bdd_labels --overlay 40

BDD100K train (old-format labels.json): images with >= 1 kept parallel lane whose laneType is "double yellow" or "single yellow",
timeofday daytime or dawn/dusk; 4000 sampled with seed 57. The GT conversion (category lane, laneDirection == parallel, no crosswalk /
road curb, bezier sampling, edge-pair merge < 20 px) is imported BY PATH from E:/FA26AI71_Quan/lane_worktree/scripts/lane/phone_lane_bdd_eval.py
(keep_lane_label, labels_to_gt_lanes, normalize_timeofday, iter_images), not copied. 1280x720 full-frame lanes -> app CropSpec crop (top 122,
height 460) -> CULane 1640x590 -> a73_pseudo_labels.assign_slots (x at the crop bottom vs the centre). The 800x320 lane input is saved as in
a73_pseudo_labels. Rows: v2 format + "source": "bdd" (session "bdd", video_ms = row index). Images whose lanes leave no point in the
model rows [270, 590] are dropped and counted.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a57_label_common as C  # noqa: E402

PBE_PATH = Path("E:/FA26AI71_Quan/lane_worktree/scripts/lane/phone_lane_bdd_eval.py")
BDD_ROOT = Path("E:/Đồ án/data/canonical/BDD100K")
YELLOW = ("double yellow", "single yellow")
TIMES = ("daytime", "dawn-dusk")   # phone_lane_bdd_eval.normalize_timeofday maps "dawn/dusk" -> "dawn-dusk"
N_SAMPLE, SEED = 4000, 57
_SIBLINGS = ("phone_lane_culane_eval", "phone_pipeline_pc")


def load_pbe(path: Path = PBE_PATH):
    """phone_lane_bdd_eval imported by path. It needs ITS worktree's adas_baselines / phone_* modules, which differ from this repo's,
    so those names are swapped in while it executes and the already-imported ones are restored afterwards."""
    root = path.parents[2]

    def names():
        return [k for k in sys.modules if k == "adas_baselines" or k.startswith("adas_baselines.") or k in _SIBLINGS]

    saved = {k: sys.modules.pop(k) for k in names()}
    old_path = list(sys.path)
    sys.path[:0] = [str(root / "src"), str(path.parent)]
    try:
        spec = importlib.util.spec_from_file_location("phone_lane_bdd_eval_a57", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        for k in names():
            del sys.modules[k]
        sys.modules.update(saved)
        sys.path[:] = old_path
    return mod


def lane_type(label: dict) -> str:
    """laneType attribute (old format) or the category suffix lane/<kind> (new format)."""
    cat = str(label.get("category") or "")
    return str((label.get("attributes") or {}).get("laneType") or "") if cat == "lane" else cat.removeprefix("lane/")


def kept_types(frame: dict, pbe) -> list[str]:
    return [lane_type(l) for l in frame.get("labels") or [] if pbe.keep_lane_label(l)]


def is_candidate(frame: dict, pbe) -> bool:
    """>= 1 kept parallel lane of a yellow type, timeofday daytime / dawn-dusk."""
    tod = pbe.normalize_timeofday((frame.get("attributes") or {}).get("timeofday"))
    return tod in TIMES and any(t in YELLOW for t in kept_types(frame, pbe))


def frame_slots(lanes_full: list[np.ndarray], w: int = 1280, h: int = 720):
    return C.slots_from_lanes(lanes_full, w, h)


# label QC (amendment 57 label_qc_fix_before_numbers): applied to the full-frame px lanes, before the crop / slot assignment
MERGE_DX_PX, MERGE_STEP_PX, MIN_DY_DX = 45.0, 10.0, 0.3


def _x_at(lane: np.ndarray, ys: np.ndarray) -> np.ndarray:
    o = np.argsort(lane[:, 1], kind="stable")
    return np.interp(ys, lane[o, 1], lane[o, 0])


def _common_dx(a: np.ndarray, b: np.ndarray, step: float = MERGE_STEP_PX):
    """(mean |dx|, ys, xa, xb) of two polylines over their common y range sampled every `step` px; None without a common range."""
    lo, hi = max(a[:, 1].min(), b[:, 1].min()), min(a[:, 1].max(), b[:, 1].max())
    if hi < lo:
        return None
    ys = np.arange(lo, hi + 1e-9, step)
    if len(ys) < 2:
        ys = np.array([lo, hi]) if hi > lo else np.array([lo])
    xa, xb = _x_at(a, ys), _x_at(b, ys)
    return float(np.mean(np.abs(xa - xb))), ys, xa, xb


def merge_parallel(lanes: list[np.ndarray], thr: float = MERGE_DX_PX) -> tuple[list[np.ndarray], int]:
    """Repeatedly replace the closest pair of polylines whose mean |dx| over the common y range is < thr by their average
    (over that common range), regardless of lane type. Returns (lanes, number of merges)."""
    out = [np.asarray(l, dtype=np.float64).reshape(-1, 2) for l in lanes if len(l) >= 2]
    merges = 0
    while True:
        best = None
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                r = _common_dx(out[i], out[j])
                if r is not None and r[0] < thr and (best is None or r[0] < best[0]):
                    best = (r[0], i, j, r[1], r[2], r[3])
        if best is None:
            return out, merges
        _, i, j, ys, xa, xb = best
        merged = np.stack([(xa + xb) / 2.0, ys], 1)
        out = [l for k, l in enumerate(out) if k not in (i, j)] + [merged]
        merges += 1


def is_flat(lane: np.ndarray, min_ratio: float = MIN_DY_DX) -> bool:
    """True when the overall |dy| / |dx| (extent of the polyline) is below `min_ratio` (near-horizontal)."""
    dy, dx = float(np.ptp(lane[:, 1])), float(np.ptp(lane[:, 0]))
    return dx > 0 and dy / dx < min_ratio


def qc_lanes(lanes: list[np.ndarray]) -> tuple[list[np.ndarray], dict]:
    """merge_parallel, then drop near-horizontal lanes. Stats: merges, flat drops."""
    merged, n_merge = merge_parallel(lanes)
    kept = [l for l in merged if not is_flat(l)]
    return kept, {"merges": n_merge, "flat_dropped": len(merged) - len(kept)}


def read_image(path: Path):
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", type=Path, default=BDD_ROOT / "annotations" / "bdd100k_labels_images_train.json")
    ap.add_argument("--images", type=Path, default=BDD_ROOT / "images" / "100k" / "train")
    ap.add_argument("--out", type=Path, default=Path("E:/week_runs/a57/bdd_labels"))
    ap.add_argument("--n", type=int, default=N_SAMPLE)
    ap.add_argument("--overlay", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="read only the first N label entries (debug)")
    a = ap.parse_args(argv)
    import cv2
    t0 = time.time()
    pbe = load_pbe()
    n_frames, type_counts, tod_counts = 0, Counter(), Counter()
    cand: dict[str, tuple[list, int, str]] = {}
    for fr in pbe.iter_images(a.labels, limit=a.limit or None):
        n_frames += 1
        tod_counts[pbe.normalize_timeofday((fr.get("attributes") or {}).get("timeofday"))] += 1
        types = kept_types(fr, pbe)
        type_counts.update(types)
        if is_candidate(fr, pbe):
            lanes, _ = pbe.labels_to_gt_lanes(fr)
            cand[pbe.frame_image_name(fr)] = (lanes, sum(t in YELLOW for t in types), pbe.normalize_timeofday(fr["attributes"]["timeofday"]))
    names = sorted(cand)
    picked = random.Random(SEED).sample(names, min(a.n, len(names)))
    a.out.mkdir(parents=True, exist_ok=True)
    presence, tods, dropped, qc = [0] * C.N_SLOTS, Counter(), Counter(), Counter()
    pool, n_rows = [], 0
    with open(a.out / "labels.jsonl", "w", encoding="utf-8") as fo:
        for name in picked:
            lanes, _, tod = cand[name]
            img = read_image(a.images / name)
            if img is None or img.shape[:2] != (720, 1280):
                dropped["missing_or_not_1280x720"] += 1
                continue
            lanes_in = len(lanes)
            lanes, st = qc_lanes(lanes)
            qc["lanes_in"] += lanes_in
            qc["lanes_out"] += len(lanes)
            qc["merges"] += st["merges"]
            qc["flat_dropped"] += st["flat_dropped"]
            qc["frames_with_merge"] += st["merges"] > 0
            qc["frames_with_flat_drop"] += st["flat_dropped"] > 0
            slots = frame_slots(lanes)
            if all(s is None for s in slots):
                dropped["no_lane_in_model_rows"] += 1
                continue
            rel = f"img/{Path(name).stem}.jpg"
            C.write_image(a.out / rel, C.lane_input(img))
            fo.write(C.row_json(rel, "bdd", n_rows, slots, "bdd", val=False, bdd_name=name, timeofday=tod) + "\n")
            n_rows += 1
            tods[tod] += 1
            for i, s in enumerate(slots):
                presence[i] += s is not None
            pool.append((name, slots, rel))
    n_overlay = min(a.overlay, len(pool))
    if n_overlay:
        od = a.out / "overlay"
        od.mkdir(parents=True, exist_ok=True)
        for name, slots, rel in random.Random(SEED).sample(pool, n_overlay):
            cv2.imwrite(str(od / Path(rel).name), C.draw_overlay(read_image(a.images / name), slots))
    summary = {"label_entries_read": n_frames, "timeofday_all": dict(tod_counts), "kept_parallel_lane_types_all_frames": dict(type_counts.most_common()),
               "yellow_types_used": list(YELLOW), "candidates": len(names), "sampled": len(picked), "rows_written": n_rows, "dropped": dict(dropped),
               "label_qc": {**{k: int(v) for k, v in qc.items()}, "merge_dx_px": MERGE_DX_PX, "min_dy_dx": MIN_DY_DX},
               "timeofday_rows": dict(tods), "slot_presence_counts": presence,
               "slot_presence_rate": [round(c / max(n_rows, 1), 4) for c in presence], "seed": SEED, "overlay_frames": n_overlay,
               "wall_s": round(time.time() - t0, 1)}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
