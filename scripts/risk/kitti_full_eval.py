"""KITTI full LiDAR-grounded evaluation (protocol: kitti_full_protocol_v1).

Offline research only — not a real-vehicle safety system.

  python scripts/risk/kitti_full_eval.py \\
    --kitti-root <Tracking> --runs-root <dir> \\
    --protocol configs/risk/kitti_full_protocol_v1.json \\
    --fusion-params <fusion_params_v3.json> \\
    --rule configs/risk/safe_gap_rule_v2.json --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.risk.safe_gap import LeadHold, assess, load_rule  # noqa: E402

NOTE = "offline research analysis; not a real-vehicle safety system"
VEHICLE_TYPES = frozenset({"Car", "Van", "Truck"})
DIST_BINS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0))
IOU_THRESH = 0.5
LEAD_LATERAL_M = 1.8
MAX_GT_RANGE_M = 80.0
TTC_WINDOW = 10  # 1.0 s at 10 Hz (protocol); adas-geodepth gt_ttc default is window=5
TTC_DT = 0.1
TTC_CLOSING_MIN_MPS = 1.0
TTC_MAX_S = 10.0
RUN_NAME_RE = re.compile(r".*_par_(\d{4})_kitti21$", re.IGNORECASE)
STATES = ("TOO_CLOSE", "SAFE", "UNCERTAIN", "UNKNOWN")
CUE_KEYS = (
    ("size", ("cues", "size", "value_m")),
    ("ground_contact", ("cues", "ground_contact", "value_m")),
    ("box_core_median", ("cues", "box_core_median", "value_m")),
    ("mask_median", ("cues", "mask_median", "value_m")),
    ("fused", ("fused", "range_longitudinal_m")),
)

# Locked from protocol.frozen_system (not structured fields in the JSON).
FROZEN_LEAD = {
    "lead_mode": "hybrid_img",
    "margin_frac": 0.2,
    "corridor_max_m": 40.0,
    "lead_hold_s": 2.0,
}
FROZEN_GPS = {
    "gps_rate_hz": 1.0,
    "gps_sigma_mps": 0.1,
    "gps_latency_s": 0.2,
    "gps_offset_frames": 0,
    "seed": 2033,
}
RANGE_OFFSET_M = 0.0

TTC_NOTE = (
    "GT TTC uses linear regression of GT lead range over trailing 1 s "
    f"({TTC_WINDOW} frames @ {TTC_DT} s); evaluate when closing speed > "
    f"{TTC_CLOSING_MIN_MPS} m/s and GT TTC <= {TTC_MAX_S} s. "
    "adas-geodepth geodepth.eval.temporal.gt_ttc defaults to window=5 (0.5 s) "
    "and CLOSING_EPS_MPS=0.05; this script follows the protocol (1 s / >1 m/s)."
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


kre = _load_module("kitti_range_eval", REPO_ROOT / "scripts" / "risk" / "kitti_range_eval.py")
ksg = _load_module("kitti_safe_gap_eval", REPO_ROOT / "scripts" / "risk" / "kitti_safe_gap_eval.py")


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


def pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 6) if xs else None


def cue_value(rec: dict, path: tuple[str, ...]) -> float | None:
    cur: Any = rec
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    if cur is None:
        return None
    try:
        v = float(cur)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def bin_key(dist_m: float) -> str | None:
    for lo, hi in DIST_BINS:
        if lo <= dist_m < hi:
            return f"[{int(lo)},{int(hi)})"
    return None


def gt_ttc_from_ranges(
    ranges: dict[int, float],
    idx: int,
    *,
    dt: float = TTC_DT,
    window: int = TTC_WINDOW,
) -> tuple[float | None, float | None]:
    """Least-squares GT TTC; closing = -slope. Matches evaluate_ttc / gt_ttc form.

    Protocol uses window=10 (1 s); adas-geodepth default window=5.
    Returns (ttc_s, closing_mps); ttc is None when not closing.
    """
    frames = [i for i in range(idx - window + 1, idx + 1) if i in ranges]
    if len(frames) < window or idx not in ranges:
        return None, None
    t = np.asarray(frames, dtype=float) * float(dt)
    y = np.asarray([ranges[i] for i in frames], dtype=float)
    slope = float(np.polyfit(t, y, 1)[0])
    closing = -slope
    if closing <= 0.0:
        return None, float(closing)
    return float(ranges[idx] / closing), float(closing)


def discover_runs(runs_root: Path) -> dict[str, Path]:
    """Map sequence id -> run dir matching "*_par_<seq>_kitti21"."""
    if not runs_root.is_dir():
        raise SystemExit(f"runs-root not found: {runs_root}")
    found: dict[str, Path] = {}
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir():
            continue
        m = RUN_NAME_RE.match(child.name)
        if not m:
            continue
        seq = m.group(1)
        if seq in found:
            raise SystemExit(f"duplicate run for sequence {seq}: {found[seq]} and {child}")
        found[seq] = child
    if not found:
        raise SystemExit(f"no run dirs matching *_par_<seq>_kitti21 under {runs_root}")
    return found


def gate_pass(value: float | None, threshold: float, op: str) -> bool:
    if value is None or not math.isfinite(float(value)):
        return False
    v = float(value)
    if op == "<=":
        return v <= float(threshold)
    if op == ">=":
        return v >= float(threshold)
    if op == "<":
        return v < float(threshold)
    if op == ">":
        return v > float(threshold)
    raise ValueError(f"unknown gate op: {op}")


def empty_raw() -> dict:
    cue_abs: dict[str, list[float]] = {k: [] for k, _ in CUE_KEYS}
    cue_avail: dict[str, int] = {k: 0 for k, _ in CUE_KEYS}
    return {
        "object_absrels": [],
        "object_absrels_p90_src": [],
        "object_matched": 0,
        "object_eligible": 0,
        "bin_absrel": {f"[{int(lo)},{int(hi)})": [] for lo, hi in DIST_BINS},
        "bin_matched": {f"[{int(lo)},{int(hi)})": 0 for lo, hi in DIST_BINS},
        "bin_eligible": {f"[{int(lo)},{int(hi)})": 0 for lo, hi in DIST_BINS},
        "class_absrel": defaultdict(list),
        "class_matched": defaultdict(int),
        "class_eligible": defaultdict(int),
        "cue_absrels": cue_abs,
        "cue_available": cue_avail,
        "lead_gt": 0,
        "lead_covered": 0,
        "lead_id_ok": 0,
        "lead_absrels": [],
        "speed_fused_err_kmh": [],
        "speed_zoh_err_kmh": [],
        "tc_tp": 0,
        "tc_fp": 0,
        "tc_fn": 0,
        "confusion": {(g, p): 0 for g in STATES for p in STATES},
        "ttc_rel_errs": [],
        "ttc_pairs": 0,
        "ttc_eligible": 0,
        "ttc_scatter": [],  # (gt, pred)
    }


def merge_raw(dst: dict, src: dict) -> None:
    for k in (
        "object_absrels",
        "object_absrels_p90_src",
        "lead_absrels",
        "speed_fused_err_kmh",
        "speed_zoh_err_kmh",
        "ttc_rel_errs",
        "ttc_scatter",
    ):
        dst[k].extend(src[k])
    for k in (
        "object_matched",
        "object_eligible",
        "lead_gt",
        "lead_covered",
        "lead_id_ok",
        "tc_tp",
        "tc_fp",
        "tc_fn",
        "ttc_pairs",
        "ttc_eligible",
    ):
        dst[k] += src[k]
    for bk in dst["bin_absrel"]:
        dst["bin_absrel"][bk].extend(src["bin_absrel"][bk])
        dst["bin_matched"][bk] += src["bin_matched"][bk]
        dst["bin_eligible"][bk] += src["bin_eligible"][bk]
    for cls, xs in src["class_absrel"].items():
        dst["class_absrel"][cls].extend(xs)
        dst["class_matched"][cls] += src["class_matched"][cls]
        dst["class_eligible"][cls] += src["class_eligible"][cls]
    for ck, _ in CUE_KEYS:
        dst["cue_absrels"][ck].extend(src["cue_absrels"][ck])
        dst["cue_available"][ck] += src["cue_available"][ck]
    for key, n in src["confusion"].items():
        dst["confusion"][key] += n


def summarise_raw(raw: dict) -> dict:
    matched = int(raw["object_matched"])
    eligible = int(raw["object_eligible"])
    cues = {}
    for ck, _ in CUE_KEYS:
        avail = int(raw["cue_available"][ck])
        xs = raw["cue_absrels"][ck]
        cues[ck] = {
            "coverage": round(avail / matched, 6) if matched else None,
            "n_available": avail,
            "absrel_p50": pct(xs, 50),
            "n": len(xs),
        }
    lead_gt = int(raw["lead_gt"])
    lead_cov = int(raw["lead_covered"])
    lead_id = int(raw["lead_id_ok"])
    tp, fp, fn = int(raw["tc_tp"]), int(raw["tc_fp"]), int(raw["tc_fn"])
    prf = ksg.prf(tp, fp, fn)
    conf = {
        f"{g}->{p}": int(raw["confusion"][(g, p)])
        for g in STATES
        for p in STATES
        if raw["confusion"][(g, p)]
    }
    conf_full = {f"{g}->{p}": int(raw["confusion"][(g, p)]) for g in STATES for p in STATES}
    ttc_elig = int(raw["ttc_eligible"])
    ttc_pairs = int(raw["ttc_pairs"])
    return {
        "G-K1_object_range": {
            "absrel_p50": pct(raw["object_absrels"], 50),
            "absrel_p90": pct(raw["object_absrels"], 90),
            "n": len(raw["object_absrels"]),
            "matched": matched,
            "eligible": eligible,
            "coverage": round(matched / eligible, 6) if eligible else None,
            "by_bin": {
                bk: {
                    "absrel_p50": pct(raw["bin_absrel"][bk], 50),
                    "n": len(raw["bin_absrel"][bk]),
                    "matched": raw["bin_matched"][bk],
                    "eligible": raw["bin_eligible"][bk],
                    "coverage": (
                        round(raw["bin_matched"][bk] / raw["bin_eligible"][bk], 6)
                        if raw["bin_eligible"][bk]
                        else None
                    ),
                }
                for bk in raw["bin_absrel"]
            },
            "by_class": {
                cls: {
                    "absrel_p50": pct(raw["class_absrel"][cls], 50),
                    "n": len(raw["class_absrel"][cls]),
                    "matched": raw["class_matched"][cls],
                    "eligible": raw["class_eligible"][cls],
                }
                for cls in sorted(raw["class_eligible"])
            },
            "by_cue": cues,
        },
        "G-K2_lead_coverage": {
            "coverage": round(lead_cov / lead_gt, 6) if lead_gt else None,
            "n_gt_lead": lead_gt,
            "n_covered": lead_cov,
        },
        "G-K3_lead_range": {
            "absrel_p50": pct(raw["lead_absrels"], 50),
            "n": len(raw["lead_absrels"]),
            "identity_accuracy": round(lead_id / lead_cov, 6) if lead_cov else None,
            "n_identity_ok": lead_id,
        },
        "G-K4_speed": {
            "fused_abs_err_p95_kmh": pct(raw["speed_fused_err_kmh"], 95),
            "zoh_abs_err_p95_kmh": pct(raw["speed_zoh_err_kmh"], 95),
            "n_fused": len(raw["speed_fused_err_kmh"]),
            "n_zoh": len(raw["speed_zoh_err_kmh"]),
        },
        "G-K5_too_close": {
            **prf,
            "confusion": conf,
            "confusion_full": conf_full,
        },
        "G-K6_ttc": {
            "coverage": round(ttc_pairs / ttc_elig, 6) if ttc_elig else None,
            "rel_err_p50": pct(raw["ttc_rel_errs"], 50),
            "n_pairs": ttc_pairs,
            "n_eligible": ttc_elig,
            "note": TTC_NOTE,
        },
    }


def evaluate_sequence(
    seq_id: str,
    labels_by_frame: dict[int, list[dict]],
    vf: list[float],
    af: list[float],
    track_frames: list[dict],
    track_risk: list[dict],
    corridor_frames: list[dict],
    lane_frames: list[dict],
    *,
    rule: dict,
    q_acc: float,
    q_bias: float,
) -> dict:
    raw = empty_raw()
    lead_mode = FROZEN_LEAD["lead_mode"]
    margin_frac = float(FROZEN_LEAD["margin_frac"])
    corridor_max_m = float(FROZEN_LEAD["corridor_max_m"])
    lead_hold_s = float(FROZEN_LEAD["lead_hold_s"])

    t_gps, v_gps = ksg.simulate_gps(
        vf,
        rate_hz=float(FROZEN_GPS["gps_rate_hz"]),
        sigma_mps=float(FROZEN_GPS["gps_sigma_mps"]),
        latency_s=float(FROZEN_GPS["gps_latency_s"]),
        offset_frames=int(FROZEN_GPS["gps_offset_frames"]),
        seed=int(FROZEN_GPS["seed"]),
    )
    fused, fused_sigma, zoh = ksg.fuse_kitti_speed(
        vf,
        af,
        t_gps,
        v_gps,
        sigma_gps=float(FROZEN_GPS["gps_sigma_mps"]),
        latency_s=float(FROZEN_GPS["gps_latency_s"]),
        q_acc=q_acc,
        q_bias=q_bias,
    )
    for i, vfi in enumerate(vf):
        if fused[i] is not None:
            raw["speed_fused_err_kmh"].append(abs(float(fused[i]) - float(vfi)) * 3.6)
        if zoh[i] is not None:
            raw["speed_zoh_err_kmh"].append(abs(float(zoh[i]) - float(vfi)) * 3.6)

    frames_by_id, risk_by_frame, corridor_by_frame = kre._index_run(
        track_frames, track_risk, corridor_frames,
    )
    lane_by_frame: dict[str, dict] = {}
    for fr in lane_frames:
        fid0 = fr.get("frame_id")
        if fid0 is not None:
            lane_by_frame[str(fid0)] = fr
    holder = LeadHold(hold_s=lead_hold_s) if lead_hold_s > 0.0 else None

    # Per GT track id -> frame -> longitudinal range (vehicles, for TTC on lead track).
    gt_ranges_by_tid: dict[str, dict[int, float]] = defaultdict(dict)
    for fi, gts in labels_by_frame.items():
        for g in gts:
            if g["type"] not in VEHICLE_TYPES:
                continue
            if g["gt_longitudinal_m"] > 0:
                gt_ranges_by_tid[str(g["track_id"])][fi] = float(g["gt_longitudinal_m"])

    n_frames = max(len(vf), max(labels_by_frame.keys(), default=-1) + 1)
    for fi in range(n_frames):
        gts = labels_by_frame.get(fi, [])
        eligible = [
            g
            for g in gts
            if g["type"] in VEHICLE_TYPES
            and g["truncated"] <= 1.0
            and g["occluded"] <= 1
            and 0 < g["gt_longitudinal_m"] <= MAX_GT_RANGE_M
        ]
        fid = f"{seq_id}_{fi:06d}"
        frame_rec = frames_by_id.get(fid)
        det_bbox = kre.detection_bbox_index(frame_rec) if frame_rec else {}
        records = risk_by_frame.get(fid, [])

        pred_items: list[tuple[int, tuple[float, float, float, float]]] = []
        pred_meta: list[dict] = []
        for rec in records:
            tid = str(rec.get("track_id"))
            bb = det_bbox.get(tid)
            if bb is None:
                continue
            pred_items.append((len(pred_meta), bb))
            pred_meta.append(rec)
        gt_items = [(i, g["bbox"]) for i, g in enumerate(eligible)]
        matching = kre.match_greedy(pred_items, gt_items)

        for gi, g in enumerate(eligible):
            raw["object_eligible"] += 1
            cls = g["type"]
            raw["class_eligible"][cls] += 1
            bk = bin_key(g["gt_longitudinal_m"])
            if bk is not None:
                raw["bin_eligible"][bk] += 1
            matched_pred = None
            for pi, mgi in matching.items():
                if mgi == gi:
                    matched_pred = pred_meta[pi]
                    break
            if matched_pred is None:
                continue
            gt_r = float(g["gt_longitudinal_m"])
            for ck, path in CUE_KEYS:
                pv = cue_value(matched_pred, path)
                if pv is None:
                    continue
                raw["cue_available"][ck] += 1
                if gt_r > 0:
                    raw["cue_absrels"][ck].append(abs(pv - gt_r) / gt_r)
            fused_r = cue_value(matched_pred, ("fused", "range_longitudinal_m"))
            if fused_r is None or gt_r <= 0:
                continue
            absrel = abs(fused_r - gt_r) / gt_r
            raw["object_absrels"].append(absrel)
            raw["object_matched"] += 1
            raw["class_absrel"][cls].append(absrel)
            raw["class_matched"][cls] += 1
            if bk is not None:
                raw["bin_absrel"][bk].append(absrel)
                raw["bin_matched"][bk] += 1

        # Lead / safe-gap / TTC
        gt_lead = kre.gt_lead_for_frame(gts)
        if gt_lead is None or not (0 < gt_lead["gt_longitudinal_m"] <= MAX_GT_RANGE_M):
            continue
        if abs(gt_lead["gt_lateral_m"]) > LEAD_LATERAL_M:
            continue
        raw["lead_gt"] += 1

        t_ns = 0
        if records:
            t_ns = max(int(r.get("timestamp_ns", 0)) for r in records)
        elif frame_rec and frame_rec.get("timestamp_ns") is not None:
            t_ns = int(frame_rec["timestamp_ns"])

        pred_lead, _ = kre.select_predicted_lead(
            records,
            corridor_by_frame.get(fid),
            t_ns,
            lead_mode,
            track_frame=frame_rec,
            lane_frame=lane_by_frame.get(fid),
            margin_frac=margin_frac,
            corridor_max_m=corridor_max_m,
        )
        if holder is not None:
            pred_lead, _ = holder.update(pred_lead, records, t_ns)

        gt_range_b = ksg.to_bumper_range(float(gt_lead["gt_longitudinal_m"]), RANGE_OFFSET_M)
        speed_gt = float(vf[fi]) if fi < len(vf) else None
        fs = fused[fi] if fi < len(fused) else None
        fsig = fused_sigma[fi] if fi < len(fused_sigma) else None
        gt_state = assess(gt_range_b, 0.0, speed_gt, 0.0, rule, k=0.0)["state"]

        pred_range = None
        pred_sigma = None
        lead_match = False
        if pred_lead is not None:
            fused_rec = pred_lead.get("fused") or {}
            rng = fused_rec.get("range_longitudinal_m")
            if rng is not None:
                try:
                    pred_range = float(rng)
                    if not math.isfinite(pred_range):
                        pred_range = None
                except (TypeError, ValueError):
                    pred_range = None
            sig = fused_rec.get("range_sigma_m")
            if sig is not None:
                try:
                    pred_sigma = float(sig)
                except (TypeError, ValueError):
                    pred_sigma = None
            if pred_range is not None:
                raw["lead_covered"] += 1
                tid = str(pred_lead.get("track_id"))
                pbb = det_bbox.get(tid)
                if pbb is not None and kre.box_iou(pbb, gt_lead["bbox"]) >= IOU_THRESH:
                    lead_match = True
                    raw["lead_id_ok"] += 1
                if gt_lead["gt_longitudinal_m"] > 0:
                    raw["lead_absrels"].append(
                        abs(pred_range - float(gt_lead["gt_longitudinal_m"]))
                        / float(gt_lead["gt_longitudinal_m"])
                    )

        pred_range_b = ksg.to_bumper_range(pred_range, RANGE_OFFSET_M) if pred_range is not None else None
        pred_state = assess(
            pred_range_b,
            pred_sigma,
            None if fs is None else float(fs),
            None if fsig is None else float(fsig),
            rule,
            k=0.0,
        )["state"]
        raw["confusion"][(gt_state, pred_state)] += 1
        gt_tc = gt_state == "TOO_CLOSE"
        pred_tc = pred_state == "TOO_CLOSE"
        if pred_tc and gt_tc:
            raw["tc_tp"] += 1
        elif pred_tc and not gt_tc:
            raw["tc_fp"] += 1
        elif (not pred_tc) and gt_tc:
            raw["tc_fn"] += 1

        # G-K6 TTC on GT lead track
        tid_gt = str(gt_lead["track_id"])
        gttc, closing = gt_ttc_from_ranges(gt_ranges_by_tid[tid_gt], fi)
        if (
            gttc is not None
            and closing is not None
            and closing > TTC_CLOSING_MIN_MPS
            and gttc <= TTC_MAX_S
        ):
            raw["ttc_eligible"] += 1
            if lead_match and pred_lead is not None:
                ttc_rec = (pred_lead.get("ttc") or {}).get("ttc_seconds")
                try:
                    pred_ttc = float(ttc_rec) if ttc_rec is not None else None
                except (TypeError, ValueError):
                    pred_ttc = None
                if pred_ttc is not None and math.isfinite(pred_ttc) and gttc > 0:
                    raw["ttc_pairs"] += 1
                    raw["ttc_rel_errs"].append(abs(pred_ttc - gttc) / gttc)
                    raw["ttc_scatter"].append((gttc, pred_ttc))

    metrics = summarise_raw(raw)
    return {
        "sequence_id": seq_id,
        "n_frames": len(vf),
        "metrics": metrics,
        "_raw": raw,
    }


def evaluate_gates(metrics: dict, protocol: dict) -> dict:
    gates_spec = protocol.get("gates_clean_test") or {}
    out: dict[str, Any] = {}
    mapping = {
        "G-K1_object_range_absrel_p50": (
            metrics["G-K1_object_range"]["absrel_p50"],
            gates_spec.get("G-K1_object_range_absrel_p50"),
        ),
        "G-K2_lead_coverage": (
            metrics["G-K2_lead_coverage"]["coverage"],
            gates_spec.get("G-K2_lead_coverage"),
        ),
        "G-K3_lead_range_absrel_p50": (
            metrics["G-K3_lead_range"]["absrel_p50"],
            gates_spec.get("G-K3_lead_range_absrel_p50"),
        ),
        "G-K4_speed_abs_err_p95_kmh": (
            metrics["G-K4_speed"]["fused_abs_err_p95_kmh"],
            gates_spec.get("G-K4_speed_abs_err_p95_kmh"),
        ),
        "G-K5_too_close_f1_camera_range": (
            metrics["G-K5_too_close"]["f1"],
            gates_spec.get("G-K5_too_close_f1_camera_range"),
        ),
        "G-K6_ttc_rel_err_p50": (
            metrics["G-K6_ttc"]["rel_err_p50"],
            gates_spec.get("G-K6_ttc_rel_err_p50"),
        ),
    }
    all_pass = True
    for name, (value, spec) in mapping.items():
        if not spec:
            out[name] = {"value": value, "threshold": None, "pass": False}
            all_pass = False
            continue
        thr = float(spec["threshold"])
        op = str(spec["op"])
        ok = gate_pass(value, thr, op)
        out[name] = {"value": value, "threshold": thr, "op": op, "pass": ok}
        if not ok:
            all_pass = False
    out["overall"] = "GO" if all_pass else "NO-GO"
    return out


def plot_range_by_bin(metrics: dict, path: Path) -> None:
    by_bin = metrics["G-K1_object_range"]["by_bin"]
    labels = list(by_bin.keys())
    vals = [by_bin[k]["absrel_p50"] if by_bin[k]["absrel_p50"] is not None else 0.0 for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, vals, color="#4C78A8")
    ax.set_ylabel("AbsRel p50")
    ax.set_xlabel("GT range bin (m)")
    ax.set_title("Object range AbsRel by bin")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_cue_absrel(metrics: dict, path: Path) -> None:
    cues = metrics["G-K1_object_range"]["by_cue"]
    labels = list(cues.keys())
    vals = [cues[k]["absrel_p50"] if cues[k]["absrel_p50"] is not None else 0.0 for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, vals, color="#F58518")
    ax.set_ylabel("AbsRel p50")
    ax.set_title("Per-cue object range AbsRel")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_speed_err(metrics: dict, path: Path) -> None:
    fused = metrics["G-K4_speed"]["fused_abs_err_p95_kmh"]
    zoh = metrics["G-K4_speed"]["zoh_abs_err_p95_kmh"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(
        ["fused", "GPS ZOH"],
        [0.0 if fused is None else fused, 0.0 if zoh is None else zoh],
        color=["#4C78A8", "#B279A2"],
    )
    ax.set_ylabel("Abs err p95 (km/h)")
    ax.set_title("Speed error vs OXTS vf")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_ttc_scatter(raw: dict, path: Path) -> None:
    pairs = raw.get("ttc_scatter") or []
    fig, ax = plt.subplots(figsize=(5, 5))
    if pairs:
        gt = [p[0] for p in pairs]
        pred = [p[1] for p in pairs]
        ax.scatter(gt, pred, s=12, alpha=0.7, color="#4C78A8")
        lim = max(max(gt), max(pred), 1.0)
        ax.plot([0, lim], [0, lim], "--", color="#333333", linewidth=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
    ax.set_xlabel("GT TTC (s)")
    ax.set_ylabel("Pred TTC (s)")
    ax.set_title("TTC scatter (matched lead)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_summary_md(result: dict, path: Path) -> None:
    lines = [
        "# KITTI full evaluation",
        "",
        NOTE,
        "",
        f"- protocol: `{result.get('protocol_path')}`",
        f"- protocol sha256: `{result.get('protocol_sha256')}`",
        f"- git commit: `{result.get('git_commit')}`",
        f"- TTC note: {TTC_NOTE}",
        "",
    ]
    for split in ("clean_test", "seen_report_only", "pooled"):
        block = result.get(split) or {}
        lines.append(f"## {split}")
        m = block.get("metrics") or {}
        g1 = m.get("G-K1_object_range") or {}
        lines.append(
            f"- G-K1 AbsRel p50={g1.get('absrel_p50')} p90={g1.get('absrel_p90')} n={g1.get('n')}"
        )
        g2 = m.get("G-K2_lead_coverage") or {}
        lines.append(f"- G-K2 lead coverage={g2.get('coverage')}")
        g3 = m.get("G-K3_lead_range") or {}
        lines.append(
            f"- G-K3 lead AbsRel p50={g3.get('absrel_p50')} identity={g3.get('identity_accuracy')}"
        )
        g4 = m.get("G-K4_speed") or {}
        lines.append(
            f"- G-K4 fused p95 km/h={g4.get('fused_abs_err_p95_kmh')} "
            f"ZOH p95={g4.get('zoh_abs_err_p95_kmh')}"
        )
        g5 = m.get("G-K5_too_close") or {}
        lines.append(
            f"- G-K5 TOO_CLOSE F1={g5.get('f1')} P={g5.get('precision')} R={g5.get('recall')}"
        )
        g6 = m.get("G-K6_ttc") or {}
        lines.append(
            f"- G-K6 TTC coverage={g6.get('coverage')} rel_err_p50={g6.get('rel_err_p50')}"
        )
        lines.append("")
    gates = result.get("gates") or {}
    lines.append("## Gates (clean_test)")
    lines.append(f"- overall: **{gates.get('overall')}**")
    for k, v in gates.items():
        if k == "overall":
            continue
        lines.append(f"- {k}: value={v.get('value')} threshold={v.get('threshold')} pass={v.get('pass')}")
    lines.append("")
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def evaluate_runs(
    kitti_root: Path,
    runs_by_seq: dict[str, Path],
    protocol: dict,
    rule: dict,
    q_acc: float,
    q_bias: float,
) -> dict:
    label_dir = kitti_root / "training" / "label_02"
    oxts_dir = kitti_root / "training" / "oxts"
    if not label_dir.is_dir():
        raise SystemExit(f"KITTI labels not found: {label_dir}")
    if not oxts_dir.is_dir():
        raise SystemExit(f"KITTI OXTS not found: {oxts_dir}")

    splits = protocol.get("splits") or {}
    clean = {str(s) for s in splits.get("clean_test") or []}
    seen = {str(s) for s in splits.get("seen_report_only") or []}

    per_sequence: list[dict] = []
    raw_by_split = {
        "clean_test": empty_raw(),
        "seen_report_only": empty_raw(),
        "pooled": empty_raw(),
    }

    for seq_id in sorted(runs_by_seq):
        run_dir = runs_by_seq[seq_id]
        tf_path = kre.find_run_file(run_dir, kre.TRACK_FRAMES)
        tr_path = kre.find_run_file(run_dir, kre.TRACK_RANGE)
        try:
            cf_path = kre.find_run_file(run_dir, kre.CORRIDOR)
            corridor_rows = kre.read_jsonl(cf_path)
        except SystemExit:
            corridor_rows = []
        try:
            lf_path = kre.find_run_file(run_dir, kre.LANE_FRAMES)
            lane_rows = kre.read_jsonl(lf_path)
        except SystemExit:
            if FROZEN_LEAD["lead_mode"] == "hybrid_img":
                raise
            lane_rows = []

        track_frames = kre.read_jsonl(tf_path)
        track_risk = kre.read_jsonl(tr_path)
        sid = kre.resolve_sequence_id(track_frames)
        try:
            sid = f"{int(sid):04d}"
        except ValueError:
            pass
        if sid != seq_id:
            # Prefer directory-encoded sequence; warn via exit if mismatch is severe.
            seq_id = sid if sid in (clean | seen | {seq_id}) else seq_id

        label_path = label_dir / f"{seq_id}.txt"
        oxts_path = oxts_dir / f"{seq_id}.txt"
        if not label_path.is_file() or not oxts_path.is_file():
            raise SystemExit(f"missing label/oxts for sequence {seq_id}")

        labels = kre.load_kitti_labels(label_path)
        vf, af = ksg.load_oxts(oxts_path)
        seq = evaluate_sequence(
            seq_id,
            labels,
            vf,
            af,
            track_frames,
            track_risk,
            corridor_rows,
            lane_rows,
            rule=rule,
            q_acc=q_acc,
            q_bias=q_bias,
        )
        raw = seq.pop("_raw")
        merge_raw(raw_by_split["pooled"], raw)
        if seq_id in clean:
            merge_raw(raw_by_split["clean_test"], raw)
        if seq_id in seen:
            merge_raw(raw_by_split["seen_report_only"], raw)
        per_sequence.append(seq)

    result: dict[str, Any] = {
        "note": NOTE,
        "ttc_definition_note": TTC_NOTE,
        "frozen_lead": dict(FROZEN_LEAD),
        "frozen_gps": dict(FROZEN_GPS),
        "range_offset_m": RANGE_OFFSET_M,
        "fusion": {"q_acc": q_acc, "q_bias": q_bias},
        "per_sequence": per_sequence,
    }
    plot_raw = raw_by_split["clean_test"] if any(
        s["sequence_id"] in clean for s in per_sequence
    ) else raw_by_split["pooled"]
    for split_name, raw in raw_by_split.items():
        result[split_name] = {
            "metrics": summarise_raw(raw),
            "n_sequences": sum(
                1
                for s in per_sequence
                if (
                    (split_name == "pooled")
                    or (split_name == "clean_test" and s["sequence_id"] in clean)
                    or (split_name == "seen_report_only" and s["sequence_id"] in seen)
                )
            ),
        }
    result["gates"] = evaluate_gates(result["clean_test"]["metrics"], protocol)
    result["_plot"] = {
        "metrics": result["clean_test"]["metrics"]
        if result["clean_test"]["n_sequences"]
        else result["pooled"]["metrics"],
        "raw": plot_raw,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kitti-root", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--fusion-params", type=Path, required=True)
    ap.add_argument("--rule", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "kitti_full_eval.json"
    md_path = out / "summary.md"
    charts = (
        out / "range_absrel_by_bin.png",
        out / "cue_absrel.png",
        out / "speed_err.png",
        out / "ttc_scatter.png",
    )
    if json_path.exists() or md_path.exists() or any(p.exists() for p in charts):
        raise SystemExit(f"refusing to overwrite outputs under {out}")

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    params = json.loads(args.fusion_params.read_text(encoding="utf-8"))
    best = params.get("best", params)
    q_acc = float(best["q_acc"])
    q_bias = float(best["q_bias"])
    rule = load_rule(args.rule)
    runs = discover_runs(args.runs_root)

    result = evaluate_runs(args.kitti_root, runs, protocol, rule, q_acc, q_bias)
    plot = result.pop("_plot")
    plot_range_by_bin(plot["metrics"], charts[0])
    plot_cue_absrel(plot["metrics"], charts[1])
    plot_speed_err(plot["metrics"], charts[2])
    plot_ttc_scatter(plot["raw"], charts[3])

    result["protocol_sha256"] = sha256_file(args.protocol)
    result["fusion_params_sha256"] = sha256_file(args.fusion_params)
    result["git_commit"] = git_commit()
    result["protocol_path"] = str(args.protocol)
    result["fusion_params_path"] = str(args.fusion_params)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write(chr(10))
    write_summary_md(result, md_path)
    print(
        json.dumps(
            {
                "out": str(out),
                "gates_overall": result["gates"]["overall"],
                "n_sequences": len(result["per_sequence"]),
                "note": NOTE,
            },
            indent=1,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
