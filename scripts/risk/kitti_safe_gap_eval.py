"""KITTI OXTS speed fusion + safe-gap eval (offline research, report only).

  python scripts/risk/kitti_safe_gap_eval.py
    --kitti-root <KITTI/Tracking> --runs <run_dir>...
    --fusion-params <json> --rule configs/risk/safe_gap_rule_v2.json
    --protocol configs/risk/kitti_safe_gap_protocol_v1.json --out <dir>

Range reference: KITTI GT lead range is camera-frame min bottom-corner z
(`gt_longitudinal_m` from kitti_range_eval). Pipeline pred range is treated as
front-bumper longitudinal. Both are mapped to the bumper frame via
`range_m_bumper = range_m_camera - range_offset_m` (protocol `range_offset_m`;
0 keeps camera and bumper numerically identical). Assessments use that shared
bumper reference for GT and predicted leads.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adas_baselines.risk.safe_gap import LeadHold, assess, load_rule  # noqa: E402
from adas_baselines.risk.speed_fusion import (  # noqa: E402
    SpeedKalman,
    _interp_v,
    speed_error_by_phase,
)

NOTE = "offline research analysis; not a real-vehicle safety system"
DT = 0.1  # KITTI Tracking OXTS rate (10 Hz)
VF_IDX = 8
AF_IDX = 14


def _load_kre():
    path = REPO_ROOT / "scripts" / "risk" / "kitti_range_eval.py"
    spec = importlib.util.spec_from_file_location("kitti_range_eval", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


kre = _load_kre()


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


def err_summary(xs: list[float]) -> dict:
    return {
        "n": len(xs),
        "p50": pct(xs, 50),
        "p95": pct(xs, 95),
        "max": round(float(np.max(xs)), 6) if xs else None,
    }


def prf(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def load_oxts(path: Path) -> tuple[list[float], list[float]]:
    vf: list[float] = []
    af: list[float] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 15:
                raise SystemExit(f"OXTS line needs >=15 fields in {path}")
            nums = [float(x) for x in parts]
            if len(nums) < 30:
                nums = nums + [0.0] * (30 - len(nums))
            vf.append(float(nums[VF_IDX]))
            af.append(float(nums[AF_IDX]))
    return vf, af


def simulate_gps(
    vf: list[float],
    *,
    rate_hz: float,
    sigma_mps: float,
    latency_s: float,
    offset_frames: int,
    seed: int,
) -> tuple[list[float], list[float]]:
    """Return (t_delivery, z) for delayed GPS fixes from GT vf."""
    n = len(vf)
    if n == 0:
        return [], []
    stride = max(1, int(round(1.0 / float(rate_hz) / DT)))
    rng = np.random.default_rng(int(seed))
    t_gps: list[float] = []
    v_gps: list[float] = []
    for fi in range(int(offset_frames), n, stride):
        z = float(vf[fi]) + float(rng.normal(0.0, float(sigma_mps)))
        t_meas = fi * DT
        t_gps.append(t_meas + float(latency_s))
        v_gps.append(z)
    return t_gps, v_gps


def fuse_kitti_speed(
    vf: list[float],
    af: list[float],
    t_gps: list[float],
    v_gps: list[float],
    *,
    sigma_gps: float,
    latency_s: float,
    q_acc: float,
    q_bias: float,
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Predict with OXTS af; delayed GPS via update_innovation (fuse_offline style).

    r_gps = gps_sigma**2 (protocol). Returns fused speed, fused sigma, ZOH speed.
    """
    n = len(vf)
    t_imu = [i * DT for i in range(n)]
    r = float(sigma_gps) ** 2
    kf = SpeedKalman(q_acc=float(q_acc), q_bias=float(q_bias), r_gps=r)

    events: list[tuple[float, int, int]] = []
    for i, t in enumerate(t_imu):
        events.append((float(t), 0, i))
    for i, t in enumerate(t_gps):
        events.append((float(t), 1, i))
    for i, t in enumerate(t_imu):
        events.append((float(t), 2, i))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    hist_t: list[float] = []
    hist_v: list[float] = []
    last_t: float | None = None
    last_a: float = 0.0
    fused: list[float | None] = [None] * n
    sigma: list[float | None] = [None] * n

    def _push_hist(t: float) -> None:
        sp = kf.speed()
        if sp is None:
            return
        if hist_t and abs(hist_t[-1] - t) < 1e-15:
            hist_v[-1] = sp
        else:
            hist_t.append(t)
            hist_v.append(sp)

    def _sigma() -> float | None:
        if kf.P is None:
            return None
        return float(math.sqrt(max(0.0, float(kf.P[0, 0]))))

    for t, kind, idx in events:
        if kind == 0:
            a = float(af[idx])
            if last_t is not None and kf.speed() is not None:
                kf.predict(a, t - last_t)
            last_t = t
            last_a = a
            _push_hist(t)
        elif kind == 1:
            z = float(v_gps[idx])
            if last_t is not None and kf.speed() is not None and t > last_t:
                kf.predict(last_a, t - last_t)
                last_t = t
                _push_hist(t)
            if kf.speed() is None:
                kf.update(z, r=r)
                last_t = t
                _push_hist(t)
            else:
                t_meas = t - float(latency_s)
                v_hat = _interp_v(hist_t, hist_v, t_meas)
                if v_hat is None:
                    v_hat = float(kf.speed())
                innov = z - float(v_hat)
                kf.update_innovation(innov, r=r)
                last_t = t
                _push_hist(t)
        else:
            if last_t is not None and kf.speed() is not None and t > last_t:
                kf.predict(last_a, t - last_t)
                last_t = t
                _push_hist(t)
            fused[idx] = kf.speed()
            sigma[idx] = _sigma()

    zoh: list[float | None] = [None] * n
    gi = 0
    last_z: float | None = None
    for i, ti in enumerate(t_imu):
        while gi < len(t_gps) and float(t_gps[gi]) <= ti + 1e-12:
            last_z = float(v_gps[gi])
            gi += 1
        zoh[i] = last_z

    return fused, sigma, zoh


def phase_bucket(vf: float, af: float) -> str:
    if float(vf) < 0.5:
        return "stop"
    if abs(float(af)) > 0.5:
        return "accel"
    return "cruise"


def speed_metrics_by_kitti_phase(
    vf: list[float],
    af: list[float],
    v_est: list[float | None],
) -> dict:
    buckets: dict[str, list[float]] = {"accel": [], "cruise": [], "stop": []}
    overall: list[float] = []
    for i, ve in enumerate(v_est):
        if ve is None:
            continue
        err = abs(float(ve) - float(vf[i])) * 3.6
        overall.append(err)
        buckets[phase_bucket(vf[i], af[i])].append(err)
    return {
        "overall": err_summary(overall),
        "by_phase": {k: err_summary(v) for k, v in buckets.items()},
    }


def to_bumper_range(range_m: float | None, range_offset_m: float) -> float | None:
    if range_m is None:
        return None
    return float(range_m) - float(range_offset_m)


def evaluate_sequence(
    seq_id: str,
    vf: list[float],
    af: list[float],
    labels_by_frame: dict[int, list[dict]],
    track_frames: list[dict],
    track_risk: list[dict],
    corridor_frames: list[dict],
    *,
    protocol: dict,
    rule: dict,
    q_acc: float,
    q_bias: float,
    lead_mode: str,
    range_offset_m: float,
    lane_frames: list[dict] | None = None,
    margin_frac: float = 0.0,
    corridor_max_m: float = 40.0,
    lead_hold_s: float = 0.0,
) -> dict:
    t_gps, v_gps = simulate_gps(
        vf,
        rate_hz=float(protocol["gps_rate_hz"]),
        sigma_mps=float(protocol["gps_sigma_mps"]),
        latency_s=float(protocol["gps_latency_s"]),
        offset_frames=int(protocol.get("gps_offset_frames", 0)),
        seed=int(protocol["seed"]),
    )
    fused, fused_sigma, zoh = fuse_kitti_speed(
        vf,
        af,
        t_gps,
        v_gps,
        sigma_gps=float(protocol["gps_sigma_mps"]),
        latency_s=float(protocol["gps_latency_s"]),
        q_acc=q_acc,
        q_bias=q_bias,
    )
    t = [i * DT for i in range(len(vf))]
    speed = {
        "fused": speed_metrics_by_kitti_phase(vf, af, fused),
        "zoh": speed_metrics_by_kitti_phase(vf, af, zoh),
        "fused_phase_startup_split": speed_error_by_phase(t, vf, fused),
        "zoh_phase_startup_split": speed_error_by_phase(t, vf, zoh),
    }

    frames_by_id, risk_by_frame, corridor_by_frame = kre._index_run(
        track_frames, track_risk, corridor_frames,
    )
    lane_by_frame: dict[str, dict] = {}
    for fr in lane_frames or []:
        fid0 = fr.get("frame_id")
        if fid0 is not None:
            lane_by_frame[str(fid0)] = fr
    holder = LeadHold(hold_s=float(lead_hold_s)) if float(lead_hold_s) > 0.0 else None
    tp_a = fp_a = fn_a = 0
    tp_b = fp_b = fn_b = 0
    known_b = 0
    lead_frames = 0

    for fi in range(len(vf)):
        gts = labels_by_frame.get(fi, [])
        gt_lead = kre.gt_lead_for_frame(gts)
        if gt_lead is None:
            continue
        lead_frames += 1
        gt_range = to_bumper_range(float(gt_lead["gt_longitudinal_m"]), range_offset_m)
        gt_state = assess(gt_range, 0.0, float(vf[fi]), 0.0, rule, k=0.0)["state"]
        gt_tc = gt_state == "TOO_CLOSE"

        fs = fused[fi]
        fsig = fused_sigma[fi]
        a = assess(
            gt_range,
            0.0,
            None if fs is None else float(fs),
            None if fsig is None else float(fsig),
            rule,
            k=0.0,
        )
        pred_a = a["state"] == "TOO_CLOSE"
        if pred_a and gt_tc:
            tp_a += 1
        elif pred_a and not gt_tc:
            fp_a += 1
        elif (not pred_a) and gt_tc:
            fn_a += 1

        fid = f"{seq_id}_{fi:06d}"
        records = risk_by_frame.get(fid, [])
        t_ns = 0
        if records:
            t_ns = max(int(r.get("timestamp_ns", 0)) for r in records)
        else:
            frame_rec = frames_by_id.get(fid)
            if frame_rec and frame_rec.get("timestamp_ns") is not None:
                t_ns = int(frame_rec["timestamp_ns"])
        frame_rec = frames_by_id.get(fid)
        pred_lead, _ = kre.select_predicted_lead(
            records, corridor_by_frame.get(fid), t_ns, lead_mode,
            track_frame=frame_rec, lane_frame=lane_by_frame.get(fid),
            margin_frac=margin_frac, corridor_max_m=corridor_max_m,
        )
        if holder is not None:
            pred_lead, _ = holder.update(pred_lead, records, t_ns)
        pred_range = None
        pred_sigma = None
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

        b = assess(
            pred_range,
            pred_sigma,
            None if fs is None else float(fs),
            None if fsig is None else float(fsig),
            rule,
            k=0.0,
        )
        if b["state"] != "UNKNOWN":
            known_b += 1
        pred_b = b["state"] == "TOO_CLOSE"
        if pred_b and gt_tc:
            tp_b += 1
        elif pred_b and not gt_tc:
            fp_b += 1
        elif (not pred_b) and gt_tc:
            fn_b += 1

    metrics_a = prf(tp_a, fp_a, fn_a)
    metrics_b = prf(tp_b, fp_b, fn_b)
    coverage_b = round(known_b / lead_frames, 6) if lead_frames else None

    return {
        "sequence_id": seq_id,
        "n_frames": len(vf),
        "n_lead_frames": lead_frames,
        "speed": speed,
        "too_close_A_gt_range_fused_speed": metrics_a,
        "too_close_B_pred_range_fused_speed": {**metrics_b, "coverage": coverage_b},
        "_series": {
            "t_s": t,
            "vf": vf,
            "fused": fused,
            "zoh": zoh,
        },
    }


def plot_speed(series: dict, seq_id: str, out_path: Path) -> None:
    t = series["t_s"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, [v * 3.6 for v in series["vf"]], label="GT vf", color="#4C78A8", lw=1.5)
    fused_kmh = [None if v is None else v * 3.6 for v in series["fused"]]
    zoh_kmh = [None if v is None else v * 3.6 for v in series["zoh"]]
    ax.plot(t, fused_kmh, label="fused", color="#F58518", lw=1.2)
    ax.plot(t, zoh_kmh, label="ZOH GPS", color="#54A24B", lw=1.0, ls="--")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("speed (km/h)")
    ax.set_title(f"KITTI speed fusion seq {seq_id}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_summary_md(result: dict, path: Path) -> None:
    lines = [
        "# KITTI safe-gap speed fusion eval",
        "",
        f"Note: {result.get('note', NOTE)}",
        f"Git commit: `{result.get('git_commit')}`",
        f"Protocol sha256: `{result.get('protocol_sha256')}`",
        f"Range reference: {result.get('range_reference')}",
        "",
        "## Pooled speed error (km/h abs)",
        "",
    ]
    pooled = result.get("pooled") or {}
    sp = pooled.get("speed") or {}
    for name in ("fused", "zoh"):
        block = sp.get(name) or {}
        ov = block.get("overall") or {}
        lines.append(
            f"- **{name}** overall: n={ov.get('n')} p50={ov.get('p50')} "
            f"p95={ov.get('p95')} max={ov.get('max')}"
        )
        by = block.get("by_phase") or {}
        for ph, row in by.items():
            lines.append(
                f"  - {ph}: n={row.get('n')} p50={row.get('p50')} "
                f"p95={row.get('p95')} max={row.get('max')}"
            )
    lines.extend(["", "## TOO_CLOSE (pooled)", ""])
    a = pooled.get("too_close_A_gt_range_fused_speed") or {}
    b = pooled.get("too_close_B_pred_range_fused_speed") or {}
    lines.append(
        f"- A (GT range + fused speed): F1={a.get('f1')} "
        f"P={a.get('precision')} R={a.get('recall')}"
    )
    lines.append(
        f"- B (pred range + fused speed): F1={b.get('f1')} "
        f"P={b.get('precision')} R={b.get('recall')} coverage={b.get('coverage')}"
    )
    lines.extend(["", "## Per sequence", ""])
    for seq in result.get("per_sequence") or []:
        sid = seq.get("sequence_id")
        fa = (seq.get("speed") or {}).get("fused", {}).get("overall") or {}
        za = (seq.get("speed") or {}).get("zoh", {}).get("overall") or {}
        lines.append(
            f"- `{sid}`: fused p95={fa.get('p95')} vs ZOH p95={za.get('p95')}; "
            f"A F1={(seq.get('too_close_A_gt_range_fused_speed') or {}).get('f1')}; "
            f"B F1={(seq.get('too_close_B_pred_range_fused_speed') or {}).get('f1')}"
        )
    lines.append("")
    path.write_text(chr(10).join(lines), encoding="utf-8")


def evaluate_runs(
    kitti_root: Path,
    run_dirs: list[Path],
    protocol: dict,
    rule: dict,
    q_acc: float,
    q_bias: float,
    lead_hold_s: float = 0.0,
) -> dict:
    label_dir = kitti_root / "training" / "label_02"
    oxts_dir = kitti_root / "training" / "oxts"
    if not label_dir.is_dir():
        raise SystemExit(f"KITTI labels not found: {label_dir}")
    if not oxts_dir.is_dir():
        raise SystemExit(f"KITTI OXTS not found: {oxts_dir}")

    allowed = {str(s) for s in protocol.get("sequences") or []}
    lead_mode = str(protocol.get("lead_mode", "hybrid"))
    range_offset_m = float(protocol.get("range_offset_m", 0.0))
    margin_frac = float(protocol.get("margin_frac", 0.0))
    corridor_max_m = float(protocol.get("corridor_max_m", 40.0))

    per_sequence: list[dict] = []
    plot_series: dict[str, dict] = {}

    fused_overall: list[float] = []
    zoh_overall: list[float] = []
    fused_phase: dict[str, list[float]] = {"accel": [], "cruise": [], "stop": []}
    zoh_phase: dict[str, list[float]] = {"accel": [], "cruise": [], "stop": []}
    tp_a = fp_a = fn_a = 0
    tp_b = fp_b = fn_b = 0
    known_b = 0
    lead_frames = 0

    for run_dir in run_dirs:
        tf_path = kre.find_run_file(run_dir, kre.TRACK_FRAMES)
        tr_path = kre.find_run_file(run_dir, kre.TRACK_RANGE)
        try:
            cf_path = kre.find_run_file(run_dir, kre.CORRIDOR)
            corridor_rows = kre.read_jsonl(cf_path)
        except SystemExit:
            if lead_mode in ("corridor", "hybrid"):
                raise
            corridor_rows = []
        try:
            lf_path = kre.find_run_file(run_dir, kre.LANE_FRAMES)
            lane_rows = kre.read_jsonl(lf_path)
        except SystemExit:
            if lead_mode == "hybrid_img":
                raise
            lane_rows = []

        track_frames = kre.read_jsonl(tf_path)
        track_risk = kre.read_jsonl(tr_path)
        seq_id = kre.resolve_sequence_id(track_frames)
        try:
            seq_id = f"{int(seq_id):04d}"
        except ValueError:
            pass
        if allowed and seq_id not in allowed:
            continue

        label_path = label_dir / f"{seq_id}.txt"
        oxts_path = oxts_dir / f"{seq_id}.txt"
        if not label_path.is_file() or not oxts_path.is_file():
            raise SystemExit(f"missing label/oxts for sequence {seq_id}")

        labels = kre.load_kitti_labels(label_path)
        vf, af = load_oxts(oxts_path)
        seq = evaluate_sequence(
            seq_id,
            vf,
            af,
            labels,
            track_frames,
            track_risk,
            corridor_rows,
            protocol=protocol,
            rule=rule,
            q_acc=q_acc,
            q_bias=q_bias,
            lead_mode=lead_mode,
            range_offset_m=range_offset_m,
            lane_frames=lane_rows,
            margin_frac=margin_frac,
            corridor_max_m=corridor_max_m,
            lead_hold_s=lead_hold_s,
        )
        series = seq.pop("_series")
        plot_series[seq_id] = series

        for i, (vfi, afi) in enumerate(zip(vf, af)):
            fe = series["fused"][i]
            ze = series["zoh"][i]
            ph = phase_bucket(vfi, afi)
            if fe is not None:
                err = abs(float(fe) - float(vfi)) * 3.6
                fused_overall.append(err)
                fused_phase[ph].append(err)
            if ze is not None:
                err = abs(float(ze) - float(vfi)) * 3.6
                zoh_overall.append(err)
                zoh_phase[ph].append(err)

        a = seq["too_close_A_gt_range_fused_speed"]
        b = seq["too_close_B_pred_range_fused_speed"]
        tp_a += a["tp"]
        fp_a += a["fp"]
        fn_a += a["fn"]
        tp_b += b["tp"]
        fp_b += b["fp"]
        fn_b += b["fn"]
        lead_frames += int(seq["n_lead_frames"])
        if b.get("coverage") is not None and seq["n_lead_frames"]:
            known_b += int(round(float(b["coverage"]) * seq["n_lead_frames"]))

        per_sequence.append(seq)

    pooled_a = prf(tp_a, fp_a, fn_a)
    pooled_b = prf(tp_b, fp_b, fn_b)
    coverage_b = round(known_b / lead_frames, 6) if lead_frames else None

    return {
        "note": NOTE,
        "report_only": bool(protocol.get("report_only", True)),
        "lead_mode": lead_mode,
        "range_offset_m": range_offset_m,
        "range_reference": (
            "bumper frame: gt_longitudinal_m (KITTI camera-z min bottom corner) "
            f"- range_offset_m ({range_offset_m}); pred fused.range_longitudinal_m "
            "assumed already bumper-referenced"
        ),
        "fusion": {"q_acc": q_acc, "q_bias": q_bias},
        "per_sequence": per_sequence,
        "pooled": {
            "speed": {
                "fused": {
                    "overall": err_summary(fused_overall),
                    "by_phase": {k: err_summary(v) for k, v in fused_phase.items()},
                },
                "zoh": {
                    "overall": err_summary(zoh_overall),
                    "by_phase": {k: err_summary(v) for k, v in zoh_phase.items()},
                },
            },
            "too_close_A_gt_range_fused_speed": pooled_a,
            "too_close_B_pred_range_fused_speed": {**pooled_b, "coverage": coverage_b},
            "n_lead_frames": lead_frames,
        },
        "_plot_series": plot_series,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kitti-root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--fusion-params", type=Path, required=True)
    ap.add_argument("--rule", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--margin-frac", type=float, default=None,
                    help="override protocol margin_frac for hybrid_img")
    ap.add_argument("--corridor-max-m", type=float, default=None,
                    help="override protocol corridor_max_m for hybrid_img")
    ap.add_argument("--lead-hold-s", type=float, default=0.0,
                    help="sticky lead hold seconds (0=off)")
    args = ap.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "kitti_safe_gap_eval.json"
    md_path = out / "summary.md"
    if json_path.exists() or md_path.exists():
        raise SystemExit(f"refusing to overwrite outputs under {out}")

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.margin_frac is not None:
        protocol["margin_frac"] = args.margin_frac
    if args.corridor_max_m is not None:
        protocol["corridor_max_m"] = args.corridor_max_m
    params = json.loads(args.fusion_params.read_text(encoding="utf-8"))
    best = params.get("best", params)
    q_acc = float(best["q_acc"])
    q_bias = float(best["q_bias"])
    rule = load_rule(args.rule)

    result = evaluate_runs(
        args.kitti_root,
        list(args.runs),
        protocol,
        rule,
        q_acc,
        q_bias,
        lead_hold_s=args.lead_hold_s,
    )
    plot_series = result.pop("_plot_series")
    for seq_id, series in plot_series.items():
        png = out / f"speed_{seq_id}.png"
        if png.exists():
            raise SystemExit(f"refusing to overwrite {png}")
        plot_speed(series, seq_id, png)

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
                "sequences": len(result["per_sequence"]),
                "note": NOTE,
            },
            indent=1,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
