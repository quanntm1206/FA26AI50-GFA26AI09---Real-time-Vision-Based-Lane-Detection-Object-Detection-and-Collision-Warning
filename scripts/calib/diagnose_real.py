#!/usr/bin/env python3
"""Diagnose self-calib gates on real A73 lane JSONL (no images/videos)."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adas_baselines.calib import self_calib as sc  # noqa: E402
from adas_baselines.calib.self_calib import (  # noqa: E402
    _centre_heading,
    _fit_pitch_one_frame,
    _is_straight_lane,
    _project_side,
    _side_points,
    _vp_pitch_yaw_one_frame,
    _width_at,
    _width_ratio_for_pitch,
    fit_height,
    fit_pitch_yaw,
    fit_roll,
    profile_from_dict,
)
from run_self_calib import (  # noqa: E402
    _find_run_jsonl,
    _load_imu_with_speed,
    _load_profile,
    _read_jsonl,
)


def _pct(vals, q):
    if not vals:
        return float('nan')
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


def diagnose_session(session, *, sessions_root, runs_root, profiles_in, grid_sample=800):
    profile0 = _load_profile(profiles_in, session)
    base = profile_from_dict(profile0)
    lane_path = _find_run_jsonl(runs_root, session, 'lane_frames')
    if lane_path is None:
        raise FileNotFoundError(f'{session}: lane_frames not found under {runs_root}')
    lane_rows = _read_jsonl(lane_path)
    session_dir = sessions_root / session
    imu_rows = _load_imu_with_speed(session_dir) if session_dir.is_dir() else []

    both = {0.3: 0, 0.4: 0, 0.5: 0}
    for row in lane_rows:
        for c in both:
            left = _side_points(row, 'ego_left', c)
            right = _side_points(row, 'ego_right', c)
            if left is not None and right is not None:
                both[c] += 1

    candidates = []
    for row in lane_rows:
        left = _side_points(row, 'ego_left', 0.5)
        right = _side_points(row, 'ego_right', 0.5)
        if left is None or right is None:
            continue
        candidates.append(row)
    step = max(1, len(candidates) // max(grid_sample, 1))
    sample = candidates[::step][:grid_sample]

    ratio_ok = best_err_ok = straight_ok = heading_ok = 0
    grid_pitches, best_errs = [], []
    for row in sample:
        left = _side_points(row, 'ego_left', 0.5)
        right = _side_points(row, 'ego_right', 0.5)
        solvable = False
        best_e = float('inf')
        best_p = None
        for pitch in np.linspace(-5.0, 20.0, 51):
            ratio = _width_ratio_for_pitch(left, right, base, float(pitch))
            if ratio is None:
                continue
            solvable = True
            err = abs(ratio - 1.0)
            if err < best_e:
                best_e = err
                best_p = float(pitch)
        if solvable:
            ratio_ok += 1
        if best_p is None:
            continue
        best_errs.append(best_e)
        pitch_refined = _fit_pitch_one_frame(left, right, base)
        if pitch_refined is None:
            continue
        best_err_ok += 1
        trial = replace(base, camera_pitch_deg=pitch_refined, camera_yaw_deg=0.0)
        g_left = _project_side(left, trial)
        g_right = _project_side(right, trial)
        if not _is_straight_lane(g_left, g_right):
            continue
        straight_ok += 1
        heading = _centre_heading(g_left, g_right)
        if heading is None or abs(heading) > sc.DEFAULT_MAX_HEADING:
            continue
        heading_ok += 1
        grid_pitches.append(pitch_refined)

    vp_pitches, vp_yaws = [], []
    vp_ok = 0
    for row in candidates:
        left = _side_points(row, 'ego_left', 0.5)
        right = _side_points(row, 'ego_right', 0.5)
        got = _vp_pitch_yaw_one_frame(left, right, base)
        if got is None:
            continue
        vp_ok += 1
        vp_pitches.append(got[0])
        vp_yaws.append(got[1])

    pitch_med = yaw_med = height = float('nan')
    width10, width20 = [], []
    py_report, h_report = {}, {}
    err = None
    try:
        pitch_med, yaw_med, py_report = fit_pitch_yaw(lane_rows, profile0)
        mid = dict(profile0)
        mid['camera_pitch_deg'] = pitch_med
        mid['camera_yaw_deg'] = yaw_med
        if imu_rows:
            roll, _ = fit_roll(imu_rows)
            mid['camera_roll_deg'] = roll
        height, h_report = fit_height(lane_rows, mid)
        fitted = replace(profile_from_dict(mid), camera_height_m=height)
        for row in candidates:
            left = _side_points(row, 'ego_left', 0.5)
            right = _side_points(row, 'ego_right', 0.5)
            if left is None or right is None:
                continue
            g_left = _project_side(left, fitted)
            g_right = _project_side(right, fitted)
            w10 = _width_at(g_left, g_right, 10.0)
            w20 = _width_at(g_left, g_right, 20.0)
            if w10 is not None and w10 > 0.5:
                width10.append(w10)
            if w20 is not None and w20 > 0.5:
                width20.append(w20)
    except Exception as exc:  # noqa: BLE001
        err = f'{type(exc).__name__}: {exc}'

    return {
        'session': session,
        'lane_path': str(lane_path),
        'rows': len(lane_rows),
        'both_ego_conf': both,
        'legacy_gates_sample_n': len(sample),
        'legacy_gates': {
            'ratio_solvable': ratio_ok,
            'best_err_le_0_15': best_err_ok,
            'straightness': straight_ok,
            'heading_le_0_05': heading_ok,
            'best_err_p50': _pct(best_errs, 50),
            'best_err_p90': _pct(best_errs, 90),
            'grid_pitch_p10': _pct(grid_pitches, 10),
            'grid_pitch_p50': _pct(grid_pitches, 50),
            'grid_pitch_p90': _pct(grid_pitches, 90),
        },
        'vp': {
            'frames_ok': vp_ok,
            'pitch_p10': _pct(vp_pitches, 10),
            'pitch_p50': _pct(vp_pitches, 50),
            'pitch_p90': _pct(vp_pitches, 90),
            'yaw_p10': _pct(vp_yaws, 10),
            'yaw_p50': _pct(vp_yaws, 50),
            'yaw_p90': _pct(vp_yaws, 90),
        },
        'fit': {
            'error': err,
            'pitch_deg': pitch_med,
            'yaw_deg': yaw_med,
            'height_m': height,
            'pitch_yaw_report': {k: py_report.get(k) for k in (
                'frames_used_pitch', 'frames_used_yaw', 'frames_vp_candidates',
                'pitch_fit_iqr_deg', 'yaw_fit_iqr_deg') if py_report},
            'height_report': {k: h_report.get(k) for k in (
                'frames_used', 'median_width_m', 'width_iqr_m') if h_report},
            'width_10m_p50': _pct(width10, 50),
            'width_20m_p50': _pct(width20, 50),
            'width_10m_n': len(width10),
            'width_20m_n': len(width20),
        },
    }


def _print_session(doc):
    print(f"=== {doc['session']} ===")
    print(f"rows={doc['rows']} lane={doc['lane_path']}")
    print(f"both_ego conf>=0.3/0.4/0.5: {doc['both_ego_conf']}")
    g = doc['legacy_gates']
    print(
        f"legacy gates (sample n={doc['legacy_gates_sample_n']}): "
        f"ratio_solvable={g['ratio_solvable']} best_err={g['best_err_le_0_15']} "
        f"straight={g['straightness']} heading={g['heading_le_0_05']} "
        f"best_err p50/p90={g['best_err_p50']:.3f}/{g['best_err_p90']:.3f} "
        f"grid_pitch p10/p50/p90={g['grid_pitch_p10']:.3f}/{g['grid_pitch_p50']:.3f}/{g['grid_pitch_p90']:.3f}"
    )
    v = doc['vp']
    print(
        f"VP frames_ok={v['frames_ok']} "
        f"pitch p10/p50/p90={v['pitch_p10']:.3f}/{v['pitch_p50']:.3f}/{v['pitch_p90']:.3f} "
        f"yaw p10/p50/p90={v['yaw_p10']:.3f}/{v['yaw_p50']:.3f}/{v['yaw_p90']:.3f}"
    )
    f = doc['fit']
    if f['error']:
        print(f"fit ERROR: {f['error']}")
    else:
        print(
            f"fit pitch={f['pitch_deg']:.3f} yaw={f['yaw_deg']:.3f} h={f['height_m']:.3f} "
            f"w10_p50={f['width_10m_p50']:.3f} (n={f['width_10m_n']}) "
            f"w20_p50={f['width_20m_p50']:.3f} (n={f['width_20m_n']}) "
            f"report={f['pitch_yaw_report']} height={f['height_report']}"
        )
    print()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sessions-root', type=Path, required=True)
    ap.add_argument('--runs-root', type=Path, required=True)
    ap.add_argument('--profiles-in', type=Path, required=True)
    ap.add_argument('--sessions', type=str, default='20261004_082052,20261004_105903')
    ap.add_argument('--grid-sample', type=int, default=800)
    ap.add_argument('--json-out', type=Path, default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    sessions = [s.strip() for s in str(args.sessions).split(',') if s.strip()]
    docs = []
    for sid in sessions:
        doc = diagnose_session(
            sid,
            sessions_root=Path(args.sessions_root),
            runs_root=Path(args.runs_root),
            profiles_in=Path(args.profiles_in),
            grid_sample=int(args.grid_sample),
        )
        docs.append(doc)
        _print_session(doc)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(docs, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
