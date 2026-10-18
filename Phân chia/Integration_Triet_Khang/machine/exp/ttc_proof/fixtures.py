"""Synthetic constant-velocity approach + stable follow fixtures for unit/offline dry-run."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _bbox_from_range(range_m: float, *, fy: float = 720.0, H: float = 1.52, img_h: int = 720) -> list[float]:
    # pinhole: h_px = fy * H / Z
    h = max(4.0, fy * H / max(range_m, 1.0))
    cy = img_h * 0.55
    y1 = cy - h / 2
    y2 = cy + h / 2
    w = h * 1.6
    x1 = 640 - w / 2
    x2 = 640 + w / 2
    return [x1, y1, x2, y2]


def make_approach_episode(
    ep: str,
    *,
    ego_mps: float = 20.0,
    lead_mps: float = 0.0,
    gap0: float = 60.0,
    n: int = 80,
    hz: float = 10.0,
    scenario: str = "CCRs",
) -> dict[str, Any]:
    """Closing approach; GT TTC decreases; bbox expands -> E4 should warn."""
    gt, tracks, risk, corr = [], [], [], []
    for i in range(n):
        t = i / hz
        gap = gap0 - (ego_mps - lead_mps) * t
        if gap < 0.1:
            gap = 0.1
        fid = f"{ep}_{i:06d}"
        ts = int(t * 1e9)
        gt.append(
            {
                "episode": ep,
                "frame_id": fid,
                "t_s": t,
                "scenario": scenario,
                "ego_kmh_target": ego_mps * 3.6,
                "gt_speed_mps": ego_mps,
                "lead_speed_mps": lead_mps,
                "gt_gap_m": gap,
            }
        )
        bb = _bbox_from_range(gap)
        tracks.append(
            {
                "frame_id": fid,
                "timestamp_ns": ts,
                "detections": [{"track_id": "1", "bbox_xyxy_px": bb, "broad_class": "car"}],
            }
        )
        closing = ego_mps - lead_mps
        ttc = gap / closing if closing > 0.3 else None
        risk.append(
            {
                "schema": "track-range-risk-v1",
                "frame_id": fid,
                "timestamp_ns": ts,
                "track_id": "1",
                "broad_class": "car",
                "cues": {"size": {"value_m": gap, "sigma_m": max(0.5, 0.1 * gap)}},
                "fused": {"range_longitudinal_m": gap, "range_sigma_m": max(0.5, 0.1 * gap)},
                "ttc": {"ttc_seconds": ttc},
                "lane_relation": {"relation": "SAME_LANE"},
                "risk": {"level": "safe", "in_ego_path": True},
            }
        )
        corr.append(
            {
                "frame_id": fid,
                "timestamp_ns": ts,
                "assignments": [
                    {
                        "track_id": "1",
                        "bin": "ego",
                        "overlap_ego": 0.9,
                        "lateral_offset_from_center_m": 0.1,
                    }
                ],
            }
        )
    return {"gt": gt, "tracks": tracks, "risk": risk, "corridor": corr}


def make_follow_episode(
    ep: str,
    *,
    ego_mps: float = 20.0,
    gap: float = 12.0,
    n: int = 100,
    hz: float = 10.0,
) -> dict[str, Any]:
    """Stable follow at short range: A2 (headway) should warn; A4 should not (no expansion)."""
    gt, tracks, risk, corr = [], [], [], []
    bb = _bbox_from_range(gap)
    for i in range(n):
        t = i / hz
        fid = f"{ep}_{i:06d}"
        ts = int(t * 1e9)
        gt.append(
            {
                "episode": ep,
                "frame_id": fid,
                "t_s": t,
                "scenario": "FOLLOW",
                "ego_kmh_target": ego_mps * 3.6,
                "gt_speed_mps": ego_mps,
                "lead_speed_mps": ego_mps,
                "gt_gap_m": gap,
            }
        )
        tracks.append(
            {
                "frame_id": fid,
                "timestamp_ns": ts,
                "detections": [{"track_id": "1", "bbox_xyxy_px": bb, "broad_class": "car"}],
            }
        )
        risk.append(
            {
                "schema": "track-range-risk-v1",
                "frame_id": fid,
                "timestamp_ns": ts,
                "track_id": "1",
                "broad_class": "car",
                "cues": {"size": {"value_m": gap, "sigma_m": 1.0}},
                "fused": {"range_longitudinal_m": gap, "range_sigma_m": 1.0},
                "ttc": {"ttc_seconds": None},
                "lane_relation": {"relation": "SAME_LANE"},
                "risk": {"level": "safe", "in_ego_path": True},
            }
        )
        corr.append(
            {
                "frame_id": fid,
                "timestamp_ns": ts,
                "assignments": [
                    {
                        "track_id": "1",
                        "bin": "ego",
                        "overlap_ego": 0.9,
                        "lateral_offset_from_center_m": 0.0,
                    }
                ],
            }
        )
    return {"gt": gt, "tracks": tracks, "risk": risk, "corridor": corr}


def write_episode_bundle(root: Path, data: dict[str, Any], ep: str) -> Path:
    cap = root / "capture"
    run = root / "runtime" / ep
    cap.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    # append frames
    with (cap / "frames.jsonl").open("a", encoding="utf-8") as f:
        for r in data["gt"]:
            f.write(json.dumps(r) + "\n")
    for name, key in (
        ("track_frames.jsonl", "tracks"),
        ("track_range_risk.jsonl", "risk"),
        ("corridor_frames.jsonl", "corridor"),
    ):
        with (run / name).open("w", encoding="utf-8") as f:
            for r in data[key]:
                f.write(json.dumps(r) + "\n")
    return run


def build_synthetic_dataset(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    if root.exists():
        import shutil

        shutil.rmtree(root)
    root.mkdir(parents=True)
    manifest = {"episodes": {}, "schema": "ttc-proof-synth-v2"}
    # crash-like approaches (dev + test); expanded for power / sensitivity
    gap0s = [120, 130, 140, 110, 150, 100, 160, 125, 105, 135, 145, 115, 155, 95, 165, 128]
    for i, gap0 in enumerate(gap0s):
        ep = f"syn_ccr_{i:02d}"
        split = "dev" if i < 8 else "test"
        data = make_approach_episode(ep, gap0=gap0, ego_mps=16.0, lead_mps=0.0, n=120)
        write_episode_bundle(root, data, ep)
        manifest["episodes"][ep] = {"split": split, "family": "CCR", "kind": "approach"}
    # slow-lead CCR (non-zero lead) — harder TTC
    for i, (gap0, lead) in enumerate([(90, 4.0), (100, 6.0), (110, 8.0), (80, 2.0)]):
        ep = f"syn_ccrm_{i:02d}"
        data = make_approach_episode(
            ep, gap0=gap0, ego_mps=16.0, lead_mps=lead, n=120, scenario="CCRm"
        )
        write_episode_bundle(root, data, ep)
        manifest["episodes"][ep] = {"split": "dev", "family": "CCRm", "kind": "approach"}
    # follow (FA pool) — denser gaps for matched-FA tuning
    for i, gap in enumerate([10.0, 12.0, 15.0, 8.0, 18.0, 9.0, 14.0, 11.0, 20.0, 7.5]):
        ep = f"syn_follow_{i:02d}"
        data = make_follow_episode(ep, gap=gap, ego_mps=20.0)
        write_episode_bundle(root, data, ep)
        manifest["episodes"][ep] = {"split": "fa_dev", "family": "FOLLOW", "kind": "follow"}
    # capture_report stub
    eps = []
    for ep, meta in manifest["episodes"].items():
        if meta["kind"] != "approach":
            continue
        rows = [json.loads(l) for l in (root / "capture" / "frames.jsonl").open(encoding="utf-8") if ep in l]
        min_gap = min(r["gt_gap_m"] for r in rows)
        eps.append(
            {
                "name": ep,
                "collision": min_gap <= 0.5,
                "min_gap_m": min_gap,
                "impact_rel_speed_mps": 20.0 if min_gap <= 0.5 else None,
                "braked": False,
            }
        )
    (root / "capture" / "capture_report.json").write_text(
        json.dumps({"episodes": eps}, indent=2), encoding="utf-8"
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
