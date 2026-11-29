"""Freeze a block-disjoint, unlabelled Vietnam drive evaluation frame set.

This selects frames for *human* annotation; it does not create ground truth or
measure model accuracy. Entire >=60 s source blocks/clips are assigned eval,
and adjacent blocks/clips are embargoed from the future fine-tuning pool.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BLOCK_MS = 60_000
OUT_COLUMNS = ["split", "block_id", "lighting", "road_speed_proxy", "priority", "source", "session",
               "frame_file", "video_ms", "reason", "speed_kmh", "lat", "lon", "left_type", "right_type", "crossing", "notes"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_id(row: dict[str, str]) -> str:
    if row["source"] == "A73":
        return f"A73:{row['session']}:{int(row['video_ms']) // BLOCK_MS}"
    if row["source"] == "dashcam":
        return f"dashcam:{row['session']}"
    raise ValueError(f"Unknown source {row['source']!r}")


def speed_band(kmh: float) -> str:
    # Speed is a sampling proxy, NOT an OSM road class or traffic density label.
    return "low_<30" if kmh < 30 else "medium_30_60" if kmh < 60 else "high_>=60"


def group_rows(rows: list[dict[str, str]], segments: list[dict[str, str]]) -> dict[str, dict]:
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for segment in segments:
        spans[segment["session"]].append((float(segment["t_start_s"]) * 1000, float(segment["t_end_s"]) * 1000))
    groups: dict[str, dict] = {}
    for row in rows:
        key = group_id(row)
        g = groups.setdefault(key, {"key": key, "source": row["source"], "session": row["session"],
                                    "rows": [], "speeds": [], "priority_frames": 0, "night_frames": 0,
                                    "dusk_frames": 0})
        g["rows"].append(row)
        ms = int(row["video_ms"])
        if row["source"] == "A73":
            if row.get("speed_kmh") not in (None, ""):
                g["speeds"].append(float(row["speed_kmh"]))
            g["priority_frames"] += any(start <= ms <= end for start, end in spans[row["session"]])
        elif row["reason"] in {"night", "dusk"}:
            g[f"{row['reason']}_frames"] += 1
    for g in groups.values():
        g["n"] = len(g["rows"])
        g["lighting"] = "day" if g["source"] == "A73" else ("night" if g["night_frames"] >= g["dusk_frames"] else "dusk")
        g["road_speed_proxy"] = speed_band(statistics.median(g["speeds"])) if g["speeds"] else "unknown"
    return groups


def dash_index(key: str) -> int:
    try:
        return int(key.rsplit("_", 1)[1])
    except ValueError:
        return -10000


def conflicts(candidate: str, selected: set[str]) -> bool:
    if candidate.startswith("A73:"):
        _, session, block = candidate.split(":")
        return any(f"A73:{session}:{int(block) + delta}" in selected for delta in (-1, 0, 1))
    index = dash_index(candidate)
    return any(other.startswith("dashcam:") and abs(dash_index(other) - index) <= 1 for other in selected)


def assign_roles(groups: dict[str, dict], selected: set[str], excluded: set[str] | None = None) -> dict[str, str]:
    excluded = excluded or set()
    if selected & excluded:
        raise ValueError("A group cannot be eval and quarantined")
    roles = {key: "pool" for key in groups}
    for key in selected:
        if key not in groups:
            raise ValueError(f"Unknown eval group: {key}")
        roles[key] = "eval"
    for key in selected:
        if key.startswith("A73:"):
            _, session, block = key.split(":")
            neighbors = [f"A73:{session}:{int(block) + delta}" for delta in (-1, 1)]
        else:
            stem = key.split(":", 1)[1]
            prefix, number = stem.rsplit("_", 1)
            neighbors = [f"dashcam:{prefix}_{int(number) + delta:0{len(number)}d}" for delta in (-1, 1)]
        for neighbor in neighbors:
            if neighbor in roles and roles[neighbor] == "pool":
                roles[neighbor] = "embargo"
    for key in excluded:
        if key in roles:
            roles[key] = "quarantine"
    return roles


def choose_groups(groups: dict[str, dict], seed: int, target: int, night_min: int = 150,
                  dusk_target: int = 30, excluded: set[str] | None = None) -> set[str]:
    rng = random.Random(seed)
    selected: set[str] = set()
    excluded = excluded or set()
    dash = [g for g in groups.values() if g["source"] == "dashcam" and g["key"] not in excluded]
    rng.shuffle(dash)
    # Prefer whole clips with enough useful frames, while dispersing adjacent files.
    dash.sort(key=lambda g: g["night_frames"], reverse=True)
    for g in dash:
        if sum(groups[k]["night_frames"] for k in selected) >= night_min:
            break
        if g["night_frames"] >= 5 and not conflicts(g["key"], selected):
            selected.add(g["key"])
    if sum(groups[k]["night_frames"] for k in selected) < night_min:
        raise ValueError("Not enough disjoint night dashcam clips for minimum eval target")
    rng.shuffle(dash)
    dash.sort(key=lambda g: g["dusk_frames"], reverse=True)
    for g in dash:
        if sum(groups[k]["dusk_frames"] for k in selected) >= dusk_target:
            break
        if g["dusk_frames"] >= 2 and not conflicts(g["key"], selected):
            selected.add(g["key"])
    day_target = max(0, target - sum(groups[k]["n"] for k in selected))
    day = [g for g in groups.values() if g["source"] == "A73" and g["n"] >= 10 and g["key"] not in excluded]
    rng.shuffle(day)
    # First guarantee review of turns/visual-priority candidates across speed bands.
    for band in ("low_<30", "medium_30_60", "high_>=60"):
        for g in sorted((x for x in day if x["road_speed_proxy"] == band and x["priority_frames"]),
                        key=lambda x: x["priority_frames"], reverse=True):
            if not conflicts(g["key"], selected):
                selected.add(g["key"])
                break
    quotas = {"low_<30": 0.25, "medium_30_60": 0.40, "high_>=60": 0.35}
    for band, share in quotas.items():
        candidates = [g for g in day if g["road_speed_proxy"] == band]
        rng.shuffle(candidates)
        while sum(groups[k]["n"] for k in selected if k.startswith("A73:") and groups[k]["road_speed_proxy"] == band) < day_target * share:
            next_group = next((g for g in candidates if g["key"] not in selected and not conflicts(g["key"], selected)), None)
            if next_group is None:
                break
            selected.add(next_group["key"])
    # Fill modest shortfall without preferring one long recording session.
    candidates = sorted(day, key=lambda g: (sum(k.startswith(f"A73:{g['session']}:") for k in selected), -g["n"]))
    for g in candidates:
        if sum(groups[k]["n"] for k in selected) >= target - 10:
            break
        if not conflicts(g["key"], selected):
            selected.add(g["key"])
    # Whole-block granularity can overshoot; remove one low-value day block when it improves target fit.
    while True:
        current = sum(groups[k]["n"] for k in selected)
        removable = [k for k in selected if k.startswith("A73:") and
                     abs(current - groups[k]["n"] - target) < abs(current - target)]
        if not removable:
            break
        best = min(removable, key=lambda k: (abs(current - groups[k]["n"] - target),
                                             groups[k]["priority_frames"] > 0, groups[k]["n"]))
        selected.remove(best)
    return selected


def run(queue_path: Path, priority_path: Path, out: Path, seed: int, target: int) -> dict:
    rows = read_csv(queue_path)
    groups = group_rows(rows, read_csv(priority_path))
    exclusions_path = Path(__file__).resolve().parents[2] / "docs/lane/a73_phase2_exclusions.csv"
    exclusions = read_csv(exclusions_path) if exclusions_path.exists() else []
    for exclusion in exclusions:
        if not (queue_path.parent / exclusion["evidence_frame"]).is_file():
            raise FileNotFoundError(f"Missing visual exclusion evidence: {exclusion['evidence_frame']}")
    excluded = {f"dashcam:{r['session']}" for r in exclusions}
    selected = choose_groups(groups, seed, target, excluded=excluded)
    roles = assign_roles(groups, selected, excluded)
    out.mkdir(parents=True, exist_ok=True)
    result = []
    for row in rows:
        key = group_id(row)
        g = groups[key]
        result.append({**row, "split": roles[key], "block_id": key, "lighting": row["reason"] if row["source"] == "dashcam" else "day",
                       "road_speed_proxy": g["road_speed_proxy"],
                       "priority": int(g["priority_frames"] > 0) if row["source"] == "A73" else 0})
    dest = out / "eval_split.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, OUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result)
    eval_rows = [r for r in result if r["split"] == "eval"]
    hash_lines = []
    for row in sorted(eval_rows, key=lambda r: r["frame_file"]):
        image = queue_path.parent / row["frame_file"]
        if not image.is_file():
            raise FileNotFoundError(image)
        hash_lines.append(f"{row['frame_file']} {sha256(image)}\n")
    digest = hashlib.sha256("".join(hash_lines).encode()).hexdigest()
    counts = Counter(r["split"] for r in result)
    light = Counter(r["lighting"] for r in eval_rows)
    bands = Counter(r["road_speed_proxy"] for r in eval_rows if r["source"] == "A73")
    manifest = {"schema": "a73-eval-split-v1", "seed": seed, "target_approx": target, "block_min_s": 60,
                "method": "whole A73 60-s blocks and whole dashcam clips; adjacent groups embargoed; speed is road proxy, not OSM road class",
                "source_queue": str(queue_path), "source_queue_sha256": sha256(queue_path),
                "priority_sha256": sha256(priority_path), "eval_split_sha256": sha256(dest), "eval_images_sha256": digest,
                "roles": dict(counts), "eval_lighting": dict(light), "eval_a73_speed_proxy": dict(bands),
                "eval_priority_frames": sum(r["priority"] for r in eval_rows),
                "selected_groups": sorted(selected), "embargo_groups": sorted(k for k, v in roles.items() if v == "embargo"),
                "quarantine_groups": sorted(excluded), "exclusions_sha256": sha256(exclusions_path) if exclusions else None,
                "limitations": ["Unlabelled selection; no model accuracy", "Dashcam date/location and cross-camera overlap not confirmed",
                                "Speed bands are not verified road classes or vehicle density", "Only selected-block contact sheets, not every frame, received visual review"]}
    (out / "eval_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue", required=True, type=Path)
    ap.add_argument("--priority", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261004)
    ap.add_argument("--target", type=int, default=600)
    args = ap.parse_args()
    report = run(args.queue, args.priority, args.out, args.seed, args.target)
    print(json.dumps({k: report[k] for k in ("seed", "target_approx", "roles", "eval_lighting", "eval_a73_speed_proxy", "eval_priority_frames")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
