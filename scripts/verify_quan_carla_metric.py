"""Replay frozen CARLA records and recompute evaluator metrics without inference."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.evaluate_quan_carla_metric import metrics, sha256
from scripts.finalize_quan_carla_metric import paired_gap


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close(first: object, second: object, path: str = "root") -> None:
    if isinstance(first, dict) and isinstance(second, dict):
        if first.keys() != second.keys():
            raise AssertionError(f"{path}: keys differ")
        for key in first:
            close(first[key], second[key], path + "." + key)
    elif isinstance(first, (float, int)) and not isinstance(first, bool) and isinstance(second, (float, int)) and not isinstance(second, bool):
        if abs(first - second) > 1e-9:
            raise AssertionError(f"{path}: {first} != {second}")
    elif first != second:
        raise AssertionError(f"{path}: {first!r} != {second!r}")


def verify(run_root: Path) -> dict:
    manifest = load(run_root / "manifest.json")
    scenario_path = run_root / "manifests/scenarios.json"
    if sha256(scenario_path) != manifest["scenario_manifest_sha256"]:
        raise AssertionError("scenario manifest changed")
    expected = load(scenario_path)["sample_count_expected"]
    ground_paths = sorted((run_root / "ground_truth/records").glob("*.json"))
    if len(ground_paths) != expected:
        raise AssertionError("ground-truth coverage differs from protocol")
    images = {}
    for path in ground_paths:
        record = load(path)
        image = run_root / "ground_truth/images" / (record["sample_id"] + ".png")
        if sha256(image) != record["image_sha256"]:
            raise AssertionError(f"image hash changed: {record['sample_id']}")
        images[record["sample_id"]] = record["image_sha256"]
    if len(images) != expected:
        raise AssertionError("duplicate ground-truth sample ID")
    modes = {}
    for mode in ("oracle", "clrnet", "laneatt"):
        files = sorted((run_root / "predictions" / mode).glob("*.json"))
        if len(files) != expected:
            raise AssertionError(f"{mode}: prediction count differs")
        rows = [load(path) for path in files]
        indexed = {row["sample_id"]: row for row in rows}
        if set(indexed) != set(images):
            raise AssertionError(f"{mode}: frame identity differs")
        if any(row["image_sha256"] != images[row["sample_id"]] for row in rows):
            raise AssertionError(f"{mode}: frame hash differs")
        groups = defaultdict(list)
        for row in rows:
            groups["overall"].append(row)
            groups["scenario:" + row["scenario"]].append(row)
            groups["side:" + row["side"]].append(row)
            groups["offset_magnitude_cm:" + str(abs(row["target_offset_cm"]))].append(row)
        report = load(run_root / "metrics" / f"{mode}_coverage_v2.json")
        for key, group in groups.items():
            close(metrics(group), report["metrics"][key], f"{mode}.{key}")
        modes[mode] = indexed
    summary = load(run_root / "summary.json")
    for mode in ("clrnet", "laneatt"):
        close(paired_gap(modes["oracle"], modes[mode]),
              summary["oracle_predicted_paired_gap"][mode], f"paired_gap.{mode}")
    return {"status": "PASS", "recorded_replay_deterministic": True,
            "expected_per_mode": expected, "image_hashes_verified": len(images),
            "metric_reports_recomputed": ["oracle", "clrnet", "laneatt"],
            "manifest_sha256": sha256(run_root / "manifest.json"),
            "summary_sha256": sha256(run_root / "summary.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run_root)
    path = args.run_root / "metrics/verification.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
