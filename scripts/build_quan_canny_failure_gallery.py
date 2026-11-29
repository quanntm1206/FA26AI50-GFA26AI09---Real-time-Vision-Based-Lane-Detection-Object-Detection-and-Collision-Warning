"""Build a report-only Canny gallery from frozen CULane test predictions.

This script does not run inference or score individual images. It stratifies by
the presence of ground-truth and predicted lane records, then samples each
stratum with a fixed hash order. The gallery is intentionally nonrepresentative
of prevalence or official evaluator accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


SCENARIOS = {
    "normal": "test0_normal.txt",
    "crowd": "test1_crowd.txt",
    "highlight": "test2_hlight.txt",
    "shadow": "test3_shadow.txt",
    "no_line": "test4_noline.txt",
    "arrow": "test5_arrow.txt",
    "curve": "test6_curve.txt",
    "crossroad": "test7_cross.txt",
    "night": "test8_night.txt",
}
CATEGORIES = (
    "definite_miss", "definite_false_positive", "correct_empty",
    "both_present_unverified",
)
CAPTIONS = {
    "definite_miss": "GT có vạch nhưng prediction rỗng: bỏ sót chắc chắn theo presence; không phải điểm evaluator mỗi ảnh.",
    "definite_false_positive": "GT không có vạch nhưng prediction có vạch: false positive theo presence; cần xem overlay để giải thích cơ chế.",
    "correct_empty": "Cả GT và prediction đều rỗng: đúng ở mức presence, không suy ra F1 từng ảnh.",
    "both_present_unverified": "GT và prediction đều có vạch: chưa xác nhận khớp hình học; không gọi đây là true positive.",
}
VISUAL_TAXONOMY = (
    "shadow", "night", "curve", "no-line", "crowd", "highlight",
    "false-edge", "broken-line", "unknown",
)
SCENARIO_TAG = {
    "shadow": "shadow", "night": "night", "curve": "curve",
    "no_line": "no-line", "crowd": "crowd", "highlight": "highlight",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_image(value: str) -> PurePosixPath:
    value = value.strip().replace("\\", "/")
    if not value or ":" in value or value.startswith("//"):
        raise ValueError(f"unsafe CULane image path: {value}")
    parts = PurePosixPath(value.lstrip("/")).parts
    if not parts or any(part in (".", "..") for part in parts):
        raise ValueError(f"unsafe CULane image path: {value}")
    if PurePosixPath(*parts).suffix.lower() != ".jpg":
        raise ValueError(f"unsafe CULane image path: {value}")
    return PurePosixPath(*parts)


def presence_category(gt_present: bool, prediction_present: bool) -> str:
    if gt_present and not prediction_present:
        return "definite_miss"
    if not gt_present and prediction_present:
        return "definite_false_positive"
    if not gt_present and not prediction_present:
        return "correct_empty"
    return "both_present_unverified"


def select_scenario_rows(rows: list[dict], scenario: str, seed: int, per_category: int) -> list[dict]:
    if per_category < 1:
        raise ValueError("per_category must be positive")
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_category[row["presence_category"]].append(row)
    selected = []
    for category in CATEGORIES:
        ranked = sorted(
            by_category[category],
            key=lambda row: (
                hashlib.sha256(f"{seed}|{scenario}|{category}|{row['sample_id']}".encode()).hexdigest(),
                row["sample_id"],
            ),
        )
        selected.extend(ranked[:per_category])
    return selected


def verify_frozen_run(run_root: Path) -> dict:
    summary = json.loads((run_root / "final_summary.json").read_text(encoding="utf-8"))
    expected = summary.get("artifact_hashes", {}).get("frozen_config_sha256")
    if not expected or sha256(run_root / "frozen_config.json") != expected:
        raise ValueError("frozen_config_sha256 missing or mismatched")
    checkpoint = summary.get("checkpoint", {})
    if checkpoint.get("frozen") is not True or checkpoint.get("test_used_for_selection") is not False:
        raise ValueError("frozen checkpoint / validation-only selection gate failed")
    if summary.get("dataset", {}).get("split") != "test":
        raise ValueError("frozen run is not CULane test")
    if summary.get("dataset", {}).get("evaluated_samples") != 34680:
        raise ValueError("frozen run does not report 34680 evaluated samples")
    expected_list = summary.get("artifact_hashes", {}).get("test_list_sha256")
    if not expected_list or sha256(run_root / "protocol" / "test_images.txt") != expected_list:
        raise ValueError("test_list_sha256 missing or mismatched")
    raw_path = run_root / "final_test_repaired.json"
    if sha256(raw_path) != summary.get("evaluator", {}).get("raw_output_sha256"):
        raise ValueError("raw evaluator hash mismatch")
    return summary


def read_images(path: Path) -> list[str]:
    return [str(safe_relative_image(line.split()[0])) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _has_lane_records(path: Path) -> bool:
    if not path.is_file():
        raise FileNotFoundError(path)
    return bool(path.read_text(encoding="utf-8").strip())


def _lane_polylines(path: Path) -> list[list[tuple[int, int]]]:
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        numbers = [float(number) for number in line.split()]
        if len(numbers) >= 4 and len(numbers) % 2 == 0:
            lines.append([(round(numbers[index]), round(numbers[index + 1])) for index in range(0, len(numbers), 2)])
    return lines


def _overlay(image_path: Path, gt_path: Path, prediction_path: Path, target: Path) -> None:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {image_path}")
    for lane in _lane_polylines(gt_path):
        for start, end in zip(lane, lane[1:]):
            cv2.line(image, start, end, (0, 255, 0), 3, cv2.LINE_AA)
    for lane in _lane_polylines(prediction_path):
        for start, end in zip(lane, lane[1:]):
            cv2.line(image, start, end, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "GT green | Canny red", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
    cv2.putText(image, "GT green | Canny red", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError(f"cannot encode overlay: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(target))


def build_gallery(run_root: Path, culane_root: Path, output_root: Path, seed: int = 17, per_category: int = 2) -> dict:
    if output_root.exists():
        raise FileExistsError(f"gallery output already exists: {output_root}")
    summary = verify_frozen_run(run_root)
    test_ids = read_images(run_root / "protocol" / "test_images.txt")
    if len(test_ids) != 34680 or len(set(test_ids)) != len(test_ids):
        raise ValueError("test manifest must contain exactly 34680 unique images")
    test_set = set(test_ids)
    scenario_lists = {}
    for scenario, filename in SCENARIOS.items():
        path = culane_root / "list" / "test_split" / filename
        members = read_images(path)
        if not members or not set(members) <= test_set:
            raise ValueError(f"official scenario list invalid: {path}")
        scenario_lists[scenario] = {"members": members, "path": path, "sha256": sha256(path)}
    all_ids = set().union(*(set(item["members"]) for item in scenario_lists.values()))
    if all_ids != test_set:
        raise ValueError("official scenario lists do not cover full frozen test manifest")

    predictions_root = run_root / "final_test" / "predictions"
    presence = {}
    for sample_id in test_ids:
        relative = safe_relative_image(sample_id)
        gt_path = culane_root / Path(str(relative.with_suffix(".lines.txt")))
        prediction_path = predictions_root / Path(str(relative.with_suffix(".lines.txt")))
        presence[sample_id] = presence_category(_has_lane_records(gt_path), _has_lane_records(prediction_path))

    rows = []
    candidate_counts = {}
    for scenario, item in scenario_lists.items():
        members = [{"sample_id": sample_id, "presence_category": presence[sample_id]} for sample_id in item["members"]]
        candidate_counts[scenario] = dict(Counter(row["presence_category"] for row in members))
        for row in select_scenario_rows(members, scenario, seed, per_category):
            sample_id = row["sample_id"]
            relative = safe_relative_image(sample_id)
            image_path = culane_root / Path(str(relative))
            gt_path = culane_root / Path(str(relative.with_suffix(".lines.txt")))
            prediction_path = predictions_root / Path(str(relative.with_suffix(".lines.txt")))
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            category = row["presence_category"]
            visual_tag = SCENARIO_TAG.get(scenario, "unknown")
            if visual_tag == "no-line" and category != "definite_false_positive":
                visual_tag = "unknown"
            unique = hashlib.sha256(f"{scenario}|{sample_id}".encode()).hexdigest()[:16]
            overlay_relative = Path("images") / scenario / f"{unique}.jpg"
            rows.append({
                "sample_id": sample_id,
                "split": "test",
                "scenario": scenario,
                "presence_category": category,
                "taxonomy": visual_tag,
                "taxonomy_status": "official_scenario_context_only" if visual_tag != "unknown" else "unverified",
                "caption": f"{scenario}: {CAPTIONS[category]}",
                "image_path": str(image_path), "image_sha256": sha256(image_path),
                "gt_path": str(gt_path), "gt_sha256": sha256(gt_path),
                "prediction_path": str(prediction_path), "prediction_sha256": sha256(prediction_path),
                "frozen_config_sha256": summary["artifact_hashes"]["frozen_config_sha256"],
                "scenario_list_sha256": item["sha256"],
                "overlay_path": str(overlay_relative).replace("\\", "/"),
            })
    output_root.mkdir(parents=True)
    for row in rows:
        _overlay(Path(row["image_path"]), Path(row["gt_path"]), Path(row["prediction_path"]), output_root / row["overlay_path"])
        row["overlay_sha256"] = sha256(output_root / row["overlay_path"])
    report = {
        "status": "report_only_posthoc",
        "selection": {"algorithm": "sha256(seed|scenario|presence_category|sample_id), ascending; per-category stratified", "seed": seed, "per_category": per_category, "pre_registered": True, "nonrepresentative": True},
        "source": {"run_root": str(run_root), "frozen_summary_sha256": sha256(run_root / "final_summary.json"), "frozen_config_sha256": summary["artifact_hashes"]["frozen_config_sha256"], "test_list_sha256": summary["artifact_hashes"]["test_list_sha256"], "dataset_root": str(culane_root), "dataset_split": "test"},
        "claim_scope": "Qualitative posthoc gallery from frozen predictions; presence categories are not CULane per-image evaluator outcomes, prevalence or model accuracy. No threshold, checkpoint or config selection from test.",
        "taxonomy": {"allowed": list(VISUAL_TAXONOMY), "policy": "Official scenario tags are context only. false-edge and broken-line require independent visual review; otherwise unknown."},
        "candidate_presence_counts_by_scenario": candidate_counts,
        "selected_count": len(rows),
        "selected_presence_counts": dict(Counter(row["presence_category"] for row in rows)),
        "rows": rows,
    }
    (output_root / "index.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output_root / "index.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    (output_root / "README.md").write_text(
        "# Canny–ROI–Hough qualitative failure gallery\n\n"
        f"Frozen test predictions; {len(rows)} scenario-stratified examples. Green = GT; red = Canny. "
        "Selection was deterministic and deliberately balanced by lane presence, **not** representative of official CULane F1. "
        "`both_present_unverified` is **not** a true-positive claim. `false-edge` and `broken-line` remain `unknown` until visual review. "
        "Do not tune on this test gallery. See `index.json` for hashes and captions.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--culane-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--per-category", type=int, default=2)
    args = parser.parse_args()
    report = build_gallery(args.run_root, args.culane_root, args.output_root, args.seed, args.per_category)
    print(json.dumps({"status": report["status"], "selected_count": report["selected_count"], "output_root": str(args.output_root)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
