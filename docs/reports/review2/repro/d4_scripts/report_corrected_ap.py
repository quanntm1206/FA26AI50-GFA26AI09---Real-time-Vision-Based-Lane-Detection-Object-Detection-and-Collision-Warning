"""Corrected per-class AP on existing fold-B scores. Prints counts only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(r"E:\wt_d4\Phân chia\Integration_Triet_Khang")
sys.path[:0] = [str(PKG / "dataset" / "a73"), str(PKG / "machine" / "exp")]

import a73_eval_review as ER  # noqa: E402
import a73_fold_ap as FA  # noqa: E402

REVIEW = Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004\eval_review_v1")
FRAMES = Path(r"D:\FA26AI71_d4\eval_d4\frames_test_B.txt")
SCORES = Path(r"D:\FA26AI71_d4\eval_d4_final_B\scores")
UJ_UNION = Path(r"D:\FA26AI71_d4\eval_d4_c025_auto\pages\unjudged_B.html.union.jsonl")
UJ_REVIEW = Path(r"D:\FA26AI71_d4\eval_d4_c025_auto\exports\a73_eval_review_puj_B.json")
CLASSES = ("pedestrian", "rider", "motorcycle", "bicycle", "car")


def truth_by_frame() -> dict[str, dict]:
    frames = {line.strip() for line in FRAMES.read_text(encoding="utf-8").splitlines() if line.strip()}
    review_paths = [REVIEW / "exports" / "a73_eval_review_p01_partial51.json"]
    review_paths.extend(sorted((REVIEW / "exports" / "drive_20261020").glob("a73_eval_review_p*.json")))
    reviews = ER._merge_reviews(review_paths)
    added, _fp = ER._unjudged_additions(ER._merge_reviews([UJ_REVIEW]), ER.load_jsonl(UJ_UNION))
    out: dict[str, dict] = {}
    for row in ER.load_jsonl(REVIEW / "eval_union.jsonl"):
        ff = str(row.get("frame_file") or "")
        if ff not in frames:
            continue
        entry = reviews.get(ff)
        if not entry or not entry.get("done"):
            continue
        out[ff] = ER.frame_class_truth(
            list(row.get("clusters") or []),
            list(entry.get("boxes") or []),
            list(entry.get("van") or []),
            list(added.get(ff) or []),
            0.5,
        )
    return out


def patched(path: Path, counts: dict[str, dict]) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    frames = []
    for fr in doc.get("per_frame") or []:
        item = dict(fr)
        item["n_obj_by_class"] = dict(counts.get(str(fr.get("frame_file")), {}))
        frames.append(item)
    return frames


def main() -> int:
    counts = truth_by_frame()
    bike_truth = sum(ER.class_truth_count(v, "bicycle") for v in counts.values())
    print(json.dumps({"fold_B_frames_with_truth": len(counts), "bicycle_truth": bike_truth}))
    names = {
        "D1": ["d1_rfs_testB"],
        "D4_s17": ["d4_foldA_s17_maskon"],
        "D4_s29": ["d4_foldA_s29_maskon"],
        "D4_s43": ["d4_foldA_s43_maskon"],
    }
    for remap in ("off", "on"):
        print("remap", remap)
        for tag, stems in names.items():
            aps = {cls: [] for cls in CLASSES}
            tps = []
            fns = []
            for stem in stems:
                frames = patched(SCORES / ("%s_remap%s.json" % (stem, remap)), counts)
                for cls in CLASSES:
                    aps[cls].append(FA._ap(frames, cls))
                summary = FA.bicycle_summary([frames])
                tps.append(summary["tp_mean"])
                fns.append(summary["fn_mean"])
            mean = {cls: round(sum(aps[cls]) / len(aps[cls]), 4) for cls in CLASSES}
            print(json.dumps({
                "model": tag,
                "per_class_ap": mean,
                "bicycle_tp": tps,
                "bicycle_fn": fns,
            }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
