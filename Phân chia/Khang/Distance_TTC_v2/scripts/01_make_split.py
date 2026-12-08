"""Make the leak-free split (whole recording days), the train holdout, and run the near-duplicate (dHash) check.
Usage: python scripts/01_make_split.py"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import latest_run, load_config, out_dir, path_of, write_json
from dtt.kitti_io import list_frames, read_calib
from dtt.split import dhash, dup_components, hamming_pairs, load_split, make_split


def main():
    cfg = load_config()
    base = path_of(cfg, "kitti_object")
    frames = list_frames(cfg)
    frame_to_p2 = {
        fr: read_calib(base / "calib" / f"{fr}.txt")["p2_line"] for fr in frames
    }
    # near-duplicate hashes first: holdout is chosen in whole look-alike clusters
    hashes = np.stack([dhash(base / "image_2" / f"{fr}.png") for fr in frames])
    hmax = cfg["dup_check"]["hamming_max"]
    pairs = hamming_pairs(hashes, hmax)
    comp = dup_components(hashes, hmax)
    split = make_split(frame_to_p2, cfg["split"]["train_frac"], cfg["split"]["holdout_frac"], cfg["seed"],
                       comp_of={fr: int(c) for fr, c in zip(frames, comp)})

    def train_holdout_cross(sp):
        """dHash near-duplicate pairs with one frame in holdout and the other in train-fit."""
        return sum(1 for i, j, _ in pairs
                   if sp[frames[i]]["split"] == "train" and sp[frames[j]]["split"] == "train"
                   and sp[frames[i]]["holdout"] != sp[frames[j]]["holdout"])

    # the day -> split assignment must be identical to the previous split run
    try:
        old = load_split(latest_run(cfg, "split") / "split.json")
    except FileNotFoundError:
        old = None
    if old is not None:
        assert all(old[fr]["split"] == split[fr]["split"] and old[fr]["day"] == split[fr]["day"] for fr in frames),             "train/val/test day assignment changed"
        print("day assignment identical to previous split: OK")

    # sanity: a day must live in exactly one split
    day_splits = {}
    for v in split.values():
        day_splits.setdefault(v["day"], set()).add(v["split"])
    assert all(len(s) == 1 for s in day_splits.values()), "a day straddles two splits"

    # summary: frames per split, per day
    summary = {
        "frames_per_split": dict(Counter(v["split"] for v in split.values())),
        "holdout_frames": sum(v["holdout"] for v in split.values()),
        "days": {},
    }
    p2_of_day = {}
    for fr, v in split.items():
        p2_of_day[v["day"]] = frame_to_p2[fr]
    for d in sorted(day_splits):
        n = sum(1 for v in split.values() if v["day"] == d)
        summary["days"][d] = dict(
            split=next(iter(day_splits[d])),
            frames=n,
            fx=float(p2_of_day[d].split()[1]),
            p2_line=p2_of_day[d],
        )
    total = len(frames)
    summary["share_per_split"] = {
        k: v / total for k, v in summary["frames_per_split"].items()
    }

    cross = [(frames[i], frames[j], d) for i, j, d in pairs if split[frames[i]]["split"] != split[frames[j]]["split"]]
    summary["near_duplicates"] = dict(
        hamming_max=hmax, pairs_total=len(pairs),
        pairs_cross_split=len(cross), pairs_within_split=len(pairs) - len(cross),
        cross_split_examples=cross[:20],
        clusters_total=int(len(set(comp))), largest_cluster=int(np.bincount(np.unique(comp, return_inverse=True)[1]).max()),
        train_holdout_cross_pairs_before_random_holdout=train_holdout_cross(old) if old is not None else None,
        train_holdout_cross_pairs_after_cluster_holdout=train_holdout_cross(split))

    run = out_dir(cfg, "split")
    write_json(
        run / "split.json", {"frames": split, "summary": summary}, cfg, n_samples=total
    )
    write_json(run / "summary.json", summary, cfg, n_samples=total)
    np.save(run / "dhash.npy", hashes)
    print("split written to", run)
    for k, v in summary.items():
        if k != "near_duplicates":
            print(k, v)
    print(
        "near_duplicates",
        {
            k: v
            for k, v in summary["near_duplicates"].items()
            if k != "cross_split_examples"
        },
    )


if __name__ == "__main__":
    main()
