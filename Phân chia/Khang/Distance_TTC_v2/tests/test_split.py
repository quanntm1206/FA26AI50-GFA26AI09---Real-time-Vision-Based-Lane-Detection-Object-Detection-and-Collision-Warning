"""Run: python -m tests.test_split   (or pytest)"""
import json

import pytest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import latest_run, load_config
from dtt.split import assign_days, hamming_pairs, make_split


def _toy():
    sizes = {"A": 700, "B": 150, "C": 100, "D": 50}
    return {f"{d}{i:04d}": f"P2 {d}" for d, n in sizes.items() for i in range(n)}


def test_no_frame_or_day_in_two_splits():
    s = make_split(_toy(), 0.70, 0.15, seed=1)
    day_splits = {}
    for v in s.values():
        day_splits.setdefault(v["day"], set()).add(v["split"])
    assert all(len(x) == 1 for x in day_splits.values())            # a day lives in one split
    assert len(s) == 1000 and all(v["split"] in ("train", "val", "test") for v in s.values())
    assert {v["split"] for v in s.values()} == {"train", "val", "test"}
    hold = [v for v in s.values() if v["holdout"]]
    assert all(v["split"] == "train" for v in hold)                 # holdout only from train
    assert len(hold) == round(0.15 * sum(v["split"] == "train" for v in s.values()))


def test_deterministic_and_best_assignment():
    assert make_split(_toy(), 0.7, 0.15, 5) == make_split(_toy(), 0.7, 0.15, 5)
    a = assign_days({"A": 700, "B": 150, "C": 150})
    assert a == {"A": "train", "B": "val", "C": "test"}             # exactly 70/15/15


def test_saved_split_file():
    cfg = load_config()
    try:
        run = latest_run(cfg, "split")
    except FileNotFoundError:
        pytest.skip("no split run in outputs/ or results/")
    fr = json.loads((run / "split.json").read_text())["frames"]
    assert len(fr) == 7481
    days = {}
    for v in fr.values():
        days.setdefault(v["day"], set()).add(v["split"])
    assert all(len(x) == 1 for x in days.values())


def test_hamming_pairs():
    h = np.zeros((3, 8), np.uint8)
    h[1, 0] = 0b00000011     # distance 2 from h[0]
    h[2, :] = 255            # far away
    assert hamming_pairs(h, 4) == [(0, 1, 2)]


if __name__ == "__main__":
    test_no_frame_or_day_in_two_splits(); test_deterministic_and_best_assignment()
    test_saved_split_file(); test_hamming_pairs()
    print("test_split: OK")
