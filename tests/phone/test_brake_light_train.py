"""amendment 69d brake_light_train.f1_counts. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import brake_light_train as bt  # noqa: E402


def test_f1_counts():
    r = bt.f1_counts([("on", "on"), ("on", "off"), ("off", "on"), ("off", "off"), ("on", "on")])
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (2, 1, 1, 1)
    assert abs(r["f1_on"] - 2 / 3) < 1e-3


def test_f1_counts_no_positive_pred():
    assert bt.f1_counts([("on", "off"), ("off", "off")])["f1_on"] == 0.0
