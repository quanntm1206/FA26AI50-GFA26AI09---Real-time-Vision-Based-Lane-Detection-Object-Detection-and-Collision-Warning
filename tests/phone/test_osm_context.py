"""amendment 69a osm_context helpers. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import osm_context as oc  # noqa: E402


def test_parse_tags():
    assert oc.parse_lanes("4") == 4 and oc.parse_lanes("2;3") == 2 and oc.parse_lanes(None) == -1
    assert oc.parse_maxspeed("60") == 60 and oc.parse_maxspeed("30 mph") == 48 and oc.parse_maxspeed("") == -1


def test_junction_nodes():
    a = {"refs": [1, 2, 3], "nodes": [[0, 0], [0, 1], [0, 2]]}
    b = {"refs": [2, 4], "nodes": [[0, 1], [1, 1]]}          # T at node 2 (interior of a)
    c = {"refs": [3, 5], "nodes": [[0, 2], [0, 3]]}          # chain continuation at node 3 (end of a, end of c)
    j = oc.junction_nodes([a, b, c])
    assert [0, 1] in j and [0, 2] not in j


def test_ahead_distance():
    xs, ys = np.array([0.0, 0.0, 30.0]), np.array([50.0, -20.0, 0.0])
    assert oc.ahead_distance(0, 0, 0.0, xs, ys) == 50.0        # bearing north: only the point at (0, 50) is ahead
    assert oc.ahead_distance(0, 0, 90.0, xs, ys) == 30.0       # bearing east
    assert oc.ahead_distance(0, 0, 180.0, np.array([0.0]), np.array([200.0])) == -1.0
    assert oc.ahead_distance(0, 0, float("nan"), xs, ys) == -1.0
