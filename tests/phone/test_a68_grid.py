"""amendment 68 grid driver: every point carries the B12 suppressor; corridor sets as registered. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import a68_grid as g  # noqa: E402
import warn_rules_replay as wr  # noqa: E402


def test_every_point_has_b12_and_parses():
    gr = g.grids()
    assert set(gr) == {"B12", "R13", "R14", "R15", "R16", "RE", "RC"}
    assert [len(gr[k]) for k in ("R13", "R14", "R15", "R16", "RE", "RC")] == [8, 2, 9, 4, 2, 2]
    for arm, pts in gr.items():
        for name, extra in pts:
            spec = extra[extra.index("--suppress") + 1]
            sup = wr.parse_suppress(spec)
            assert sup["S12"] == {"m": 2.0}, (arm, name)
            if arm in ("B12", "RE", "RC"):
                assert set(sup) == {"S12"}


def test_corridor_sets():
    calib = {"a": {"cx": 1000.0, "v0": 480.0, "H": 1.3}, "b": {"cx": 1040.0, "v0": 520.0, "H": 1.4},
             "c": {"cx": 1020.0, "v0": 500.0, "H": 1.35}}
    s = g.corridor_sets(calib)
    assert s["H0"]["a"] == (960.0, 486.0, 1.5)
    assert s["H1s"]["b"] == (1040.0, 520.0, 1.4)
    assert s["H1m"]["a"] == s["H1m"]["c"] == (1020.0, 500.0, 1.35)
