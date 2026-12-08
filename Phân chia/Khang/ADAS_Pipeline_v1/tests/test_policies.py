"""Unit tests for the E1b alert policies (no model files needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adas import config as C  # noqa: E402

CFG = C.load_config()
C.add_import_paths(CFG)


def test_lead_only_picks_closest_in_path():
    from adas.policies import lead_only

    objs = [
        {"z_m": 30.0, "in_path": True, "level": 0},
        {"z_m": 12.0, "in_path": False, "level": 2},
        {"z_m": 18.0, "in_path": True, "level": 1},
    ]
    assert lead_only(objs)["z_m"] == 18.0
    assert lead_only([{"z_m": 5.0, "in_path": False, "level": 2}]) is None


def _run(xs, z=20.0):
    from adas.policies import CutInTracker

    tr = CutInTracker(CFG)
    out = []
    for f, x in enumerate(xs):
        out.append(
            tr.update(f, [{"track_id": 7, "lateral_m": x, "z_m": z}])[0]["cutin"]
        )
    return out


def test_cutin_fires_when_drifting_in():
    # 3.5 m -> moving 1 m/s toward the corridor (0.1 m per frame at 10 Hz): reaches 1.75 m in < 1 s near the end
    xs = [3.5 - 0.1 * i for i in range(12)]
    got = _run(xs)
    assert not any(got[:4])  # no full window yet
    assert got[-1]  # |X| = 2.4 m, v = -1 m/s -> 0.65 s to enter


def test_cutin_silent_parallel_leaving_or_far():
    assert not any(_run([3.0] * 10))  # parallel
    assert not any(_run([2.0 + 0.1 * i for i in range(10)]))  # moving away
    assert not any(_run([3.5 - 0.1 * i for i in range(12)], z=60.0))  # too far ahead
    assert not any(
        _run([-(3.5 - 0.1 * i) for i in range(12)])[:4]
    )  # sign-symmetric, still needs a window
