"""amendment 58: S10 (front-view lead on the left) onset suppressor of scripts/phone/warn_rules_replay.py. Synthetic data only."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import warn_rules_replay as wr  # noqa: E402

P = wr.load_params()
CAL = {"cx": 0.0, "v0": 0.0, "H": 1.5}
S10 = {"S10": {"p": 0.9, "hw": 1.0, "win": 1.0, "min_rows": 3.0}}


def track(x_m, *, n=30, z0=40.0, closing=10.0, cls="car", tid=1) -> pd.DataFrame:
    k = np.arange(n)
    z = z0 - closing * k / 10.0
    tr = pd.DataFrame({"video_ms": k * 100, "track_id": tid, "cls": cls, "y1": 0.0, "y2": 100.0 * z0 / z, "v2m_m": z,
                       "range_m": z, "is_lead": 1, "predicted": 0, "level": 0, "ttc_s": np.nan})
    u = x_m * tr["y2"] / CAL["H"]
    return tr.assign(x1=u, x2=u)


def probs(tr: pd.DataFrame, p) -> pd.DataFrame:
    return pd.DataFrame({"video_ms": tr.video_ms, "track_id": tr.track_id, "p_front": p})


def lv_of(tr, vp, sup=S10):
    return wr.mirror(tr, P, suppress=sup, calib=CAL, view_probs=vp)[0]


def test_parse_and_suffix():
    sup = wr.parse_suppress("S10:p=0.9,hw=1.0")
    assert sup == S10
    assert wr.suppress_suffix(sup) == "_S10p0.9hw1.0"
    assert wr.suppress_suffix(wr.parse_suppress("S10:p=0.7,hw=1.5,win=2,min_rows=4")) == "_S10p0.7hw1.5w2n4"
    assert wr.suppress_suffix(wr.parse_suppress("S9:m=9,hw=1.0;S10:p=0.9,hw=1.0")) == "_S9m9hw1.0_S10p0.9hw1.0"
    for bad in ("S10:p=0.9", "S10:hw=1", "S10:p=0.9,hw=1,m=2", "S10:p=0.9,hw=1;S10:p=0.8,hw=1"):
        with pytest.raises(ValueError):
            wr.parse_suppress(bad)


def test_block_front_view_car_on_the_left():
    tr = track(-3.0)
    assert wr.mirror(tr, P)[0].max() >= 1
    assert lv_of(tr, probs(tr, 0.95)).max() == 0


@pytest.mark.parametrize("x_m, cls, p", [(3.0, "car", 0.95),        # right of the ego
                                         (-0.5, "car", 0.95),       # inside the half width
                                         (-3.0, "car", 0.5),        # rear view (P(front) below p)
                                         (-3.0, "motorcycle", 0.95),   # not 4-wheel
                                         (-3.0, "pedestrian", 0.95)])
def test_no_block(x_m, cls, p):
    tr = track(x_m, cls=cls)
    lv0 = wr.mirror(tr, P)[0]
    assert lv0.max() >= 1
    np.testing.assert_array_equal(lv_of(tr, probs(tr, p)), lv0)


@pytest.mark.parametrize("cls", ["car", "truck", "bus", "van"])
def test_four_wheel_classes_blocked(cls):
    tr = track(-3.0, cls=cls)
    assert lv_of(tr, probs(tr, 0.99)).max() == 0


def test_too_few_probability_rows_keep_the_onset():
    tr = track(-3.0)
    lv0 = wr.mirror(tr, P)[0]
    first = int(np.argmax(lv0 >= 1))
    sparse = probs(tr, np.where(tr.index >= first - 1, 0.95, np.nan))     # only 2 rows with a probability at the onset
    assert lv_of(tr, sparse)[first] >= 1
    assert lv_of(tr, probs(tr, np.nan)).max() >= 1                       # no probability at all: never blocks
    assert lv_of(tr, probs(tr, 0.95).iloc[0:0]).max() >= 1               # empty frame as well


def test_median_not_mean():
    tr = track(-3.0)
    lv0 = wr.mirror(tr, P)[0]
    first = int(np.argmax(lv0 >= 1))
    p = np.full(len(tr), 0.95)
    p[max(first - 3, 0):first - 1] = 0.0                                  # two outliers in the 1 s window do not move the median
    assert lv_of(tr, probs(tr, p))[first] == 0
    p2 = np.full(len(tr), 0.0)
    p2[first - 1:first + 1] = 0.99                                        # two high rows only: median stays low
    assert lv_of(tr, probs(tr, p2))[first] >= 1


def test_blocked_onset_can_refire_later():
    tr = track(-3.0, n=40, closing=8.0)
    lv0 = wr.mirror(tr, P)[0]
    first = int(np.argmax(lv0 >= 1))
    p = np.where(tr.index < first + 3, 0.95, 0.0)                         # looks like a front view only around the first onset
    lv = lv_of(tr, probs(tr, p))
    assert lv[first] == 0
    later = np.nonzero(lv >= 1)[0]
    assert len(later) and later[0] > first                               # the same lead re-fires once the 1 s median drops below p
    assert (lv[later[0]:] == lv0[later[0]:]).all()                        # and then follows the unsuppressed levels


def test_ongoing_warning_is_not_cut():
    tr = track(-3.0)
    lv0 = wr.mirror(tr, P)[0]
    first = int(np.argmax(lv0 >= 1))
    p = np.where(tr.index <= first, 0.0, 0.99)                            # becomes front-view only after the onset
    np.testing.assert_array_equal(lv_of(tr, probs(tr, p)), lv0)


def test_missing_inputs_raise():
    tr = track(-3.0)
    with pytest.raises(ValueError):
        wr.mirror(tr, P, suppress=S10, calib=CAL)                         # no view_probs
    with pytest.raises(ValueError):
        wr.mirror(tr, P, suppress=S10, view_probs=probs(tr, 0.95))        # no calib
    with pytest.raises(ValueError):
        wr.mirror(tr.drop(columns="cls"), P, suppress=S10, calib=CAL, view_probs=probs(tr, 0.95))


def test_s9_and_s10_together():
    tr = track(-3.0).assign(ego_speed_mps=8.0)
    both = {**wr.parse_suppress("S9:m=9,hw=1.0"), **S10}
    lv = wr.mirror(tr, P, suppress=both, calib=CAL, view_probs=probs(tr, 0.0))[0]       # S10 inactive, S9 (closing 10 < 8 + 9) inactive
    np.testing.assert_array_equal(lv, wr.mirror(tr, P)[0])


def _make_run(root: Path, name: str, tr: pd.DataFrame) -> Path:
    d = root / name
    d.mkdir(parents=True)
    tr.to_csv(d / "tracks.csv", index=False)
    (d / "headless.json").write_text(json.dumps({"video": "T_x.mp4"}), encoding="utf-8")
    (d / "run.json").write_text(json.dumps({"settings": {"run_config": {}}}), encoding="utf-8")
    return d


def test_cli_s10(tmp_path):
    runs = tmp_path / "runs"
    tr = track(-3.0)
    _make_run(runs, "T_20261004_000000", tr)
    vp = tmp_path / "vp" / "T_20261004_000000"
    vp.mkdir(parents=True)
    probs(tr, 0.95).to_csv(vp / "view_probs.csv", index=False)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"default": CAL}), encoding="utf-8")
    args = ["--runs", str(runs), "--suppress", "S10:p=0.9,hw=1.0", "--variants", "base", "--calib", str(cal)]
    assert wr.main([*args, "--out", str(tmp_path / "o1"), "--view-probs", str(tmp_path / "vp")]) == 0
    out = pd.read_csv(tmp_path / "o1" / "base_T_20261004_000000_S10p0.9hw1.0" / "tracks.csv")
    assert out.level.max() == 0
    with pytest.raises(SystemExit):                                       # --view-probs missing
        wr.main([*args, "--out", str(tmp_path / "o2")])
    with pytest.raises(FileNotFoundError):                                # run without a view_probs.csv: fail closed
        wr.main([*args, "--out", str(tmp_path / "o3"), "--view-probs", str(tmp_path / "empty")])


def _head_module(tmp_path):
    r = subprocess.run(["git", "show", "HEAD:scripts/phone/warn_rules_replay.py"], cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        pytest.skip("git HEAD version not available")
    p = tmp_path / "head" / "warn_rules_replay_head.py"
    p.parent.mkdir()
    p.write_bytes(r.stdout.replace(b"ROOT = Path(__file__).resolve().parents[2]", f"ROOT = Path({str(ROOT)!r})".encode()))
    import importlib.util
    spec = importlib.util.spec_from_file_location("warn_rules_replay_head", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_defaults_byte_identical_to_head(tmp_path):
    """Without S10 the outputs equal the pre-amendment-58 module: plain run, S2 and S9 suppressors, all variants, every output file."""
    head = _head_module(tmp_path)
    runs = tmp_path / "runs"
    for i, x in enumerate((-3.0, 3.0)):
        _make_run(runs, f"T_2026100{i}_000000", track(x, tid=i + 1).assign(ego_speed_mps=8.0))
    ego = tmp_path / "ego"
    ego.mkdir()
    for i in range(2):
        pd.DataFrame({"video_ms": range(0, 3000, 100), "speed_mps": 8.0, "along_mps2": 0.0}).to_csv(ego / f"a73_2026100{i}_000000.csv", index=False)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"default": CAL}), encoding="utf-8")
    for tag, extra in (("plain", []), ("s2", ["--suppress", "S2:v_min_kmh=20", "--ego-dir", str(ego)]),
                       ("s9", ["--suppress", "S9:m=9,hw=1.0", "--ego-dir", str(ego), "--calib", str(cal)])):
        assert head.main(["--runs", str(runs), "--out", str(tmp_path / f"h_{tag}"), *extra]) == 0
        assert wr.main(["--runs", str(runs), "--out", str(tmp_path / f"n_{tag}"), *extra]) == 0
        old = sorted(p.relative_to(tmp_path / f"h_{tag}") for p in (tmp_path / f"h_{tag}").rglob("*") if p.is_file())
        new = sorted(p.relative_to(tmp_path / f"n_{tag}") for p in (tmp_path / f"n_{tag}").rglob("*") if p.is_file())
        assert old == new and old
        for rel in old:
            assert (tmp_path / f"h_{tag}" / rel).read_bytes() == (tmp_path / f"n_{tag}" / rel).read_bytes(), (tag, rel)
