"""amendment 59: S12 (OSM divided road), S13 (range persistence), S14 (standstill + launch) onset suppressors of
scripts/phone/warn_rules_replay.py. Synthetic data only."""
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


def track(x_m=0.0, *, n=40, z0=40.0, closing=10.0, cls="car", tid=1, ego_v=8.0, ego_a=0.0) -> pd.DataFrame:
    k = np.arange(n)
    z = z0 - closing * k / 10.0
    tr = pd.DataFrame({"video_ms": k * 100, "track_id": tid, "cls": cls, "y1": 0.0, "y2": 100.0 * z0 / z, "v2m_m": z,
                       "range_m": z, "is_lead": 1, "predicted": 0, "level": 0, "ttc_s": np.nan,
                       "ego_speed_mps": ego_v, "ego_along_mps2": ego_a})
    u = x_m * tr["y2"] / CAL["H"]
    return tr.assign(x1=u, x2=u)


def road(tr: pd.DataFrame, divided=1) -> pd.DataFrame:
    return pd.DataFrame({"video_ms": tr.video_ms, "divided": divided})


def run(tr, spec, rd=None):
    return wr.mirror(tr, P, suppress=wr.parse_suppress(spec), calib=CAL, road=rd)[0]


def first_on(lv) -> int:
    return int(np.argmax(np.asarray(lv) >= 1))


# ---------------------------------------------------------------- parse / suffix
def test_parse_and_suffix():
    sup = wr.parse_suppress("S12:m=2;S13:k=3,w=0.5,rmax=30;S14:a=0.3")
    assert sup == {"S12": {"m": 2.0}, "S13": {"k": 3.0, "w": 0.5, "rmax": 30.0}, "S14": {"a": 0.3}}
    assert wr.suppress_suffix(sup) == "_S12m2_S13k3w0.5r30_S14a0.3"
    for bad in ("S12:", "S12:m=2,x=1", "S13:k=3,w=1", "S14:b=1", "S13:k=3,w=1,rmax=3;S13:k=3,w=1,rmax=3"):
        with pytest.raises(ValueError):
            wr.parse_suppress(bad)


# ---------------------------------------------------------------- S12
def test_s12_blocks_divided_closing_fast_not_lateral():
    tr = track(0.0, ego_v=3.0)                       # closing 10 m/s > 3 + 2
    assert wr.mirror(tr, P)[0].max() >= 1
    assert run(tr, "S12:m=2", road(tr, 1)).max() == 0
    assert run(tr, "S12:m=5", road(tr, 1)).max() == 0   # 10 > 3 + 5


def test_s12_no_block():
    tr = track(0.0, ego_v=3.0)
    lv0 = wr.mirror(tr, P)[0]
    np.testing.assert_array_equal(run(tr, "S12:m=2", road(tr, 0)), lv0)            # not divided
    np.testing.assert_array_equal(run(tr, "S12:m=2", road(tr.iloc[0:0], 1)), lv0)  # no road rows at all
    np.testing.assert_array_equal(run(tr, "S12:m=2"), lv0)                         # no road frame
    np.testing.assert_array_equal(run(track(0.0, ego_v=9.0), "S12:m=2", road(tr, 1)), wr.mirror(track(0.0, ego_v=9.0), P)[0])
    lateral = track(0.0 + np.arange(40) * 0.15, ego_v=3.0)                         # X moves 1.5 m/s
    np.testing.assert_array_equal(run(lateral, "S12:m=2", road(lateral, 1)), wr.mirror(lateral, P)[0])


def test_s12_boundary_closing_vs_ego_plus_m():
    assert run(track(0.0, ego_v=7.9), "S12:m=2", road(track(), 1)).max() == 0      # 10 > 9.9
    assert run(track(0.0, ego_v=8.1), "S12:m=2", road(track(), 1)).max() >= 1      # 10 < 10.1


def test_s12_needs_three_rows_and_ego():
    tr = track(0.0, ego_v=3.0)
    lv0 = wr.mirror(tr, P)[0]
    nan_ego = tr.assign(ego_speed_mps=np.nan)
    np.testing.assert_array_equal(run(nan_ego, "S12:m=2", road(tr, 1)), lv0)
    assert wr._s12_block([(0.0, 20.0, 0.0), (0.1, 19.0, 0.0)], 3.0, 2.0) is False  # 2 rows
    assert wr._s12_block([(0.0, 20.0, 0.0), (0.1, 19.0, 0.0), (0.2, 18.0, 0.0)], 3.0, 2.0) is True


def test_s12_refire():
    tr = track(0.0, ego_v=3.0)
    lv0 = wr.mirror(tr, P)[0]
    first = first_on(lv0)
    rd = pd.DataFrame({"video_ms": tr.video_ms, "divided": (tr.video_ms <= tr.video_ms[first] + 100).astype(int)})
    lv = run(tr, "S12:m=2", rd)
    assert lv[first] == 0
    later = np.nonzero(lv >= 1)[0]
    assert len(later) and later[0] > first
    np.testing.assert_array_equal(lv[later[0]:], lv0[later[0]:])


def test_s12_missing_inputs():
    tr = track(0.0)
    with pytest.raises(ValueError):
        wr.mirror(tr, P, suppress=wr.parse_suppress("S12:m=2"), road=road(tr))     # no calib
    with pytest.raises(ValueError):
        wr.mirror(tr.drop(columns="ego_speed_mps"), P, suppress=wr.parse_suppress("S12:m=2"), calib=CAL, road=road(tr))


# ---------------------------------------------------------------- S13
def test_s13_delays_onset_by_k_rows():
    tr = track()
    lv0 = wr.mirror(tr, P)[0]
    f = first_on(lv0)
    lv = run(tr, "S13:k=3,w=0.5,rmax=1000")
    assert first_on(lv) == f + 2 and (lv[:f + 2] == 0).all()
    np.testing.assert_array_equal(lv[f + 2:], lv0[f + 2:])
    lv5 = run(tr, "S13:k=5,w=0.5,rmax=1000")
    assert first_on(lv5) == f + 4


def test_s13_k1_is_identity():
    tr = track()
    np.testing.assert_array_equal(run(tr, "S13:k=1,w=1.0,rmax=1000"), wr.mirror(tr, P)[0])


def test_s13_range_boundary():
    tr = track()
    lv0 = wr.mirror(tr, P)[0]
    f = first_on(lv0)
    j = f + 2                                                     # k=3 row
    rng = tr.range_m.to_numpy()
    med = float(np.median(rng[(tr.video_ms.to_numpy() >= tr.video_ms[j] - 500) & (np.arange(len(tr)) <= j)]))
    assert first_on(run(tr, f"S13:k=3,w=0.5,rmax={med}")) == j                 # median == rmax passes (<=)
    later = first_on(run(tr, f"S13:k=3,w=0.5,rmax={med - 0.01}"))
    assert later > j                                                          # waits until the median range falls under rmax
    assert (run(tr, "S13:k=3,w=0.5,rmax=1")).max() == 0 or first_on(run(tr, "S13:k=3,w=0.5,rmax=1")) > later


def test_s13_far_lead_never_onsets_and_nan_range_blocks():
    tr = track()
    assert run(tr, "S13:k=3,w=1.0,rmax=0.5").max() == 0
    nr = tr.assign(range_m=np.nan)
    assert run(nr, "S13:k=1,w=1.0,rmax=1000").max() == 0                         # nan median fails


def test_s13_reset_by_nonlead_row_refire():
    tr = track(n=60)
    lv0 = wr.mirror(tr, P)[0]
    f = first_on(lv0)
    gap = tr.assign(is_lead=np.where(tr.index == f + 1, 0, 1))                  # not lead for one row during the hold-back
    lv = run(gap, "S13:k=3,w=0.5,rmax=1000")
    assert (lv[[f, f + 2, f + 3]] == 0).all() and lv[f + 4] >= 1                # the count restarts after the non-lead row


def test_s13_does_not_cut_running_warning():
    tr = track()
    lv0 = wr.mirror(tr, P)[0]
    f = first_on(lv0)
    lv = run(tr, "S13:k=3,w=0.5,rmax=1000")
    # rows after the onset are never touched even when the median range would fail rmax later
    far = tr.assign(range_m=np.where(tr.index > f + 2, 500.0, tr.range_m))
    lvf = wr.mirror(far, P, suppress=wr.parse_suppress("S13:k=3,w=0.5,rmax=1000"))[0]
    assert first_on(lvf) == f + 2
    assert (lvf[f + 2:] >= 1).sum() >= 1 and (lv[f + 2:] >= 1).all() == (lv0[f + 2:] >= 1).all()


# ---------------------------------------------------------------- S14
def test_s14_blocks_standstill_without_launch():
    tr = track(ego_v=0.5, ego_a=0.0)
    assert wr.mirror(tr, P)[0].max() >= 1
    assert run(tr, "S14:a=0.3").max() == 0
    assert run(tr, "S14:a=0.6").max() == 0


@pytest.mark.parametrize("v, a_val, a", [(0.5, 0.4, 0.3),      # launching (max along over the window >= a)
                                         (0.5, 0.3, 0.3),      # boundary: max == a is not < a
                                         (1.0, 0.0, 0.3),      # ego speed boundary: 1.0 is not < 1
                                         (5.0, 0.0, 0.3)])
def test_s14_no_block(v, a_val, a):
    tr = track(ego_v=v, ego_a=a_val)
    np.testing.assert_array_equal(run(tr, f"S14:a={a}"), wr.mirror(tr, P)[0])


def test_s14_speed_just_below_one_blocks_and_nan_ego_never_blocks():
    assert run(track(ego_v=0.99, ego_a=0.0), "S14:a=0.3").max() == 0
    tr = track(ego_v=0.5, ego_a=np.nan)
    np.testing.assert_array_equal(run(tr, "S14:a=0.3"), wr.mirror(tr, P)[0])
    tr = track(ego_v=np.nan, ego_a=0.0)
    np.testing.assert_array_equal(run(tr, "S14:a=0.3"), wr.mirror(tr, P)[0])


def test_s14_refire_after_launch():
    base = track(ego_v=0.5)
    lv0 = wr.mirror(base, P)[0]
    f = first_on(lv0)
    tr = base.assign(ego_along_mps2=np.where(base.index <= f, 0.0, 1.0))
    lv = run(tr, "S14:a=0.3")
    assert lv[f] == 0
    assert first_on(lv) == f + 1                       # the 1 s max now includes the launch row
    np.testing.assert_array_equal(lv[f + 1:], lv0[f + 1:])


def test_s14_window_is_one_second():
    base = track(ego_v=0.5, n=60)
    lv0 = wr.mirror(base, P)[0]
    f = first_on(lv0)
    old = base.assign(ego_along_mps2=np.where(base.index == f - 15, 2.0, 0.0))    # launch 1.5 s earlier: outside the window
    assert run(old, "S14:a=0.3")[f] == 0
    near = base.assign(ego_along_mps2=np.where(base.index == f - 9, 2.0, 0.0))    # 0.9 s earlier: inside
    assert run(near, "S14:a=0.3")[f] >= 1


def test_s14_needs_ego_column():
    with pytest.raises(ValueError):
        wr.mirror(track().drop(columns=["ego_along_mps2"]), P, suppress=wr.parse_suppress("S14:a=0.3"))


# ---------------------------------------------------------------- combination, CLI, byte identity
def test_combination_is_composition():
    tr = track(ego_v=0.5, ego_a=0.0)
    lv = run(tr, "S12:m=2;S13:k=3,w=0.5,rmax=1000;S14:a=0.3", road(tr, 0))
    assert lv.max() == 0                                    # S14 blocks
    tr2 = track(ego_v=5.0, ego_a=1.0)
    lv2 = run(tr2, "S12:m=2;S13:k=3,w=0.5,rmax=1000;S14:a=0.3", road(tr2, 0))
    assert first_on(lv2) == first_on(wr.mirror(tr2, P)[0]) + 2


def _make_run(root: Path, name: str, tr: pd.DataFrame) -> Path:
    d = root / name
    d.mkdir(parents=True)
    tr.drop(columns=["ego_speed_mps", "ego_along_mps2"]).to_csv(d / "tracks.csv", index=False)
    (d / "headless.json").write_text(json.dumps({"video": "T_x.mp4"}), encoding="utf-8")
    (d / "run.json").write_text(json.dumps({"settings": {"run_config": {}}}), encoding="utf-8")
    return d


def test_cli_all_three(tmp_path):
    runs, ego, rd = tmp_path / "runs", tmp_path / "ego", tmp_path / "road"
    tr = track(ego_v=3.0)
    _make_run(runs, "T_20261004_000000", tr)
    ego.mkdir()
    pd.DataFrame({"video_ms": range(0, 4000, 50), "speed_mps": 3.0, "along_mps2": 0.0}).to_csv(ego / "a73_20261004_000000.csv", index=False)
    (rd / "T_20261004_000000").mkdir(parents=True)
    road(tr, 1).to_csv(rd / "T_20261004_000000" / "road.csv", index=False)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"default": CAL}), encoding="utf-8")
    base = ["--runs", str(runs), "--variants", "base", "--ego-dir", str(ego), "--calib", str(cal), "--road-dir", str(rd)]
    assert wr.main([*base, "--out", str(tmp_path / "o1"), "--suppress", "S12:m=2"]) == 0
    assert pd.read_csv(tmp_path / "o1" / "base_T_20261004_000000_S12m2" / "tracks.csv").level.max() == 0
    assert wr.main([*base, "--out", str(tmp_path / "o2"), "--suppress", "S13:k=3,w=0.5,rmax=1000"]) == 0
    assert (tmp_path / "o2" / "base_T_20261004_000000_S13k3w0.5r1000" / "tracks.csv").is_file()
    assert wr.main([*base, "--out", str(tmp_path / "o3"), "--suppress", "S14:a=0.3"]) == 0
    assert (tmp_path / "o3" / "base_T_20261004_000000_S14a0.3" / "tracks.csv").is_file()
    with pytest.raises(SystemExit):                          # S12 without --road-dir
        wr.main(["--runs", str(runs), "--out", str(tmp_path / "o4"), "--suppress", "S12:m=2", "--ego-dir", str(ego), "--calib", str(cal)])
    with pytest.raises(SystemExit):                          # S14 without --ego-dir
        wr.main(["--runs", str(runs), "--out", str(tmp_path / "o5"), "--suppress", "S14:a=0.3"])
    empty = tmp_path / "noroad"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):                   # fail closed when a run has no road.csv
        wr.main(["--runs", str(runs), "--out", str(tmp_path / "o6"), "--suppress", "S12:m=2", "--ego-dir", str(ego),
                 "--calib", str(cal), "--road-dir", str(empty)])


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


def test_all_off_byte_identical_to_head(tmp_path):
    """Without S12 / S13 / S14 the outputs equal the pre-amendment-59 module (HEAD): plain, S2, S9 and S2+S6 runs, every output file."""
    head = _head_module(tmp_path)
    if hasattr(head, "S12_WIN_S"):
        pytest.skip("HEAD already contains amendment 59")
    runs = tmp_path / "runs"
    for i, x in enumerate((-3.0, 3.0)):
        _make_run(runs, f"T_2026100{i}_000000", track(x, tid=i + 1))
    ego = tmp_path / "ego"
    ego.mkdir()
    for i in range(2):
        pd.DataFrame({"video_ms": range(0, 4000, 100), "speed_mps": 8.0, "along_mps2": 0.0}).to_csv(ego / f"a73_2026100{i}_000000.csv", index=False)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"default": CAL}), encoding="utf-8")
    for tag, extra in (("plain", []), ("s2", ["--suppress", "S2:v_min_kmh=20", "--ego-dir", str(ego)]),
                       ("s9", ["--suppress", "S9:m=9,hw=1.0", "--ego-dir", str(ego), "--calib", str(cal)]),
                       ("s26", ["--suppress", "S2:v_min_kmh=5;S6:v_stop_kmh=10,rep_s=10", "--ego-dir", str(ego)])):
        assert head.main(["--runs", str(runs), "--out", str(tmp_path / f"h_{tag}"), *extra]) == 0
        assert wr.main(["--runs", str(runs), "--out", str(tmp_path / f"n_{tag}"), *extra]) == 0
        old = sorted(p.relative_to(tmp_path / f"h_{tag}") for p in (tmp_path / f"h_{tag}").rglob("*") if p.is_file())
        new = sorted(p.relative_to(tmp_path / f"n_{tag}") for p in (tmp_path / f"n_{tag}").rglob("*") if p.is_file())
        assert old == new and old
        for rel in old:
            assert (tmp_path / f"h_{tag}" / rel).read_bytes() == (tmp_path / f"n_{tag}" / rel).read_bytes(), (tag, rel)
