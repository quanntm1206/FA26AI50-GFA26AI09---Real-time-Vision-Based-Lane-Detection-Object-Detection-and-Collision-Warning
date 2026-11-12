"""Tests for sus_score.py. All rows below are SYNTHETIC, for testing only."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sus_score as ss  # noqa: E402

BEST = [5, 1] * 5   # odd=5 -> 4 each, even=1 -> 4 each => 40*2.5 = 100
WORST = [1, 5] * 5  # => 0


def make_row(pid="SYN1", sus=None, csat="4", **over):
    sus = sus or [3] * 10
    row = {"participant_id": pid, "csat": csat}
    row.update({f"sus_{i + 1}": str(v) for i, v in enumerate(sus)})
    for k in range(1, 6):
        row[f"t{k}_success"] = "1"
        row[f"t{k}_time_s"] = "30"
    row.update(over)
    return row


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ss.REQUIRED_COLS + ["biggest_problem", "suggestion"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_all_threes_is_50():
    assert ss.sus_score([3] * 10) == 50.0


def test_best_and_worst():
    assert ss.sus_score(BEST) == 100.0
    assert ss.sus_score(WORST) == 0.0


def test_reversed_items_handled():
    # all 5s: odd items give 4 each (20), even items give 0 -> 50
    assert ss.sus_score([5] * 10) == 50.0
    # all 1s: odd give 0, even give 4 each (20) -> 50
    assert ss.sus_score([1] * 10) == 50.0
    # only item 2 (even) changes 3 -> 1: contribution 2 -> 4, +2 raw -> +5 points
    items = [3] * 10
    items[1] = 1
    assert ss.sus_score(items) == 55.0
    # only item 1 (odd) changes 3 -> 5: contribution 2 -> 4, +2 raw -> 55
    items = [3] * 10
    items[0] = 5
    assert ss.sus_score(items) == 55.0


@pytest.mark.parametrize("bad", [0, 6, -1, 2.5])
def test_invalid_item_rejected(bad):
    items = [3] * 10
    items[4] = bad
    with pytest.raises(ValueError):
        ss.sus_score(items)


def test_wrong_item_count_rejected():
    with pytest.raises(ValueError):
        ss.sus_score([3] * 9)


def test_parse_row_rejects_bad_values():
    for over in ({"sus_3": "7"}, {"csat": "0"}, {"t1_success": "2"},
                 {"t2_time_s": "-5"}, {"sus_1": ""}, {"t1_time_s": "abc"}):
        with pytest.raises(ValueError):
            ss.parse_row(make_row(**over))


def test_grade():
    assert ss.grade(50) == "F"
    assert ss.grade(68) == "C"
    assert ss.grade(85) == "A+"
    assert ss.grade(100) == "A+"


def test_bootstrap_seeded_and_bounded():
    v = [50.0, 60.0, 70.0, 80.0]
    a = ss.bootstrap_ci(v, seed=1, n_boot=500)
    assert a == ss.bootstrap_ci(v, seed=1, n_boot=500)
    assert min(v) <= a[0] <= a[1] <= max(v)


def test_summary_values():
    rows = [ss.parse_row(make_row("S1", BEST, csat="5")),
            ss.parse_row(make_row("S2", WORST, csat="2", t1_success="0", t1_time_s="90")),
            ss.parse_row(make_row("S3", [3] * 10, csat="4", t1_time_s="50"))]
    s = ss.summarize(rows, seed=7, n_boot=500)
    assert s["n_valid"] == 3
    assert s["sus"]["mean"] == 50.0
    assert s["csat"]["n_satisfied_4_5"] == 2
    assert s["tasks"]["t1"]["success_rate"] == pytest.approx(2 / 3)
    # S2 failed t1, so its 90 s is excluded; median of [30, 50] = 40
    assert s["tasks"]["t1"]["median_time_s_successes"] == 40.0
    assert s["tasks"]["t2"]["median_time_s_successes"] == 30.0


def test_main_refuses_with_no_valid_rows(tmp_path, capsys):
    p = tmp_path / "in.csv"
    write_csv(p, [make_row(sus_1="9")])
    assert ss.main([str(p), "--out", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out" / "uat_summary.json").exists()


def test_main_empty_template_refuses(tmp_path):
    p = tmp_path / "in.csv"
    write_csv(p, [])
    assert ss.main([str(p), "--out", str(tmp_path / "out")]) == 2


def test_main_writes_outputs_and_skips_invalid(tmp_path, capsys):
    p = tmp_path / "in.csv"
    write_csv(p, [make_row("A"), make_row("B", csat="9")])
    assert ss.main([str(p), "--out", str(tmp_path / "out"), "--boot", "200"]) == 0
    data = json.loads((tmp_path / "out" / "uat_summary.json").read_text(encoding="utf-8"))
    assert data["n_valid"] == 1 and len(data["rejected_rows"]) == 1
    assert (tmp_path / "out" / "uat_summary.md").exists()
    assert "n = 1 valid" in capsys.readouterr().out


def test_missing_columns_exit(tmp_path):
    p = tmp_path / "in.csv"
    p.write_text("participant_id,csat\nx,3\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        ss.load(p)
