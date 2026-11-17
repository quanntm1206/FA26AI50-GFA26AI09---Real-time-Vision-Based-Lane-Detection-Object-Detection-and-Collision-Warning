"""Tests of scripts/eval/lane_layer_a.py: lines.txt parsing, G3_frame on the 1640x590 crop and the CLI on tiny synthetic folders (numpy only)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import lane_layer_a as la  # noqa: E402

# vertical lanes covering y 300..590 (y_ref = 0.85 * 590 = 501.5 is inside); tolerance = 0.04 * 1640 = 65.6 px
LEFT500 = "500 590 500 300"
LEFT560 = "560 590 560 300"      # +60 px: agrees
LEFT570 = "570 590 570 300"      # +70 px: disagrees
RIGHT1100 = "1100 590 1100 300"


def lanes(*texts):
    return la.lines_txt_to_lanes("\n".join(texts) + "\n")


# ---- lines_txt_to_lanes

def test_lines_txt_to_lanes_two_lanes():
    out = la.lines_txt_to_lanes("10 500 20 400\n30.5 590 40.5 300 50.5 200\n")
    assert len(out) == 2
    np.testing.assert_array_equal(out[0], [[10, 500], [20, 400]])
    np.testing.assert_array_equal(out[1], [[30.5, 590], [40.5, 300], [50.5, 200]])


def test_lines_txt_to_lanes_sorts_by_y_descending():
    out = la.lines_txt_to_lanes("20 400 10 500")
    np.testing.assert_array_equal(out[0], [[10, 500], [20, 400]])


def test_lines_txt_to_lanes_empty_blank_crlf_and_single_point():
    assert la.lines_txt_to_lanes("") == []
    assert la.lines_txt_to_lanes(None) == []
    assert la.lines_txt_to_lanes("\n  \n\r\n") == []
    assert la.lines_txt_to_lanes("5 5\n") == []                       # one point is not a lane
    out = la.lines_txt_to_lanes("1 10 2 5 \r\n\r\n3 20 4 8\r\n")
    assert [len(x) for x in out] == [2, 2]
    np.testing.assert_array_equal(out[1], [[3, 20], [4, 8]])


def test_lines_txt_to_lanes_odd_count_raises():
    with pytest.raises(ValueError, match="line 2"):
        la.lines_txt_to_lanes("1 2 3 4\n1 2 3\n")


def test_lines_txt_to_lanes_not_a_number_raises():
    with pytest.raises(ValueError):
        la.lines_txt_to_lanes("1 2 a 4\n")


# ---- list_to_relpaths / has_test_word

def test_list_to_relpaths():
    text = "/driver_23_30frame/05171102_0766.MP4/00020.jpg\n\n/d/c.MP4/00050.jpg 1 1 0 0\n"
    assert la.list_to_relpaths(text) == ["driver_23_30frame/05171102_0766.MP4/00020.lines.txt", "d/c.MP4/00050.lines.txt"]
    assert la.list_to_relpaths("") == []


def test_has_test_word():
    assert la.has_test_word("E:/x/list/test.txt")
    assert la.has_test_word("E:/x/list/CULane_test_split.txt")
    assert not la.has_test_word("E:/x/list/val.txt")
    assert not la.has_test_word("E:/x/list/latest.txt")
    assert not la.has_test_word("E:/test/list/val.txt")             # only the file name is checked


# ---- score_images (G3_frame on the 1640x590 crop)

def test_score_same_lanes_agree():
    s = lanes(LEFT500, RIGHT1100)
    assert la.score_images([s], [s]) == [{"left": True, "right": True, "agree": True}]


def test_score_tolerance_is_4_percent_of_1640():
    s = lanes(LEFT500, RIGHT1100)
    assert la.score_images([s], [lanes(LEFT560, RIGHT1100)])[0]["agree"] is True       # 60 <= 65.6
    r = la.score_images([s], [lanes(LEFT570, RIGHT1100)])[0]                            # 70 > 65.6
    assert r == {"left": False, "right": True, "agree": False}


def test_score_one_side_missing_disagrees_both_missing_agrees():
    s = lanes(LEFT500, RIGHT1100)
    assert la.score_images([s], [lanes(LEFT500)])[0] == {"left": True, "right": False, "agree": False}
    assert la.score_images([[]], [[]])[0] == {"left": True, "right": True, "agree": True}
    assert la.score_images([s], [[]])[0] == {"left": False, "right": False, "agree": False}


def test_score_lane_not_reaching_y_ref_is_not_an_ego_lane():
    short = lanes("500 400 500 100")                                 # y 100..400, y_ref 501.5 is outside
    assert la.score_images([short], [[]])[0]["agree"] is True        # student has no ego lane either: both absent
    assert la.score_images([lanes(LEFT500)], [short])[0]["left"] is False


def test_score_length_mismatch_raises():
    with pytest.raises(ValueError):
        la.score_images([[]], [[], []])


# ---- bootstrap_ci / layer_a

def test_bootstrap_constant_flags_give_degenerate_ci():
    assert la.bootstrap_ci(np.ones(30)) == [[1.0, 1.0]]
    assert la.bootstrap_ci(np.zeros((30, 2))) == [[0.0, 0.0], [0.0, 0.0]]


def test_bootstrap_empty_is_none():
    assert la.bootstrap_ci(np.zeros((0, 3))) is None


def test_bootstrap_half_ones_brackets_the_mean_and_is_deterministic():
    flags = np.array([1] * 50 + [0] * 50)
    ci = la.bootstrap_ci(flags, n_boot=500)
    lo, hi = ci[0]
    assert 0.35 < lo < 0.5 < hi < 0.65
    assert la.bootstrap_ci(flags, n_boot=500) == ci
    assert la.bootstrap_ci(np.stack([flags, flags], 1), n_boot=500) == [ci[0], ci[0]]    # columns share the resamples


def test_layer_a_rates_and_keys():
    rows = [{"left": True, "right": True, "agree": True}, {"left": False, "right": True, "agree": False},
            {"left": True, "right": False, "agree": False}, {"left": True, "right": True, "agree": True}]
    r = la.layer_a(rows)
    assert (r["n"], r["agree_rate"], r["left_rate"], r["right_rate"]) == (4, 0.5, 0.75, 0.75)
    assert set(r["ci95"]) == {"agree_rate", "left_rate", "right_rate"}
    assert r["ci95"]["agree_rate"][0] <= 0.5 <= r["ci95"]["agree_rate"][1]


def test_layer_a_no_rows():
    r = la.layer_a([])
    assert r["n"] == 0 and r["agree_rate"] is None
    assert r["ci95"] == {"agree_rate": None, "left_rate": None, "right_rate": None}


# ---- CLI on synthetic folders

IMAGES = ["d/a.MP4/00020", "d/a.MP4/00050", "d/b.MP4/00020", "d/b.MP4/00050"]


def put(root, stem, text):
    p = Path(root) / f"{stem}.lines.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def make_case(tmp_path):
    list_path = tmp_path / "val.txt"
    list_path.write_text("".join(f"/{s}.jpg\n" for s in IMAGES), encoding="utf-8")
    stu, tea = tmp_path / "stu", tmp_path / "tea"
    both = f"{LEFT500}\n{RIGHT1100}\n"
    put(stu, IMAGES[0], both); put(tea, IMAGES[0], both)                                   # agree
    put(stu, IMAGES[1], both); put(tea, IMAGES[1], f"{LEFT570}\n{RIGHT1100}\n")            # left disagrees
    put(stu, IMAGES[2], both); put(tea, IMAGES[2], f"{LEFT500}\n")                         # right disagrees
    put(stu, IMAGES[3], ""); put(tea, IMAGES[3], "")                                       # both empty: agrees
    return list_path, stu, tea


def run(tmp_path, list_path, stu, tea, *extra):
    out = tmp_path / "out" / "lane_layer_a.json"
    code = la.main(["--student-dir", str(stu), "--teacher-dir", str(tea), "--list", str(list_path), "--out", str(out), *extra])
    return code, out


def test_cli_end_to_end(tmp_path, capsys):
    list_path, stu, tea = make_case(tmp_path)
    code, out = run(tmp_path, list_path, stu, tea)
    assert code == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert (d["n"], d["agree_rate"], d["left_rate"], d["right_rate"]) == (4, 0.5, 0.75, 0.75)
    assert d["n_missing_student"] == 0 and d["n_missing_teacher"] == 0
    assert d["n_images_no_lanes_in_both"] == 1
    assert d["n_list_is_expected_val"] is False                      # 4 images, not the 9,675 of VAL
    for m in ("agree_rate", "left_rate", "right_rate"):
        lo, hi = d["ci95"][m]
        assert lo <= d[m] <= hi
    p = d["params"]
    assert (p["img_w"], p["img_h"], p["crop_top"], p["crop_h"]) == (1640, 590, 0, 590)
    assert (p["y_ref_frac"], p["tol_frac_w"], p["step"]) == (0.85, 0.04, 10)
    assert (p["bootstrap_n"], p["bootstrap_seed"], p["bootstrap_unit"]) == (2000, 17, "image")
    assert out.read_text(encoding="utf-8").startswith("{\n \"")      # indent 1
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["agree_rate"] == 0.5 and line["n"] == 4


def test_cli_teacher_dir_absent_exits_3_and_writes_nothing(tmp_path, capsys):
    list_path, stu, _ = make_case(tmp_path)
    code, out = run(tmp_path, list_path, stu, tmp_path / "no_such_clrnet_dir")
    assert code == 3
    assert not out.exists()
    assert "CLRNet VAL predictions not found" in capsys.readouterr().err


def test_cli_teacher_dir_without_lines_txt_exits_3(tmp_path):
    list_path, stu, _ = make_case(tmp_path)
    empty = tmp_path / "empty_teacher"
    empty.mkdir()
    (empty / "readme.txt").write_text("x", encoding="utf-8")
    code, out = run(tmp_path, list_path, stu, empty)
    assert code == 3 and not out.exists()


def test_cli_missing_teacher_file_exits_2_unless_missing_as_empty(tmp_path):
    list_path, stu, tea = make_case(tmp_path)
    (tea / f"{IMAGES[3]}.lines.txt").unlink()
    code, out = run(tmp_path, list_path, stu, tea)
    assert code == 2 and not out.exists()
    code, out = run(tmp_path, list_path, stu, tea, "--missing-as-empty")
    assert code == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["n_missing_teacher"] == 1 and d["agree_rate"] == 0.5    # student file is empty too: agrees


def test_cli_missing_student_dir_exits_2(tmp_path):
    list_path, _, tea = make_case(tmp_path)
    code, out = run(tmp_path, list_path, tmp_path / "no_student", tea)
    assert code == 2 and not out.exists()


def test_cli_refuses_test_list(tmp_path, capsys):
    _, stu, tea = make_case(tmp_path)
    test_list = tmp_path / "test.txt"
    test_list.write_text("".join(f"/{s}.jpg\n" for s in IMAGES), encoding="utf-8")
    code, out = run(tmp_path, test_list, stu, tea)
    assert code == 2 and not out.exists()
    assert "test" in capsys.readouterr().err


def test_cli_malformed_prediction_exits_2(tmp_path):
    list_path, stu, tea = make_case(tmp_path)
    put(stu, IMAGES[0], "1 2 3\n")
    code, out = run(tmp_path, list_path, stu, tea)
    assert code == 2 and not out.exists()
