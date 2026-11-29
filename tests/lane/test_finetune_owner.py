"""amendment_56a: finetune_student_a73.py --owner / --owner-repeat (duplicate rule); needs torch + torchvision (WSL training venv)."""
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("cv2")

LANE = Path(__file__).resolve().parents[2] / "scripts" / "lane"
sys.path.insert(0, str(LANE))
spec = importlib.util.spec_from_file_location("finetune_student_a73", LANE / "finetune_student_a73.py")
FT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FT)


def test_drop_owner_duplicates_same_session_within_one_frame():
    items = [{"session": "s1", "video_ms": 1000}, {"session": "s1", "video_ms": 1033}, {"session": "s1", "video_ms": 1034},
             {"session": "s2", "video_ms": 1000}]
    keep, n = FT.drop_owner_duplicates(items, [{"session": "s1", "video_ms": 1000}])
    assert n == 2 and keep == [items[2], items[3]]


def test_owner_off_adds_no_owner_args():
    ap_src = (LANE / "finetune_student_a73.py").read_text(encoding="utf-8")
    assert '"--owner-repeat", type=int, default=0' in ap_src


def _write_rows(path, rows):
    import json
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_parse_extra_windows_path_and_ratio():
    assert FT.parse_extra("E:/week_runs/a57/carla_labels/labels.jsonl:0.5") == (Path("E:/week_runs/a57/carla_labels/labels.jsonl"), 0.5)
    for bad in ("nocolon", "x.jsonl:0", "x.jsonl:-1"):
        with pytest.raises(ValueError):
            FT.parse_extra(bad)


def test_extra_rows_exclude_val_and_heldout(tmp_path):
    rows = [{"img": f"i{k}.jpg", "val": v, "split": sp, "slots": [None] * 4}
            for k, (v, sp) in enumerate([(False, "train"), (True, "train"), (False, "heldout"), (False, "train")])]
    _write_rows(tmp_path / "labels.jsonl", rows)
    ds = FT.A73Rows(tmp_path, 100, train=True, val=False, labels=tmp_path / "labels.jsonl", exclude_heldout=True)
    assert [r["img"] for r in ds.items] == ["i0.jpg", "i3.jpg"]
    # default behaviour (A73 / owner rows): split is ignored, only val matters
    assert len(FT.A73Rows(tmp_path, 100, train=True, val=False).items) == 3


def test_draw_indices_seeded_count_and_replacement():
    import random
    random.seed(5); a = FT.draw_indices(10, 4)
    random.seed(5); b = FT.draw_indices(10, 4)
    assert a == b and len(set(a)) == 4
    random.seed(5); c = FT.draw_indices(3, 8)
    assert len(c) == 8 and set(c) <= {0, 1, 2}


def test_extra_off_keeps_args_json_keys():
    src = (LANE / "finetune_student_a73.py").read_text(encoding="utf-8")
    assert 'if k != "extra" or v' in src and '"--extra", action="append", default=None' in src
