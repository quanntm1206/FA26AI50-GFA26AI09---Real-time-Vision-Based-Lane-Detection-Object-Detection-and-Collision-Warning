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
