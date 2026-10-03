"""Derived-instance builder: connected components per class, class mapping, YOLO-seg lines, pack layout."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dataset"))
import build_bdd100k_insseg_from_semantic_v1 as B  # noqa: E402


def _sem():
    s = np.full((60, 100), 0, np.uint8)       # road
    s[10:20, 10:30] = 13                      # car A
    s[10:20, 50:70] = 13                      # car B (separate component)
    s[30:50, 80:90] = 11                      # person
    s[55:57, 0:3] = 18                        # tiny bicycle (6 px) -> dropped
    s[0:5, 0:5] = 255                         # ignore
    return s


def test_components_become_instances_with_pack_ids():
    inst = B.instances_from_semantic(_sem(), min_area=10)
    cls = sorted(c for c, _ in inst)
    assert cls == [0, 2, 2]                   # person->0 pedestrian, two cars->2, tiny bicycle dropped


def test_build_pack(tmp_path):
    imgs, seg = tmp_path / "bdd100k_images_10k.zip", tmp_path / "bdd100k_seg_maps.zip"
    with zipfile.ZipFile(imgs, "w") as z:
        for sp in ("train", "val"):
            z.writestr(f"10k/{sp}/x{sp}.jpg", cv2.imencode(".jpg", np.zeros((60, 100, 3), np.uint8))[1].tobytes())
        z.writestr("10k/test/t.jpg", b"x")
    with zipfile.ZipFile(seg, "w") as z:
        for sp in ("train", "val"):
            z.writestr(f"labels/{sp}/x{sp}_train_id.png", cv2.imencode(".png", _sem())[1].tobytes())
    out = tmp_path / "bdd100k_insseg_yolo_v1.zip"
    info = B.build(imgs, seg, out, min_area=10)
    assert info["counts"] == {"train": 1, "val": 1} and info["instances"]["car"] == 4
    with zipfile.ZipFile(out) as z:
        lines = z.read("bdd100k_insseg_yolo/labels/train/xtrain.txt").decode().splitlines()
        man = json.loads(z.read("bdd100k_insseg_yolo/PACK_MANIFEST.json"))
        assert not any("test" in n for n in z.namelist())
    assert len(lines) == 3 and all(len(l.split()) >= 7 and len(l.split()) % 2 == 1 for l in lines)
    assert "DERIVED" in man["label_source"]
    with pytest.raises(SystemExit):
        B.build(imgs, seg, out, min_area=10)  # never overwrites
