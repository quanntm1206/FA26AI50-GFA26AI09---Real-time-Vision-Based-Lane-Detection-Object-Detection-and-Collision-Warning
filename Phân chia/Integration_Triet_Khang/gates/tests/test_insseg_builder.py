"""Synthetic Scalabel polygon labels -> YOLO-seg pack (format test only; real data is placed by the user)."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL.Image")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dataset"))
import build_bdd100k_insseg_yolo_pack_v1 as B  # noqa: E402


def _src(tmp: Path) -> Path:
    src = tmp / "src"
    for split, names in (("train", ["a.jpg", "b.jpg"]), ("val", ["c.jpg"])):
        d = src / "images" / "10k" / split
        d.mkdir(parents=True)
        frames = []
        for n in names:
            PIL.new("RGB", (100, 50)).save(d / n)
            frames.append({"name": n, "labels": [
                {"id": "1", "category": "car", "attributes": {}, "poly2d": [{"vertices": [[10, 10], [50, 10], [50, 40]], "types": "LLL", "closed": True}]},
                {"id": "2", "category": "caravan", "attributes": {}, "poly2d": [{"vertices": [[1, 1], [2, 1], [2, 2]], "types": "LLL", "closed": True}]},
                {"id": "3", "category": "pedestrian", "attributes": {"crowd": True}, "poly2d": [{"vertices": [[1, 1], [2, 1], [2, 2]], "types": "LLL", "closed": True}]},
            ]})
        lab = src / "labels" / "ins_seg" / "polygons"
        lab.mkdir(parents=True, exist_ok=True)
        (lab / f"ins_seg_{split}.json").write_text(json.dumps(frames), encoding="utf-8")
    return src


def test_builder_writes_yolo_seg_pack(tmp_path):
    src, out = _src(tmp_path), tmp_path / "pack.zip"
    info = B.build(src, out, check_only=False)
    assert info["counts"] == {"train": 2, "val": 1}
    with zipfile.ZipFile(out) as z:
        lab = z.read("bdd100k_insseg_yolo/labels/train/a.txt").decode().strip().split()
        man = json.loads(z.read("bdd100k_insseg_yolo/PACK_MANIFEST.json"))
    assert lab[0] == "2" and lab[1:3] == ["0.100000", "0.200000"]      # car id 2, x/w, y/h normalised
    assert man["skipped"] == {"category:caravan": 3, "crowd_or_ignore": 3}
    assert json.loads(out.with_suffix(".zip.sha256.json").read_text())["sha256"]
    with pytest.raises(SystemExit):
        B.build(src, out, check_only=False)                             # never overwrites


def test_check_only_writes_nothing(tmp_path):
    src, out = _src(tmp_path), tmp_path / "pack.zip"
    res = B.build(src, out, check_only=True)
    assert res["check_only"] and not out.exists()
