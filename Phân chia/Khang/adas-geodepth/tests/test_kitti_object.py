import math

import pytest

from geodepth.data.kitti_object import nearest_footprint, read_calib, read_labels

CALIB = """P0: 7.070493e+02 0 6.040814e+02 0 0 7.070493e+02 1.805066e+02 0 0 0 1 0
P1: 7.070493e+02 0 6.040814e+02 -3.797842e+02 0 7.070493e+02 1.805066e+02 0 0 0 1 0
P2: 7.070493e+02 0 6.040814e+02 4.575831e+01 0 7.070493e+02 1.805066e+02 -3.454157e-01 0 0 1 4.981016e-03
P3: 7.070493e+02 0 6.040814e+02 -3.341081e+02 0 7.070493e+02 1.805066e+02 2.330660e+00 0 0 1 3.201153e-03
R0_rect: 1 0 0 0 1 0 0 0 1
Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0
Tr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0
"""


def test_read_calib(tmp_path):
    p = tmp_path / "c.txt"
    p.write_text(CALIB)
    c = read_calib(p)
    assert math.isclose(c.fx, 707.0493) and math.isclose(c.cy, 180.5066)
    assert c.P2.shape == (3, 4) and "7.070493e+02" in c.key


def test_read_labels_skips_dontcare(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("Car 0.00 0 -1.58 587.0 173.3 614.1 200.1 1.65 1.67 3.64 -0.65 1.71 46.70 -1.59\n"
                 "DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10\n")
    rows = read_labels(p)
    assert len(rows) == 1 and rows[0]["kitti_class"] == "Car"
    assert rows[0]["hwl"] == [1.65, 1.67, 3.64] and rows[0]["xyz"] == [-0.65, 1.71, 46.70]


def test_nearest_footprint_facing_camera():
    # ry = -pi/2: length along z; nearest corner z = 20 - 4/2 = 18
    z, lat = nearest_footprint([0.0, 1.6, 20.0], [1.5, 1.8, 4.0], -math.pi / 2)
    assert math.isclose(z, 18.0, abs_tol=1e-6) and math.isclose(lat, 0.0, abs_tol=1e-6)


def test_nearest_footprint_side_on():
    # ry = 0: length along x, width along z; nearest z = 10 - 1.8/2
    z, _ = nearest_footprint([3.0, 1.6, 10.0], [1.5, 1.8, 4.0], 0.0)
    assert math.isclose(z, 9.1, abs_tol=1e-6)


def _write_tiny_png(path, size=(32, 16)):
    from PIL import Image
    Image.new("RGB", size, color=(10, 20, 30)).save(path)


def _minimal_cfg():
    return {"eval_subset": {"classes": ["Car"], "max_truncation": 0.5, "max_occlusion": 2}}


CALIB_B = """P0: 1 0 0 0 0 1 0 0 0 0 1 0
P1: 1 0 0 0 0 1 0 0 0 0 1 0
P2: 7.000000e+02 0 6.000000e+02 0 0 7.000000e+02 1.800000e+02 0 0 0 1 0
P3: 1 0 0 0 0 1 0 0 0 0 1 0
R0_rect: 1 0 0 0 1 0 0 0 1
Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0
Tr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0
"""

LABEL = "Car 0.00 0 -1.58 10.0 10.0 40.0 40.0 1.65 1.67 3.64 -0.65 1.71 46.70 -1.59\n"

def test_build_object_table_calib_group_matches_read(tmp_path):
    from geodepth.data.kitti_object import build_object_table

    root = tmp_path / "kitti"
    for d in ("label_2", "calib", "image_2"):
        (root / "training" / d).mkdir(parents=True)
    # three samples, two calib groups (000000/000001 share CALIB, 000002 uses CALIB_B)
    for sid, calib, size in (
        ("000000", CALIB, (64, 32)),
        ("000001", CALIB, (64, 32)),
        ("000002", CALIB_B, (80, 40)),
    ):
        (root / "training" / "label_2" / f"{sid}.txt").write_text(LABEL)
        (root / "training" / "calib" / f"{sid}.txt").write_text(calib)
        _write_tiny_png(root / "training" / "image_2" / f"{sid}.png", size=size)
    cfg = _minimal_cfg()
    read_rows = build_object_table(root, cfg, image_size_mode="read")
    group_rows = build_object_table(root, cfg, image_size_mode="calib_group")
    by_id = lambda rows: {r["sample_id"]: (r["img_w"], r["img_h"]) for r in rows}
    assert by_id(read_rows) == by_id(group_rows) == {
        "000000": (64, 32), "000001": (64, 32), "000002": (80, 40),
    }


def test_build_object_table_calib_group_missing_image_raises(tmp_path):
    from geodepth.data.kitti_object import build_object_table

    root = tmp_path / "kitti"
    for d in ("label_2", "calib", "image_2"):
        (root / "training" / d).mkdir(parents=True)
    (root / "training" / "label_2" / "000000.txt").write_text(LABEL)
    (root / "training" / "calib" / "000000.txt").write_text(CALIB)
    # no PNG written
    with pytest.raises(RuntimeError, match="calib groups with no image"):
        build_object_table(root, _minimal_cfg(), image_size_mode="calib_group")
