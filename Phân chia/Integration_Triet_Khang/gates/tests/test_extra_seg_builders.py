"""Cityscapes + nuImages YOLO-seg pack builders: label decoding, class mapping, skips, pack layout (synthetic data only)."""
from __future__ import annotations

import base64
import json
import sys
import zipfile
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dataset"))
import build_cityscapes_insseg_yolo_v1 as CS  # noqa: E402
import build_nuimages_insseg_yolo_v1 as NI  # noqa: E402


def _encode(mask: np.ndarray) -> dict:
    """Binary mask -> nuImages-style RLE dict (column-major runs starting with 0, COCO string, base64)."""
    flat = mask.T.reshape(-1)
    cnts, cur, run = [], 0, 0
    for v in flat:
        if v == cur:
            run += 1
        else:
            cnts.append(run)
            cur, run = v, 1
    cnts.append(run)
    return {"size": list(mask.shape), "counts": base64.b64encode(NI.rle_counts_to_string(cnts)).decode()}


def test_coco_rle_string_codec():
    assert NI.rle_counts_to_string([1, 2, 1]) == b"121"
    for cnts in ([0, 5, 3, 2, 1, 7], [100000, 3, 99990, 7, 1, 1], [4, 40, 2, 300, 1]):
        assert NI.rle_counts_from_string(NI.rle_counts_to_string(cnts)) == cnts


def test_mask_decode_round_trip_column_major():
    m = np.zeros((7, 11), np.uint8)
    m[1:4, 2:9] = 1
    m[5, 0] = 1
    m[6, 10] = 1
    assert (NI.mask_decode(_encode(m)) == m).all()
    with pytest.raises(ValueError):
        NI.mask_decode({"size": [7, 12], "counts": _encode(m)["counts"]})


def _ids():
    ids = np.full((64, 128), 7, np.int32)             # road (labelId 7)
    ids[5:20, 5:40] = 26 * 1000 + 0                   # car #0
    ids[5:20, 60:90] = 26 * 1000 + 1                  # car #1
    ids[30:60, 100:110] = 24 * 1000 + 0               # person #0
    ids[40:50, 10:30] = 26                            # cargroup (no instance id) -> skipped
    ids[40:50, 40:60] = 30 * 1000 + 0                 # trailer -> skipped
    ids[62:64, 0:2] = 33 * 1000 + 0                   # 4 px bicycle -> dropped
    return ids


def test_cityscapes_instances_mapping_and_skips():
    from collections import Counter
    notes = Counter()
    found = CS.instances_from_ids(_ids().astype(np.int64), 10, notes)
    assert sorted(c for c, _ in found) == [0, 2, 2]
    assert notes["skipped_group_regions"] == 1 and notes["skipped_trailer"] == 1 and notes["dropped_small"] == 1


def test_cityscapes_build_pack(tmp_path):
    imgs, gt = tmp_path / "leftImg8bit_trainvaltest.zip", tmp_path / "gtFine_trainvaltest.zip"
    png = cv2.imencode(".png", np.zeros((64, 128, 3), np.uint8))[1].tobytes()
    ids_png = cv2.imencode(".png", _ids().astype(np.uint16))[1].tobytes()
    with zipfile.ZipFile(imgs, "w") as zi, zipfile.ZipFile(gt, "w") as zg:
        for split in ("train", "val", "test"):
            zi.writestr(f"leftImg8bit/{split}/aachen/aachen_000000_00001{len(split)}_leftImg8bit.png", png)
            zg.writestr(f"gtFine/{split}/aachen/aachen_000000_00001{len(split)}_gtFine_instanceIds.png", ids_png)
    out = tmp_path / "cityscapes_insseg_yolo_v1.zip"
    info = CS.build(imgs, gt, out, min_area=10)
    assert info["counts"] == {"train": 1, "val": 1} and info["instances"] == {"car": 4, "pedestrian": 2}
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        man = json.loads(z.read("cityscapes_insseg_yolo/PACK_MANIFEST.json"))
        lines = z.read("cityscapes_insseg_yolo/labels/train/aachen_000000_000015.txt").decode().splitlines()
        assert z.read("cityscapes_insseg_yolo/images/train/aachen_000000_000015.png") == png   # byte-for-byte
    assert not any("/test/" in n for n in names) and "OFFICIAL" in man["label_source"]
    assert len(lines) == 3 and all(len(l.split()) >= 7 and len(l.split()) % 2 == 1 for l in lines)
    with pytest.raises(SystemExit):
        CS.build(imgs, gt, out, min_area=10)


def _nuimages(root: Path) -> None:
    h, w = 90, 160
    cats = [{"token": "c_car", "name": "vehicle.car"}, {"token": "c_ped", "name": "human.pedestrian.adult"},
            {"token": "c_trl", "name": "vehicle.trailer"}, {"token": "c_cone", "name": "movable_object.trafficcone"}]
    for version, tag in (("v1.0-train", "tr"), ("v1.0-val", "va")):
        (root / version).mkdir(parents=True)
        car = np.zeros((h, w), np.uint8)
        car[20:50, 30:90] = 1
        ped = np.zeros((h, w), np.uint8)
        ped[10:80, 120:130] = 1
        sds = [{"token": f"sd_{tag}", "filename": f"samples/CAM_FRONT/{tag}_key.jpg", "is_key_frame": True, "width": w, "height": h},
               {"token": f"sw_{tag}", "filename": f"sweeps/CAM_FRONT/{tag}_sweep.jpg", "is_key_frame": False, "width": w, "height": h}]
        anns = [{"token": f"a1{tag}", "sample_data_token": f"sd_{tag}", "category_token": "c_car", "mask": _encode(car)},
                {"token": f"a2{tag}", "sample_data_token": f"sd_{tag}", "category_token": "c_ped", "mask": _encode(ped)},
                {"token": f"a3{tag}", "sample_data_token": f"sd_{tag}", "category_token": "c_trl", "mask": _encode(car)},
                {"token": f"a4{tag}", "sample_data_token": f"sd_{tag}", "category_token": "c_cone", "mask": None},
                {"token": f"a5{tag}", "sample_data_token": f"sd_{tag}", "category_token": "c_car", "mask": None}]
        for name, rows in (("category", cats), ("object_ann", anns), ("sample_data", sds)):
            (root / version / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        img = root / sds[0]["filename"]
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))[1].tobytes())


def test_nuimages_build_pack(tmp_path):
    root = tmp_path / "nuimages"
    _nuimages(root)
    out = tmp_path / "nuimages_insseg_yolo_v1.zip"
    info = NI.build(root, out, min_area=10)
    assert info["counts"] == {"train": 1, "val": 1}                     # sweeps are never packed
    assert info["instances"] == {"car": 2, "pedestrian": 2}
    assert info["notes"]["skipped_vehicle.trailer"] == 2 and info["notes"]["skipped_null_mask"] == 2
    assert info["notes"]["skipped_movable_object.trafficcone"] == 2
    with zipfile.ZipFile(out) as z:
        lines = z.read("nuimages_insseg_yolo/labels/train/tr_key.txt").decode().splitlines()
        assert "nuimages_insseg_yolo/images/val/va_key.jpg" in z.namelist()
    car_line = next(l for l in lines if l.startswith("2 "))
    xy = np.array(car_line.split()[1:], float).reshape(-1, 2)
    assert xy[:, 0].min() == pytest.approx(30 / 160, abs=0.01) and xy[:, 1].max() == pytest.approx(49 / 90, abs=0.02)


def test_miotcd_build_pack(tmp_path):
    import io
    import tarfile
    import build_miotcd_det_yolo_v1 as MT

    jpg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
    gt = "00000001,car,10,10,30,20\n00000001,pickup_truck,0,0,64,48\n00000010,work_van,5,5,5,9\n00000010,bus,60,40,80,60\n"
    tar = tmp_path / "MIO-TCD-Localization.tar"
    with tarfile.open(tar, "w") as tf:
        for name, data in (("gt_train.csv", gt.encode()), ("train/00000001.jpg", jpg), ("train/00000010.jpg", jpg),
                           ("train/00000011.jpg", jpg), ("test/00200000.jpg", jpg)):
            ti = tarfile.TarInfo(MT.PREFIX + name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    out = tmp_path / "miotcd_det_yolo_v1.zip"
    info = MT.build(tar, out)
    assert info["counts"] == {"train": 2, "val": 1}                    # id 10 -> val; test never packed
    assert info["instances"] == {"car": 1, "pickup_truck": 1, "bus": 1}
    assert info["notes"] == {"dropped_degenerate_boxes": 1, "images_without_objects": 1}
    with zipfile.ZipFile(out) as z:
        assert not any("/test/" in n or "00200000" in n for n in z.namelist())
        car = z.read("miotcd_det_yolo/labels/train/00000001.txt").decode().splitlines()[0].split()
        bus = z.read("miotcd_det_yolo/labels/val/00000010.txt").decode().split()
    assert car[0] == "3" and [float(v) for v in car[1:]] == pytest.approx([20 / 64, 15 / 48, 20 / 64, 10 / 48], abs=1e-5)
    assert bus[0] == "2" and float(bus[3]) == pytest.approx(4 / 64, abs=1e-5)   # clipped to the image


def test_instance_polygon_joins_split_parts_without_losing_area():
    m = np.zeros((60, 120), np.uint8)
    m[10:40, 5:35] = 1        # part A (occluder in between)
    m[15:45, 70:110] = 1      # part B, larger
    m[50:55, 50:56] = 1       # small part C
    poly, parts = CS.instance_polygon(m)
    assert parts == 3
    f = np.zeros_like(m)
    cv2.fillPoly(f, [poly.astype(np.int32)], 1)
    iou = (f & m).sum() / (f | m).sum()
    assert iou > 0.95                                   # largest part alone would give ~0.53
    single = np.zeros_like(m)
    single[5:25, 5:25] = 1
    p1, n1 = CS.instance_polygon(single)
    assert n1 == 1 and len(p1) == 4


def test_bdd_det_v2_maps_official_2018_names_and_fails_on_unknown():
    """v1 lost every person/motor/bike box; v2 must map them and refuse unknown categories."""
    import collections
    import build_bdd100k_yolo_pack_v2 as V2

    frame = {"name": "x.jpg", "labels": [
        {"category": "person", "box2d": {"x1": 10, "y1": 20, "x2": 30, "y2": 80}},
        {"category": "motor", "box2d": {"x1": 100, "y1": 100, "x2": 200, "y2": 180}},
        {"category": "bike", "box2d": {"x1": 1270, "y1": 700, "x2": 1300, "y2": 760}},   # clipped to 1280x720
        {"category": "car", "box2d": {"x1": 5, "y1": 5, "x2": 5, "y2": 9}},               # degenerate -> dropped
        {"category": "drivable area", "poly2d": []}]}
    st = collections.Counter()
    lines = V2.yolo_lines(frame, st)
    assert [l.split()[0] for l in lines] == ["0", "6", "7"]
    assert lines[0] == "0 0.015625 0.069444 0.015625 0.083333"
    assert st["dropped_degenerate"] == 1 and st["pedestrian"] == st["motorcycle"] == st["bicycle"] == 1
    with pytest.raises(SystemExit, match="unknown box category"):
        V2.yolo_lines({"name": "y.jpg", "labels": [{"category": "pedestrian", "box2d": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}}]}, st)


def _compcars(root: Path) -> Path:
    scipy_io = pytest.importorskip("scipy.io")
    data = root / "data"
    (data / "misc").mkdir(parents=True)
    names = np.empty((1, 3), dtype=object)
    names[0, 0], names[0, 1], names[0, 2] = np.array(["MPV"]), np.array(["SUV"]), np.array(["sedan"])
    scipy_io.savemat(str(data / "misc" / "car_type.mat"), {"types": names})
    # model ids: 1 -> sedan, 2 -> SUV, 3 -> no type (0); many models so the 15 % val split by model is non-empty
    attrs = ["model_id maximum_speed displacement door_number seat_number type"]
    for mid in range(1, 61):
        attrs.append(f"{mid} 200 2.0 4 5 {3 if mid % 2 else 2}")
    attrs.append("999 0 0 0 0 0")
    (data / "misc" / "attributes.txt").write_text("\n".join(attrs) + "\n", encoding="utf-8")
    img = np.full((120, 200, 3), 90, np.uint8)
    for mid in list(range(1, 61)) + [999]:
        d_img, d_lab = data / "image" / "5" / str(mid) / "2014", data / "label" / "5" / str(mid) / "2014"
        d_img.mkdir(parents=True)
        d_lab.mkdir(parents=True)
        (d_img / "a.jpg").write_bytes(cv2.imencode(".jpg", img)[1].tobytes())   # imwrite fails on non-ASCII paths
        (d_lab / "a.txt").write_text("2\n1\n21 11 180 110\n", encoding="utf-8")
    return data


def test_vehicle_type_pack_splits_by_model_and_maps_types(tmp_path):
    import build_vehicle_type_cls_v1 as VT

    data = _compcars(tmp_path / "Đồ án")                        # non-ASCII path: cv2.imread fails there on Windows
    (data / "image" / "5" / "59" / "2014" / "a.jpg").write_bytes(b"")   # 0-byte file left by a missing archive part
    assert VT.compcars_type_names(data / "misc" / "car_type.mat") == {1: "mpv", 2: "suv", 3: "sedan"}
    out = tmp_path / "vehicle_type_cls_v1.zip"
    info = VT.build(data, out)
    assert info["classes"] == ["sedan", "suv"]
    with zipfile.ZipFile(out) as z:
        names = [n for n in z.namelist() if n.endswith(".jpg")]
        man = json.loads(z.read("vehicle_type_cls/PACK_MANIFEST.json"))
    models_val = {n.split("_")[2] for n in names if "/val/" in n}
    models_train = {n.split("_")[2] for n in names if "/train/" in n}
    assert models_val and not models_val & models_train            # unseen car models in val
    assert man["notes"]["compcars_no_type"] == 1 and man["notes"]["viewpoint_rear"] == 59
    assert man["notes"]["compcars_missing_image"] == 1
    crop = cv2.imdecode(np.frombuffer(zipfile.ZipFile(out).read(names[0]), np.uint8), 1)
    assert crop.shape[0] < 120 and crop.shape[1] < 200              # cropped to the (1-based) bbox + margin


def test_vehicle_type_evaluate_bookkeeping(tmp_path):
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[2] / "machine"))
    tv = pytest.importorskip("train_vehicle_type")
    for c, n in (("sedan", 3), ("suv", 2)):
        (tmp_path / c).mkdir()
        for i in range(n):
            (tmp_path / c / f"{i}.jpg").write_bytes(b"x")
    def fake(paths):  # every suv predicted as sedan, sedans right
        return [("sedan", ["sedan", "suv"]) for _ in paths]
    m = tv.evaluate(fake, ["sedan", "suv"], tmp_path)
    assert m["top1"] == pytest.approx(3 / 5) and m["top5"] == 1.0 and m["n_val"] == 5
    assert m["per_class_accuracy"] == {"sedan": 1.0, "suv": 0.0} and m["confusion_matrix"] == [[3, 0], [2, 0]]


def test_dashcam_degradation_is_deterministic_and_shape_preserving():
    import build_vehicle_type_cls_v2 as V2
    img = np.random.default_rng(0).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    a, ops_a = V2.degrade(img, V2.rng_for("x"))
    b, ops_b = V2.degrade(img, V2.rng_for("x"))
    assert a.shape == img.shape and ops_a == ops_b and np.array_equal(a, b) and ops_a
    night = V2.degrade(img, V2.rng_for(next(k for k in map(str, range(500)) if "night" in V2.degrade(img, V2.rng_for(k))[1])))[0]
    assert night.mean() < img.mean() * 0.6


def test_car_head_pack_size_groups_and_clean_val(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    import build_vehicle_type_cls_v2 as V2
    data = tmp_path / "Đồ án" / "data"
    (data / "misc").mkdir(parents=True)
    names = np.empty((1, 4), dtype=object)
    for i, n in enumerate(["sedan", "SUV", "pickup", "minibus"]):
        names[0, i] = np.array([n])
    scipy_io.savemat(str(data / "misc" / "car_type.mat"), {"types": names})
    attrs = ["model_id maximum_speed displacement door_number seat_number type"] + [f"{m} 200 2.0 4 5 {(m % 4) + 1}" for m in range(1, 401)]
    (data / "misc" / "attributes.txt").write_text("\n".join(attrs) + "\n", encoding="utf-8")
    img = cv2.imencode(".jpg", np.full((120, 200, 3), 120, np.uint8))[1].tobytes()
    for m in range(1, 401):
        d_img, d_lab = data / "image" / "3" / str(m) / "2015", data / "label" / "3" / str(m) / "2015"
        d_img.mkdir(parents=True)
        d_lab.mkdir(parents=True)
        (d_img / "a.jpg").write_bytes(img)
        (d_lab / "a.txt").write_text("2\n1\n21 11 180 110\n", encoding="utf-8")
    info = V2.build("car", tmp_path / "car_type_cls_v2.zip", compcars=data)
    assert info["classes"] == ["low", "minibus_van", "pickup", "tall"]
    assert 0.3 < info["notes"]["train_degraded"] / sum(v for k, v in info["counts"].items() if k.startswith("train/")) < 0.7
    with zipfile.ZipFile(tmp_path / "car_type_cls_v2.zip") as z:
        vals = [n for n in z.namelist() if "/val/" in n and n.endswith(".jpg")]
        crop = cv2.imdecode(np.frombuffer(z.read(vals[0]), np.uint8), 1)
    assert abs(float(crop.mean()) - 120) < 3                         # validation crops are never degraded


def test_vehicle_type_runtime_gating_rule():
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[2] / "machine"))
    vi = pytest.importorskip("vehicle_type_infer")
    thr = {"min_box_height_px": 80, "min_confidence": {"car": 0.6, "truck": 0.5}}
    ok = vi.decide("car", 120, "tall", 0.9, thr, "yolo11s-cls-car")
    assert ok == {"label": "tall", "confidence": 0.9, "model_id": "yolo11s-cls-car"}
    assert vi.decide("car", 60, "tall", 0.99, thr, "m") is None            # box too small
    assert vi.decide("car", 120, "tall", 0.55, thr, "m") is None           # not confident enough
    assert vi.decide("bus", 300, "tall", 0.99, thr, "m") is None           # no head for this detector class
    assert vi.decide("truck", 200, "work_van", 0.5, thr, "m")["label"] == "work_van"
    with pytest.raises(ValueError):
        vi.decide("car", 120, "articulated_truck", 0.9, thr, "m")          # a car head can never emit truck types
    thr2 = {**thr, "output_label_map": {"truck": {"articulated_truck": "heavy_truck"}}}
    assert vi.decide("truck", 200, "articulated_truck", 0.9, thr2, "m")["label"] == "heavy_truck"
    assert vi.load_thresholds()["status"] == "chosen" and "heavy_truck" in vi.allowed_labels("truck", vi.load_thresholds())


def test_silver_threshold_rule():
    ev = pytest.importorskip("eval_vehicle_type_silver")
    rows = ([{"silver": "low", "pred": "low", "conf": 0.9, "box_h": 120} for _ in range(8)]
            + [{"silver": "low", "pred": "tall", "conf": 0.4, "box_h": 60} for _ in range(4)]
            + [{"silver": None, "pred": "tall", "conf": 0.2, "box_h": 50}])
    t = ev.choose_thresholds(rows)
    assert t["meets_target"] and t["accuracy"] == 1.0 and t["n_kept"] == 8
    assert (t["min_box_height_px"], t["min_confidence"]) == (48, 0.5)   # largest coverage, then lowest height/conf
    assert ev.accuracy(rows) == {"n_labelled": 12, "n_unsure": 1, "accuracy": 8 / 12}


def test_weights_resolve_next_to_result_json_with_sha_check(tmp_path):
    import hashlib as _h
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[2] / "machine"))
    vi = pytest.importorskip("vehicle_type_infer")
    (tmp_path / "yolo11s-cls-car_best.pt").write_bytes(b"weights")
    r = {"model": "yolo11s-cls-car", "best_pt": {"path": "/home/other/machine/best.pt", "sha256": _h.sha256(b"weights").hexdigest()}}
    assert vi.resolve_weights(tmp_path / "result.json", r).name == "yolo11s-cls-car_best.pt"
    r["best_pt"]["sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="sha256"):
        vi.resolve_weights(tmp_path / "result.json", r)
