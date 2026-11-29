"""Synthetic tests for phone↔PC parity tooling (no real dataset I/O)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from adas_baselines.app.range_size_prior import RangeSizePrior

REPO = Path(__file__).resolve().parents[2]


def _load_phone_parity():
    path = REPO / "scripts" / "validation" / "phone_parity.py"
    spec = importlib.util.spec_from_file_location("phone_parity", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pp():
    return _load_phone_parity()


# --- deterministic sampling / flat_id / manifest ---


def test_deterministic_sample_sorted_and_seeded(pp):
    cands = [f"id_{i:03d}" for i in range(50)]
    a = pp.deterministic_sample(cands, n=10, seed=17)
    b = pp.deterministic_sample(cands, n=10, seed=17)
    c = pp.deterministic_sample(cands, n=10, seed=18)
    assert a == b
    assert a == sorted(a)
    assert len(a) == 10
    assert a != c


def test_flat_id(pp):
    assert pp.flat_id("driver_23/foo/bar.jpg") == "driver_23__foo__bar"
    assert pp.flat_id("000123.png") == "000123"


def test_prepare_bdd_manifest_schema(pp, tmp_path):
    img_root = tmp_path / "bdd"
    img_root.mkdir()
    for i in range(8):
        (img_root / f"img_{i:02d}.jpg").write_bytes(b"fake")
    out = tmp_path / "bench"
    man = pp.prepare_set("bdd_val", n=5, seed=17, out_dir=out, bdd_images=img_root)
    assert man["set"] == "bdd_val"
    assert len(man["items"]) == 5
    for it in man["items"]:
        assert set(it.keys()) >= {"id", "file", "tasks"}
        assert it["tasks"] == ["object"]
        assert it["file"].startswith("img/")
        assert (out / "bdd_val" / it["file"]).is_file()
    sample = json.loads((out / "bdd_val" / "sample_ids.json").read_text(encoding="utf-8"))
    assert len(sample) == 5


def test_prepare_culane_manifest_schema(pp, tmp_path):
    root = tmp_path / "culane"
    (root / "list").mkdir(parents=True)
    rels = [f"driver_x/frame/{i:04d}.jpg" for i in range(6)]
    (root / "list" / "test.txt").write_text("\n".join(rels) + "\n", encoding="utf-8")
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    out = tmp_path / "bench"
    man = pp.prepare_set("culane_test", n=3, seed=17, out_dir=out, culane_root=root)
    assert man["set"] == "culane_test"
    assert len(man["items"]) == 3
    assert man["items"][0]["tasks"] == ["lane_clrnet", "lane_ufld"]


def test_prepare_kitti_fy_and_filter(pp, tmp_path):
    root = tmp_path / "kitti"
    for sub in ("image_2", "calib", "label_2"):
        (root / sub).mkdir(parents=True)
    ids = ["000001", "000002", "000003"]
    for iid in ids:
        (root / "image_2" / f"{iid}.png").write_bytes(b"png")
        # P2 row-major; index 5 = fy
        (root / "calib" / f"{iid}.txt").write_text(
            "P0: 1 0 0 0 0 1 0 0 0 0 1 0\n"
            "P2: 700 0 600 0 0 721.54 180 0 0 0 1 0\n",
            encoding="utf-8",
        )
    # 000001: keep car (trunc 0, occ 0, h=70); drop truncated; drop short; map Van
    (root / "label_2" / "000001.txt").write_text(
        "Car 0.00 0 0.0 10 20 110 90 1.5 1.6 3.5 0 0 10 0\n"
        "Car 0.50 0 0.0 10 20 110 90 1.5 1.6 3.5 0 0 10 0\n"
        "Pedestrian 0.00 0 0.0 1 1 10 20 1.7 0.5 0.5 0 0 5 0\n"
        "Van 0.00 1 0.0 200 100 300 200 1.8 1.8 4 0 0 12 0\n"
        "DontCare -1 -1 0 0 0 10 10 0 0 0 0 0 0 0\n",
        encoding="utf-8",
    )
    (root / "label_2" / "000002.txt").write_text("", encoding="utf-8")
    (root / "label_2" / "000003.txt").write_text(
        "Truck 0.00 0 0.0 5 5 55 65 3 2 8 0 0 20 0\n",
        encoding="utf-8",
    )
    ids_path = tmp_path / "split_ids.json"
    ids_path.write_text(json.dumps({"test": ids + ["999999"]}), encoding="utf-8")
    out = tmp_path / "bench"
    man = pp.prepare_set(
        "kitti_object",
        n=10,
        seed=17,
        out_dir=out,
        kitti_object_root=root,
        kitti_ids=ids_path,
    )
    assert len(man["items"]) == 3  # 999999 missing image skipped
    by_id = {it["id"]: it for it in man["items"]}
    assert by_id["000001"]["fy"] == pytest.approx(721.54)
    boxes = by_id["000001"]["range_boxes"]
    classes = [b["cls"] for b in boxes]
    assert "car" in classes
    assert classes.count("car") == 2  # Car + Van
    assert "pedestrian" not in classes  # height 19 < 25
    assert by_id["000003"]["range_boxes"][0]["cls"] == "truck"


def test_parse_kitti_object_fy_and_filter_standalone(pp):
    fy = pp.parse_kitti_object_fy("P2: 1 2 3 4 5 721.5 7 8 9 10 11 12\n")
    assert fy == pytest.approx(721.5)
    boxes = pp.parse_kitti_object_range_boxes(
        "Car 0.2 1 0 0 0 50 50 1 1 1 0 0 0 0\n"  # h=50 keep
        "Car 0.31 0 0 0 0 50 50 1 1 1 0 0 0 0\n"  # trunc
        "Pedestrian 0 2 0 0 0 50 50 1 1 1 0 0 0 0\n"  # occ>1
    )
    assert len(boxes) == 1
    assert boxes[0]["cls"] == "car"


# --- range port ---


def test_range_size_prior_hand_computed():
    prior = RangeSizePrior.from_dict(
        {
            "classes": {
                "car": {"height_m": 1.5884, "sigma_m": 0.2668},
                "person": {"height_m": 1.7117, "sigma_m": 0.1595},
            }
        }
    )
    fy = 721.54
    box_h = 70.0
    range_cam = fy * 1.5884 / box_h
    expected_range = max(0.0, range_cam - 1.6)
    expected_sigma = range_cam * math.sqrt((0.2668 / 1.5884) ** 2 + (2.0 / box_h) ** 2)
    est = prior.estimate("car", box_h, fy)
    assert est is not None
    assert est.range_m == pytest.approx(expected_range)
    assert est.sigma_m == pytest.approx(expected_sigma)
    # aliases
    est_p = prior.estimate("pedestrian", 80.0, fy)
    est_person = prior.estimate("person", 80.0, fy)
    assert est_p is not None and est_person is not None
    assert est_p.range_m == pytest.approx(est_person.range_m)
    assert prior.estimate("unknown", 50.0, fy) is None
    assert prior.estimate("car", 0.5, fy) is None


def test_range_replica_item(pp):
    prior = RangeSizePrior.from_dict({"classes": {"car": {"height_m": 1.5, "sigma_m": 0.2}}})
    boxes = [{"cls": "car", "x1": 0, "y1": 0, "x2": 40, "y2": 60}]
    out = pp.replica_range_item(boxes, fy=700.0, prior=prior)
    assert len(out["estimates"]) == 1
    assert out["estimates"][0]["range_m"] == pytest.approx(max(0.0, 700.0 * 1.5 / 60.0 - 1.6))


# --- object matching ---


def test_object_match_iou_edge_and_class(pp):
    # Perfect overlap IoU=1
    rep = [{"cls": "car", "score": 0.9, "x1": 0, "y1": 0, "x2": 10, "y2": 10}]
    phone = [{"cls": "car", "score": 0.8, "x1": 0, "y1": 0, "x2": 10, "y2": 10}]
    m = pp.match_object_boxes(rep, phone, iou_thresh=0.9)
    assert m["matched"] == 1
    assert m["match_rate"] == 1.0
    assert m["score_abs_diffs"][0] == pytest.approx(0.1)

    # IoU exactly at edge: boxes with IoU=0.9
    # a: 0,0,10,10 area=100; b shifted so inter=90 → IoU=90/(100+100-90)=0.818 — need 0.9
    # For IoU=0.9: inter/union=0.9. Same size A: inter/(2A-inter)=0.9 → inter=0.9*2A-0.9*inter → 1.9 inter=1.8A → inter=A*(18/19)
    # Use nearly identical boxes to stay above 0.9, and a clear miss below.
    near = [{"cls": "car", "score": 0.9, "x1": 0, "y1": 0, "x2": 10, "y2": 10}]
    phone_near = [{"cls": "car", "score": 0.9, "x1": 0.05, "y1": 0.05, "x2": 10.05, "y2": 10.05}]
    assert pp.box_dict_iou(near[0], phone_near[0]) >= 0.9
    assert pp.match_object_boxes(near, phone_near)["matched"] == 1

    # below 0.9
    phone_far = [{"cls": "car", "score": 0.9, "x1": 5, "y1": 5, "x2": 15, "y2": 15}]
    assert pp.box_dict_iou(near[0], phone_far[0]) < 0.9
    assert pp.match_object_boxes(near, phone_far)["matched"] == 0

    # class mismatch
    phone_cls = [{"cls": "truck", "score": 0.9, "x1": 0, "y1": 0, "x2": 10, "y2": 10}]
    m2 = pp.match_object_boxes(rep, phone_cls)
    assert m2["matched"] == 0
    assert m2["phone_extra"] == 1


# --- lane Hungarian ---


def _vert_lane(x: float, y0: float = 100.0, y1: float = 500.0) -> list[list[float]]:
    return [[x, y0], [x, y1]]


def test_lane_match_hungarian(pp):
    phone = [_vert_lane(100), _vert_lane(200)]
    replica = [_vert_lane(100.5), _vert_lane(201)]
    m = pp.match_lanes(phone, replica)
    assert m["matched"] == 2
    assert m["match_rate"] == 1.0
    assert m["count_mismatch"] is False
    assert all(d <= 2.0 for d in m["mean_abs_dx"])


def test_lane_match_count_mismatch_and_nonoverlap(pp):
    phone = [_vert_lane(100)]
    replica = [_vert_lane(100), _vert_lane(300)]
    m = pp.match_lanes(phone, replica)
    assert m["count_mismatch"] is True
    assert m["matched"] == 1
    assert m["match_rate"] == pytest.approx(0.5)

    # non-overlapping y → inf cost → no match
    a = [[10.0, 0.0], [10.0, 40.0]]  # only 5 rows at 0,10,20,30,40 — wait need overlap
    b = [[10.0, 200.0], [10.0, 400.0]]
    assert math.isinf(pp.lane_pair_cost(a, b))
    m2 = pp.match_lanes([a], [b])
    assert m2["matched"] == 0


def test_lane_pair_cost_insufficient_rows(pp):
    # overlap only ~20 px → at most 3 samples every 10 → inf
    a = [[5.0, 100.0], [5.0, 120.0]]
    b = [[6.0, 100.0], [6.0, 120.0]]
    assert math.isinf(pp.lane_pair_cost(a, b))


# --- gates / latency ---


def test_evaluate_parity_gates(pp):
    g = pp.evaluate_parity_gates(0.96, {"lane_clrnet": 0.97, "lane_ufld": 0.95}, True)
    assert g["overall"] == "PASS"
    assert g["object"]["pass"] is True
    g2 = pp.evaluate_parity_gates(0.90, {"lane_clrnet": 1.0}, True)
    assert g2["overall"] == "FAIL"
    g3 = pp.evaluate_parity_gates(None, None, False)
    assert g3["overall"] == "FAIL"
    assert g3["range"]["pass"] is False


def test_summarize_latency(pp):
    items = [
        {
            "thermal_status": 1,
            "battery_temp_c": 30.0,
            "paused_s": 5.0,
            "object": {"infer_ms": 10.0, "total_ms": 12.0},
        },
        {
            "thermal_status": 1,
            "battery_temp_c": 40.0,
            "paused_s": 0.0,
            "object": {"infer_ms": 20.0, "total_ms": 22.0},
        },
        {
            "thermal_status": 3,
            "battery_temp_c": 35.0,
            "paused_s": 2.5,
            "object": {"infer_ms": 15.0, "total_ms": 18.0},
        },
    ]
    s = pp.summarize_latency(items, ["object"])
    assert s["paused_s_total"] == pytest.approx(7.5)
    assert s["battery_temp_c"]["min"] == 30.0
    assert s["battery_temp_c"]["max"] == 40.0
    assert s["thermal_status_hist"] == {"1": 2, "3": 1}
    assert s["tasks"]["object"]["infer_ms_p50"] == pytest.approx(15.0)


def test_compare_range_and_end_to_end_compare(pp, tmp_path):
    prior = RangeSizePrior.from_dict({"classes": {"car": {"height_m": 1.5, "sigma_m": 0.2}}})
    boxes = [{"cls": "car", "x1": 0, "y1": 0, "x2": 40, "y2": 60}]
    fy = 700.0
    rep_est = pp.replica_range_item(boxes, fy, prior)["estimates"]
    # phone identical → all within
    cr = pp.compare_range_estimates(rep_est, rep_est)
    assert cr["all_within"] is True
    assert cr["fraction_within"] == 1.0
    # phone off by 2%
    phone_est = [{"cls": "car", "range_m": rep_est[0]["range_m"] * 1.02, "sigma_m": 1.0}]
    cr2 = pp.compare_range_estimates(phone_est, rep_est)
    assert cr2["all_within"] is False
    assert cr2["max_rel"] == pytest.approx(0.02)

    # end-to-end compare write
    set_dir = tmp_path / "kitti_object"
    set_dir.mkdir()
    replica = {
        "set": "kitti_object",
        "items": [
            {
                "id": "k1",
                "file": "img/k1.png",
                "tasks": ["range"],
                "range": {"estimates": rep_est, "infer_ms": 0, "total_ms": 0},
            }
        ],
    }
    phone = {
        "set": "kitti_object",
        "items": [
            {
                "id": "k1",
                "file": "img/k1.png",
                "tasks": ["range"],
                "range": {"estimates": rep_est, "infer_ms": 1.0, "total_ms": 2.0},
                "thermal_status": 0,
                "battery_temp_c": 32.0,
                "paused_s": 0,
            }
        ],
    }
    (set_dir / "replica.json").write_text(json.dumps(replica), encoding="utf-8")
    phone_path = tmp_path / "results.json"
    phone_path.write_text(json.dumps(phone), encoding="utf-8")
    parity = pp.run_compare("kitti_object", tmp_path, phone_path)
    assert parity["gates"]["overall"] == "PASS"
    assert (set_dir / "parity.json").is_file()
    assert (set_dir / "parity.md").is_file()
    assert (set_dir / "latency_kitti_object.png").is_file()


def test_build_parser_help(pp):
    help_text = pp.build_parser().format_help()
    assert "prepare" in help_text
    assert "replica" in help_text
    assert "compare" in help_text
