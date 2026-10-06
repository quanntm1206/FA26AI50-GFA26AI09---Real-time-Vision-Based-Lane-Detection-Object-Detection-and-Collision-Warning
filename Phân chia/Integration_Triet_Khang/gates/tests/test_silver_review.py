"""dataset/review_silver_labels.py: stratified HTML review sample + merge agreement (stdlib only)."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dataset"))
import review_silver_labels as R  # noqa: E402

# Minimal valid JPEG (1x1), stdlib-only — no cv2 required.
MIN_JPEG = base64.b64decode(
    " /9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0a"
    "HBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAA"
    "AAAAAAAAAAAAA//EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8Af//Z".replace(" ", "")
)

CAR_CLASSES = ["low", "tall", "pickup", "minibus_van"]
TRUCK_CLASSES = ["articulated_truck", "pickup", "single_unit_truck", "work_van"]
TODS = ["dawn/dusk", "daytime", "night"]


def _make_silver(tmp: Path, n_car: int = 12, n_truck: int = 6, null_every: int = 5) -> Path:
    crops = tmp / "crops"
    crops.mkdir(parents=True)
    index, labels = {}, {}
    for det, n, classes in (("car", n_car, CAR_CLASSES), ("truck", n_truck, TRUCK_CLASSES)):
        for i in range(n):
            cid = f"{det}_{i:03d}"
            tod = TODS[i % len(TODS)]
            hbin = ("48-80", "80-150", ">=150")[i % 3]
            lab = None if (i % null_every == 0) else classes[i % len(classes)]
            index[cid] = {
                "detector_class": det, "image": f"{cid}.jpg", "label_index": i,
                "box": {"x1": 0, "y1": 0, "x2": 10, "y2": 60}, "tod": tod, "hbin": hbin,
            }
            labels[cid] = {
                "label": lab, "detector_class": det, "image": f"{cid}.jpg",
                "label_index": i, "tod": tod, "hbin": hbin,
            }
            (crops / f"{cid}.jpg").write_bytes(MIN_JPEG)
    (tmp / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    meta = {
        "schema": "bdd-vehicle-type-silver-v1",
        "car_classes": CAR_CLASSES,
        "truck_classes": TRUCK_CLASSES,
        "labels": labels,
    }
    (tmp / "silver_labels.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return tmp


def test_sample_ids_deterministic_stratified():
    labels = {}
    for det, n in (("car", 20), ("truck", 10)):
        for i in range(n):
            cid = f"{det}_{i:03d}"
            labels[cid] = {
                "label": "low" if det == "car" else "pickup",
                "detector_class": det,
                "tod": TODS[i % 3],
                "hbin": "80-150",
            }
    labels["car_000"]["label"] = None  # excluded
    a = R.sample_ids(labels, 8, 17)
    b = R.sample_ids(labels, 8, 17)
    c = R.sample_ids(labels, 8, 99)
    assert a == b and len(a) == 8 and a != c
    assert all(labels[cid]["label"] is not None for cid in a)
    dets = {labels[cid]["detector_class"] for cid in a}
    assert dets == {"car", "truck"}


def test_html_contains_selects_and_data_uri(tmp_path):
    silver = _make_silver(tmp_path / "silver")
    out = tmp_path / "review.html"
    assert R.main(["html", "--silver", str(silver), "--n", "6", "--seed", "17", "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.count("<select") == 6
    assert "data:image/jpeg;base64," in html
    assert "Export JSON" in html
    assert "silver-human-review-v1" in html


def test_html_refuses_overwrite(tmp_path):
    silver = _make_silver(tmp_path / "silver")
    out = tmp_path / "review.html"
    out.write_text("exists", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        R.main(["html", "--silver", str(silver), "--n", "4", "--out", str(out)])


def test_merge_agreement_and_does_not_touch_silver(tmp_path):
    silver = _make_silver(tmp_path / "silver")
    silver_labels = silver / "silver_labels.json"
    review = {
        "schema": "silver-human-review-v1",
        "seed": 17,
        "items": {
            "car_001": "tall",
            "car_002": "pickup",
            "truck_001": "work_van",
            "truck_002": "unsure",
        },
    }
    meta = json.loads(silver_labels.read_text(encoding="utf-8"))
    for cid in review["items"]:
        assert meta["labels"][cid]["label"] is not None
    meta["labels"]["car_001"]["label"] = "tall"
    meta["labels"]["car_002"]["label"] = "pickup"
    meta["labels"]["truck_001"]["label"] = "pickup"
    meta["labels"]["truck_002"]["label"] = "work_van"
    silver_labels.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    before = silver_labels.read_bytes()

    rev_path = tmp_path / "human_review.json"
    rev_path.write_text(json.dumps(review, indent=1), encoding="utf-8")
    out = tmp_path / "silver_review_v1.json"
    assert R.main(["merge", "--silver", str(silver), "--review", str(rev_path), "--out", str(out)]) == 0
    assert silver_labels.read_bytes() == before
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["n_reviewed"] == 4
    assert result["n_unsure_human"] == 1
    assert result["agreement"] == pytest.approx(2 / 3)
    assert result["disagreements"] == [{"crop_id": "truck_001", "ai": "pickup", "human": "work_van"}]
    assert result["agreement_per_detector_class"]["car"] == 1.0
    assert result["agreement_per_detector_class"]["truck"] == 0.0

    ai = {cid: meta["labels"][cid]["label"] for cid in review["items"]}
    human = review["items"]
    assert R.agreement(ai, human)["agreement"] == pytest.approx(2 / 3)

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        R.main(["merge", "--silver", str(silver), "--review", str(rev_path), "--out", str(out)])
