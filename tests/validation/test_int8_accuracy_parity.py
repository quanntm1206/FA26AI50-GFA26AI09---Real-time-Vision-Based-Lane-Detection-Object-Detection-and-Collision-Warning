"""Synthetic tests for int8 accuracy parity helpers (no BDD images)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "validation" / "int8_accuracy_parity.py"


def _load():
    # sibling imports need scripts/validation on path
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("int8_accuracy_parity", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mod = _load()


def test_build_parser_help():
    help_text = mod.build_parser().format_help()
    assert "prepare" in help_text
    assert "replica" in help_text
    assert "compare" in help_text


def test_deterministic_sample_seeded():
    cands = [f"a/{i:03d}.jpg" for i in range(40)]
    a = mod.deterministic_sample(cands, 10, 18)
    b = mod.deterministic_sample(cands, 10, 18)
    c = mod.deterministic_sample(cands, 10, 19)
    assert a == b == sorted(a)
    assert a != c


def test_detection_agreement_and_identity():
    ref = [{
        "id": "x",
        "boxes": [
            {"x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.5, "cls": "car"},
            {"x1": 20, "y1": 20, "x2": 30, "y2": 30, "score": 0.4, "cls": "truck"},
        ],
    }]
    other = [{
        "id": "x",
        "boxes": [
            {"x1": 0.5, "y1": 0.5, "x2": 10.5, "y2": 10.5, "score": 0.55, "cls": "car"},
            {"x1": 50, "y1": 50, "x2": 60, "y2": 60, "score": 0.9, "cls": "truck"},
        ],
    }]
    a = mod.detection_agreement(ref, other, conf=0.30, iou_thr=0.5)
    assert a["total_ref"] == 2
    assert a["matched"] == 1
    assert a["rate"] == pytest.approx(0.5)
    # near-identical -> IoU>=0.9
    other2 = [{
        "id": "x",
        "boxes": [
            {"x1": 0.1, "y1": 0.1, "x2": 10.1, "y2": 10.1, "score": 0.5, "cls": "car"},
        ],
    }]
    ref1 = [{"id": "x", "boxes": [ref[0]["boxes"][0]]}]
    ident = mod.identity_iou09(ref1, other2, conf=0.30)
    assert ident["rate"] == pytest.approx(1.0)


def test_bootstrap_determinism():
    # 2 images, 1 class
    pb = [np.array([[0, 0, 10, 10]], float), np.array([[0, 0, 8, 8]], float)]
    ps = [np.array([0.9]), np.array([0.8])]
    pc = [np.array([0], np.int64), np.array([0], np.int64)]
    gb = [np.array([[0, 0, 10, 10]], float), np.array([[0, 0, 8, 8]], float)]
    gc = [np.array([0], np.int64), np.array([0], np.int64)]
    # device == pc -> diffs ~ 0
    a = mod.bootstrap_map_diffs((pb, ps, pc), (pb, ps, pc), (gb, gc), [0], n=20, seed=0)
    b = mod.bootstrap_map_diffs((pb, ps, pc), (pb, ps, pc), (gb, gc), [0], n=20, seed=0)
    assert a == b
    assert a["mAP50_diff"]["mean"] == pytest.approx(0.0)
    c = mod.bootstrap_map_diffs((pb, ps, pc), (pb, ps, pc), (gb, gc), [0], n=20, seed=1)
    # different seed still near zero here but CI endpoints may differ in general; structure ok
    assert "p2_5" in c["mAP50_diff"]


def test_gates_logic(tmp_path):
    proto = REPO / "configs/validation/int8_accuracy_parity_protocol_v1.json"
    phone = {
        "mAP50": 0.50,
        "mAP50_95": 0.30,
        "operating_point": {"precision": 0.70, "recall": 0.60},
        "items": [{
            "id": "a",
            "boxes": [{"x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.5, "cls": "car"}],
        }],
        "class_names": ["car"],
    }
    pc8 = {
        "mAP50": 0.505,
        "mAP50_95": 0.302,
        "operating_point": {"precision": 0.71, "recall": 0.61},
        "items": [{
            "id": "a",
            "boxes": [{"x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": 0.5, "cls": "car"}],
        }],
        "class_names": ["car"],
    }
    pc32 = {"mAP50": 0.52, "mAP50_95": 0.31, "operating_point": {"precision": 0.72, "recall": 0.62}, "items": pc8["items"]}
    phone_p = tmp_path / "phone.json"
    pc8_p = tmp_path / "pc8.json"
    pc32_p = tmp_path / "pc32.json"
    phone_p.write_text(json.dumps(phone), encoding="utf-8")
    pc8_p.write_text(json.dumps(pc8), encoding="utf-8")
    pc32_p.write_text(json.dumps(pc32), encoding="utf-8")
    out = tmp_path / "out"
    payload = mod.run_compare(
        type("A", (), {
            "phone": str(phone_p),
            "pc_int8": str(pc8_p),
            "pc_fp32": str(pc32_p),
            "protocol": str(proto),
            "labels": None,
            "manifest": None,
            "out": str(out),
        })()
    )
    assert payload["gates"]["A_map_equivalence"]["pass"] is True
    assert payload["gates"]["B_vs_fp32"]["pass"] is True
    assert payload["gates"]["C_operating_point"]["pass"] is True
    assert payload["gates"]["D_detection_agreement"]["pass"] is True
    assert (out / "int8_accuracy_parity.json").is_file()
    assert (out / "summary.md").is_file()


def test_prepare_excludes_and_copies(tmp_path):
    bdd = tmp_path / "bdd"
    bdd.mkdir()
    for i in range(20):
        (bdd / f"img_{i:02d}.jpg").write_bytes(b"fake")
    exclude = {"img_00": "img_00.jpg", "img_01": "rel"}
    ex_path = tmp_path / "exclude.json"
    ex_path.write_text(json.dumps(exclude), encoding="utf-8")
    out = tmp_path / "pack"
    # shutil.copy2 needs real files — ok
    manifest = mod.run_prepare(
        type("A", (), {
            "bdd_images": str(bdd),
            "exclude": str(ex_path),
            "n": 5,
            "seed": 18,
            "out": str(out),
        })()
    )
    assert manifest["n"] == 5
    assert (out / "manifest.json").is_file()
    ids = set(json.loads((out / "sample_ids.json").read_text(encoding="utf-8")))
    assert "img_00" not in ids
    assert "img_01" not in ids
