"""YOLOv10n baseline-only protocol, train_handoff flag, and BASELINE-01 gate."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine"), str(PKG / "gates")]

from common import BDD_CLASSES  # noqa: E402
import check_baseline as CB  # noqa: E402
import train_handoff as th  # noqa: E402

BASELINE_PROTOCOL = PKG / "baselines" / "yolov10n_baseline_protocol_v1.json"
TRAIN_PROTOCOL = PKG / "protocol" / "train_protocol_v1.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_baseline_protocol_train_val_and_inherits_sha():
    bp = json.loads(BASELINE_PROTOCOL.read_text(encoding="utf-8"))
    tp = json.loads(TRAIN_PROTOCOL.read_text(encoding="utf-8"))
    assert bp["schema"] == "baseline-only-protocol-v1"
    assert bp["model"] == "yolov10n.pt" and bp["task"] == "detect"
    assert bp["inherits"] == "protocol/train_protocol_v1.json"
    assert bp["inherits_sha256"] == _sha(TRAIN_PROTOCOL)
    assert bp["train"] == tp["train"]
    assert bp["val"] == tp["val"]


def test_train_handoff_rejects_yolov10n_without_baseline_protocol():
    with pytest.raises(SystemExit):
        th.parse_args(["--model", "yolov10n", "--data", "d.yaml", "--pack-zip", "p.zip", "--out", "o"])


def test_train_handoff_accepts_yolov10n_with_baseline_protocol(tmp_path):
    """Accepted by argparse + inherits check; stops before any train/download."""
    root = tmp_path / "bdd100k_det_yolo"
    root.mkdir()
    data = root / "data.yaml"
    data.write_text("x", encoding="utf-8")
    zp = tmp_path / "bdd100k_det_yolo_v2.zip"
    zp.with_suffix(".zip.sha256.json").write_text(json.dumps({"sha256": "ab" * 32}), encoding="utf-8")
    args = [
        "--model", "yolov10n",
        "--baseline-protocol", str(BASELINE_PROTOCOL),
        "--data", str(data),
        "--pack-zip", str(zp),
        "--out", str(tmp_path / "res"),
    ]
    # choices accept yolov10n; fails on unverified dataset (no training)
    with pytest.raises(SystemExit, match="not set up from"):
        th.main(args)
    a = th.parse_args(args)
    assert a.model == "yolov10n" and a.baseline_protocol == BASELINE_PROTOCOL


def test_train_handoff_refuses_stale_inherits_sha256(tmp_path):
    bad = tmp_path / "bad_baseline.json"
    doc = json.loads(BASELINE_PROTOCOL.read_text(encoding="utf-8"))
    doc["inherits_sha256"] = "00" * 32
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match="inherits_sha256"):
        th.load_baseline_protocol(bad)


def _fixture_result(pack_sha: str) -> dict:
    bp = json.loads(BASELINE_PROTOCOL.read_text(encoding="utf-8"))
    return {
        "schema": "object-rv2-result-v1",
        "model": "yolov10n",
        "run_name": "yolov10n_seed17",
        "smoke": False,
        "baseline_only": True,
        "baseline_protocol_sha256": _sha(BASELINE_PROTOCOL),
        "protocol_sha256": _sha(TRAIN_PROTOCOL),
        "dataset_pack_sha256": pack_sha,
        "overrides": {},
        "train": copy.deepcopy(bp["train"]),
        "val": copy.deepcopy(bp["val"]),
        "classes": list(BDD_CLASSES),
        "metrics_val": {
            "mAP50": 0.5,
            "mAP50_95": 0.3,
            "precision": 0.6,
            "recall": 0.5,
            "per_class_mAP50_95": {c: 0.3 for c in BDD_CLASSES},
        },
        "best_pt": {"path": "external", "bytes": 1, "sha256": "ab" * 32},
    }


def test_check_baseline_pass_fail(tmp_path, monkeypatch):
    import common

    pack_sha = "ac" * 32
    reg = json.loads(common.REGISTRY_FILE.read_text(encoding="utf-8"))
    reg["packs"]["bdd100k_det_yolo_v2"]["sha256"] = pack_sha
    reg_path = tmp_path / "registry.json"
    reg_path.write_text(json.dumps(reg), encoding="utf-8")
    monkeypatch.setattr(common, "REGISTRY_FILE", reg_path)

    bp = json.loads(BASELINE_PROTOCOL.read_text(encoding="utf-8"))
    ok = _fixture_result(pack_sha)
    status, reasons = CB.check_baseline(ok, bp)
    assert status == "PASS" and reasons == []

    wrong_pack = copy.deepcopy(ok)
    wrong_pack["dataset_pack_sha256"] = "ff" * 32
    status, reasons = CB.check_baseline(wrong_pack, bp)
    assert status == "FAIL" and any("dataset_pack_sha256" in r for r in reasons)

    bad_hp = copy.deepcopy(ok)
    bad_hp["train"] = {**bad_hp["train"], "epochs": 999}
    status, reasons = CB.check_baseline(bad_hp, bp)
    assert status == "FAIL" and any("train hyperparameters" in r for r in reasons)

    # CLI smoke
    result_path = tmp_path / "result_yolov10n_seed17.json"
    result_path.write_text(json.dumps(ok), encoding="utf-8")
    assert CB.main(["--result", str(result_path), "--baseline-protocol", str(BASELINE_PROTOCOL)]) == 0
