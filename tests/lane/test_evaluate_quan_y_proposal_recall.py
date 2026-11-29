"""Y2 evaluator source-binding and fail-closed coverage checks."""

import hashlib
import json

import pytest

from scripts.evaluate_quan_y_proposal_recall import _prediction_paths, _verified


def test_prediction_listing_requires_all_frame_ids_and_exact_hash(tmp_path):
    capture = {"rows": [{"sample_id": f"frame_{index}"} for index in range(30)]}
    for name in (f"frame_{index}.json" for index in range(30)):
        (tmp_path / name).write_text(json.dumps({"sample_id": name[:-5]}), encoding="utf-8")
    paths = sorted(tmp_path.glob("frame_*.json"))
    listing = hashlib.sha256("".join(
        path.name + ":" + hashlib.sha256(path.read_bytes()).hexdigest() + "\n"
        for path in paths).encode()).hexdigest()
    assert _prediction_paths(tmp_path, capture, listing) == paths
    (tmp_path / "frame_1.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="listing hash"):
        _prediction_paths(tmp_path, capture, listing)


def test_prediction_listing_rejects_missing_frame(tmp_path):
    capture = {"rows": [{"sample_id": "frame_0"}]}
    with pytest.raises(RuntimeError, match="coverage"):
        _prediction_paths(tmp_path, capture, "0" * 64)


def test_verified_source_rejects_hash_drift(tmp_path):
    path = tmp_path / "source.json"
    path.write_text("{}", encoding="utf-8")
    assert _verified(path, hashlib.sha256(b"{}").hexdigest())["path"] == str(path)
    with pytest.raises(RuntimeError, match="source hash mismatch"):
        _verified(path, "0" * 64)
