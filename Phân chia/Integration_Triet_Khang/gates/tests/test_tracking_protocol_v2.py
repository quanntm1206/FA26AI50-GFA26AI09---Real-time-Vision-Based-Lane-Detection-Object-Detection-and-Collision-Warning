
"""Task G1: tracking_protocol_v2 defaults, TRK-01 v2/legacy, sweep split dirs, run_machine KITTI step."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
GATES = PKG / "gates"
FIX = GATES / "fixtures"
sys.path[:0] = [str(PKG / "machine"), str(GATES)]

import checks  # noqa: E402
import common as C  # noqa: E402
import make_fixtures  # noqa: E402
import track_tools as T  # noqa: E402
import tracking_sweep as S  # noqa: E402


def _patch_protocol_sha(monkeypatch, yaml_path: Path) -> str:
    sha = hashlib.sha256(Path(yaml_path).read_bytes()).hexdigest()
    monkeypatch.setattr(C, "tracking_tracker_config_sha", lambda: sha)
    monkeypatch.setattr(checks, "tracking_tracker_config_sha", lambda: sha)
    monkeypatch.setattr(T, "PROTOCOL_TRACKER_SHA", sha)
    return sha


def test_defaults_from_tracking_protocol_v2():
    assert T.DEFAULT_IMGSZ == C.tracking_detector_imgsz() == 960
    assert T.DEFAULT_CONF == C.tracking_detector_conf() == 0.25
    assert T.DEFAULT_TRACKER == C.tracking_tracker_name() == "botsort"
    assert C.tracking_report_split() == [f"{i:04d}" for i in range(11, 21)]
    assert C.tracking_selection_split() == [f"{i:04d}" for i in range(0, 11)]
    assert "model_id" in C.tracking_mask_settings()


def test_yaml_sha_mismatch_systemexit(tmp_path, monkeypatch):
    pkg = tmp_path / "ultralytics"
    cfg = pkg / "cfg" / "trackers"
    cfg.mkdir(parents=True)
    body = b"tracker_type: botsort\ntrack_high_thresh: 0.5\n"
    (cfg / "botsort.yaml").write_bytes(body)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    fake = types.ModuleType("ultralytics")
    fake.__file__ = str(pkg / "__init__.py")
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    dst = T.frozen_tracker_yaml(tmp_path / "out", "botsort")
    with pytest.raises(SystemExit, match="ultralytics version mismatch"):
        T.assert_tracker_protocol_sha(dst, "botsort")


def test_trk_01_v2_pass(monkeypatch):
    sub = FIX / "trk_v2_pass"
    _patch_protocol_sha(monkeypatch, sub / "tracking" / "botsort.yaml")
    r = checks.trk_01(sub, "triet")
    assert r.status == "PASS"
    assert "IDF1_kitti_filtered" in r.details[0]


def test_trk_01_v2_fail_seg(monkeypatch):
    sub = FIX / "trk_v2_fail_seg"
    _patch_protocol_sha(monkeypatch, sub / "tracking" / "botsort.yaml")
    r = checks.trk_01(sub, "triet")
    assert r.status == "FAIL"
    assert any("detect" in d for d in r.details)


def test_trk_01_v2_fail_sequences(monkeypatch):
    sub = FIX / "trk_v2_fail_sequences"
    _patch_protocol_sha(monkeypatch, sub / "tracking" / "botsort.yaml")
    r = checks.trk_01(sub, "triet")
    assert r.status == "FAIL"
    assert any("sequences" in d for d in r.details)


def test_trk_01_v2_fail_sha(monkeypatch):
    sub = FIX / "trk_v2_fail_sha"
    _patch_protocol_sha(monkeypatch, sub / "tracking" / "botsort.yaml")
    r = checks.trk_01(sub, "triet")
    assert r.status == "FAIL"
    assert any("sha" in d.lower() for d in r.details)


def test_trk_01_v2_fail_missing_kitti_filtered(monkeypatch):
    sub = FIX / "trk_v2_fail_no_kitti_filtered"
    _patch_protocol_sha(monkeypatch, sub / "tracking" / "botsort.yaml")
    r = checks.trk_01(sub, "triet")
    assert r.status == "FAIL"
    assert any("metrics_kitti_filtered" in d for d in r.details)


def test_trk_01_legacy_v1_still_pass():
    root = Path(tempfile.mkdtemp()) / "pass"
    make_fixtures.main(["--out", str(root)])
    try:
        r = checks.trk_01(root / "triet", "triet")
        assert r.status == "PASS"
        assert "legacy" in " ".join(r.details).lower()
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)


def _fake_kitti_eval(result_json, kitti, out_dir, sequences, device="0", conf=None, imgsz=640, tracker="bytetrack"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = json.loads(Path(result_json).read_text(encoding="utf-8"))
    conf_eff = 0.1 if conf is None else float(conf)
    doc = {
        "schema": "handoff-tracking-v1",
        "detector_model_id": r["model"],
        "tracker": tracker,
        "imgsz": imgsz,
        "conf": conf_eff,
        "metrics": {"IDF1": 0.5, "ID_switches": 1, "MOTA": 0.4, "HOTA": None},
        "metrics_detail": {"overall": {"IDF1": 0.5, "ID_switches": 1, "MOTA": 0.4, "HOTA": None, "FP": 2, "FN": 3, "GT": 10}},
        "metrics_kitti_filtered": {"IDF1": 0.6, "ID_switches": 0, "MOTA": 0.55, "HOTA": None, "FP": 1, "FN": 2, "GT": 8},
        "mean_det_track_ms": 12.5,
        "sequences": sequences,
    }
    (out_dir / "tracking_metrics.json").write_text(json.dumps(doc, indent=2) + chr(10), encoding="utf-8")
    return doc["metrics"]


def _result(tmp: Path, model: str = "yolov8s") -> Path:
    p = tmp / f"result_{model}_seed17.json"
    p.write_text(json.dumps({"model": model, "best_pt": {"sha256": "ab" * 32, "path": "x.pt"}}), encoding="utf-8")
    return p


def test_sweep_split_specific_dirs_and_aggregate(tmp_path):
    res = _result(tmp_path)
    out = tmp_path / "sweep"
    kitti = tmp_path / "kitti"
    S.run_sweep(
        [res], kitti, out, "dev",
        imgsz_list=[640], conf_list=[0.25], trackers=["bytetrack"],
        kitti_eval_fn=_fake_kitti_eval,
    )
    combo = "yolov8s_bytetrack_img640_conf0.25"
    assert (out / "dev" / combo / "tracking_metrics.json").is_file()
    S.run_sweep(
        [res], kitti, out, "dev",
        imgsz_list=[960], conf_list=[0.25], trackers=["bytetrack"],
        kitti_eval_fn=_fake_kitti_eval,
    )
    md = (out / "sweep_dev.md").read_text(encoding="utf-8")
    assert "yolov8s_bytetrack_img640_conf0.25" in md
    assert "yolov8s_bytetrack_img960_conf0.25" in md
    doc = json.loads((out / "sweep_dev.json").read_text(encoding="utf-8"))
    assert len(doc["rows"]) == 2


def test_run_machine_sh_kitti_uses_detect_and_tracking_v2():
    sh = (PKG / "machine" / "run_machine.sh").read_text(encoding="utf-8")
    assert "result_yolov8s_seed17.json" in sh
    assert "tracking_v2_" in sh
    ps = (PKG / "machine" / "run_machine.ps1").read_text(encoding="utf-8")
    assert "result_yolov8s_seed17.json" in ps
    assert "tracking_v2_" in ps
