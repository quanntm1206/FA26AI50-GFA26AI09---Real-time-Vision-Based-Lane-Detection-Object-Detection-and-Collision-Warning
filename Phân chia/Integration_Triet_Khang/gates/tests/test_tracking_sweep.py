"""P2: tracking_sweep combos, resume, heldout guard, markdown table (fake kitti_eval)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine"), str(PKG / "gates")]
import tracking_sweep as S  # noqa: E402


def _result(tmp: Path, model: str = "yolov8s-seg") -> Path:
    p = tmp / f"result_{model}_seed17.json"
    p.write_text(json.dumps({"model": model, "best_pt": {"sha256": "ab" * 32, "path": "x.pt"}}), encoding="utf-8")
    return p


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


def test_sweep_combos_resume_and_table(tmp_path):
    res = _result(tmp_path)
    out = tmp_path / "sweep"
    kitti = tmp_path / "kitti"
    summary = S.run_sweep(
        [res], kitti, out, "dev",
        imgsz_list=[640, 960],
        conf_list=[0.25, None],
        trackers=["bytetrack"],
        kitti_eval_fn=_fake_kitti_eval,
    )
    assert len(summary["combos"]) == 4
    assert all(not c["skipped"] for c in summary["combos"])
    assert (out / "sweep_dev.json").is_file()
    md = (out / "sweep_dev.md").read_text(encoding="utf-8")
    assert "IDF1_kitti_filtered" in md and "mean_det_track_ms" in md
    assert "yolov8s-seg_bytetrack_img640_conf0.25" in md
    assert "confnone" in md

    # resume: pre-existing metrics -> skipped
    summary2 = S.run_sweep(
        [res], kitti, out, "dev",
        imgsz_list=[640, 960],
        conf_list=[0.25, None],
        trackers=["bytetrack"],
        kitti_eval_fn=_fake_kitti_eval,
    )
    assert all(c["skipped"] for c in summary2["combos"])


def test_heldout_requires_confirm(tmp_path):
    res = _result(tmp_path)
    with pytest.raises(SystemExit, match="confirm-heldout"):
        S.run_sweep([res], tmp_path / "k", tmp_path / "o", "heldout", [640], [None], ["bytetrack"], kitti_eval_fn=_fake_kitti_eval)

    summary = S.run_sweep(
        [res], tmp_path / "k", tmp_path / "o2", "heldout", [640], [None], ["bytetrack"],
        confirm_heldout=True, kitti_eval_fn=_fake_kitti_eval,
    )
    assert summary["sequences"] == S.HELDOUT_SEQS
