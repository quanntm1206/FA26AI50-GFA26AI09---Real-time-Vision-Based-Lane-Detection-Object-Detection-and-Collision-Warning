"""G2: mask_attach (protocol v2) - pure association + CLI/runtime wiring (synthetic only)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "src"),
    str(REPO / "object_rv2" / "parallel_pipeline"),
    str(PKG / "machine"),
    str(RUNTIME),
    str(GATES),
]

import mask_attach as MA  # noqa: E402
import parallel_perception as PP  # noqa: E402
import parallel_runner as PR  # noqa: E402
import track_tools as T  # noqa: E402
from checks import out_03, _validate_track_file, _mask_attach_declared  # noqa: E402


def _det(label, box, mask=None):
    return {
        "track_id": "1",
        "class_id": 2,
        "label": label,
        "broad_class": "car" if label == "car" else label,
        "confidence": 0.9,
        "bbox_xyxy_px": list(box),
        "contact_point_px": [(box[0] + box[2]) / 2, box[3]],
        "truncated": False,
        "mask": mask,
        "mask_source": "none" if mask is None else "seg_model",
    }


def test_attach_masks_iou_label_greedy_one_to_one_clip_and_no_match():
    dets = [_det("car", [10, 10, 50, 50]), _det("car", [100, 100, 140, 140])]
    seg = [
        ("car", [12, 12, 48, 48], [[0, 0], [60, 0], [60, 60], [0, 60]]),
        ("car", [102, 102, 138, 138], [[110, 110], [130, 110], [130, 130]]),
    ]
    n = MA.attach_masks(dets, seg, iou_thr=0.5)
    assert n == 2
    assert dets[0]["mask_source"] == "seg_model"
    for px, py in dets[0]["mask"]["polygons"][0]:
        assert 10 <= px <= 50 and 10 <= py <= 50

    dets2 = [_det("car", [10, 10, 50, 50])]
    seg2 = [("pedestrian", [10, 10, 50, 50], [[15, 15], [40, 15], [40, 40]])]
    assert MA.attach_masks(dets2, seg2) == 0
    assert dets2[0]["mask"] is None and dets2[0]["mask_source"] == "none"

    dets3 = [_det("car", [0, 0, 10, 10])]
    seg3 = [("car", [50, 50, 60, 60], [[51, 51], [59, 51], [59, 59]])]
    assert MA.attach_masks(dets3, seg3, iou_thr=0.5) == 0

    dets4 = [_det("car", [0, 0, 100, 100]), _det("car", [10, 10, 90, 90])]
    seg4 = [("car", [10, 10, 90, 90], [[20, 20], [80, 20], [80, 80]])]
    assert MA.attach_masks(dets4, seg4) == 1
    assert sum(d["mask"] is not None for d in dets4) == 1
    assert dets4[1]["mask"] is not None


def test_mask_result_rejected_for_seg_detector(tmp_path):
    with pytest.raises(SystemExit, match="mask-result"):
        MA.reject_mask_result_for_seg_detector("yolov8s-seg", tmp_path / "m.json")
    MA.reject_mask_result_for_seg_detector("yolov8s", None)
    rjson = tmp_path / "r.json"
    rjson.write_text(
        json.dumps({"model": "yolov8s-seg", "best_pt": {"path": "x", "sha256": "ab" * 32}}),
        encoding="utf-8",
    )
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    with pytest.raises(SystemExit, match="mask-result"):
        T.export(rjson, imgs, "s", 10.0, tmp_path / "out.jsonl", mask_result=tmp_path / "m.json")


def test_out03_accepts_detect_mask_attach_fixture():
    sub = GATES / "fixtures" / "out03_mask_attach"
    assert _mask_attach_declared(sub)
    r = out_03(sub, "triet")
    assert r.status == "PASS", r.details
    track = sub / "tracks" / "yolov8s" / "track_frames.jsonl"
    errs, _ = _validate_track_file(track, "detect", allow_mask_attach=False)
    assert any("detect model must emit mask" in e for e in errs)
    errs2, st = _validate_track_file(track, "detect", allow_mask_attach=True)
    assert errs2 == []
    assert st["mask_ratio"] is not None and st["mask_ratio"] >= 0.9


def _write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    buf.tofile(str(path))


def _mk_images(tmp: Path, n: int = 4, seq: str = "seq") -> Path:
    d = tmp / seq
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.zeros((64, 96, 3), dtype=np.uint8)
        img[:, :, 1] = 40 + i * 10
        _write_png(d / f"{i:06d}.png", img)
    return d


def _track_row(frame_id: str, ts: int, index: int) -> dict:
    return {
        "schema": "track-frame-v1",
        "frame_id": frame_id,
        "timestamp_ns": int(ts),
        "image_wh": [96, 64],
        "source": {"sequence_id": "seq", "frame_index": index},
        "model": {
            "model_id": "yolov8s",
            "task": "detect",
            "weights_sha256": "ab" * 32,
            "tracker": "botsort",
            "tracker_config_sha256": "cd" * 32,
        },
        "detections": [{
            "track_id": "1", "class_id": 2, "label": "car", "broad_class": "car",
            "confidence": 0.9, "bbox_xyxy_px": [10.0, 10.0, 40.0, 40.0],
            "contact_point_px": [25.0, 40.0], "truncated": False,
            "mask": None, "mask_source": "none",
        }],
        "timing_ms": {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1, "tracking": 0.1},
    }


def test_parallel_mask_every_and_latency(tmp_path, monkeypatch):
    imgs = _mk_images(tmp_path, 4)
    calls = {"mask": 0}

    def fake_build(args, sequence_id, id_map, tracker_tmpdir):
        backends = []

        def obj_infer(fr: PR.Frame):
            fid = id_map[fr.frame_id]
            return _track_row(fid, int(fr.timestamp_ns), fr.frame_id)

        b_obj = PR.Backend("object", lambda img: None)
        b_obj.info = {"model_id": "yolov8s", "weights_sha256": "ab" * 32, "provider": "fake"}
        b_obj._infer_frame = obj_infer
        backends.append(b_obj)

        def mask_infer(fr: PR.Frame):
            calls["mask"] += 1
            time.sleep(0.02)
            return [("car", [10.0, 10.0, 40.0, 40.0], [[12.0, 12.0], [38.0, 12.0], [38.0, 38.0], [12.0, 38.0]])]

        b_mask = PR.Backend("mask", lambda img: None)
        b_mask.info = {"model_id": "yolov8s-seg", "weights_sha256": "ab" * 32, "imgsz": 640, "conf": 0.25}
        b_mask._infer_frame = mask_infer
        backends.append(b_mask)

        det_meta = {
            "model_id": "yolov8s", "weights_sha256": "ab" * 32, "provider": "fake",
            "imgsz": 960, "conf": 0.25, "tracker": "botsort", "tracker_config_sha256": "cd" * 32,
        }
        return backends, None, "detect", det_meta, None, None, None, None

    monkeypatch.setattr(PP, "_build_backends", fake_build)
    out = tmp_path / "out_mask"
    rc = PP._run_cli([
        "--images", str(imgs), "--out-dir", str(out),
        "--det-result", str(tmp_path / "d.json"),
        "--no-depth", "--warmup", "0",
        "--every", "mask=2",
    ])
    assert rc == 0
    tracks = [json.loads(l) for l in (out / "parallel" / "track_frames.jsonl").read_text().splitlines() if l]
    assert len(tracks) == 4
    assert [t["frame_id"] for t in tracks] == [f"seq_{i:06d}" for i in range(4)]
    for i, t in enumerate(tracks):
        d = t["detections"][0]
        if i % 2 == 0:
            assert d["mask"] is not None and d["mask_source"] == "seg_model"
        else:
            assert d["mask"] is None and d["mask_source"] == "none"
    assert calls["mask"] == 2
    report = json.loads((out / "parallel" / "report.json").read_text(encoding="utf-8"))
    assert "mask" in report["models"]
    lat = report.get("mask_latency_ms") or report["runs"]["parallel"]["per_model_infer_ms"].get("mask")
    assert lat is not None and lat["p50"] is not None and lat["n"] == 2
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["models"]["mask"]["model_id"] == "yolov8s-seg"
    assert man["timing_ms"]["mask_p50"] is not None
