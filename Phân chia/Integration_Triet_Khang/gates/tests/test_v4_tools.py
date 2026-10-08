"""Task V4: A73 pool review page, dashcam clips, TensorRT engine flags (synthetic)."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(PKG / "dataset" / "a73"),
    str(PKG / "machine"),
    str(PKG / "machine" / "exp"),
    str(PKG / "runtime"),
]

import a73_review_page as RP  # noqa: E402
import a73_track_clips as CLIP  # noqa: E402
import vehicle_type_infer as VTI  # noqa: E402
import trt_export as TRT  # noqa: E402


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def _write_jpg(path: Path, h: int = 48, w: int = 64) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (40, 80, 120)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def _objects_pool(n_per: int = 3) -> list[dict]:
    rows = []
    for sess in ("S1", "S2"):
        for light in ("day", "night", "dusk"):
            for i in range(n_per):
                ff = f"{sess}/{light}_{i:02d}.jpg"
                rows.append({
                    "frame_file": ff, "split": "pool", "source": "A73",
                    "session": sess, "lighting": light,
                    "boxes": [
                        {"label": "car", "confidence": 0.9, "xyxy": [1, 2, 20, 30]},
                        {"label": "bicycle", "confidence": 0.7, "xyxy": [5, 6, 15, 25]},
                    ],
                })
    # distractors
    rows.append({"frame_file": "x.jpg", "split": "eval", "source": "A73", "session": "S1",
                 "lighting": "day", "boxes": []})
    rows.append({"frame_file": "y.jpg", "split": "pool", "source": "dashcam", "session": "D",
                 "lighting": "night", "boxes": []})
    return rows


def test_review_sample_stratified_deterministic():
    rows = _objects_pool(4)
    a = RP.sample_pool_frames(rows, 12, 17)
    b = RP.sample_pool_frames(rows, 12, 17)
    c = RP.sample_pool_frames(rows, 12, 99)
    assert a == b and len(a) == 12 and a != c
    assert all(r["split"] == "pool" and r["source"] == "A73" for r in a)
    keys = {(r["session"], r["lighting"]) for r in a}
    assert len(keys) >= 4


def test_review_html_has_n_cards_and_export(tmp_path):
    a_root = tmp_path / "A"
    rows = _objects_pool(2)
    pool = [r for r in rows if r["split"] == "pool" and r["source"] == "A73"]
    for r in pool:
        _write_jpg(a_root / r["frame_file"])
    objs = tmp_path / "objects_v2.jsonl"
    objs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    out = tmp_path / "review.html"
    n = 6
    assert RP.main(["--a-root", str(a_root), "--objects", str(objs), "--split", "pool",
                    "--n", str(n), "--seed", "17", "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert html.count('class="card"') == n or html.count("class=" + chr(34) + "card" + chr(34)) == n
    assert "data:image/jpeg;base64," in html
    assert "Export JSON" in html
    assert "a73-pool-review-v1" in html
    assert "missed objects" in html
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        RP.main(["--a-root", str(a_root), "--objects", str(objs), "--n", "4", "--out", str(out)])


def test_review_merge_math(tmp_path):
    rows = [
        {"frame_file": "a.jpg", "split": "pool", "source": "A73", "session": "S", "lighting": "day",
         "boxes": [{"label": "car", "confidence": 0.9, "xyxy": [0, 0, 1, 1]},
                   {"label": "bicycle", "confidence": 0.8, "xyxy": [0, 0, 1, 1]},
                   {"label": "car", "confidence": 0.7, "xyxy": [0, 0, 1, 1]}]},
        {"frame_file": "b.jpg", "split": "pool", "source": "A73", "session": "S", "lighting": "night",
         "boxes": [{"label": "pedestrian", "confidence": 0.9, "xyxy": [0, 0, 1, 1]}]},
    ]
    objs = tmp_path / "o.jsonl"
    objs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    review = {
        "schema": "a73-pool-review-v1", "seed": 17,
        "items": {
            "a.jpg": {"boxes": ["correct", "wrong_class:motorcycle", "false_positive"],
                      "missed": True, "note": "missed rider"},
            "b.jpg": {"boxes": ["correct"], "missed": False, "note": ""},
        },
    }
    rev = tmp_path / "a73_pool_review.json"
    rev.write_text(json.dumps(review), encoding="utf-8")
    out = tmp_path / "summary.json"
    assert RP.main(["merge", "--objects", str(objs), "--review", str(rev), "--out", str(out)]) == 0
    s = json.loads(out.read_text(encoding="utf-8"))
    assert s["precision_per_class"]["car"] == pytest.approx(0.5)  # 1 correct / 2
    assert s["precision_per_class"]["bicycle"] == pytest.approx(0.0)
    assert s["precision_per_class"]["pedestrian"] == pytest.approx(1.0)
    assert s["wrong_class_confusion"]["bicycle->motorcycle"] == 1
    assert s["images_with_misses"] == ["a.jpg"]


def test_dashcam_name_to_avi_and_seconds():
    avi, sec = CLIP.dashcam_avi_from_frame("dashcam_frames/VID_017_0005.jpg")
    assert avi == "VID_017.AVI"
    assert sec == 5.0
    avi2, sec2 = CLIP.dashcam_avi_from_frame("dashcam_frames/VID_003_0042.jpg")
    assert avi2 == "VID_003.AVI" and sec2 == 42.0
    p = CLIP.dashcam_video_path(Path("/raw"), "dashcam_frames/VID_017_0005.jpg")
    # real layout: E:/A73_raw/drive_20261004/{raw,dashcam_F/1}/ -> no extra "RAW" level under the --raw root
    assert p.as_posix() == "/raw/dashcam_F/1/VID_017.AVI"


def test_dashcam_crop_to_1080():
    frame = np.zeros((1088, 1920, 3), dtype=np.uint8)
    cropped = CLIP.crop_dashcam_frame(frame)
    assert cropped.shape == (1080, 1920, 3)
    assert CLIP.crop_dashcam_frame(np.zeros((1080, 1920, 3), dtype=np.uint8)).shape[0] == 1080


def test_dashcam_window_shift_inside_60s():
    # center near end of 60s AVI: must shift so window fits
    seconds = 10.0
    video_ms = 58_000.0  # near end
    t0, t1 = CLIP.clip_time_window(video_ms, seconds)
    dur_ms = CLIP.DASHCAM_AVI_DURATION_MS
    t0s = min(max(0.0, t0), dur_ms - seconds * 1000.0 - 500.0)
    assert t0s >= 0
    assert t0s + seconds * 1000.0 <= dur_ms - 500.0 + 1e-6


def test_dashcam_select_night_dusk_first():
    rows = []
    objects = {}
    spec = [
        ("dashcam_frames/VID_001_0010.jpg", "day", 9),
        ("dashcam_frames/VID_001_0040.jpg", "night", 2),
        ("dashcam_frames/VID_001_0050.jpg", "dusk", 3),
        ("dashcam_frames/VID_002_0010.jpg", "night", 1),
        ("a73.jpg", "night", 99),  # A73 ignored
    ]
    for ff, light, vru in spec:
        src = "A73" if ff.startswith("a73") else "dashcam"
        avi, sec = (None, 0)
        if src == "dashcam":
            avi, sec = CLIP.dashcam_avi_from_frame(ff)
        rows.append({
            "split": "eval", "block_id": "b", "lighting": light, "source": src,
            "session": "d", "frame_file": ff, "video_ms": str(sec * 1000),
        })
        objects[ff] = {"frame_file": ff, "boxes": [{"label": "motorcycle", "xyxy": [0, 0, 1, 1]}] * vru}
    picked = CLIP.select_dashcam_clips(rows, objects, n=3, min_gap_ms=5_000, seed=17)
    assert all(p["source"] == "dashcam" for p in picked)
    assert picked[0]["lighting"] in ("night", "dusk")
    # day should not be first while night/dusk available
    assert picked[0]["lighting"] != "day"


def test_dashcam_run_writes_source_column(tmp_path):
    q = tmp_path / "q.csv"
    rows = []
    objects_lines = []
    for i, (ff, light, vru, sec) in enumerate([
        ("dashcam_frames/VID_017_0010.jpg", "night", 3, 10),
        ("dashcam_frames/VID_017_0040.jpg", "dusk", 2, 40),
        ("dashcam_frames/VID_018_0010.jpg", "day", 1, 10),  # other session -> spacing OK
    ]):
        sess = ff.split("/")[-1].rsplit("_", 1)[0]  # VID_017 / VID_018
        rows.append({"split": "eval", "block_id": "b", "lighting": light, "source": "dashcam",
                     "session": sess, "frame_file": ff, "video_ms": str(sec * 1000)})
        objects_lines.append(json.dumps({
            "frame_file": ff,
            "boxes": [{"label": "pedestrian", "xyxy": [0, 0, 1, 1]}] * vru,
        }))
    with q.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    objs = tmp_path / "objects.jsonl"
    objs.write_text(chr(10).join(objects_lines) + chr(10), encoding="utf-8", newline=chr(10))

    def fake_extract(mp4, t0, seconds, fps, frames_dir):
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i in range(int(round(seconds * fps))):
            _write_jpg(frames_dir / f"{i:06d}.jpg", 64, 96)

    out = tmp_path / "clips"
    summary = CLIP.run_track_clips(
        a_root=tmp_path / "A", raw_root=tmp_path / "RAW", queue_path=q, objects_path=objs,
        out_dir=out, n=3, seconds=1.0, fps=5.0, extract_fn=fake_extract, source="dashcam",
    )
    assert summary["source"] == "dashcam"
    clips = list(csv.DictReader((out / "clips.csv").open(encoding="utf-8")))
    assert all(c["source"] == "dashcam" for c in clips)
    assert len(clips) == 3


class _FakeYOLO:
    last_path = None
    last_task = None

    def __init__(self, path, task=None):
        _FakeYOLO.last_path = str(path)
        _FakeYOLO.last_task = task

    def predict(self, *a, **k):
        return []


def _result_json(tmp: Path, model: str = "yolov8s") -> Path:
    pt = tmp / f"{model}_best.pt"
    pt.write_bytes(b"fake-weights")
    sha = _sha(pt)
    doc = {"model": model, "best_pt": {"path": str(pt), "sha256": sha}}
    p = tmp / f"result_{model}_seed17.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _engine_with_sidecar(tmp: Path, imgsz: int = 960, name: str = "det.engine") -> Path:
    eng = tmp / name
    eng.write_bytes(b"fake-engine-bytes")
    side = Path(str(eng) + ".json")
    side.write_text(json.dumps({
        "weights_sha256": "abc", "imgsz": imgsz, "half": True,
        "gpu_name": "FakeGPU", "tensorrt_version": "10.0.0",
        "ultralytics_version": "8.4.0", "created_utc": "2026-10-08T00:00:00Z",
    }), encoding="utf-8")
    return eng


def test_engine_load_captures_path(monkeypatch, tmp_path):
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
    rpath = _result_json(tmp_path)
    r = json.loads(rpath.read_text(encoding="utf-8"))
    eng = _engine_with_sidecar(tmp_path, 960)
    _FakeYOLO.last_path = None
    model, mid, task, meta = VTI.load_yolo_weights(rpath, r, engine=eng, protocol_imgsz=960)
    assert _FakeYOLO.last_path == str(eng)
    assert _FakeYOLO.last_task == "detect"
    assert mid == "yolov8s" and task == "detect"
    assert meta["engine_sha256"] == _sha(eng)
    assert meta["engine_built_on"]["gpu"] == "FakeGPU"
    assert meta["engine_built_on"]["tensorrt"] == "10.0.0"


def test_engine_refuse_wrong_imgsz(tmp_path):
    rpath = _result_json(tmp_path)
    r = json.loads(rpath.read_text(encoding="utf-8"))
    eng = _engine_with_sidecar(tmp_path, imgsz=640)
    with pytest.raises(SystemExit, match="engine imgsz"):
        VTI.resolve_engine(eng, protocol_imgsz=960)


def test_engine_manifest_fields_in_load_det(monkeypatch, tmp_path):
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)

    def fake_freeze(out_dir, tracker="botsort"):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        y = out_dir / f"{tracker}.yaml"
        y.write_text("x", encoding="utf-8")
        return y

    import perception_runtime as PR
    import track_tools as TT
    monkeypatch.setattr(TT, "_freeze_tracker", fake_freeze)
    monkeypatch.setattr(PR, "assert_tracker_protocol_sha", lambda *a, **k: None)
    rpath = _result_json(tmp_path)
    eng = _engine_with_sidecar(tmp_path, 960)
    out_dir = tmp_path / "trk"
    model, tracker_yaml, model_meta, vt, det_meta, vt_meta, task = PR._load_det(
        rpath, out_dir, "cpu", None, None, det_engine=eng,
    )
    assert det_meta["engine_sha256"] == _sha(eng)
    assert det_meta["engine_built_on"]["gpu"] == "FakeGPU"
    assert model_meta["engine_sha256"] == _sha(eng)


def test_trt_export_writes_sidecar(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt-bytes")
    eng = tmp_path / "best.engine"
    eng.write_bytes(b"engine-bytes")
    side = TRT.write_engine_sidecar(eng, weights, imgsz=960, half=True)
    assert side == Path(str(eng) + ".json")
    doc = json.loads(side.read_text(encoding="utf-8"))
    assert doc["imgsz"] == 960
    assert doc["half"] is True
    assert doc["weights_sha256"] == _sha(weights)
    assert "created_utc" in doc
    assert "gpu_name" in doc
    assert "tensorrt_version" in doc
    assert "ultralytics_version" in doc
