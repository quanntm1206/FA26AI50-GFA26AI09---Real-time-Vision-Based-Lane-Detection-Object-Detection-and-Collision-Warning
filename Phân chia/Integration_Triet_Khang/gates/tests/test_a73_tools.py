"""Synthetic tests for dataset/a73 tools (no real A/RAW data, no real models)."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73"), str(PKG / "machine"), str(PKG / "gates")]

import a73_camera_profile as CAM  # noqa: E402
import a73_cvat_xml_v2 as CVAT  # noqa: E402
import a73_prelabel_v2 as PRE  # noqa: E402
import a73_track_clips as CLIP  # noqa: E402


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def _write_jpg(path: Path, h: int, w: int, color=(40, 80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def _det_result(tmp: Path, weights: Path | None = None) -> Path:
    if weights is None:
        weights = tmp / "yolov8s_best.pt"
        weights.write_bytes(b"fake-weights")
    doc = {
        "schema": "object-rv2-result-v1",
        "model": "yolov8s",
        "best_pt": {"path": str(weights), "bytes": weights.stat().st_size, "sha256": _sha_file(weights)},
    }
    p = tmp / "result_yolov8s_seed17.json"
    p.write_text(json.dumps(doc) + chr(10), encoding="utf-8", newline=chr(10))
    return p


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = types.SimpleNamespace(tolist=lambda: xyxy)
        self.conf = types.SimpleNamespace(tolist=lambda: conf)
        self.cls = types.SimpleNamespace(tolist=lambda: cls)

    def __len__(self):
        return len(self.xyxy.tolist())


class _FakeModel:
    def __init__(self, boxes_by_call=None):
        self.calls = 0
        self.boxes_by_call = boxes_by_call or []
        self.names = {0: "car", 1: "motorcycle", 2: "pedestrian", 3: "rider"}

    def predict(self, img, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        h, w = img.shape[:2]
        if self.boxes_by_call:
            xyxy, conf, cls = self.boxes_by_call[min(self.calls - 1, len(self.boxes_by_call) - 1)]
        else:
            # one car; for tall dashcam images also a box into the padding band
            xyxy = [[10, 10, 50, 40]]
            if h == 1088:
                xyxy.append([20, 1070, 60, 1088])
            conf = [0.9] * len(xyxy)
            cls = [0] * len(xyxy)
        res = types.SimpleNamespace(boxes=_Boxes(xyxy, conf, cls), names=self.names)
        return [res]


def _queue_csv(path: Path, rows: list[dict]) -> None:
    fields = ["split", "block_id", "lighting", "road_speed_proxy", "priority", "source",
              "session", "frame_file", "video_ms", "reason", "speed_kmh", "lat", "lon",
              "left_type", "right_type", "crossing", "notes"]
    with path.open("w", encoding="utf-8-sig", newline=chr(10)) as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            base = {k: "" for k in fields}
            base.update(r)
            w.writerow(base)


def test_prelabel_resume_dashcam_clip_and_manifest(tmp_path):
    a_root = tmp_path / "A"
    # A73 frame 1080p + dashcam 1088
    f1 = "sess/frames/0001.jpg"
    f2 = "dashcam_frames/VID_017_0000.jpg"
    f3 = "sess/frames/0002.jpg"
    _write_jpg(a_root / f1, 1080, 1920)
    _write_jpg(a_root / f2, 1088, 1920)
    _write_jpg(a_root / f3, 1080, 1920)
    q = tmp_path / "eval_split.csv"
    _queue_csv(q, [
        {"split": "eval", "block_id": "b1", "lighting": "day", "source": "A73", "session": "sess",
         "frame_file": f1, "video_ms": "1000"},
        {"split": "eval", "block_id": "b1", "lighting": "day", "source": "dashcam", "session": "d",
         "frame_file": f2, "video_ms": "2000"},
        {"split": "pool", "block_id": "b2", "lighting": "night", "source": "A73", "session": "sess",
         "frame_file": f3, "video_ms": "3000"},
    ])
    det = _det_result(tmp_path)
    out = tmp_path / "objects_v2"
    model = _FakeModel()

    # first run interrupted: write only first row into partial via resume path
    summary1 = PRE.run_prelabel(
        a_root=a_root, queue_path=q, det_result=det, out_dir=out,
        splits=["eval", "pool"], device="cpu", resume=False, model=model,
    )
    assert summary1["frames_total"] == 3
    jsonl = out / "object_frames.jsonl"
    man = json.loads((out / "objects_manifest.json").read_text(encoding="utf-8"))
    assert man["counts"]["frames"] == 3
    assert man["counts"]["per_split"]["eval"] == 2
    assert man["protocol_sha256"] == PRE.sha256_file(PRE.PROTOCOL_PATH)

    recs = [json.loads(x) for x in jsonl.read_text(encoding="utf-8").splitlines() if x]
    by = {r["frame_file"]: r for r in recs}
    assert by[f2]["image_wh"] == [1920, 1088]
    assert by[f2]["image_height_effective"] == 1080
    # padding-band box must be clipped to y<=1080
    ys = [b["xyxy"][3] for b in by[f2]["boxes"]]
    assert all(y <= 1080.0 + 1e-6 for y in ys)

    # resume: move jsonl back to partial, drop last record, refuse without --resume, then resume
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    partial = jsonl.with_name(jsonl.name + ".partial")
    jsonl.rename(partial)
    (out / "objects_manifest.json").unlink()
    partial.write_text(chr(10).join(lines[:1]) + chr(10), encoding="utf-8", newline=chr(10))
    with pytest.raises(SystemExit, match="resume"):
        PRE.run_prelabel(a_root=a_root, queue_path=q, det_result=det, out_dir=out,
                         splits=["eval", "pool"], device="cpu", resume=False, model=_FakeModel())
    model2 = _FakeModel()
    summary2 = PRE.run_prelabel(
        a_root=a_root, queue_path=q, det_result=det, out_dir=out,
        splits=["eval", "pool"], device="cpu", resume=True, model=model2,
    )
    assert summary2["frames_skipped_resume"] == 1
    assert summary2["frames_written"] == 2
    assert summary2["frames_total"] == 3


def _sample_v1_xml(path: Path) -> None:
    lines = [
        "<?xml version='1.0' encoding='utf-8'?>",
        "<annotations>",
        "  <version>1.1</version>",
        "  <meta><task><labels>",
        "    <label><name>lane_marking</name></label>",
        "    <label><name>car</name></label>",
        "    <label><name>motorcycle</name></label>",
        "  </labels></task></meta>",
        '  <image id="0" name="img0.jpg" width="100" height="80">',
        '    <box label="car" source="manual" occluded="0" xtl="1.00" ytl="2.00" xbr="10.00" ybr="20.00" z_order="0">',
        '      <attribute name="reviewed">false</attribute>',
        "    </box>",
        '    <polyline label="lane_marking" source="manual" occluded="0" points="1.0,2.0;3.0,4.0" z_order="0">',
        '      <attribute name="side">left</attribute>',
        "    </polyline>",
        "  </image>",
        '  <image id="1" name="img1.jpg" width="100" height="80">',
        '    <polyline label="lane_marking" source="manual" occluded="0" points="5.0,6.0;7.0,8.0" z_order="0" />',
        "  </image>",
        "</annotations>",
        "",
    ]
    path.write_text(chr(10).join(lines), encoding="utf-8", newline=chr(10))


def test_cvat_xml_v2_preserves_polylines_replaces_boxes(tmp_path):
    v1 = tmp_path / "v1.xml"
    _sample_v1_xml(v1)
    fmap = tmp_path / "frame_map.csv"
    with fmap.open("w", encoding="utf-8", newline=chr(10)) as fh:
        w = csv.DictWriter(fh, fieldnames=["cvat_name", "frame_file", "split", "source", "session"])
        w.writeheader()
        w.writerow({"cvat_name": "img0.jpg", "frame_file": "a/0.jpg", "split": "eval", "source": "A73", "session": "s"})
        w.writerow({"cvat_name": "img1.jpg", "frame_file": "a/1.jpg", "split": "eval", "source": "A73", "session": "s"})
    objects = tmp_path / "object_frames.jsonl"
    recs = [
        {"frame_file": "a/0.jpg", "boxes": [{"label": "car", "confidence": 0.9, "xyxy": [2, 3, 8, 9], "vehicle_type": None}]},
        {"frame_file": "a/1.jpg", "boxes": [{"label": "motorcycle", "confidence": 0.8, "xyxy": [4, 5, 12, 15], "vehicle_type": None}]},
    ]
    objects.write_text(chr(10).join(json.dumps(r) for r in recs) + chr(10), encoding="utf-8", newline=chr(10))
    out = tmp_path / "cvat_v2" / "cvat_eval_annotations_v2.xml"
    summary = CVAT.build_cvat_v2(v1, fmap, objects, out)
    assert summary["ok"] is True
    root = ET.parse(out).getroot()
    imgs = [el for el in root if el.tag == "image"]
    assert len(imgs[0].findall("box")) == 1
    assert imgs[0].find("box").attrib["source"] == "auto"
    assert imgs[0].find("polyline").attrib["points"] == "1.0,2.0;3.0,4.0"
    assert imgs[0].find("polyline").find("attribute").text == "left"
    # v1 manual box removed
    assert imgs[0].find("box").attrib["xtl"] == "2.00"
    assert (out.parent / "xml_check.json").is_file()
    assert (out.parent / "README.md").is_file()


def test_cvat_check_fails_on_altered_polyline_unknown_label_oob(tmp_path):
    v1 = tmp_path / "v1.xml"
    _sample_v1_xml(v1)
    # good v2 first
    fmap = tmp_path / "frame_map.csv"
    with fmap.open("w", encoding="utf-8", newline=chr(10)) as fh:
        w = csv.DictWriter(fh, fieldnames=["cvat_name", "frame_file", "split", "source", "session"])
        w.writeheader()
        w.writerow({"cvat_name": "img0.jpg", "frame_file": "a/0.jpg", "split": "eval", "source": "A73", "session": "s"})
        w.writerow({"cvat_name": "img1.jpg", "frame_file": "a/1.jpg", "split": "eval", "source": "A73", "session": "s"})
    objects = tmp_path / "objs.jsonl"
    objects.write_text(chr(10).join([
        json.dumps({"frame_file": "a/0.jpg", "boxes": [{"label": "car", "xyxy": [1, 1, 2, 2]}]}),
        json.dumps({"frame_file": "a/1.jpg", "boxes": []}),
    ]) + chr(10), encoding="utf-8", newline=chr(10))
    out = tmp_path / "ok.xml"
    CVAT.build_cvat_v2(v1, fmap, objects, out)

    bad_poly = tmp_path / "bad_poly.xml"
    bad_poly.write_bytes(out.read_bytes().replace(b"1.0,2.0;3.0,4.0", b"9.0,9.0;8.0,8.0"))
    with pytest.raises(AssertionError, match="polylines"):
        CVAT.check_cvat_v2(v1, bad_poly)

    bad_label = tmp_path / "bad_label.xml"
    bad_label.write_bytes(out.read_bytes().replace(b'label="car"', b'label="airplane"'))
    with pytest.raises(AssertionError, match="unknown box label"):
        CVAT.check_cvat_v2(v1, bad_label)

    bad_oob = tmp_path / "bad_oob.xml"
    root = ET.parse(out).getroot()
    box = root.find("image").find("box")
    box.set("xbr", "999.00")
    ET.ElementTree(root).write(str(bad_oob), encoding="utf-8", xml_declaration=True)
    with pytest.raises(AssertionError):
        CVAT.check_cvat_v2(v1, bad_oob)


def test_camera_profile_scale_centre_pitch_sign(tmp_path):
    raw = tmp_path / "RAW"
    sess = "20261004_082052"
    doc_dir = raw / "raw" / "Documents" / "LaneTeach" / sess
    doc_dir.mkdir(parents=True)
    cam = {
        "intrinsics_fx_fy_cx_cy_s": [2663.158, 2663.158, 0, 0, 0],
        "pixel_array_size": [4000, 3000],
        "active_array": [0, 0, 4000, 3000],
    }
    (doc_dir / "camera.json").write_text(json.dumps(cam) + chr(10), encoding="utf-8", newline=chr(10))
    (raw / "vehicle_setup.json").write_text(json.dumps({"mount": "windshield centre"}) + chr(10),
                                           encoding="utf-8", newline=chr(10))
    frames = doc_dir / "frames.csv"
    with frames.open("w", encoding="utf-8", newline=chr(10)) as fh:
        w = csv.DictWriter(fh, fieldnames=["video_ms", "pitch_deg", "roll_deg", "speed_mps"])
        w.writeheader()
        # ignored (slow)
        w.writerow({"video_ms": "0", "pitch_deg": "99", "roll_deg": "99", "speed_mps": "1"})
        # used
        w.writerow({"video_ms": "100", "pitch_deg": "2", "roll_deg": "-1", "speed_mps": "5"})
        w.writerow({"video_ms": "200", "pitch_deg": "4", "roll_deg": "1", "speed_mps": "6"})
        w.writerow({"video_ms": "300", "pitch_deg": "6", "roll_deg": "3", "speed_mps": "7"})

    # pure math unit
    K = CAM.scale_intrinsics(2663.158, 2663.158, 4000, 1920, 1080)
    assert K["scale"] == pytest.approx(1920 / 4000)
    assert K["crop_height_px"] == pytest.approx(4000 * 9 / 16)
    assert K["fx"] == pytest.approx(2663.158 * 1920 / 4000)
    assert K["cx"] == 960.0 and K["cy"] == 540.0

    out = tmp_path / "a73" / f"{sess}.json"
    summary = CAM.build_camera_profile(
        raw_root=raw, session=sess, video_wh=(1920, 1080), height_m=1.5,
        height_source="user estimate 2026-10-08", out_json=out, pitch_sign=-1.0,
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["calibration_valid"] is False
    assert "gravity_pitch_deg_median" not in doc  # camera_profile_v1 has additionalProperties false
    side = json.loads((out.parent / f"{sess}.calibration.json").read_text(encoding="utf-8"))
    assert side["gravity_pitch_deg_median"] == pytest.approx(4.0)  # median of 2,4,6
    assert doc["camera_pitch_deg"] == pytest.approx(-4.0)
    assert doc["camera_roll_deg"] == pytest.approx(1.0)
    assert doc["fx"] == pytest.approx(K["fx"])
    assert (out.parent / f"{sess}_pitch_series.csv").is_file()
    assert summary["scale"] == pytest.approx(K["scale"])


def test_track_clip_selection_eval_spacing_stratification(tmp_path):
    spec = [
        (0, 5, "day", "eval", "A73"),
        (10_000, 9, "day", "eval", "A73"),  # close to 0; skipped after 0 if 0 picked first by score? score 9 wins first
        (120_000, 3, "day", "eval", "A73"),
        (40_000, 4, "night", "eval", "A73"),
        (160_000, 2, "night", "eval", "A73"),
        (80_000, 6, "dusk", "eval", "A73"),
        (200_000, 1, "dusk", "eval", "A73"),
        (240_000, 8, "day", "pool", "A73"),
        (280_000, 8, "day", "eval", "dashcam"),
    ]
    rows = []
    objects = {}
    for i, (ms, vru_n, light, split, src) in enumerate(spec):
        ff = f"f{i}.jpg"
        rows.append({
            "split": split, "block_id": "b1", "lighting": light, "source": src,
            "session": "S1", "frame_file": ff, "video_ms": str(ms),
        })
        objects[ff] = {
            "frame_file": ff,
            "boxes": [{"label": "motorcycle", "xyxy": [0, 0, 1, 1]}] * vru_n,
        }

    picked = CLIP.select_track_clips(rows, objects, n=6, min_gap_ms=30_000, seed=17)
    assert all(p["split"] == "eval" and p["source"] == "A73" for p in picked)
    assert {p["lighting"] for p in picked} == {"day", "night", "dusk"}
    # day first choice is highest VRU at 10s; second day cannot be 0 (gap) so 120s
    day = [p for p in picked if p["lighting"] == "day"]
    assert float(day[0]["video_ms"]) == 10_000
    if len(day) > 1:
        assert float(day[1]["video_ms"]) == 120_000
    by_sess: dict[str, list[float]] = {}
    for p in picked:
        by_sess.setdefault(p["session"], []).append(float(p["video_ms"]))
    for ms_list in by_sess.values():
        ms_list.sort()
        for a, b in zip(ms_list, ms_list[1:]):
            assert b - a >= 30_000


def test_cvat_video_xml_track_structure(tmp_path):
    jsonl = tmp_path / "tracks.jsonl"
    rows = []
    for fi in range(5):
        dets = [{
            "track_id": "7",
            "label": "car",
            "bbox_xyxy_px": [10 + fi, 20, 30 + fi, 40],
            "confidence": 0.9,
        }]
        if fi < 3:
            dets.append({
                "track_id": "3",
                "label": "pedestrian",
                "bbox_xyxy_px": [1, 2, 3, 4],
                "confidence": 0.8,
            })
        rows.append({
            "schema": "track-frame-v1",
            "source": {"frame_index": fi},
            "detections": dets,
        })
    jsonl.write_text(chr(10).join(json.dumps(r) for r in rows) + chr(10), encoding="utf-8", newline=chr(10))
    tracks = CLIP.tracks_from_jsonl(jsonl)
    out = tmp_path / "clip.xml"
    CLIP.write_cvat_video_xml(tracks, out, n_frames=5)
    root = ET.parse(out).getroot()
    trs = root.findall("track")
    assert len(trs) == 2
    assert all(t.attrib["source"] == "auto" for t in trs)
    # ids are remapped 0..n-1
    assert {t.attrib["id"] for t in trs} == {"0", "1"}
    by_label = {t.attrib["label"]: t for t in trs}
    for tr in trs:
        boxes = tr.findall("box")
        assert boxes
        assert all(b.attrib["keyframe"] == "1" for b in boxes)
        assert boxes[0].find("attribute").attrib["name"] == "reviewed"
        assert boxes[0].find("attribute").text == "false"
    # car visible on frames 0-4 = the whole clip: every box visible, no outside keyframe past the last frame
    car = [(int(b.attrib["frame"]), b.attrib["outside"]) for b in by_label["car"].findall("box")]
    assert car == [(0, "0"), (1, "0"), (2, "0"), (3, "0"), (4, "0")]
    # pedestrian visible on frames 0-2: last real box stays visible, then an outside keyframe on frame 3
    ped = [(int(b.attrib["frame"]), b.attrib["outside"]) for b in by_label["pedestrian"].findall("box")]
    assert ped == [(0, "0"), (1, "0"), (2, "0"), (3, "1")]


def test_cvat_video_xml_gap_gets_outside_keyframe(tmp_path):
    jsonl = tmp_path / "tracks.jsonl"
    rows = [{"schema": "track-frame-v1", "source": {"frame_index": fi},
             "detections": ([{"track_id": "5", "label": "car", "bbox_xyxy_px": [1, 1, 9, 9], "confidence": 0.9}] if fi in (0, 1, 4) else [])}
            for fi in range(6)]
    jsonl.write_text(chr(10).join(json.dumps(r) for r in rows) + chr(10), encoding="utf-8", newline=chr(10))
    out = tmp_path / "gap.xml"
    CLIP.write_cvat_video_xml(CLIP.tracks_from_jsonl(jsonl), out, n_frames=6)
    boxes = [(int(b.attrib["frame"]), b.attrib["outside"]) for b in ET.parse(out).getroot().find("track").findall("box")]
    assert boxes == [(0, "0"), (1, "0"), (2, "1"), (4, "0"), (5, "1")]


def test_run_track_clips_writes_clips_csv(tmp_path):
    a_root = tmp_path / "A"
    raw = tmp_path / "RAW"
    q = tmp_path / "q.csv"
    rows = []
    objects_lines = []
    for i, (ms, light, vru) in enumerate([
        (0, "day", 2), (40_000, "night", 1), (80_000, "dusk", 3),
    ]):
        ff = f"s/frames/{i:04d}.jpg"
        rows.append({"split": "eval", "block_id": "b", "lighting": light, "source": "A73",
                     "session": "SESS", "frame_file": ff, "video_ms": str(ms)})
        objects_lines.append(json.dumps({
            "frame_file": ff,
            "boxes": [{"label": "pedestrian", "xyxy": [0, 0, 1, 1]}] * vru,
        }))
    _queue_csv(q, rows)
    objs = tmp_path / "objects.jsonl"
    objs.write_text(chr(10).join(objects_lines) + chr(10), encoding="utf-8", newline=chr(10))

    def fake_extract(mp4, t0, seconds, fps, frames_dir):
        frames_dir.mkdir(parents=True, exist_ok=True)
        n = int(round(seconds * fps))
        for i in range(n):
            _write_jpg(frames_dir / f"{i:06d}.jpg", 64, 96)

    def fake_export(det_result, frames_dir, sequence_id, fps, out_jsonl, device):
        # one track across first 3 frames
        lines = []
        frames = sorted(frames_dir.glob("*.jpg"))
        for i, _fp in enumerate(frames):
            det = []
            if i < 3:
                det = [{"track_id": "1", "label": "car", "bbox_xyxy_px": [1, 2, 3, 4], "confidence": 0.9}]
            lines.append(json.dumps({
                "schema": "track-frame-v1",
                "source": {"frame_index": i},
                "detections": det,
            }))
        out_jsonl.write_text(chr(10).join(lines) + chr(10), encoding="utf-8", newline=chr(10))
        return {"frames": len(frames)}

    det = _det_result(tmp_path)
    out = tmp_path / "track_clips_v1"
    summary = CLIP.run_track_clips(
        a_root=a_root, raw_root=raw, queue_path=q, objects_path=objs, out_dir=out,
        n=3, seconds=1.0, fps=5.0, det_result=det,
        extract_fn=fake_extract, export_fn=fake_export,
    )
    assert summary["n_clips"] == 3
    clips = list(csv.DictReader((out / "clips.csv").open(encoding="utf-8")))
    assert len(clips) == 3
    assert {c["lighting"] for c in clips} == {"day", "night", "dusk"}
    # each clip has xml with outside on last frame
    xmls = list(out.glob("clip_*/clip_*.xml"))
    assert len(xmls) == 3
    root = ET.parse(xmls[0]).getroot()
    boxes = root.find("track").findall("box")
    assert boxes[-1].attrib["outside"] == "1"
    assert (out / "README.md").is_file()

