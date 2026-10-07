import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HANDOFF = Path(os.environ.get("HANDOFF_ROOT", ""))
PKG = HANDOFF / "Phân chia" / "Integration_Triet_Khang"
pytestmark = pytest.mark.skipif(not PKG.is_dir(), reason="HANDOFF_ROOT not set")
if PKG.is_dir():
    sys.path[:0] = [str(PKG / "gates")]
    from checks import _check_range_risk_rows  # noqa: E402
    from jsonschema_lite import validate  # noqa: E402

from geodepth.integration.handoff_hook import FusionEngine  # noqa: E402

CAMERA = HANDOFF.parent / "camera_profiles" / "kitti_tracking" / "0000.json"
SIZE_PRIOR = PKG / "gates" / "fixtures" / "example_pass" / "khang" / "fusion" / "size_prior_v1.json"
TS0 = 1_659_501_578_000_000


FY, CY, H_CAM = 721.5377, 172.854, 1.65


def _realistic_prior(tmp_path):
    doc = json.loads(SIZE_PRIOR.read_text(encoding="utf-8"))
    for sect in ("classes", "vehicle_types"):
        for e in doc[sect].values():
            e.update(height_m=1.6, width_m=1.8, length_m=4.2, sigma_m=0.15)
    p = tmp_path / "size_prior.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _engine(tmp_path):
    return FusionEngine.from_files(size_prior=_realistic_prior(tmp_path), camera=CAMERA, residual=None,
                                   depth_out=tmp_path / "depth")


def _box_at(z, x1=560.0):
    """Box of a 1.6 m tall car at range z, consistent with both the size and the ground-contact cue."""
    h = FY * 1.6 / z
    y2 = CY + FY * H_CAM / z
    return (x1, y2 - h, x1 + 1.2 * h, y2)


def _frame(ts):
    return {"frame_id": f"f{ts}", "timestamp_ns": ts, "image_wh": [1242, 375]}


def _track(ts, box=None, vt=None, tid="7", cls="car"):
    box = box or _box_at(15.0)
    return {"frame_id": f"f{ts}", "timestamp_ns": ts, "image_wh": [1242, 375], "detections": [
        {"track_id": tid, "broad_class": cls, "label": cls, "confidence": 0.9, "bbox_xyxy_px": list(box),
         "contact_point_px": [(box[0] + box[2]) / 2, box[3]], "truncated": False, "vehicle_type": vt}]}


def _depth(fid="d0", wh=(644, 364), value=12.0):
    return {"map": np.full((wh[1], wh[0]), value, np.float32), "input_wh": list(wh), "frame_wh": [1242, 375], "frame_id": fid}


def test_rows_valid_and_fail_closed(tmp_path):
    schema = json.loads((PKG / "contracts" / "track_range_risk_v1.schema.json").read_text(encoding="utf-8"))
    eng = _engine(tmp_path)
    rows = []
    vt = {"label": "tall", "confidence": 0.9, "model_id": "yolo11s-cls-car"}
    for k in range(4):
        ts = TS0 + k * 100_000_000
        age = {"depth": 0.0 if k < 3 else 450.0, "lane": None}
        rows += eng(_frame(ts), _track(ts, vt=vt), None, None, _depth(), age)
    assert len(rows) == 4
    for r in rows:
        assert validate(r, schema, schema) == []
    assert _check_range_risk_rows(rows) == []
    assert rows[0]["cues"]["box_core_median"]["value_m"] is not None
    assert rows[-1]["cues"]["box_core_median"]["value_m"] is None
    assert "DEPTH_STALE" in rows[-1]["cues"]["box_core_median"]["reason_codes"]
    assert rows[0]["cues"]["size"]["prior"].startswith("vehicle_types.tall")
    assert all(r["lane_relation"]["relation"] == "UNKNOWN" and r["risk"]["in_ego_path"] is None for r in rows)
    assert rows[-1]["fused"]["range_longitudinal_m"] is not None


def test_track_reappears_with_older_timestamp_resets(tmp_path):
    eng = _engine(tmp_path)
    eng(_frame(TS0 + 500), _track(TS0 + 500), None, None, None, {"depth": None})
    rows = eng(_frame(TS0 + 400), _track(TS0 + 400), None, None, None, {"depth": None})
    assert rows and "TRACK_RESET" in rows[0]["fused"]["reason_codes"]


def test_closing_track_gets_ttc(tmp_path):
    eng = _engine(tmp_path)
    rows = []
    for k in range(6):  # box grows -> range shrinks
        ts = TS0 + k * 100_000_000
        rows += eng(_frame(ts), _track(ts, box=_box_at(20.0 - 1.0 * k)), None, None, None, {"depth": None})
    assert rows[-1]["ttc"]["ttc_seconds"] is not None and rows[-1]["ttc"]["relative_speed_mps"] > 0
    assert rows[0]["ttc"]["ttc_seconds"] is None


def test_unsupported_class_skipped(tmp_path):
    eng = _engine(tmp_path)
    assert eng(_frame(TS0), _track(TS0, cls="traffic light"), None, None, None, {"depth": None}) == []


def test_depth_frames_written_once_per_depth_frame(tmp_path):
    eng = _engine(tmp_path)
    for k in range(3):
        ts = TS0 + k * 100_000_000
        eng(_frame(ts), _track(ts), None, None, _depth(wh=(20, 10), value=5.0), {"depth": 0.0})
    lines = (tmp_path / "depth" / "depth_frames.jsonl").read_text(encoding="utf-8").splitlines()
    schema = json.loads((PKG / "contracts" / "depth_frame_v1.schema.json").read_text(encoding="utf-8"))
    assert len(lines) == 1 and validate(json.loads(lines[0]), schema, schema) == []


def test_conflicting_cues_abstain_with_reason(tmp_path):
    doc = json.loads(SIZE_PRIOR.read_text(encoding="utf-8"))
    doc["classes"]["car"].update(height_m=0.5, sigma_m=0.02)  # size cue ~4.7 m vs ground cue 15 m
    prior = tmp_path / "bad_prior.json"
    prior.write_text(json.dumps(doc), encoding="utf-8")
    eng = FusionEngine.from_files(size_prior=prior, camera=CAMERA)
    rows = eng(_frame(TS0), _track(TS0, box=_box_at(15.0)), None, None, None, {"depth": None})
    f = rows[0]["fused"]
    assert f["range_longitudinal_m"] is None and "CUE_DISAGREEMENT_3SIGMA" in f["reason_codes"]
    assert rows[0]["temporal"]["range_m"] is None and rows[0]["ttc"]["ttc_seconds"] is None


def test_nonpositive_kalman_range_resets_instead_of_crashing():
    from geodepth.integration.handoff_hook import _Track, temporal_update

    st = _Track()
    assert temporal_update(st, 20.0, 0.1, TS0) is not None
    assert temporal_update(st, 5.0, 0.1, TS0 + 100_000_000) is not None   # -150 m/s apparent closing speed
    out = temporal_update(st, 0.5, 50.0, TS0 + 200_000_000)               # noisy cue -> prediction dominates (< 0)
    assert out is None and st.history == [] and st.filt is not None
    assert temporal_update(st, 6.0, 0.5, TS0 + 300_000_000) is not None   # filter restarted cleanly


class _ShiftResidual:
    """Stand-in residual that doubles every range, to detect where it is applied."""

    def correct(self, row, z_a):
        return 2.0 * z_a, 0.1 * z_a


def test_residual_only_applied_to_vehicle_classes_it_was_trained_on(tmp_path):
    eng = _engine(tmp_path)
    plain = eng._size_cue(_track(TS0, cls="person")["detections"][0], [1242, 375], TS0)[0].longitudinal_m
    eng.residual = _ShiftResidual()
    person = eng._size_cue(_track(TS0, cls="person")["detections"][0], [1242, 375], TS0)[0].longitudinal_m
    car_plain = FusionEngine.from_files(size_prior=_realistic_prior(tmp_path), camera=CAMERA)._size_cue(
        _track(TS0)["detections"][0], [1242, 375], TS0)[0].longitudinal_m
    car = eng._size_cue(_track(TS0)["detections"][0], [1242, 375], TS0)[0].longitudinal_m
    assert person == plain and abs(car - 2 * car_plain) < 1e-9


def test_truck_labelled_pickup_does_not_use_car_pickup_prior(tmp_path):
    doc = json.loads(_realistic_prior(tmp_path).read_text(encoding="utf-8"))
    doc["classes"]["truck"].update(height_m=3.2)
    doc["vehicle_types"]["pickup"].update(height_m=1.7)
    p = tmp_path / "p2.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    eng = FusionEngine.from_files(size_prior=p, camera=CAMERA)
    det = _track(TS0, cls="truck", vt={"label": "pickup", "confidence": 0.9, "model_id": "yolo11s-cls-truck"})["detections"][0]
    h, _, key, _ = eng._height_prior(det, [1242, 375])
    assert h == 3.2 and key == "classes.truck"


def test_edge_truncated_box_uses_class_prior_with_reason(tmp_path):
    eng = _engine(tmp_path)
    vt = {"label": "tall", "confidence": 0.9, "model_id": "m"}
    det = _track(TS0, box=(400.0, 250.0, 700.0, 375.0), vt=vt)["detections"][0]  # bottom cut by the image border
    cue, key, _ = eng._size_cue(det, [1242, 375], TS0)
    assert key == "classes.car" and "SIZE_BOX_TRUNCATED" in cue.reason_codes


def test_one_bad_detection_does_not_drop_the_frame(tmp_path):
    eng = _engine(tmp_path)
    good = _track(TS0)["detections"][0]
    bad = dict(good, track_id="9", bbox_xyxy_px=[600.0, 200.0, 600.0, 200.0],
               vehicle_type={"label": "tall", "confidence": None, "model_id": "m"})
    rows = eng(_frame(TS0), {"detections": [bad, good]}, None, None, None, {"depth": None})
    assert len(rows) == 2
    bad_row = next(r for r in rows if r["track_id"] == "9")
    assert bad_row["fused"]["range_longitudinal_m"] is None and bad_row["fused"]["reason_codes"]
    assert next(r for r in rows if r["track_id"] == "7")["fused"]["range_longitudinal_m"] is not None
