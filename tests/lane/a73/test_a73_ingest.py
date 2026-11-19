import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

SPEC = importlib.util.spec_from_file_location("a73_ingest", Path(__file__).resolve().parents[3] / "scripts/lane/a73_ingest.py")
ing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ing)

HEADER = "elapsed_ns,image_ts_ns,frame,infer_ms,n_lines,state,left_progress,right_progress,pitch_deg,roll_deg,speed_mps,video_ms,event,lines"


GPS_HEADER = "elapsed_ns,utc_ms,lat,lon,alt_m,h_acc_m,speed_mps,speed_acc_mps,bearing_deg,bearing_acc_deg,video_ms"


def make_session(raw: Path, sid: str = "20261004_080000", seconds: int = 4, gps: bool = False) -> None:
    mov, doc = raw / "Movies/LaneTeach", raw / "Documents/LaneTeach" / sid
    mov.mkdir(parents=True); doc.mkdir(parents=True)
    vw = cv2.VideoWriter(str(mov / f"LaneTeach_{sid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 90))
    for i in range(10 * seconds):
        vw.write(np.full((90, 160, 3), i % 255, np.uint8))
    vw.release()
    (doc / "session.json").write_text(json.dumps({"schema": "laneteach-session-v1", "id": sid}), encoding="utf-8")
    (doc / "teach_profile.json").write_text("{}", encoding="utf-8")
    lines = [HEADER]
    for i in range(10 * seconds):
        state = "CROSS_LEFT" if 20 <= i < 25 else "OK"
        event = "STATE_OK_TO_CROSS_LEFT" if i == 20 else ("VIDEO_START" if i == 0 else "")
        lines.append(f"{i},{i},{i},12.5,2,{state},0.1,0.2,-3.0,0.5,13.9,{i * 100},{event},\"1.0:2.0 3.0:4.0|5.0:6.0\"")
    (doc / "frames.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if gps:                                          # 1 Hz fixes heading north, ~11.1 m per 0.0001 deg lat
        g = [GPS_HEADER] + [f"{i * 10**9},{1791100000000 + i * 1000},{21.0 + i * 0.0001:.7f},105.8000000,12.0,4.0,11.10,0.5,0.0,5.0,{i * 1000}"
                            for i in range(seconds)]
        (doc / "gps.csv").write_text("\n".join(g) + "\n", encoding="utf-8")


def test_ingest_end_to_end(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_session(raw)
    sessions = ing.find_sessions(raw)
    assert set(sessions) == {"20261004_080000"} and set(sessions["20261004_080000"]) == {"dir", "video"}
    res = ing.ingest("20261004_080000", sessions["20261004_080000"], out, 1.0)
    assert res["status"] == "ingested"
    d = out / "20261004_080000"
    qc = json.loads((d / "qc.json").read_text(encoding="utf-8"))
    assert qc["rows"] == 40 and qc["cross_events"] == 1
    assert qc["checks"]["video_present_and_readable"] == "PASS" and qc["checks"]["video_sync_ok"] == "PASS"
    assert qc["speed_kmh"]["p50"] == 50.04
    queue = list(csv.DictReader((d / "label_queue.csv").open(encoding="utf-8-sig")))
    reasons = {r["reason"] for r in queue}
    assert {"grid", "pre_cross", "cross_event", "post_cross"} <= reasons
    assert all((d / r["frame_file"]).exists() for r in queue)
    assert [r for r in queue if r["reason"] == "cross_event"][0]["app_state"] == "CROSS_LEFT"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert len(man["raw_files"]) == 4 and all(len(f["sha256"]) == 64 for f in man["raw_files"])
    assert ing.ingest("20261004_080000", sessions["20261004_080000"], out, 1.0)["status"] == "skipped_exists"


def test_missing_video_warns(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_session(raw)
    for p in (raw / "Movies/LaneTeach").iterdir():
        p.unlink()
    res = ing.ingest("20261004_080000", ing.find_sessions(raw)["20261004_080000"], out, 1.0)
    assert res["overall"] == "WARN" and res["checks"]["video_present_and_readable"] == "WARN"
    assert res["label_queue_frames"] == 0


def test_gps_track_and_geotagged_queue(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_session(raw, gps=True)
    res = ing.ingest("20261004_080000", ing.find_sessions(raw)["20261004_080000"], out, 1.0)
    assert res["checks"]["gps_track"] == "PASS"
    d = out / "20261004_080000"
    g = json.loads((d / "qc.json").read_text(encoding="utf-8"))["gps"]
    assert g["fixes"] == 4 and g["gaps_over_5s"] == 0 and abs(g["track_km"] - 0.0334) < 0.001
    gj = json.loads((d / "track.geojson").read_text(encoding="utf-8"))
    assert gj["features"][0]["geometry"]["coordinates"][0] == [105.8, 21.0]
    assert (d / "track.gpx").read_text(encoding="utf-8").count("<trkpt") == 4
    q = {r["video_ms"]: r for r in csv.DictReader((d / "label_queue.csv").open(encoding="utf-8-sig"))}
    assert q["1000"]["lat"] == "21.0001" and q["1000"]["lon"] == "105.8"


def test_gps_interpolation_skips_long_gaps():
    fixes = [{"vms": 0.0, "lat": 21.0, "lon": 105.0}, {"vms": 1000.0, "lat": 21.001, "lon": 105.0}, {"vms": 9000.0, "lat": 21.1, "lon": 105.0}]
    assert ing.gps_at(fixes, 500) == (21.0005, 105.0)
    assert ing.gps_at(fixes, 5000) is None


def test_v010_session_without_gps_warns(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_session(raw)
    res = ing.ingest("20261004_080000", ing.find_sessions(raw)["20261004_080000"], out, 1.0)
    assert res["checks"]["gps_track"] == "WARN" and not (out / "20261004_080000" / "track.geojson").exists()


def test_v030_imu_health_camera(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_session(raw, gps=True)
    doc = raw / "Documents/LaneTeach/20261004_080000"
    imu = ["elapsed_ns,sensor,x,y,z"] + [f"{i * 20_000_000},{s},0.01,0.02,9.8" for i in range(200) for s in ("gyro", "accel")]
    (doc / "imu.csv").write_text("\n".join(imu) + "\n", encoding="utf-8")
    hl = ["elapsed_ns,video_ms,battery_pct,battery_temp_c,plugged,current_ma,thermal_status,free_gb,infer_ms,model_on",
          "0,,80,35.0,true,500,1,100.0,280.0,true", "10000000000,10000,79,38.5,true,450,2,99.9,300.0,true"]
    (doc / "health.csv").write_text("\n".join(hl) + "\n", encoding="utf-8")
    (doc / "camera.json").write_text(json.dumps({"schema": "laneteach-camera-v1", "focal_lengths_mm": [5.06]}), encoding="utf-8")
    res = ing.ingest("20261004_080000", ing.find_sessions(raw)["20261004_080000"], out, 1.0)
    assert res["checks"]["imu_logged"] == "PASS" and res["checks"]["device_not_critical"] == "PASS"
    assert res["checks"]["app_realtime"] == "PASS"                   # 12.5 ms synthetic rows, threshold 500 ms
    q = json.loads((out / "20261004_080000" / "qc.json").read_text(encoding="utf-8"))
    assert q["imu"]["gyro"]["rate_hz"] == 50.3 and q["health"]["battery_temp_c_max"] == 38.5 and q["camera"]["focal_lengths_mm"] == [5.06]
