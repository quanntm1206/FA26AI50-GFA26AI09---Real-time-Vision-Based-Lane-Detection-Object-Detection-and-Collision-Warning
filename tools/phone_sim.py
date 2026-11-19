"""Replay an A73 LaneTeach session as a phone TCP client (research only)."""
from __future__ import annotations

import argparse
import csv
import json
import socket
import time
from pathlib import Path

import cv2
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.app.protocol import encode


def load_gps(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if not (r.get("video_ms") or "").strip() or not (r.get("speed_mps") or "").strip():
                continue  # fix logged outside the recording / without speed: no video time to align
            rows.append({
                "elapsed_ns": int(float(r["elapsed_ns"])),
                "video_ms": float(r["video_ms"]),
                "t_ns": int(float(r["elapsed_ns"])),
                "speed_mps": float(r["speed_mps"]),
                "speed_acc_mps": float(r.get("speed_acc_mps") or 0.0),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "h_acc_m": float(r.get("h_acc_m") or 0.0),
                "bearing_deg": float(r.get("bearing_deg") or 0.0),
            })
    return rows


def load_imu(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "elapsed_ns": int(float(r["elapsed_ns"])),
                "sensor": r["sensor"],
                "x": float(r["x"]),
                "y": float(r["y"]),
                "z": float(r["z"]),
            })
    return rows


def imu_video_ms(sample: dict, gps0_elapsed: int, gps0_video_ms: float) -> float:
    return (sample["elapsed_ns"] - gps0_elapsed) / 1e6 + gps0_video_ms


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phone client simulator for ADAS live server")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--session-dir", type=Path, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--duration-s", type=float, default=60.0)
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args(argv)

    camera = None
    gps_rows: list[dict] = []
    imu_rows: list[dict] = []
    if args.session_dir is not None:
        cam_path = args.session_dir / "camera.json"
        if cam_path.is_file():
            camera = json.loads(cam_path.read_text(encoding="utf-8"))
        gps_path = args.session_dir / "gps.csv"
        imu_path = args.session_dir / "imu.csv"
        if gps_path.is_file():
            gps_rows = load_gps(gps_path)
        if imu_path.is_file():
            imu_rows = load_imu(imu_path)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {args.video}")

    sock = socket.create_connection((args.host, args.port), timeout=10)
    seq = 0
    session = "phone_sim"
    t0_mono = time.monotonic_ns()

    def send(header: dict, payload: bytes = b"") -> None:
        nonlocal seq
        header = dict(header)
        header.setdefault("session", session)
        header.setdefault("seq", seq)
        header.setdefault("t_ns", time.monotonic_ns() - t0_mono)
        sock.sendall(encode(header, payload))
        seq += 1

    send({
        "type": "hello",
        "device": "phone_sim",
        "camera": camera,
        "source": "sim" if args.session_dir else "video",
        "fps_hint": float(args.fps),
    })

    gps0_elapsed = gps_rows[0]["elapsed_ns"] if gps_rows else 0
    gps0_video_ms = gps_rows[0]["video_ms"] if gps_rows else 0.0
    gps_i = 0
    imu_i = 0
    if imu_rows and gps_rows:
        for s in imu_rows:
            s["_video_ms"] = imu_video_ms(s, gps0_elapsed, gps0_video_ms)

    start_ms = float(args.start_s) * 1000.0
    end_ms = start_ms + float(args.duration_s) * 1000.0
    if start_ms > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_ms)
        # skip sensor history before the window (keep 2 s for the speed filter): one message with minutes of
        # IMU samples exceeds the server's frame-header limit and the connection is dropped
        while gps_i < len(gps_rows) and gps_rows[gps_i]["video_ms"] < start_ms - 2000.0:
            gps_i += 1
        while imu_i < len(imu_rows) and imu_rows[imu_i].get("_video_ms", 0) < start_ms - 2000.0:
            imu_i += 1

    frame_period = 1.0 / max(float(args.fps), 1e-3)
    frame_id = 0
    wall0 = time.perf_counter()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            video_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if video_ms > end_ms:
                break
            h, w = bgr.shape[:2]
            if args.width and w != args.width:
                nh = int(h * (args.width / float(w)))
                bgr = cv2.resize(bgr, (int(args.width), nh), interpolation=cv2.INTER_AREA)
                h, w = bgr.shape[:2]

            # sensors up to current video time
            gps_batch = []
            while gps_i < len(gps_rows) and gps_rows[gps_i]["video_ms"] <= video_ms:
                g = gps_rows[gps_i]
                gps_batch.append({
                    "t_ns": int(g["elapsed_ns"]),
                    "speed_mps": g["speed_mps"],
                    "speed_acc_mps": g["speed_acc_mps"],
                    "lat": g["lat"],
                    "lon": g["lon"],
                    "h_acc_m": g["h_acc_m"],
                    "bearing_deg": g["bearing_deg"],
                })
                gps_i += 1
            imu_batch = []
            while imu_i < len(imu_rows) and imu_rows[imu_i].get("_video_ms", 0) <= video_ms:
                s = imu_rows[imu_i]
                imu_batch.append({
                    "t_ns": int(s["elapsed_ns"]),
                    "sensor": s["sensor"],
                    "x": s["x"],
                    "y": s["y"],
                    "z": s["z"],
                })
                imu_i += 1
            if gps_batch or imu_batch:
                send({"type": "sensor", "gps": gps_batch, "imu": imu_batch})

            ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
            if ok_enc:
                send({
                    "type": "frame",
                    "frame_id": frame_id,
                    "w": int(w),
                    "h": int(h),
                }, buf.tobytes())
            frame_id += 1
            target = wall0 + frame_id * frame_period
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    finally:
        send({"type": "bye"})
        sock.close()
        cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
