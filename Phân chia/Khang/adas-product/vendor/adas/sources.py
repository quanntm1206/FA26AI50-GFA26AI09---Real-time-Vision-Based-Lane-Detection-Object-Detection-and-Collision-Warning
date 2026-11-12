# vendored from ADAS_Pipeline_v1@c0e7743:src/adas/sources.py
"""Frame sources: KITTI Tracking sequence (native size, 10 Hz) or video subsampled to the processing rate."""

from pathlib import Path

import numpy as np


def read_p2(calib_file) -> np.ndarray:
    for line in Path(calib_file).read_text().splitlines():
        if line.startswith("P2:"):
            return np.array(line.split()[1:], float).reshape(3, 4)
    raise ValueError(f"no P2 in {calib_file}")


def kitti_source(cfg, seq: str, max_frames=None) -> dict:
    import cv2

    from .lane import kitti_profile

    root = Path(cfg["paths"]["kitti_tracking"])
    files = sorted((root / "image_02" / seq).glob("*.png"))[:max_frames]
    h, w = cv2.imread(str(files[0])).shape[:2]
    dt_ns = int(1e9 / cfg["ttc"]["fps"])

    def frames():
        for p in files:
            yield cv2.imread(str(p)), int(p.stem) * dt_ns

    return {
        "frames": frames(),
        "width": w,
        "height": h,
        "n": len(files),
        "profile": kitti_profile(cfg, read_p2(root / "calib" / f"{seq}.txt"), w, h),
        "frame_ids": [int(p.stem) for p in files],
    }


def video_source(
    path, camera_json, fps_out: float, frame_size, minutes=None, max_frames=None, start_s: float = 0.0
) -> dict:
    """Every k-th frame so that the rate is ~fps_out (A73 30 fps -> every 3rd, as the lane runner)."""
    import cv2

    W, H = map(int, frame_size)

    def frames():
        cap = cv2.VideoCapture(str(path))
        if start_s:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
        step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / fps_out)))
        t_max = start_s + minutes * 60.0 if minutes else float("inf")
        i = n = 0
        while True:
            ok, bgr = cap.read()
            t_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not ok or t_s > t_max or (max_frames and n >= max_frames):
                break
            if i % step == 0:
                n += 1
                yield (
                    cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA),
                    int(t_s * 1e9),
                )
            i += 1
        cap.release()

    return {"frames": frames(), "width": W, "height": H, "profile": str(camera_json)}


class StreamSpeed:
    """Ego speed sent by the phone in each frame header (GPS replay on the phone); `.at()` like EgoSpeed."""

    def __init__(self):
        self.v = None

    def at(self, _video_ms):
        return self.v


def phone_stream_source(port: int, frame_size, accept_timeout_s: float = 120.0) -> dict:
    """M2: TCP server for the android_adas `stream` mode (phone decodes + JPEG, PC runs the pipeline).

    Phone connects through `adb reverse tcp:PORT tcp:PORT`. Wire format: int32 header_len | header JSON |
    int32 jpeg_len | jpeg (header_len 0 = end). Before the next frame is read, the previous one is answered with
    one JSON line {frame, pc_ms} (pc_ms = time from frame received to the answer), so the phone can log the
    round trip on its own clock. `frames()` yields (bgr, t_ns); headers of yielded frames are kept in `headers`.
    """
    import json
    import socket
    import struct
    import time

    import cv2

    W, H = map(int, frame_size)
    speed = StreamSpeed()
    headers = []

    def read_exact(conn, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("phone closed the stream")
            buf.extend(chunk)
        return bytes(buf)

    def frames():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", int(port)))
        srv.listen(1)
        srv.settimeout(accept_timeout_s)
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        prev = None
        try:
            while True:
                if prev is not None:
                    conn.sendall((json.dumps({"frame": prev[0], "pc_ms": (time.perf_counter() - prev[1]) * 1000.0}) + "\n").encode())
                try:
                    (hl,) = struct.unpack(">i", read_exact(conn, 4))
                except ConnectionError:
                    break
                if hl == 0:
                    break
                hdr = json.loads(read_exact(conn, hl))
                (jl,) = struct.unpack(">i", read_exact(conn, 4))
                jpg = read_exact(conn, jl)
                t_recv = time.perf_counter()
                bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if bgr.shape[1] != W or bgr.shape[0] != H:
                    bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
                hdr["pc_decode_ms"] = (time.perf_counter() - t_recv) * 1000.0
                speed.v = hdr.get("speed_mps")
                headers.append(hdr)
                prev = (hdr["frame"], t_recv)
                yield bgr, int(hdr["video_ms"]) * 1_000_000
        finally:
            conn.close()
            srv.close()

    return {"frames": frames(), "width": W, "height": H, "speed": speed, "headers": headers}
