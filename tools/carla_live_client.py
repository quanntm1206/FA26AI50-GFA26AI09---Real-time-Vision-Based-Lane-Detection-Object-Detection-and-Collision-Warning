"""Live CARLA -> live_server phone client (research only; needs a running CARLA server).

Drives one protocol episode in synchronous mode and streams it like the phone would:
hello (camera profile, source=carla), JPEG frames with an optional GT header, 1 Hz noisy
GPS speed and ~50 Hz accelerometer samples.  ``carla`` is imported lazily, so ``--help``
works without it.  All scenario logic lives in scripts/risk/carla_scenario.py.

  python tools/carla_live_client.py --server-port 5600 --episode-index 0 --duration-s 60

Research prototype - not a safety system.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

IMU_PER_FRAME = 5  # 10 Hz frames x 5 = 50 Hz accelerometer
GRAVITY = 9.81


def _load_scenario():
    name = "carla_scenario"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "risk" / "carla_scenario.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stream a CARLA safe-gap episode to the ADAS live_server")
    ap.add_argument("--host", default="127.0.0.1", help="CARLA host")
    ap.add_argument("--port", type=int, default=2000, help="CARLA port")
    ap.add_argument("--server-host", default="127.0.0.1", help="live_server TCP host")
    ap.add_argument("--server-port", type=int, default=5600, help="live_server TCP port")
    ap.add_argument("--protocol", type=Path, default=ROOT / "configs" / "risk" / "carla_safe_gap_protocol_v4.json")
    ap.add_argument("--rule", type=Path, default=ROOT / "configs" / "risk" / "safe_gap_rule_v2.json")
    ap.add_argument("--episode-index", type=int, default=0)
    ap.add_argument("--duration-s", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=10.0, help="frame rate sent to the server (sync ticks)")
    ap.add_argument("--gt-out", type=Path, default=None, help="optional gt.jsonl path")
    ap.add_argument("--no-gt-header", action="store_true", help="do not attach GT to frame headers")
    ap.add_argument("--gps-sigma", type=float, default=0.1, help="GPS speed noise sigma (m/s)")
    ap.add_argument("--imu-sigma", type=float, default=0.18, help="accel noise sigma (m/s^2)")
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--seed", type=int, default=2033)
    ap.add_argument("--no-probe", action="store_true", help="skip semantic road-fraction spawn probe")
    ap.add_argument("--no-pace", action="store_true", help="do not sleep to real time")
    return ap


class Sender:
    def __init__(self, sock, session: str = "carla_live") -> None:
        from adas_baselines.app.protocol import encode

        self._encode = encode
        self._sock = sock
        self._session = session
        self._seq = 0

    def send(self, header: dict, payload: bytes = b"") -> None:
        h = dict(header)
        h.setdefault("session", self._session)
        h.setdefault("seq", self._seq)
        self._sock.sendall(self._encode(h, payload))
        self._seq += 1


def imu_samples(t_prev: float, v_prev: float, t_cur: float, v_cur: float, bias: float,
                sigma: float, seed: int, rng) -> list[dict]:
    """~50 Hz accel samples (forward axis = x) from the GT speed change over one frame."""
    import numpy as np
    from adas_baselines.risk.speed_fusion import sim_imu_from_speed

    t = np.linspace(t_prev, t_cur, IMU_PER_FRAME + 1)[1:]
    v = np.linspace(v_prev, v_cur, IMU_PER_FRAME + 1)[1:]
    ax = sim_imu_from_speed(t, v, sigma, bias, seed)
    out = []
    for ti, a in zip(t, ax):
        out.append({
            "t_ns": int(round(float(ti) * 1e9)),
            "sensor": "accel",
            "x": float(a),
            "y": float(rng.normal(0.0, sigma)),
            "z": GRAVITY + float(rng.normal(0.0, sigma)),
        })
    return out


def run(args) -> int:
    import cv2
    import numpy as np
    from adas_baselines.risk.safe_gap import load_rule

    sc = _load_scenario()
    protocol = sc.load_protocol(args.protocol)
    rule = load_rule(args.rule)
    spec = sc.episode_spec(protocol, args.episode_index, rule)
    camera = sc.build_camera_profile(protocol)
    dt = float(protocol["carla"]["fixed_delta_seconds"])
    record_every = max(1, int(round(1.0 / (float(args.fps) * dt))))
    n_ticks = int(round(float(args.duration_s) / dt))
    rng = np.random.default_rng(int(args.seed) + int(args.episode_index))
    imu_bias = float(rng.normal(0.0, 0.10))

    carla = sc._import_carla()  # lazy: only needed for a real run
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)

    sw = ep = sock = gt_fh = sender = None
    saved = 0
    try:
        sw = sc.setup_sync_world(client, protocol)
        spawns = sc.select_spawns(sw, protocol, max_points=4, probe=not args.no_probe)
        spawn = spawns[int(args.episode_index) % len(spawns)]
        ep = sc.spawn_episode(sw, protocol, spec, spawn, rule)

        sock = socket.create_connection((args.server_host, args.server_port), timeout=10)
        sender = Sender(sock)
        sender.send({
            "type": "hello", "device": "carla_sim", "camera": camera,
            "source": "carla", "fps_hint": float(args.fps), "t_ns": 0,
        })
        if args.gt_out is not None:
            Path(args.gt_out).parent.mkdir(parents=True, exist_ok=True)
            gt_fh = Path(args.gt_out).open("w", encoding="utf-8")

        prev = None  # (t_sim, gt_speed)
        next_gps_t = 0.0
        wall0 = time.perf_counter()
        for tk in range(n_ticks):
            sc.lead_speed_command(sw, protocol, ep, tk * dt)
            _fid, img = sc.tick(sw, ep)
            if tk % record_every != 0:
                continue
            t_sim = (tk + 1) * dt  # > 0 so the server never falls back to its own clock
            gt = sc.gt_snapshot(ep)

            gps, imu = [], []
            if t_sim >= next_gps_t - 1e-9:
                gps.append({
                    "t_ns": int(round(t_sim * 1e9)),
                    "speed_mps": max(0.0, gt["gt_speed_mps"] + float(rng.normal(0.0, args.gps_sigma))),
                    "speed_acc_mps": 0.1,
                    "lat": 0.0, "lon": 0.0, "h_acc_m": 0.0, "bearing_deg": 0.0,
                })
                next_gps_t += 1.0
            if prev is not None:
                imu = imu_samples(prev[0], prev[1], t_sim, gt["gt_speed_mps"], imu_bias,
                                  float(args.imu_sigma), int(args.seed) + saved, rng)
            prev = (t_sim, gt["gt_speed_mps"])
            if gps or imu:
                sender.send({"type": "sensor", "gps": gps, "imu": imu, "t_ns": int(round(t_sim * 1e9))})

            bgr = sc.image_to_bgr(img)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
            if not ok:
                continue
            header = {
                "type": "frame", "frame_id": saved, "w": int(bgr.shape[1]), "h": int(bgr.shape[0]),
                "t_ns": int(round(t_sim * 1e9)),
            }
            if not args.no_gt_header:
                header["gt"] = {"gt_speed_mps": gt["gt_speed_mps"], "gt_gap_m": gt["gt_gap_m"]}
            sender.send(header, buf.tobytes())
            if gt_fh is not None:
                gt_fh.write(json.dumps({
                    "episode": spec["episode"], "frame_id": f"{spec['episode']}_{saved:06d}",
                    "frame_index": saved, "t_s": tk * dt, "t_ns": int(round(t_sim * 1e9)),
                    "gt_speed_mps": gt["gt_speed_mps"], "gt_gap_m": gt["gt_gap_m"],
                    "weather": spec["weather"], "weather_adverse": spec["weather_adverse"],
                    "speed_kmh_target": spec["speed_kmh"], "gap_multiplier": spec["gap_multiplier"],
                    "target_gap_m": ep.target_gap_m,
                }) + "\n")
                gt_fh.flush()
            saved += 1
            if not args.no_pace:
                delay = wall0 + saved / float(args.fps) - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        print(json.dumps({"episode": spec["episode"], "frames_sent": saved}))
        return 0
    except (BrokenPipeError, ConnectionError) as exc:
        print(f"live_server connection lost: {exc}", file=sys.stderr)
        return 1
    finally:
        if gt_fh is not None:
            gt_fh.close()
        if sock is not None:
            try:
                if sender is not None:
                    sender.send({"type": "bye"})
            except Exception:
                pass
            try:
                sock.close()
            except OSError:
                pass
        sc.cleanup(sw, ep)  # destroy actors, restore async mode / original settings


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
