"""E2 on the Galaxy A73: run the pipeline on the phone (M1) or use the phone as the camera (M2), on LaneTeach video.

  python scripts/07_phone_run.py --mode pipeline --session 20261004_082052 --start-s 600 --dur-s 60 [--record 60]
  python scripts/07_phone_run.py --mode stream   --session 20261004_082052 --start-s 600 --dur-s 60

M1 (pipeline): the android_adas app decodes the MP4 that is already on the phone's SD card, runs CLRNet + C16 + D1
(ONNX Runtime Android) + ByteTrack + Z/TTC + corridor + FCW + GPS gate on the phone, writes frames.jsonl; pulled to
outputs/<utc>_phone_m1_<session>_t<start>/.
M2 (stream): the app decodes + JPEG-encodes and streams frames over USB (adb reverse); `01_run.py --phone-stream`
runs the Python pipeline on the PC and answers each frame; both sides log timing.
pipe_config.json is generated from config.yaml + the session camera profile so phone and PC use the same numbers.
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, file_sha256, load_config  # noqa: E402

PKG = "vn.fa26.adaspipe"
APK = (
    HERE
    / "android_adas"
    / "app"
    / "build"
    / "outputs"
    / "apk"
    / "release"
    / "app-release.apk"
)
ADB = os.environ.get("ADB") or str(
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "Android"
    / "Sdk"
    / "platform-tools"
    / "adb.exe"
)
SD_VIDEO = os.environ.get("A73_VIDEO_DIR", "/storage/0099-C980/Movies/LaneTeach")
ENV = {**os.environ, "MSYS_NO_PATHCONV": "1"}


def adb(*a, check=True, capture=True, timeout=600):
    r = subprocess.run(
        [ADB, *a], capture_output=capture, text=True, env=ENV, timeout=timeout
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(a)} -> {r.returncode}: {r.stderr.strip()}")
    return r.stdout if capture else ""


def remote_files() -> str:
    return f"/sdcard/Android/data/{PKG}/files"


def pipe_config(cfg: dict, camera_json: Path) -> dict:
    import yaml
    from ultralytics.utils import ROOT

    from adas.lane import load_profile
    from adas.range_ttc import load_priors

    W, H = map(int, cfg["lane"]["frame_size"])
    prof = load_profile(str(camera_json), W)
    meta = json.loads(Path(str(cfg["models"]["detector_onnx"]) + ".json").read_text())
    names = [meta["names"][str(i)] for i in range(len(meta["names"]))]
    trk = yaml.safe_load(
        (ROOT / "cfg" / "trackers" / Path(cfg["detector"]["tracker"]).name).read_text()
    )
    return {
        "fx": prof.fx,
        "fy": prof.fy,
        "cx": prof.cx,
        "frame_w": W,
        "frame_h": H,
        "fps": cfg["ttc"]["fps"],
        "detector": {
            "imgsz": cfg["detector"]["imgsz"],
            "conf": cfg["detector"]["conf"],
            "nms_iou": 0.7,
            "names": names,
            "keep_classes": cfg["detector"]["keep_classes"],
            "vn_remap": bool(cfg["detector"]["vn_remap"]),
        },
        "tracker": {
            k: trk[k]
            for k in (
                "track_high_thresh",
                "track_low_thresh",
                "new_track_thresh",
                "track_buffer",
                "match_thresh",
                "fuse_score",
            )
        },
        "h_eff": load_priors(cfg),
        **(
            {"h_lateral": load_priors(cfg, "lateral_priors_json")}
            if cfg["range"].get("lateral_priors_json")
            else {}
        ),
        "ttc": cfg["ttc"],
        "corridor": cfg["corridor"],
        "lane": cfg["lane"],
        "ego": cfg["ego"],
        "_camera_profile": str(camera_json),
    }


def push_if_changed(local: Path, remote: str):
    """Push unless the phone already holds a file with the same SHA-256."""
    want = file_sha256(local)
    have = (
        adb("shell", f"sha256sum {remote} 2>/dev/null", check=False)
        .split(" ")[0]
        .strip()
    )
    if have != want:
        adb("push", str(local), remote, timeout=1800)
    return want


def wait_done(remote_run: str, timeout_s: float):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if (
            adb("shell", f"test -f {remote_run}/DONE && echo y", check=False).strip()
            == "y"
        ):
            return True
        time.sleep(5)
    return False


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--mode", choices=["pipeline", "stream", "live"], required=True)
    ap.add_argument("--det-model", help="M1/live: detector ONNX to run instead of detector_onnx (e.g. d1_640_int8.onnx)")
    ap.add_argument("--lane-model", help="M1/live: CLRNet ONNX instead of clrnet_onnx (e.g. the int8 one)")
    ap.add_argument("--imgsz", type=int, help="detector input size matching --det-model (default config 960)")
    ap.add_argument("--lane-every", type=int, default=1, help="run CLRNet every k-th processed frame")
    ap.add_argument("--record-size", help="screenrecord --size WxH (smaller eases GPU load when the GPU runs the detector)")
    ap.add_argument("--skip-install", action="store_true", help="do not reinstall the APK")
    ap.add_argument("--display-interp", action="store_true", help="live: boxes extrapolated to the frame on screen (E4b-B)")
    ap.add_argument("--tag", default="", help="extra name tag for the output folder")
    ap.add_argument(
        "--session", required=True, help="LaneTeach session id, e.g. 20261004_082052"
    )
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--dur-s", type=float, default=60.0)
    ap.add_argument("--ep", choices=["cpu", "xnnpack"], default="cpu")
    ap.add_argument("--det-backend", choices=["onnx", "litert", "litert_cpu"], default="onnx",
                    help="detector runtime; litert expects a .tflite --det-model (onnx2tf, NHWC)")
    ap.add_argument("--ep-lane", choices=["cpu", "xnnpack", "litert_cpu"], help="EP of CLRNet (default: --ep)")
    ap.add_argument("--threads-det", type=int, help="ORT intra-op threads of the detector (default: --threads)")
    ap.add_argument("--threads-lane", type=int, help="ORT intra-op threads of CLRNet (default: --threads)")
    ap.add_argument(
        "--threads", type=int, default=0, help="ORT intra-op threads (0 = ORT default)"
    )
    ap.add_argument(
        "--sequential",
        action="store_true",
        help="M1: lane and object one after another",
    )
    ap.add_argument("--vn-remap", action="store_true")
    ap.add_argument("--port", type=int, default=5577)
    ap.add_argument("--jpeg-q", type=int, default=85)
    ap.add_argument("--queue", action="store_true", help="M2: never drop frames (parity reference run)")
    ap.add_argument("--pc-detector", choices=["pt", "onnx"], default="pt", help="M2: detector backend on the PC")
    ap.add_argument("--pc-detector-onnx", help="M2 (E4 parity): ONNX the PC runs, e.g. d1_960x544.onnx for the phone's TFLite")
    ap.add_argument(
        "--record",
        type=int,
        default=0,
        help="also screen-record the phone for N s (<= 180)",
    )
    ap.add_argument(
        "--meta-dir",
        default=os.environ.get("A73_META", "{drive}/adas/a73/laneteach_meta"),
    )
    ap.add_argument("--timeout-min", type=float, default=60.0)
    a = ap.parse_args()

    cfg = load_config()
    cfg["detector"]["vn_remap"] = bool(a.vn_remap)
    add_import_paths(cfg)
    drive = HERE.anchor.rstrip("\\/")
    meta_dir = Path(a.meta_dir.replace("{drive}", drive))
    gps = meta_dir / a.session / "gps.csv"
    cam = (
        Path(cfg["paths"]["material"]) / "camera_profiles" / "a73" / f"{a.session}.json"
    )
    if not gps.exists() or not cam.exists():
        sys.exit(f"missing {gps if not gps.exists() else cam}")
    devs = [l for l in adb("devices").splitlines()[1:] if l.strip().endswith("device")]
    if not devs:
        sys.exit("no phone on adb (USB dropped?)")

    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"{a.session}_t{int(a.start_s)}"
    out = (
        Path(cfg["paths"]["outputs"])
        / f"{utc}_phone_{dict(pipeline='m1', stream='m2', live='live')[a.mode]}{a.tag}_{tag}"
    )
    out.mkdir(parents=True)
    pc = pipe_config(cfg, cam)
    if a.imgsz:
        pc["detector"]["imgsz"] = a.imgsz
    (out / "pipe_config.json").write_text(json.dumps(pc, indent=1))

    # install + inputs (models only for M1)
    if not APK.exists():
        sys.exit(f"build the app first: {APK}")
    if not a.skip_install:  # skip when the installed app is already this build (e.g. a Play Protect dialog blocks adb install)
        adb("install", "-r", "-g", str(APK), timeout=300)
    adb("shell", "pm", "grant", PKG, "android.permission.READ_MEDIA_VIDEO", check=False)
    rf = remote_files()
    # the app creates its own models/ and runs/ (dirs made by adb are unreadable for the app on the Tab S9 FE)
    adb("shell", f"rm -f {rf}/READY", check=False)
    adb("shell", "am", "start", "-S", "-n", f"{PKG}/.MainActivity", "--es", "mode", "prepare")
    for _ in range(30):
        if adb("shell", f"test -f {rf}/READY && echo y", check=False).strip() == "y":
            break
        time.sleep(1)
    else:
        sys.exit("app did not create its folders (prepare)")
    hashes = {}
    det_name, lane_name = "d1_rfs_960.onnx", "clrnet-r18.onnx"
    if a.mode in ("pipeline", "live"):
        m = cfg["models"]
        for local in (
            Path(m["detector_onnx"]),
            Path(m["clrnet_onnx"]),
            Path(m["marking_onnx"]),
        ):
            name = "clrnet-r18.onnx" if local == Path(m["clrnet_onnx"]) else local.name
            hashes[name] = push_if_changed(local, f"{rf}/models/{name}")
        if a.det_model:
            det_name = Path(a.det_model).name
            hashes[det_name] = push_if_changed(Path(a.det_model), f"{rf}/models/{det_name}")
        if a.lane_model:
            parts = a.lane_model.split("+")  # "bn.tflite+head.onnx" = E4 GPU split, both files pushed
            lane_name = "+".join(Path(q).name for q in parts)
            for q in parts:
                hashes[Path(q).name] = push_if_changed(Path(q), f"{rf}/models/{Path(q).name}")
    adb("push", str(out / "pipe_config.json"), f"{rf}/pipe_config.json")
    adb("push", str(gps), f"{rf}/gps_{a.session}.csv")
    video = f"{SD_VIDEO}/LaneTeach_{a.session}.mp4"
    if adb("shell", f"test -f {video} && echo y", check=False).strip() != "y":
        sys.exit(f"video not on phone: {video}")

    run_name = out.name
    extras = [
        "--es",
        "mode",
        a.mode,
        "--es",
        "video",
        video,
        "--es",
        "gps",
        f"gps_{a.session}.csv",
        "--el",
        "start_ms",
        str(int(a.start_s * 1000)),
        "--el",
        "max_ms",
        str(int(a.dur_s * 1000)),
        "--es",
        "ep",
        a.ep,
        "--ei",
        "threads",
        str(a.threads),
        "--ei",
        "threads_det",
        str(a.threads if a.threads_det is None else a.threads_det),
        "--ei",
        "threads_lane",
        str(a.threads if a.threads_lane is None else a.threads_lane),
        "--es",
        "ep_lane",
        a.ep_lane or a.ep,
        "--es",
        "det_backend",
        a.det_backend,
        "--ez",
        "parallel",
        str(not a.sequential).lower(),
        "--es",
        "out",
        run_name,
        "--ei",
        "port",
        str(a.port),
        "--ei",
        "jpeg_q",
        str(a.jpeg_q),
        "--ez",
        "queue",
        str(a.queue).lower(),
        "--es",
        "det_model",
        det_name,
        "--es",
        "lane_model",
        lane_name,
        "--ei",
        "lane_every",
        str(a.lane_every),
        "--ez",
        "display_interp",
        str(a.display_interp).lower(),
    ]
    pc_proc = None
    if a.mode == "stream":
        adb("reverse", f"tcp:{a.port}", f"tcp:{a.port}")
        py = sys.executable
        cmd = [
            py,
            str(HERE / "scripts" / "01_run.py"),
            "--phone-stream",
            str(a.port),
            "--camera",
            str(cam),
            "--name",
            f"phone_m2_{tag}",
            "--detector",
            a.pc_detector,
            "--gps-from-stream",
            "--blur",
        ] + (["--vn-remap"] if a.vn_remap else []) + (
            ["--detector-onnx", a.pc_detector_onnx] if a.pc_detector_onnx else []
        ) + (["--clrnet-onnx", a.lane_model] if a.lane_model else []) + (
            ["--lane-every", str(a.lane_every)] if a.lane_every > 1 else []
        )
        pc_proc = subprocess.Popen(
            cmd,
            cwd=str(HERE),
            stdout=open(out / "pc_runner.log", "w"),
            stderr=subprocess.STDOUT,
        )
        time.sleep(15)  # models load before the phone connects (accept timeout 120 s)
    adb("shell", "am", "start", "-S", "-n", f"{PKG}/.MainActivity", *extras)
    rec = None
    if a.record:
        time.sleep(10)  # let the app open its video decoder first; both at once fails MediaCodec.start on the A73
        rec = subprocess.Popen(
            [
                ADB,
                "shell",
                "screenrecord",
                "--time-limit",
                str(min(180, a.record)),
                "--bit-rate",
                "8000000",
                *(["--size", a.record_size] if a.record_size else []),
                f"/sdcard/{run_name}.mp4",
            ],
            env=ENV,
        )
    t0 = time.time()
    ok = wait_done(f"{rf}/runs/{run_name}", a.timeout_min * 60)
    wall = time.time() - t0
    if rec is not None:
        rec.wait(timeout=200)
        time.sleep(2)
        adb("pull", f"/sdcard/{run_name}.mp4", str(out / "screen.mp4"), check=False)
        adb("shell", "rm", f"/sdcard/{run_name}.mp4", check=False)
    adb("pull", f"{rf}/runs/{run_name}/.", str(out), check=False, timeout=1800)
    if pc_proc is not None:
        pc_proc.wait(timeout=300)
    info = {
        "argv": sys.argv,
        "utc": utc,
        "done": ok,
        "wall_s": wall,
        "video": video,
        "gps": str(gps),
        "camera": str(cam),
        "model_sha256": hashes,
        "apk_sha256": file_sha256(APK),
        "config_sha256": hashlib.sha256(
            json.dumps(pc, sort_keys=True).encode()
        ).hexdigest(),
    }
    (out / "host.json").write_text(json.dumps(info, indent=1))
    print(("done" if ok else "TIMEOUT"), out)


if __name__ == "__main__":
    main()
