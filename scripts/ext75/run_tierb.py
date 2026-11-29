"""amendment 75 tier B ("same rule"): run a system's detector through OUR PC pipeline (pc_ttc_kitti: ByteTrack + v2m range + ekf_h TTC +
corridor lead) and OUR warning rules (warn_rules_replay; S12 on the A73), on KITTI, CARLA and the 11 A73 evaluation segments. WSL.

Systems (detector defaults of each repo, app_fps_protocol_v1 amendment_75):
  OURS_PC  D-d best.pt (BDD classes), imgsz 960, conf 0.25, NMS 0.7 (= the existing PC runs)
  VCA      Ultralytics yolov10n.pt COCO (Vehicle-CV-ADAS demo.py object_config), imgsz 640, conf 0.4, NMS 0.5
  LYNE     lyne-indian-yolov8n.pt (Lyne-ADAS models/weights), imgsz 320, conf 0.26 (= 0.40 x 0.65, ObjectDetector.kt:53), NMS 0.5

  python scripts/ext75/run_tierb.py --system LYNE [--only kitti,carla,a73]
Outputs: /mnt/e/week_runs/a75/<SYS>/{kitti_raw,kitti_score.json,carla/...} and /mnt/f/a75_runs/<SYS>/a73/{raw,in,replay}.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

PY = "/home/admin_mugen/adas_exp/.venv/bin/python"
REPO = Path("/mnt/e/wt_app_test")
DTT = "/mnt/d/FA26AI71_pipe/Distance_TTC_v2"
DTT_KITTI = "/mnt/e/Đồ án/Distance_TTC_v2"
COCO = {"car": "car", "truck": "truck", "bus": "bus", "person": "pedestrian", "motorcycle": "motorcycle", "bicycle": "bicycle"}
LYNE = {"person": "pedestrian", "rider": "rider", "bicycle": "bicycle", "motorcycle": "motorcycle", "autorickshaw": "car", "car": "car",
        "truck": "truck", "bus": "bus"}
SYSTEMS = {
    "OURS_PC": {"weights": "/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train/weights/best.pt", "imgsz": 960, "conf": 0.25, "nms": 0.7,
                "map": None},
    "VCA": {"weights": "/mnt/f/ext75/models/yolov10n.pt", "imgsz": 640, "conf": 0.4, "nms": 0.5, "map": COCO},
    "LYNE": {"weights": "/mnt/f/ext75/Lyne-ADAS/models/weights/lyne-indian-yolov8n.pt", "imgsz": 320, "conf": 0.26, "nms": 0.5, "map": LYNE},
    # self-driving-ish YOLOX-nano: thresholds / NMS / input size are fixed inside scripts/ext75/yolox_track.py (detection_engine.h defaults)
    "SDI": {"weights": "/mnt/f/ext75/sdi_models/resource/model/yolox_nano_480x640.onnx", "imgsz": 640, "conf": 0.2, "nms": 0.5, "map": COCO},
}
KITTI_SEQS = ",".join(f"{i:04d}" for i in range(21))
CARLA_CAPS = ["/mnt/f/carla_imm/cap_highway_v2", "/mnt/f/carla_imm/cap_ped_town01_v1", "/mnt/f/carla_imm/cap_ped_town02_v1",
              "/mnt/f/carla_imm/cap_ped_town05_v1", "/mnt/f/carla_imm/cap_nhtsa_fcw_v1"]
CARLA_MP4 = [Path("/mnt/e/week_runs/a66/pc66b/mp4"), Path("/mnt/f/a71_pc/mp4")]
A73_SEGS = ["20261004_082052", "20261004_084053", "20261004_092055", "20261004_102057", "20261004_105903", "20261004_111903",
            "20261004_113904", "20261004_120654", "20261004_124656", "20261004_130656", "20261004_132657"]
A73_VIDEO = Path("/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach")
A73_CALIB = Path("/mnt/e/week_runs/a58/calib_a73_t11.json")
A73_FY = 2663.15771484375 * 1920 / 4000          # camera.json intrinsics of the 4000 px array scaled to the 1920 px video
REPLAY_A73 = ["--variants", "base", "--ego-dir", "/mnt/e/week_runs/ego", "--calib", str(A73_CALIB), "--road-dir", "/mnt/e/week_runs/a59/road",
              "--suppress", "S12:m=2"]


def det_args(s: dict) -> list[str]:
    a = ["--weights", s["weights"], "--imgsz", str(s["imgsz"]), "--conf", str(s["conf"]), "--nms-iou", str(s["nms"])]
    return a + (["--name-map", json.dumps(s["map"])] if s["map"] else [])


def run(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env={**os.environ, "DTT_ROOT": "/mnt/e/Đồ án"})
    if r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {' '.join(cmd[:3])} (see {log})")


def prep(raw: Path, dst: Path) -> None:
    """cam_in: v2m_m := range_m (pc_ttc_kitti writes the prior range in range_m), copy headless.json / run.json."""
    for r in sorted(raw.iterdir()):
        if not (r / "tracks.csv").is_file():
            continue
        t = dst / r.name
        t.mkdir(parents=True, exist_ok=True)
        for f in ("headless.json", "run.json"):
            shutil.copy(r / f, t / f)
        tr = pd.read_csv(r / "tracks.csv")
        tr["v2m_m"] = tr["range_m"]
        tr.to_csv(t / "tracks.csv", index=False)


def kitti(sysname: str, s: dict, root: Path) -> None:
    raw = root / "kitti_raw"
    if not (raw / "pc_run.json").is_file():
        run([PY, "scripts/phone/pc_ttc_kitti.py", "--dtt", DTT_KITTI, *det_args(s), "--seqs", KITTI_SEQS, "--run-prefix", f"{sysname}_",
             "--out", str(raw)], root / "kitti.log")
    run([PY, "scripts/phone/kitti_replay_score.py", "--runs", str(raw), "--dtt", DTT_KITTI, "--base", "range=pc_prior,ttc=pc_ekf_h,lead=pc_geo",
         "--out", str(root / "kitti_score.json")], root / "kitti.log")


def carla(sysname: str, s: dict, root: Path) -> None:
    w = root / "carla"
    (w / "mp4").mkdir(parents=True, exist_ok=True)
    for d in CARLA_MP4:                      # same 10 fps mp4 as OURS (symlinks on NTFS)
        for f in d.glob("*.mp4"):
            link = w / "mp4" / f.name
            if not link.exists():
                os.symlink(f, link)
    env = {**os.environ, "CAPS": " ".join(CARLA_CAPS), "WORK": str(w), "HORIZON_Y": "326.46", "STEPS": "detect prep replay score",
           "DD": s["weights"], "DET_IMGSZ": str(s["imgsz"]), "DET_CONF": str(s["conf"]), "DET_NMS": str(s["nms"])}
    if s["map"]:
        env["NAME_MAP"] = json.dumps(s["map"])
    log = root / "carla.log"
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(["bash", "scripts/carla/run_imm_pipeline.sh"], stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"carla pipeline exit {r.returncode} (see {log})")


def a73(sysname: str, s: dict, root: Path) -> None:
    calib = json.loads(A73_CALIB.read_text(encoding="utf-8"))
    raw, cin, rep = root / "raw", root / "in", root / "replay"
    for seg in A73_SEGS:
        if (raw / f"T_{seg}" / "tracks.csv").is_file():
            continue
        c = calib[seg]
        run([PY, "scripts/phone/pc_ttc_kitti.py", "--dtt", DTT, *det_args(s), "--seqs", seg, "--video", str(A73_VIDEO / f"LaneTeach_{seg}.mp4"),
             "--sample-fps", "10", "--fy", f"{A73_FY:.3f}", "--cx", str(c["cx"]), "--cy", str(c["v0"]), "--cam-h", str(c["H"]),
             "--horizon-y", str(c["v0"]), "--run-prefix", "T_", "--out", str(raw)], root / "a73.log")
    prep(raw, cin)
    run([PY, "scripts/phone/warn_rules_replay.py", "--runs", str(cin), "--out", str(rep), *REPLAY_A73], root / "a73.log")


def c2k(sysname: str, s: dict, root: Path) -> None:
    """comma2k19 188 segments (mp4 of scripts/oprun c2k_run.sh), calibration of c2k_run.sh (fy 910, cx 582, cy 437, cam_h 1.22), replay base."""
    raw, cin, rep = root / "raw", root / "in", root / "replay"
    for mp4 in sorted(Path("/mnt/e/week_runs/c2k/mp4").glob("c*.mp4")):
        if (raw / f"{sysname}_{mp4.stem}" / "tracks.csv").is_file():
            continue
        run([PY, "scripts/phone/pc_ttc_kitti.py", "--dtt", DTT, *det_args(s), "--seqs", mp4.stem, "--video", str(mp4), "--sample-fps", "10",
             "--fy", "910", "--cx", "582", "--cy", "437", "--cam-h", "1.22", "--run-prefix", f"{sysname}_", "--out", str(raw)], root / "c2k.log")
    prep(raw, cin)
    run([PY, "scripts/phone/warn_rules_replay.py", "--runs", str(cin), "--out", str(rep), "--variants", "base"], root / "c2k.log")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    ap.add_argument("--only", default="kitti,carla,a73")
    a = ap.parse_args(argv)
    s = SYSTEMS[a.system]
    for step in a.only.split(","):
        if step == "kitti":
            kitti(a.system, s, Path(f"/mnt/e/week_runs/a75/{a.system}"))
        elif step == "carla":
            carla(a.system, s, Path(f"/mnt/e/week_runs/a75/{a.system}"))
        elif step == "a73":
            a73(a.system, s, Path(f"/mnt/f/a75_runs/{a.system}/a73"))
        elif step == "c2k":
            c2k(a.system, s, Path(f"/mnt/f/a75_runs/{a.system}/c2k"))
        print(f"{a.system} {step} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
