"""amendment 75 tier A ("native"): run a system's own pipeline + warning rule on KITTI, CARLA and the 11 A73 evaluation segments, writing tracks.csv
in the layout the existing scorers read (WSL, GPU).

  python scripts/ext75/run_tiera.py --system VCA [--only kitti,carla,a73] [--limit-frames N]
Systems: VCA (scripts/ext75/vca_tiera.py), LYNE (scripts/ext75/lyne_port.py), OADAS (scripts/ext75/oadas_tiera.py).
A system object has reset(dataset, seq, calib) and step(frame_bgr, t_s, v_ego_mps | None) -> (level, lead dict | None); lead dict has
box (x1, y1, x2, y2) in frame pixels, range (m or None), conf, cls (app class), track_id.
Outputs: A73 /mnt/f/a75_runs/<SYS>_A/a73/replay/T_<seg>; CARLA /mnt/e/week_runs/a75/<SYS>_A/carla/replay/camera_base/base_T_<id> (+ score step
of run_imm_pipeline.sh); KITTI /mnt/e/week_runs/a75/<SYS>_A/kitti_raw/<SYS>A_<seq> + kitti_replay_score.py.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path("/mnt/e/wt_app_test")
PY = "/home/admin_mugen/adas_exp/.venv/bin/python"
DTT_KITTI = "/mnt/e/Đồ án/Distance_TTC_v2"
KITTI = Path("/mnt/e/Đồ án/data/canonical/KITTI/Tracking/training")
HEADER = ["t_ns", "frame_id", "video_ms", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "range_m", "v2m_m", "ttc_s", "level", "is_lead",
          "fuc_status", "predicted"]
A73_SEGS = ["20261004_082052", "20261004_084053", "20261004_092055", "20261004_102057", "20261004_105903", "20261004_111903",
            "20261004_113904", "20261004_120654", "20261004_124656", "20261004_130656", "20261004_132657"]
A73_VIDEO = Path("/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach")
A73_CALIB = Path("/mnt/e/week_runs/a58/calib_a73_t11.json")
A73_FY = 2663.15771484375 * 1920 / 4000
CARLA_CAPS = ["/mnt/f/carla_imm/cap_highway_v2", "/mnt/f/carla_imm/cap_ped_town01_v1", "/mnt/f/carla_imm/cap_ped_town02_v1",
              "/mnt/f/carla_imm/cap_ped_town05_v1", "/mnt/f/carla_imm/cap_nhtsa_fcw_v1"]


def safe(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "x", s)


def make_system(name: str):
    if name == "VCA":
        from vca_tiera import VcaSystem
        return VcaAdapter(VcaSystem("/mnt/f/ext75/models/yolov10n.pt", "/mnt/f/ext75/sdi_models/resource/model/ultra_fast_lane_detection_culane_288x800.onnx"))
    if name == "LYNE":
        from lyne_port import LyneSystem
        return LyneSystem("/mnt/f/ext75/Lyne-ADAS/models/weights/lyne-indian-yolov8n.pt")
    if name == "OADAS":
        from oadas_tiera import OadasSystem
        return OadasSystem("/mnt/d/FA26AI71_d4/out/E5_m1quan-5060ti_20261101/D-d/train/weights/best.pt")
    raise ValueError(name)


class VcaAdapter:
    COCO_TO_APP = {"person": "pedestrian", "bicycle": "bicycle", "car": "car", "motorbike": "motorcycle", "bus": "bus", "truck": "truck"}

    def __init__(self, s):
        self.s = s

    def reset(self, dataset: str, seq: str, calib: dict) -> None:
        self.s.reset()

    def step(self, frame, t_s, v_ego):
        lv, cp, _ = self.s.step(frame)
        if cp is None:
            return lv, None
        return lv, {"box": cp["box"], "range": cp["dist"], "conf": cp["conf"], "cls": self.COCO_TO_APP[cp["label"]], "track_id": 1}


def write_run(run: Path, rows: list, rc: dict, video_name: str) -> None:
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "tracks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    (run / "run.json").write_text(json.dumps({"mode": "ext75_tierA", "settings": {"run_config": rc}}), encoding="utf-8")
    (run / "headless.json").write_text(json.dumps({"video": video_name, "run_config": rc}), encoding="utf-8")


def run_frames(system, frames, rc_name: str):
    """frames: iterator of (t_s, frame_bgr, v_ego). Returns tracks rows (one lead row per frame with a lead)."""
    rows = []
    for i, (t, img, v) in enumerate(frames):
        lv, lead = system.step(img, t, v)
        if lead is None:
            continue
        x1, y1, x2, y2 = lead["box"]
        r = lead.get("range")
        rows.append([int(round(t * 1e9)), i + 1, int(round(t * 1000)), lead.get("track_id", 1), lead.get("cls", "car"), f"{lead.get('conf', 0):.4f}",
                     f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}", "" if r is None else f"{r:.3f}", "" if r is None else f"{r:.3f}",
                     "" if lead.get("ttc") is None else f"{lead['ttc']:.4f}", int(lv), 1, "", 0])
    return rows


def video_frames(path: Path, fps_out: float, speed_fn=None):
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(vfps / fps_out)))
    i = 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, img = cap.retrieve()
            if ok:
                t = i / vfps
                yield t, img, (speed_fn(t) if speed_fn else None)
        i += 1
    cap.release()


def speed_lookup(ts: np.ndarray, vs: np.ndarray, tol: float = 0.3):
    o = np.argsort(ts)
    ts, vs = ts[o], vs[o]

    def f(t: float):
        j = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
        k = j - 1 if abs(ts[j - 1] - t) <= abs(ts[j] - t) else j
        return float(vs[k]) if abs(ts[k] - t) <= tol else None
    return f


def do_a73(system, name: str, limit: int | None) -> None:
    calib = json.loads(A73_CALIB.read_text(encoding="utf-8"))
    root = Path(f"/mnt/f/a75_runs/{name}_A/a73/replay")
    for seg in A73_SEGS:
        run = root / f"T_{seg}"
        if (run / "tracks.csv").is_file():
            continue
        c = calib[seg]
        eg = pd.read_csv(f"/mnt/e/week_runs/ego/a73_{seg}.csv")
        sp = speed_lookup(eg.video_ms.to_numpy(float) / 1000.0, eg.speed_mps.to_numpy(float))
        system.reset("a73", seg, {"fy": A73_FY, "cx": c["cx"], "cy": c["v0"], "cam_h": c["H"], "w": 1920, "h": 1080})
        fr = video_frames(A73_VIDEO / f"LaneTeach_{seg}.mp4", 10.0, sp)
        rows = run_frames(system, fr if limit is None else itertools.islice(fr, limit), name)     # islice stops decoding
        write_run(run, rows, {"range": f"{name.lower()}_native", "ttc": f"{name.lower()}_native", "lead": f"{name.lower()}_native"}, f"LaneTeach_{seg}.mp4")
        print(f"{name} a73 {seg} rows {len(rows)}", flush=True)


def do_carla(system, name: str, limit: int | None) -> None:
    w = Path(f"/mnt/e/week_runs/a75/{name}_A/carla")
    rep = w / "replay" / "camera_base"
    for cap in CARLA_CAPS:
        capp = Path(cap)
        rows_by_ep: dict[str, list] = {}
        for line in open(capp / "frames.jsonl", encoding="utf-8"):
            r = json.loads(line)
            rows_by_ep.setdefault(r["episode"], []).append(r)
        for ep, fr in rows_by_ep.items():
            eid = f"{capp.name}__{ep}"
            run = rep / f"base_T_{safe(eid)}"
            if (run / "tracks.csv").is_file():
                continue
            fr.sort(key=lambda x: x["t_s"])
            system.reset("carla", eid, {"fy": 640.0, "cx": 640.0, "cy": 326.46, "cam_h": 1.5, "w": 1280, "h": 720})
            frames = ((x["t_s"], cv2.imread(str(capp / x["frame_file"])), x.get("gt_speed_mps")) for i, x in enumerate(fr) if limit is None or i < limit)
            rows = run_frames(system, ((t, im, v) for t, im, v in frames if im is not None), name)
            write_run(run, rows, {"range": f"{name.lower()}_native", "ttc": f"{name.lower()}_native", "lead": f"{name.lower()}_native"}, f"{eid}.mp4")
    env = {**os.environ, "CAPS": " ".join(CARLA_CAPS), "WORK": str(w), "STEPS": "score"}
    with open(w / "score.log", "a", encoding="utf-8") as f:
        subprocess.run(["bash", "scripts/carla/run_imm_pipeline.sh"], stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env=env, check=True)


def kitti_speed(seq: str):
    ox = np.loadtxt(KITTI / "oxts" / f"{seq}.txt")
    v = np.hypot(ox[:, 8], ox[:, 9])               # vf, vl (m/s)
    return speed_lookup(np.arange(len(v)) / 10.0, v)


def do_kitti(system, name: str, limit: int | None) -> None:
    root = Path(f"/mnt/e/week_runs/a75/{name}_A")
    raw = root / "kitti_raw"
    for i in range(21):
        seq = f"{i:04d}"
        run = raw / f"{name}A_{seq}"
        if (run / "tracks.csv").is_file():
            continue
        system.reset("kitti", seq, {"fy": 721.5377, "cx": 609.5593, "cy": 172.854, "cam_h": 1.65, "w": 1242, "h": 375})
        sp = kitti_speed(seq)
        imgs = sorted((KITTI / "image_02" / seq).glob("*.png"))
        frames = ((k / 10.0, cv2.imread(str(p)), sp(k / 10.0)) for k, p in enumerate(imgs) if limit is None or k < limit)
        rows = run_frames(system, frames, name)
        write_run(run, rows, {"range": f"{name.lower()}_native", "ttc": f"{name.lower()}_native", "lead": f"{name.lower()}_native"}, f"kitti_{seq}.mp4")
    base = f"range={name.lower()}_native,ttc={name.lower()}_native,lead={name.lower()}_native"
    with open(root / "kitti.log", "a", encoding="utf-8") as f:
        subprocess.run([PY, "scripts/phone/kitti_replay_score.py", "--runs", str(raw), "--dtt", DTT_KITTI, "--base", base, "--out",
                        str(root / "kitti_score.json")], stdout=f, stderr=subprocess.STDOUT, cwd=REPO, check=True,
                       env={**os.environ, "DTT_ROOT": "/mnt/e/Đồ án"})


def do_c2k(system, name: str, limit: int | None) -> None:
    """comma2k19 188 segments: mp4 of c2k_run.sh at 10 Hz, CAN speed, calibration of c2k_run.sh (fy 910, cx 582, horizon 437, cam_h 1.22)."""
    root = Path(f"/mnt/f/a75_runs/{name}_A/c2k")
    idx = dict(line.split() for line in open("/mnt/e/week_runs/c2k/index_wsl.txt", encoding="utf-8") if len(line.split()) == 2)
    for mp4 in sorted(Path("/mnt/e/week_runs/c2k/mp4").glob("c*.mp4")):
        run = root / mp4.stem
        if (run / "tracks.csv").is_file() or mp4.stem not in idx:
            continue
        seg = Path(idx[mp4.stem])
        d = seg / "processed_log" / "CAN" / "speed"
        t0 = float(np.load(seg / "global_pose" / "frame_times")[0])
        sp = speed_lookup(np.load(d / "t") - t0, np.load(d / "value").reshape(-1))
        system.reset("c2k", mp4.stem, {"fy": 910.0, "cx": 582.0, "cy": 437.0, "cam_h": 1.22, "w": 1164, "h": 874})
        fr = video_frames(mp4, 10.0, sp)
        rows = run_frames(system, fr if limit is None else itertools.islice(fr, limit), name)
        write_run(run, rows, {"range": f"{name.lower()}_native", "ttc": f"{name.lower()}_native", "lead": f"{name.lower()}_native"}, mp4.name)
    with open(Path(f"/mnt/e/week_runs/a75/{name}_A") / "c2k.log", "a", encoding="utf-8") as f:
        subprocess.run([PY, "scripts/ext75/c2k_score.py", "--runs", str(root), "--out", f"/mnt/e/week_runs/a75/{name}_A_c2k_score.json"],
                       stdout=f, stderr=subprocess.STDOUT, cwd=REPO, check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--system", choices=("VCA", "LYNE", "OADAS"), required=True)
    ap.add_argument("--only", default="kitti,carla,a73")
    ap.add_argument("--limit-frames", type=int, default=None, help="smoke: frames per sequence / episode / segment")
    a = ap.parse_args(argv)
    system = make_system(a.system)
    for step in a.only.split(","):
        {"kitti": do_kitti, "carla": do_carla, "a73": do_a73, "c2k": do_c2k}[step](system, a.system, a.limit_frames)
        print(f"{a.system} tierA {step} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
