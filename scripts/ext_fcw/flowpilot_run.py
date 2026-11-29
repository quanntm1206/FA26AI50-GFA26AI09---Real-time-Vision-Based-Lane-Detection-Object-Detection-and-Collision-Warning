"""amendment 59b: offline runner of the flowpilot driving model (f2 supercombo.onnx) and its disengaged FCW (model_fcw = hardBrakePredicted).

Third-party source is read only at E:/ext/flowpilot (flowdriveai/flowpilot, GPL-3.0, commit 59f5cf3ff0fb5ca7b483b146f3bf4fee30239410); cited as FP:<file>:<line>.
Nothing of flowpilot is imported; only the numeric steps are re-implemented. scripts/oprun/op_offline.py is imported (not modified) for the geometry helpers
that are identical in both projects (euler -> rotation, medmodel intrinsics, warp matrix, yuv 6-channel packing, 20 Hz grid, video readers).

Where FCW is raised (disengaged, no car):
  FP:selfdrive/controls/controlsd.py:356-360  model_fcw = modelV2.meta.hardBrakePredicted and not CS.brakePressed and not stock_long_is_braking
                                              planner_fcw = longitudinalPlan.fcw and self.enabled ; fcw event if planner_fcw or model_fcw
  -> model_fcw does not need `enabled`: it is the disengaged channel (stock_long_is_braking needs `enabled`, so it is False when disengaged;
     brakePressed is unknown on A73 / comma2k19 here and taken as False, disclosed).
  FP:selfdrive/controls/lib/longitudinal_planner.py:105  planner fcw = mpc.crash_cnt > 5, only used with `self.enabled` (controlsd.py:358) -> engaged only.
  hardBrakePredicted: FP:selfdrive/modeld/java/ai.flow.modeld/Parser.java:324-342 (the path the apps use; same rule in modeld/models/driving.cc:70-97):
     5-slot buffer of sigmoid(meta[8 + 6 + 6*0]) (brake 5 m/s2 prob at 2 s) with thresholds 0.05, 0.05, 0.15, 0.15, 0.15 (CommonModelF2.java:41-43)
     and 3-slot buffer of sigmoid(meta[8 + 4 + 6*0]) (brake 3 m/s2) each > 0.7. Slots = consecutive model frames (20 Hz).

Model path used by every launcher: FP:common/java/ai.flow.common/Path.java:22-24 getModelDir() prefix "f2" -> selfdrive/assets/models/f2/supercombo.onnx;
ModelExecutorF2 is created in AndroidLauncher.java:128, Lwjgl3Launcher.java:48, HeadlessLauncher.java:51, Launcher.java:64. The f3 model (modelparsed) is not
reachable from them (opt-in param "F3" for the sim bridge only), so only f2 is run.

Model I/O (FP:selfdrive/modeld/java/ai.flow.modeld/ModelExecutorF2.java:35-39, 118-157): input_imgs [1,12,128,256] f32 (two stacked 6-channel yuv420 frames, raw 0..255,
slot 0 = previous frame (zeros before the first), slot 1 = current), desire [1,8] (index 0 = 1, line 133), traffic_convention [1,2] zeros (never set),
initial_state [1,512] (zeros, then outputs[6097:6609] fed back, lines 150-151); outputs [1,6609] (CommonModelF2.java:27-33 offsets).
Frame warp: Preprocess.getWrapMatrix (Preprocess.java:28-43) = K @ view_from_device @ R(rpy) @ inv(medmodel_intrinsics @ view_from_device), applied with
Preprocess.TransformImg (:62-68, cv2.warpPerspective(img, inv(M))) = cv2.warpPerspective(..., WARP_INVERSE_MAP) with M as op_offline.get_warp_matrix(big=False).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from scripts.oprun import op_offline as o

FP_ROOT = Path("E:/ext/flowpilot")
ONNX_PATH = FP_ROOT / "selfdrive/assets/models/f2/supercombo.onnx"

# ---- CommonModelF2.java:7-38 ----
DESIRE_LEN = 8
LEAD_MHP_N, LEAD_TRAJ_LEN, LEAD_PRED_DIM, LEAD_MHP_SELECTION = 5, 6, 4, 3
LEAD_MHP_VALS = LEAD_PRED_DIM * LEAD_TRAJ_LEN                       # 24
LEAD_MHP_GROUP_SIZE = 2 * LEAD_MHP_VALS + LEAD_MHP_SELECTION        # 51
PLAN_IDX = 0
LL_IDX = PLAN_IDX + 5 * (2 * 15 * 33 + 1)                           # 4955
LL_PROB_IDX = LL_IDX + 4 * 2 * 2 * 33
RE_IDX = LL_PROB_IDX + 8
LEAD_IDX = RE_IDX + 2 * 2 * 2 * 33                                  # 5755
LEAD_PROB_IDX = LEAD_IDX + LEAD_MHP_N * LEAD_MHP_GROUP_SIZE         # 6010
DESIRE_STATE_IDX = LEAD_PROB_IDX + 3                                # 6013
META_IDX = DESIRE_STATE_IDX + DESIRE_LEN
POSE_IDX = META_IDX + 32 + 32                                       # 6085
OUTPUT_SIZE = POSE_IDX + 12                                         # 6097
TEMPORAL_SIZE = 512
NUM_META_INTERVALS, META_STRIDE = 5, 6
FCW_5_LOW, FCW_5_HIGH, FCW_3 = 0.05, 0.15, 0.7                      # CommonModelF2.java:41-43

CSV_COLS = ["t_s", "src_t_s", "lead_x", "lead_y", "lead_v", "lead_a", "lead_prob", "hb3", "hb4", "hb5", "hardBrakePredicted", "fcw"]


def sigmoid(x):
    """Parser.java:sigmoid (float32; clipped only to avoid numpy overflow warnings)."""
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, np.float64), -80.0, 80.0)))


class HardBrakeF2:
    """Parser.java:324-342 exactly (buffers are static in Java and never reset; here reset per segment)."""

    def __init__(self) -> None:
        self.prev5 = np.zeros(5, np.float32)
        self.prev3 = np.zeros(3, np.float32)

    def update(self, brake5_0: float, brake3_0: float) -> bool:
        self.prev5[:-1] = self.prev5[1:]                    # :324 arraycopy(prev5, 1, prev5, 0, 4)
        self.prev3[:-1] = self.prev3[1:]                    # :325
        self.prev5[4] = brake5_0                            # :326
        self.prev3[2] = brake3_0                            # :327
        ok = True
        for i in range(5):                                  # :331-334
            ok = ok and bool(self.prev5[i] > (FCW_5_LOW if i < 2 else FCW_5_HIGH))
        for i in range(3):                                  # :336-339
            ok = ok and bool(self.prev3[i] > FCW_3)
        return ok


def parse_outputs(raw: np.ndarray) -> dict:
    """outputs [1,6609] -> lead slot 0 (t = 0 s) of the best of 5 mixtures, lead prob, brake probs of the first interval, state (Parser.java:parser)."""
    out = np.asarray(raw, np.float32).reshape(-1)
    if out.size != OUTPUT_SIZE + TEMPORAL_SIZE:
        raise ValueError(f"unexpected output size {out.size}")
    lead = out[LEAD_IDX:LEAD_PROB_IDX]
    lead_prob = sigmoid(out[LEAD_PROB_IDX:DESIRE_STATE_IDX])
    meta = out[DESIRE_STATE_IDX:POSE_IDX]
    leads = []
    for k in range(LEAD_MHP_SELECTION):                     # get_lead_data (Parser.java:get_best_data): argmax of the selection logit k, first max wins
        best = 0
        for i in range(1, LEAD_MHP_N):
            if lead[(i + 1) * LEAD_MHP_GROUP_SIZE + k - 3] > lead[(best + 1) * LEAD_MHP_GROUP_SIZE + k - 3]:
                best = i
        grp = lead[best * LEAD_MHP_GROUP_SIZE:(best + 1) * LEAD_MHP_GROUP_SIZE]
        leads.append(grp[:LEAD_MHP_VALS].reshape(LEAD_TRAJ_LEN, LEAD_PRED_DIM))
    b3 = sigmoid([meta[DESIRE_LEN + 4 + i * META_STRIDE] for i in range(NUM_META_INTERVALS)])
    b4 = sigmoid([meta[DESIRE_LEN + 5 + i * META_STRIDE] for i in range(NUM_META_INTERVALS)])
    b5 = sigmoid([meta[DESIRE_LEN + 6 + i * META_STRIDE] for i in range(NUM_META_INTERVALS)])
    return {"lead": np.stack(leads), "lead_prob": lead_prob, "brake3": b3, "brake4": b4, "brake5": b5,
            "state": out[OUTPUT_SIZE:OUTPUT_SIZE + TEMPORAL_SIZE].copy()}


class FlowModel:
    """ORT session of the f2 supercombo with the ModelExecutorF2 state handling."""

    def __init__(self, onnx_path: Path = ONNX_PATH, threads: int = 0) -> None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.providers = self.sess.get_providers()
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros((1, 12, 128, 256), np.float32)  # ImagePrepareCPU.netInputBuff
        self.desire = np.zeros((1, 8), np.float32)
        self.desire[0, 0] = 1.0                             # ModelExecutorF2.java:133
        self.traffic = np.zeros((1, 2), np.float32)
        self.state = np.zeros((1, 512), np.float32)
        self.hb = HardBrakeF2()

    def step(self, img6: np.ndarray) -> dict:
        """img6: uint8 [6,128,256] of the current frame."""
        self.buf[0, 0:6] = self.buf[0, 6:12]                # ImagePrepareCPU.java:46 (slot 1 -> slot 0)
        self.buf[0, 6:12] = img6.astype(np.float32)         # slot 1 = current
        raw = self.sess.run(None, {"input_imgs": self.buf, "desire": self.desire, "traffic_convention": self.traffic,
                                   "initial_state": self.state})[0]
        p = parse_outputs(raw)
        self.state[0] = p["state"]
        p["hard_brake_predicted"] = self.hb.update(float(p["brake5"][0]), float(p["brake3"][0]))
        return p


def csv_row(t: float, src_t: float, p: dict) -> list:
    lead0 = p["lead"][0, 0]                                 # slot 0, t = 0 s: x, y, v, a
    hb = int(p["hard_brake_predicted"])
    return [round(t, 3), round(src_t, 3), *[round(float(x), 4) for x in lead0], round(float(p["lead_prob"][0]), 4),
            round(float(p["brake3"][0]), 5), round(float(p["brake4"][0]), 5), round(float(p["brake5"][0]), 5), hb, hb]


def write_run(out_csv: Path, rows: list[list]) -> list[float]:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        w.writerows(rows)
    t = np.array([r[0] for r in rows], float)
    fcw = np.array([r[-1] for r in rows], bool)
    ons = o.onsets_from(t, fcw)
    with open(out_csv.with_name(out_csv.stem + "_onsets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["onset_t_s"])
        w.writerows([[round(x, 3)] for x in ons])
    return ons


def run_frames(model: FlowModel, frames: Iterable[tuple[float, float, np.ndarray]], k: np.ndarray, euler_at,
               max_frames: int | None = None) -> list[list]:
    """frames yields (t_s, src_t_s, BGR image); euler_at(t_s) -> device_from_calib rpy (liveCalibration rpyCalib, ModelExecutorF2.java:143-148)."""
    rows, key, m = [], None, None
    for n, (t, src_t, bgr) in enumerate(frames):
        if max_frames is not None and n >= max_frames:
            break
        e = euler_at(t)
        kk = tuple(np.round(e, 7))
        if kk != key:
            key, m = kk, o.get_warp_matrix(e, k, False)
        img = o.pack_yuv420_6ch(o.warp_to_model(bgr, m))
        rows.append(csv_row(t, src_t, model.step(img)))
    return rows


def _c2k_euler_at(calib_csv: Path):
    cal = np.loadtxt(calib_csv, delimiter=",", skiprows=1, ndmin=2) if calib_csv.is_file() else np.zeros((0, 23))
    eul = np.array([o.euler_from_extrinsic(r[1:13]) for r in cal]) if len(cal) else np.zeros((0, 3))

    def euler_at(t):
        if not len(cal):
            return np.zeros(3)
        return eul[max(int(np.searchsorted(cal[:, 0], t, side="right")) - 1, 0)]
    return euler_at


_MODEL = None


def _init(threads: int) -> None:
    global _MODEL
    _MODEL = FlowModel(threads=threads)


def _retry(fn, args: tuple, tries: int = 3) -> dict:
    """Out-of-memory in the decoder (cv2 SystemError / numpy MemoryError) kills a whole pool otherwise: retry the segment from scratch."""
    for k in range(tries):
        try:
            return fn(*args)
        except (SystemError, MemoryError, OSError) as e:
            if k == tries - 1:
                return {"seg": str(args[0]), "error": f"{type(e).__name__}: {e}"[:200]}
            time.sleep(30 * (k + 1))
    raise AssertionError


def _run_a73(args: tuple) -> dict:
    return _retry(_run_a73_once, args)


def _run_c2k(args: tuple) -> dict:
    return _retry(_run_c2k_once, args)


def _run_a73_once(seg, video, calib, out_dir, max_frames) -> dict:
    t0 = time.time()
    e = o.euler_from_vp(float(calib["cx"]), float(calib["v0"]), o.A73_K)
    _MODEL.reset()
    rows = run_frames(_MODEL, o.video_frames(Path(video), o.DT_MDL), o.A73_K, lambda t: e, max_frames)
    ons = write_run(Path(out_dir) / f"{seg}.csv", rows)
    return {"seg": seg, "frames": len(rows), "onsets": len(ons), "max_hb3": max((r[7] for r in rows), default=0.0),
            "max_hb5": max((r[9] for r in rows), default=0.0), "wall_s": round(time.time() - t0, 1)}


def _run_c2k_once(name, seg, radar_dir, out_dir) -> dict:
    t0 = time.time()
    ft = np.load(Path(seg) / "global_pose/frame_times")
    tt = ft - ft[0]
    euler_at = _c2k_euler_at(Path(radar_dir) / f"{name}_calib.csv")
    _MODEL.reset()
    frames = ((float(tt[i]), float(tt[i]), img) for i, (_, _, img) in enumerate(o.video_frames(Path(seg) / "video.hevc", None)) if i < len(tt))
    rows = run_frames(_MODEL, frames, o.NEO_K, euler_at)
    ons = write_run(Path(out_dir) / f"{name}.csv", rows)
    return {"seg": name, "frames": len(rows), "onsets": len(ons), "max_hb3": max((r[7] for r in rows), default=0.0),
            "max_hb5": max((r[9] for r in rows), default=0.0), "wall_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    from concurrent.futures import ProcessPoolExecutor

    from scripts.oprun.a73_calib import test_segments
    from scripts.oprun.c2k_port_check import read_index, summarize
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a73 = sub.add_parser("a73")
    a73.add_argument("--t-segments", type=Path, default=Path("E:/week_runs/t_segments.txt"))
    a73.add_argument("--calib", type=Path, default=Path("E:/week_runs/a58/calib_a73_t11.json"))
    a73.add_argument("--video-dir", type=Path, default=Path("E:/A73_raw/drive_20261004/raw/Movies/LaneTeach"))
    a73.add_argument("--out-dir", type=Path, default=Path("E:/week_runs/a59b/flowpilot/a73"))
    a73.add_argument("--only", default=None)
    c2k = sub.add_parser("c2k")
    c2k.add_argument("--index", type=Path, default=Path("E:/week_runs/c2k/index.txt"))
    c2k.add_argument("--radar-dir", type=Path, default=Path("E:/week_runs/a58/c2k_radar"))
    c2k.add_argument("--events", type=Path, default=Path("E:/week_runs/c2k/hard_brake_events.json"))
    c2k.add_argument("--out-dir", type=Path, default=Path("E:/week_runs/a59b/flowpilot/c2k"))
    c2k.add_argument("--summary", type=Path, default=Path("E:/week_runs/a59b/flowpilot/c2k_summary.json"))
    c2k.add_argument("--limit", type=int, default=None)
    c2k.add_argument("--summarize-only", action="store_true")
    for p in (a73, c2k):
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--threads", type=int, default=3)
        p.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.cmd == "a73":
        calib = json.loads(a.calib.read_text(encoding="utf-8"))
        segs = [s for s in test_segments(a.t_segments) if not a.only or s in a.only.split(",")]
        jobs = [(s, str(a.video_dir / f"LaneTeach_{s}.mp4"), calib[s], str(a.out_dir), a.max_frames) for s in segs
                if a.max_frames or not (a.out_dir / f"{s}_onsets.csv").is_file()]
        runs = []
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.threads,)) as ex:
            for r in ex.map(_run_a73, jobs):
                runs.append(r)
                print(json.dumps(r), flush=True)
        import pandas as pd
        done = []
        for sg in segs:                               # totals from the per-segment csvs (runs resumed over several invocations)
            f = a.out_dir / f"{sg}.csv"
            if f.is_file():
                d = pd.read_csv(f)
                done.append({"seg": sg, "frames": int(len(d)), "span_s": round(float(d.t_s.iloc[-1] - d.t_s.iloc[0]), 1),
                             "onsets": int(len(pd.read_csv(a.out_dir / f"{sg}_onsets.csv"))), "max_hb3": float(d.hb3.max()), "max_hb5": float(d.hb5.max())})
        errs = [r for r in runs if "error" in r]
        summ = {"segments": len(done), "segments_requested": len(segs), "errors": errs, "frames": sum(r["frames"] for r in done),
                "onsets": sum(r["onsets"] for r in done), "max_hb3": max((r["max_hb3"] for r in done), default=0.0),
                "max_hb5": max((r["max_hb5"] for r in done), default=0.0), "runs": done}
        (a.out_dir / "run_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in summ.items() if k != "runs"}))
        return 0
    index = read_index(a.index)
    if a.limit:
        index = dict(list(index.items())[:a.limit])
    runs = []
    if not a.summarize_only:
        todo = [(n, str(s), str(a.radar_dir), str(a.out_dir)) for n, s in index.items() if not (a.out_dir / f"{n}_onsets.csv").is_file()]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.threads,)) as ex:
            for r in ex.map(_run_c2k, todo):
                runs.append(r)
                print(json.dumps(r), flush=True)
    res = summarize(index, a.radar_dir, a.out_dir, a.events)
    res["run_wall_s"] = round(time.time() - t0, 1)
    res["runs_executed"] = len(runs)
    a.summary.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("onsets", "hard_brake_detail")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
