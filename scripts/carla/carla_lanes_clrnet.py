"""CLRNet-R18 lanes on the CARLA capture (app_fps_protocol_v1 amendment_54), written in the phone's lanes.csv / metrics.csv format.

Per episode <cap>/frames/<ep>/%06d.jpg (10 Hz, frame k at video_ms = k * 100) the teacher CLRNet-R18 onnx runs with the A73 preprocessing and
decode (scripts/lane/a73_pseudo_labels.py, amendment 46): CULane 1640x590 geometry, CUT 270 rows, 800x320 input, BGR, /255, CHW,
adas_baselines.lane.rv3.clrnet_decode.decode (conf 0.4). Output <out>/<ep>/lanes.csv (seq,video_ms,img_w,img_h,n_lanes,lanes,vp_x,vp_y;
lanes = "x:y;x:y|..." in 1280x720 full-frame px, points bottom -> top, 1 decimal as the phone file; seq = k + 1, one result per frame;
vp = intersection of the straight-line fits of the two ego lanes, empty without an ego pair) and <out>/<ep>/metrics.csv (t_ns,lane_seq with
t_ns = video_ms * 1e6, the t_ns of the camera tracks.csv; lane_source = last, one lane result per frame).

Crop (the CARLA camera is 1280x720, horizon v0 = 360 - 640 * tan(3 deg) = 326.4 px): the full-width band of rows [top, 720) is resized
to 1640x590 and the A73 CUT keeps its rows from 270 / 590, i.e. the model sees source rows [top + 270 / 590 * (720 - top), 720) at
800x320 (a73_pseudo_labels.input_rows). top is chosen so that the first model row top + 270 / 590 * (720 - top) is ~ v0 - 10 = 316.4;
the solution is top = -24.0, which is above the frame, so top is clamped to 0 (band = the whole frame, first model row 329.5 = v0 + 3 px;
the horizon is therefore at the top edge of the model input, 13 px lower than the target). Lanes map back with
x = x_culane * 1280 / 1640, y = top + y_culane * (720 - top) / 590. The same text is stored in summary.json["crop"].

Timing check (per episode, in summary.json["timing"]): frames.jsonl t_s * 1000 == k * 100 for every frame, the jpg count == the frames.jsonl
row count, and, when the camera run <cam-runs>/<cam-prefix><ep>/tracks.csv exists, every video_ms is a multiple of 100 inside the frame range.

--model student (app_fps_protocol_v1 amendment_56): the deployed lane student (ufldv2s800 a13d2 fp32 onnx) instead of CLRNet, ORT CPU. Same crop choice
(whole frame band, top = 0, so the model input starts at row round(270 * 720 / 590) = 329 as the app crop with ch = 720); preprocessing and decode are
those of scripts/phone/lane_replay.py (preprocess, infer_grid, lane_mirror.decode_ufldv2 with 4 slots, map_to_bitmap), imported not copied. The
decoded slots go to lanes.csv in slot order (left -> right), empty slots omitted; summary.json gets "amendment": "amendment_56", "model", "student_onnx".

  python scripts/carla/carla_lanes_clrnet.py --cap E:/carla_onc/capture_onc_v2 --out E:/week_runs/a54/lanes [--episodes eps.txt] [--overlay 10]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lane"))
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
from a73_pseudo_labels import CUT, IN_H, IN_W, ORI_H, ORI_W, input_rows  # noqa: E402
from lead_ext_replay import _parse, ego_lane  # noqa: E402

IMG_W, IMG_H = 1280, 720
FY, CY, PITCH_DEG = 640.0, 360.0, 3.0
V0 = CY - FY * math.tan(math.radians(PITCH_DEG))   # horizon row of the camera, 326.4
TARGET_ROW = V0 - 10.0
FRAME_MS = 100
CAP_DEFAULT = "E:/carla_onc/capture_onc_v2"
STUDENT_DEFAULT = "D:/FA26AI71_lane_student/a13_d2_export/ufldv2s800_student_a13d2.onnx"
CLRNET_DEFAULT = "E:/FA26AI71_Quan/transfer/int01_pack/models/lane_onnx/clrnet-r18.onnx"
CAM_RUNS_DEFAULT = "E:/week_runs/a53v2b/cam_raw"
CAM_PREFIX_DEFAULT = "pcD1ekfh_"
CROP_TEXT = ("band rows [top, 720) full width -> 1640x590 -> CUT 270 -> 800x320; top solves top + 270/590*(720-top) = v0 - 10 "
             f"(v0 = {V0:.1f}) -> {{solved:.1f}}, clamped to 0 (first model row {{first:.1f}} = v0 + {{below:.1f}} px)")


def solve_top() -> float:
    """top with top + CUT / ORI_H * (720 - top) = TARGET_ROW (unclamped)."""
    k = CUT / ORI_H
    return (TARGET_ROW - k * IMG_H) / (1.0 - k)


def band_top() -> int:
    return int(min(max(round(solve_top()), 0), IMG_H - 1))


def crop_text() -> str:
    top = band_top()
    first = top + CUT / ORI_H * (IMG_H - top)
    return CROP_TEXT.format(solved=solve_top(), first=first, below=first - V0)


def to_frame(lane: np.ndarray, top: int) -> np.ndarray:
    """CULane (1640x590 of the band) lane points -> 1280x720 full-frame px."""
    out = np.empty_like(lane, dtype=np.float64)
    out[:, 0] = lane[:, 0] * IMG_W / ORI_W
    out[:, 1] = top + lane[:, 1] * (IMG_H - top) / ORI_H
    return out


def encode(lanes) -> str:
    return "|".join(";".join(f"{x:.1f}:{y:.1f}" for x, y in ln) for ln in lanes)


def _line(ln):
    """x = a * y + b least squares of one lane (None for a degenerate lane)."""
    p = np.asarray(ln, float)
    if len(p) < 2 or np.ptp(p[:, 1]) < 1e-6:
        return None
    a, b = np.polyfit(p[:, 1], p[:, 0], 1)
    return a, b


def vp_of(lanes):
    """Intersection of the straight-line fits of the two ego lanes (lead_ext_replay.ego_lane), None without a pair / parallel."""
    ego = ego_lane([[tuple(p) for p in ln] for ln in lanes], IMG_W, IMG_H)
    if ego is None:
        return None
    fl, fr = _line(ego[0]), _line(ego[1])
    if fl is None or fr is None or abs(fl[0] - fr[0]) < 1e-9:
        return None
    y = (fr[1] - fl[1]) / (fl[0] - fr[0])
    return fl[0] * y + fl[1], y


def providers(ort) -> list:
    av = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in av] + ["CPUExecutionProvider"]


def preprocess(img: np.ndarray, top: int) -> np.ndarray:
    import cv2
    band_h = IMG_H - top
    x = cv2.resize(img[input_rows(top, band_h):IMG_H], (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
    return (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def load_frames_index(cap: Path) -> dict:
    idx: dict = {}
    with open(cap / "frames.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                idx.setdefault(r["episode"], []).append(r)
    return idx


def list_episodes(cap: Path, episodes_file: Path | None) -> list[str]:
    if episodes_file is not None:
        return [ln.strip() for ln in episodes_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return sorted(d.name for d in (cap / "frames").iterdir() if d.is_dir() and (d / "DONE").exists())


def timing_check(rows: list, n_jpg: int, cam_tracks: Path | None) -> dict:
    ok_t = all(abs(r["t_s"] * 1000.0 - k * FRAME_MS) < 0.5 for k, r in enumerate(rows))
    out = {"frames_jsonl_rows": len(rows), "jpgs": n_jpg, "t_s_is_k_x100ms": bool(ok_t), "count_match": len(rows) == n_jpg}
    if cam_tracks is not None and cam_tracks.exists():
        ms = sorted({int(float(r["video_ms"])) for r in csv.DictReader(open(cam_tracks, newline="", encoding="utf-8"))})
        out["cam_tracks_video_ms"] = {"n": len(ms), "min": ms[0] if ms else None, "max": ms[-1] if ms else None,
                                      "all_multiples_of_100": all(m % FRAME_MS == 0 for m in ms),
                                      "inside_frame_range": bool(ms) and ms[0] >= 0 and ms[-1] <= (len(rows) - 1) * FRAME_MS}
    return out


def student_lanes(flat, top: int = 0) -> list:
    """Student logits (flat output array) -> lanes in 1280x720 px, slot order, empty slots omitted. App mirror of lane_replay.infer_frame_ex
    for the whole-frame band (top = 0, crop height 720); lane_replay's own decode / grid / bitmap mapping."""
    import lane_replay as LR
    outputs = {"logits": flat}
    lanes = LR.LM.decode_ufldv2(outputs, LR.infer_grid(outputs), lanes=LR.N_LANES, rows=LR.N_ROWS)
    return [np.asarray(l, dtype=np.float64) for l in LR.LM.map_to_bitmap(lanes, 0, top, IMG_W, IMG_H - top)]


def student_session(ort, path: Path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_student_frame(sess, img: np.ndarray, top: int = 0) -> list:
    import lane_replay as LR
    x = LR.preprocess(img, top, IMG_H - top)
    return student_lanes(sess.run(None, {sess.get_inputs()[0].name: x})[0], top)


def run_episode(sess, cap: Path, ep: str, n_frames: int, out_dir: Path, CD, top: int, student: bool = False) -> None:
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_l, rows_m = [], []
    for k in range(n_frames):
        img = cv2.imread(str(cap / "frames" / ep / f"{k:06d}.jpg"))
        if img is None or img.shape[:2] != (IMG_H, IMG_W):
            raise RuntimeError(f"{ep} frame {k}: unreadable or not {IMG_W}x{IMG_H}")
        if student:
            lanes = run_student_frame(sess, img, top)
        else:
            pred = sess.run(None, {"images": preprocess(img, top)})[0][0]
            lanes = [to_frame(l, top) for l in CD.decode(pred)]
        vp = vp_of(lanes)
        ms = k * FRAME_MS
        rows_l.append([k + 1, ms, IMG_W, IMG_H, len(lanes), encode(lanes), "" if vp is None else f"{vp[0]:.1f}", "" if vp is None else f"{vp[1]:.1f}"])
        rows_m.append([ms * 1_000_000, k + 1])
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_ns", "lane_seq"])
        w.writerows(rows_m)
    tmp = out_dir / "lanes.csv.tmp"   # lanes.csv last: its existence marks a finished episode (resume)
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seq", "video_ms", "img_w", "img_h", "n_lanes", "lanes", "vp_x", "vp_y"])
        w.writerows(rows_l)
    tmp.replace(out_dir / "lanes.csv")


def read_lanes(path: Path) -> list[dict]:
    return [{"seq": int(r["seq"]), "video_ms": int(r["video_ms"]), "lanes": _parse(r["lanes"]), "vp": (r["vp_x"], r["vp_y"])}
            for r in csv.DictReader(open(path, newline="", encoding="utf-8"))]


def episode_stats(lanes_csv: Path) -> dict:
    res = read_lanes(lanes_csv)
    n_lane = sum(1 for r in res if r["lanes"])
    n_ego = sum(1 for r in res if ego_lane(r["lanes"], IMG_W, IMG_H) is not None)
    return {"frames": len(res), "frames_with_lane": n_lane, "frames_with_ego_pair": n_ego}


def summarize(cap_idx: dict, out: Path, episodes: list[str], timing: dict, crop: str) -> dict:
    per_ep, per_sc = {}, {}
    for ep in episodes:
        lc = out / ep / "lanes.csv"
        if not lc.exists():
            continue
        st = episode_stats(lc)
        sc = cap_idx[ep][0]["scenario"] if ep in cap_idx and cap_idx[ep] else ep.split("_")[0]
        st["scenario"] = sc
        per_ep[ep] = st
        a = per_sc.setdefault(sc, {"episodes": 0, "frames": 0, "frames_with_lane": 0, "frames_with_ego_pair": 0})
        a["episodes"] += 1
        for k in ("frames", "frames_with_lane", "frames_with_ego_pair"):
            a[k] += st[k]
    for a in per_sc.values():
        a["lane_fraction"] = a["frames_with_lane"] / a["frames"] if a["frames"] else None
        a["ego_pair_fraction"] = a["frames_with_ego_pair"] / a["frames"] if a["frames"] else None
    for st in per_ep.values():
        st["lane_fraction"] = st["frames_with_lane"] / st["frames"] if st["frames"] else None
        st["ego_pair_fraction"] = st["frames_with_ego_pair"] / st["frames"] if st["frames"] else None
    return {"amendment": "amendment_54", "crop": crop, "episodes": per_ep, "scenarios": per_sc, "timing": timing}


def draw_overlays(cap: Path, out: Path, episodes: list[str], n: int, seed: int = 54) -> list[str]:
    import cv2
    pool = [(ep, k) for ep in episodes if (out / ep / "lanes.csv").exists() for k in range(len(read_lanes(out / ep / "lanes.csv")))]
    random.Random(seed).shuffle(pool)
    od = out / "overlay"
    od.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    paths = []
    for ep, k in pool[:n]:
        if ep not in cache:
            cache[ep] = read_lanes(out / ep / "lanes.csv")
        r = cache[ep][k]
        img = cv2.imread(str(cap / "frames" / ep / f"{k:06d}.jpg"))
        ego = ego_lane(r["lanes"], IMG_W, IMG_H)
        ego_ids = {id(ego[0]), id(ego[1])} if ego else set()
        for ln in r["lanes"]:
            col = (0, 255, 0) if id(ln) in ego_ids else (0, 200, 255)   # ego pair green, others yellow (BGR)
            cv2.polylines(img, [np.round(np.array(ln)).astype(np.int32).reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
        if r["vp"][0]:
            cv2.drawMarker(img, (int(float(r["vp"][0])), int(float(r["vp"][1]))), (255, 255, 0), cv2.MARKER_CROSS, 14, 1)
        cv2.putText(img, f"{ep} k={k} lanes={len(r['lanes'])} ego={'y' if ego else 'n'}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        p = od / f"{re.sub(r'[^0-9A-Za-z]', 'x', ep)}_{k:06d}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(str(p))
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap", type=Path, default=Path(CAP_DEFAULT))
    ap.add_argument("--episodes", type=Path, default=None, help="file with one episode per line (default: every episode with DONE)")
    ap.add_argument("--clrnet", type=Path, default=Path(CLRNET_DEFAULT))
    ap.add_argument("--model", choices=("clrnet", "student"), default="clrnet")
    ap.add_argument("--student-onnx", type=Path, default=Path(STUDENT_DEFAULT))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overlay", type=int, default=0)
    ap.add_argument("--cam-runs", type=Path, default=Path(CAM_RUNS_DEFAULT))
    ap.add_argument("--cam-prefix", default=CAM_PREFIX_DEFAULT)
    a = ap.parse_args(argv)
    import onnxruntime as ort
    student = a.model == "student"
    CD = None
    if not student:
        from adas_baselines.lane.rv3 import clrnet_decode as CD

    idx = load_frames_index(a.cap)
    eps = list_episodes(a.cap, a.episodes)
    top = band_top()
    sess = None
    timing, done_now = {}, []
    a.out.mkdir(parents=True, exist_ok=True)
    for ep in eps:
        rows = idx.get(ep, [])
        n_jpg = len(list((a.cap / "frames" / ep).glob("*.jpg")))
        timing[ep] = timing_check(rows, n_jpg, a.cam_runs / f"{a.cam_prefix}{ep}" / "tracks.csv")
        if (a.out / ep / "lanes.csv").exists():
            print(json.dumps({"episode": ep, "skipped": "lanes.csv exists"}), flush=True)
            continue
        if sess is None:
            sess = student_session(ort, a.student_onnx) if student else ort.InferenceSession(str(a.clrnet), providers=providers(ort))
            print("providers", sess.get_providers(), flush=True)
        run_episode(sess, a.cap, ep, n_jpg, a.out / ep, CD, top, student)
        done_now.append(ep)
        print(json.dumps({"episode": ep, **episode_stats(a.out / ep / "lanes.csv")}), flush=True)
    summ = summarize(idx, a.out, eps, timing, crop_text())
    summ["providers"] = sess.get_providers() if sess else None
    if student:
        summ.update({"amendment": "amendment_56", "model": "student", "student_onnx": str(a.student_onnx)})
    if a.overlay:
        summ["overlays"] = draw_overlays(a.cap, a.out, eps, a.overlay)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({"scenarios": summ["scenarios"], "overlays": summ.get("overlays", [])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
