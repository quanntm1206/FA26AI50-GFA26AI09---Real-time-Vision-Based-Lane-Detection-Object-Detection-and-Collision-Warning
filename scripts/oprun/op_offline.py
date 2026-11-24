"""amendment 58: offline runner of the openpilot v0.11.2 driving model (ORT) on A73 mp4 / comma2k19 hevc, plus its FCW (model_fcw).

Mirror of openpilot/selfdrive/modeld/modeld.py (tag v0.11.2, source read only at E:/ext/openpilot/openpilot, cited as OP:<file>:<line>).
Only pure-python / numpy math is copied; nothing of openpilot (tinygrad, cereal, msgq) is imported.

ONNX  OP:selfdrive/modeld/models/driving_supercombo.onnx (read with onnxruntime 1.26):
  inputs : new_img [2,6,128,256] u8 | desire [8] f32 | traffic_convention [1,2] f32 | action_t [1,2] f32
           state_img_q [2,5,6,128,256] u8 | state_desire_q [100,1,8] f32 | state_feat_q [96,1,512] f32
  outputs: outputs [1,2576] f32 | next_state_img_q | next_state_desire_q | next_state_feat_q (same shapes as the state inputs)
  metadata output_slices (base64 pickle): meta 0:55, desire_pred 55:87, pose 87:99, wide_from_device_euler 99:105, road_transform 105:117,
  lane_lines 117:645, lane_lines_prob 645:653, road_edges 653:917, lead 917:1061, lead_prob 1061:1064, hidden_state 1064:1576,
  plan 1576:2566, desire_state 2566:2574, pad -2:.
  new_img[0] = `img` (road camera, get_warp_matrix(.., big=False)), new_img[1] = `big_img` (wide camera, big=True): OP:modeld.py:403-404
  (vision_input_names = ('img', 'big_img'), OP:modeld.py:151) and the warp pickle is built with `--frames 2 --layout yuv420 --warp-to 512x256`
  (OP:selfdrive/modeld/SConscript:60). Each state_*_q is a shift register: the onnx appends the new entry and returns the shifted queue as
  next_state_*_q (verified empirically: next_state_img_q[:, -1] == new_img, next_state_img_q[:, :-1] == state_img_q[:, 1:]), fed back
  unchanged = the `state_pairs` of OP:modeld.py:148-149 (and the copy in __init__ lines 162-164).

NOT AVAILABLE in the tree and therefore inferred / disclosed (see `LAYOUT_NOTE`): the tinygrad warp pickles are git-lfs pointers and
tinygrad_repo/examples/openpilot/compile_warp.py is absent, so the exact YUV420 packing of the warp output cannot be read; the openpilot
convention (4 sub-sampled luma planes [0::2,0::2], [1::2,0::2], [0::2,1::2], [1::2,1::2], then U, V at half resolution = 6 x 128 x 256)
is used. The warp is applied to the BGR frame (cv2.warpPerspective, bilinear) and converted to I420 afterwards, whereas openpilot warps
the NV12 planes; the difference is disclosed, not corrected.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import pickle
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

OP_ROOT = Path("E:/ext/openpilot/openpilot")
ONNX_PATH = OP_ROOT / "selfdrive/modeld/models/driving_supercombo.onnx"

LAYOUT_NOTE = ("yuv420 6-channel layout inferred (compile_warp.py / warp pkl absent): ch0-3 = Y[0::2,0::2], Y[1::2,0::2], Y[0::2,1::2], "
               "Y[1::2,1::2]; ch4 = U, ch5 = V (each 128x256); warp on BGR then cv2 COLOR_BGR2YUV_I420")

# ---- constants (OP:selfdrive/modeld/constants.py) ----
MODEL_RUN_FREQ = 20                                           # constants.py:17
DT_MDL = 0.05                                                 # OP:common/realtime.py:15
FCW_THRESHOLDS_5MS2 = np.array([.05, .05, .15, .15, .15], dtype=np.float32)   # constants.py:29
FCW_THRESHOLDS_3MS2 = np.array([.7, .7], dtype=np.float32)                    # constants.py:30
META_SLICE = slice(0, 55)           # output_slices['meta']
LEAD_SLICE = slice(917, 1061)       # output_slices['lead']
LEAD_PROB_SLICE = slice(1061, 1064)  # output_slices['lead_prob']
HARD_BRAKE_3 = slice(4, 31, 6)      # constants.py:81 (class Meta)
HARD_BRAKE_4 = slice(5, 31, 6)      # constants.py:82
HARD_BRAKE_5 = slice(6, 31, 6)      # constants.py:83
LEAD_T_IDXS = [0., 2., 4., 6., 8., 10.]   # constants.py:11
LEAD_WIDTH, LEAD_TRAJ_LEN, LEAD_MHP_SELECTION = 4, 6, 3   # constants.py:37, 49, 55

# ---- camera / model geometry (OP:common/transformations/model.py, camera.py, transformations.py) ----
MEDMODEL_INPUT_SIZE = (512, 256)          # model.py:10
MEDMODEL_CY = 47.6                        # model.py:12
medmodel_fl = 910.0                       # model.py:14
medmodel_intrinsics = np.array([[medmodel_fl, 0.0, 0.5 * MEDMODEL_INPUT_SIZE[0]],
                                [0.0, medmodel_fl, MEDMODEL_CY],
                                [0.0, 0.0, 1.0]])                      # model.py:15-19
SBIGMODEL_INPUT_SIZE = (512, 256)         # model.py:33
sbigmodel_fl = 455.0                      # model.py:36
sbigmodel_intrinsics = np.array([[sbigmodel_fl, 0.0, 0.5 * SBIGMODEL_INPUT_SIZE[0]],
                                 [0.0, sbigmodel_fl, 0.5 * (256 + MEDMODEL_CY)],
                                 [0.0, 0.0, 1.0]])                     # model.py:37-41
device_frame_from_view_frame = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])   # camera.py:75-79
view_frame_from_device_frame = device_frame_from_view_frame.T                          # camera.py:80


def euler2rot(euler) -> np.ndarray:
    """transformations.py:141-156 (rot_from_euler): Z-Y-X rotation of (roll, pitch, yaw)."""
    phi, theta, psi = euler
    cx, sx = np.cos(phi), np.sin(phi)
    cy, sy = np.cos(theta), np.sin(theta)
    cz, sz = np.cos(psi), np.sin(psi)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def rot2euler(rot: np.ndarray) -> np.ndarray:
    """Euler (roll, pitch, yaw) of a Z-Y-X rotation matrix (inverse of euler2rot; transformations.py:159 goes via quaternions, same result)."""
    pitch = -np.arcsin(np.clip(rot[2, 0], -1.0, 1.0))
    roll = np.arctan2(rot[2, 1], rot[2, 2])
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    return np.array([roll, pitch, yaw])


# model.py:56-62 (view_frame_from_calib_frame(0,0,0,0) = camera.py:93-97 with height 0)
def _frame_from_calib(intr: np.ndarray) -> np.ndarray:
    return intr @ view_frame_from_device_frame @ euler2rot([0.0, 0.0, 0.0])


calib_from_medmodel = np.linalg.inv(_frame_from_calib(medmodel_intrinsics))      # model.py:61
calib_from_sbigmodel = np.linalg.inv(_frame_from_calib(sbigmodel_intrinsics))    # model.py:62


def get_warp_matrix(device_from_calib_euler, intrinsics: np.ndarray, bigmodel_frame: bool = False) -> np.ndarray:
    """model.py:65-70 verbatim: camera pixel = M @ model pixel (homogeneous)."""
    calib_from_model = calib_from_sbigmodel if bigmodel_frame else calib_from_medmodel
    device_from_calib = euler2rot(device_from_calib_euler)
    camera_from_calib = intrinsics @ view_frame_from_device_frame @ device_from_calib
    return camera_from_calib @ calib_from_model


def intrinsics_from(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


A73_K = intrinsics_from(1278.3, 1278.3, 960.0, 540.0)            # amendment 52, principal point of the 1920x1080 frame
NEO_K = intrinsics_from(910.0, 910.0, 1164 / 2, 874 / 2)         # OP:camera.py:53 _neo_config.narrow_road = (1164, 874, 910.0); K per camera.py:20-26


def euler_from_vp(cx: float, v0: float, k: np.ndarray) -> np.ndarray:
    """device_from_calib_euler (roll 0) whose calib x axis (straight ahead) projects to the vanishing point (cx, v0) in the camera.

    Same sign convention as OP:common/transformations/transformations.py get_calib_from_vp (yaw = atan(x_n), pitch = -atan(y_n cos yaw)),
    derived from camera_from_calib = K @ view_frame_from_device_frame @ rot(rpy) (model.py:68): forward = rot[:,0] = (cz cy, sz cy, -sy),
    view = (dev_y, dev_z, dev_x) -> u = fx tan(yaw) + cx0, v = -fy tan(pitch) / cos(yaw) + cy0.
    """
    xn = (cx - k[0, 2]) / k[0, 0]
    yn = (v0 - k[1, 2]) / k[1, 1]
    yaw = np.arctan(xn)
    pitch = -np.arctan(yn * np.cos(yaw))
    return np.array([0.0, pitch, yaw])


def euler_from_extrinsic(ext: Iterable[float]) -> np.ndarray:
    """comma2k19 (openpilot 0.5.2 liveCalibration.extrinsicMatrix, 3x4 row-major) -> device_from_calib euler (roll 0, as calibd).

    The 0.5.2 matrix is not in the v0.11.2 axis convention (its 3x3 block has det -1: column 0 = road-forward axis with view z = -0.999 on
    the logged segments), so only the forward axis is used: +-column 0, sign chosen so it points into the image (z > 0), is the calib x axis
    in the view frame -> normalised VP (xn, yn) -> get_calib_from_vp conventions (OP:common/transformations/transformations.py
    get_calib_from_vp: yaw = atan(xn), pitch = -atan(yn cos yaw)), identical to euler_from_vp.
    """
    m = np.asarray(list(ext), float).reshape(3, 4)[:, :3]
    f = m[:, 0]
    if not np.all(np.isfinite(f)) or np.linalg.norm(f) < 0.5:         # unset calibration (zeros) -> identity calibration
        return np.zeros(3)
    if f[2] < 0:
        f = -f
    if f[2] < 0.5:
        return np.zeros(3)
    xn, yn = f[0] / f[2], f[1] / f[2]
    yaw = np.arctan(xn)
    return np.array([0.0, -np.arctan(yn * np.cos(yaw)), yaw])

# ---- frames ----
def pack_yuv420_6ch(bgr: np.ndarray) -> np.ndarray:
    """512x256 BGR (h=256, w=512) -> uint8 [6,128,256] (LAYOUT_NOTE)."""
    import cv2
    assert bgr.shape[:2] == (MEDMODEL_INPUT_SIZE[1], MEDMODEL_INPUT_SIZE[0]), bgr.shape
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)          # (384, 512): Y 256 rows, U 64 rows, V 64 rows
    y = i420[:256]
    u = i420[256:320].reshape(128, 256)
    v = i420[320:384].reshape(128, 256)
    return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], u, v]).astype(np.uint8)


def warp_to_model(frame_bgr: np.ndarray, m_model_to_cam: np.ndarray) -> np.ndarray:
    """cv2.warpPerspective of a camera frame to the 512x256 model frame; M maps model pixel -> camera pixel (get_warp_matrix) = WARP_INVERSE_MAP."""
    import cv2
    return cv2.warpPerspective(frame_bgr, m_model_to_cam.astype(np.float64), MEDMODEL_INPUT_SIZE,
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def iter_grid(frames: Iterable[tuple[float, object]], dt: float = DT_MDL) -> Iterator[tuple[float, float, object]]:
    """Nearest frame to every grid time k*dt. frames yields (t_s, getter); getter() -> image is called only when the frame is the best so far
    of its grid bin (so a decoder can grab() every frame and retrieve() only candidates). Yields (grid_t_s, src_t_s, image)."""
    best = None   # (k, dist, t_src, img)
    for t, get in frames:
        k = int(round(t / dt))
        d = abs(t - k * dt)
        if best is not None and k != best[0]:
            yield best[0] * dt, best[2], best[3]
            best = None
        if best is None or d < best[1]:
            best = (k, d, t, get())
    if best is not None:
        yield best[0] * dt, best[2], best[3]


# ---- output parsing (OP:selfdrive/modeld/parse_model_outputs.py) ----
def safe_exp(x):
    return np.exp(np.clip(x, -np.inf, 11))                    # parse_model_outputs.py:4-6


def sigmoid(x):
    return 1. / (1. + safe_exp(-x))                           # parse_model_outputs.py:8-9


def parse_outputs(raw: np.ndarray) -> dict[str, np.ndarray]:
    """raw [1,2576] -> {'meta' [1,55] sigmoid (parse_binary_crossentropy, :38,:103), 'lead_prob' [1,3] sigmoid (:104),
    'lead' [1,3,6,4] mu of the non-mhp mdn (:105-109, parse_mdn :44-86 with in_N=0,out_N=0: mu = first half of the 144 values, std = exp(second half))}."""
    raw = np.asarray(raw, np.float32).reshape(1, -1)
    meta = sigmoid(raw[:, META_SLICE])
    lead_prob = sigmoid(raw[:, LEAD_PROB_SLICE])
    lead_raw = raw[:, LEAD_SLICE]
    shape = LEAD_MHP_SELECTION * LEAD_TRAJ_LEN * LEAD_WIDTH            # 72
    if lead_raw.shape[1] != 2 * shape:                                  # is_mhp (:88-93) would be True; not the case for this onnx
        raise ValueError(f"unexpected lead width {lead_raw.shape[1]}")
    n_values = lead_raw.shape[1] // 2
    lead = lead_raw[:, :n_values].reshape(1, LEAD_MHP_SELECTION, LEAD_TRAJ_LEN, LEAD_WIDTH)
    lead_std = safe_exp(lead_raw[:, n_values:2 * n_values]).reshape(lead.shape)
    return {"meta": meta, "lead_prob": lead_prob, "lead": lead, "lead_std": lead_std}


class HardBrake:
    """fill_model_msg.py:142-148 exactly: 5-slot / 2-slot rolling buffers of the t=2 s HARD_BRAKE_5 / HARD_BRAKE_3 probabilities."""

    def __init__(self) -> None:
        self.prev5 = np.zeros(5, dtype=np.float32)            # fill_model_msg.py:15 (FCW_5MS2_PROBS_WIDTH = 5)
        self.prev3 = np.zeros(2, dtype=np.float32)            # fill_model_msg.py:16 (FCW_3MS2_PROBS_WIDTH = 2)

    def update(self, meta: np.ndarray) -> bool:
        self.prev5[:-1] = self.prev5[1:]                       # :142
        self.prev5[-1] = meta[0, HARD_BRAKE_5][0]              # :143
        self.prev3[:-1] = self.prev3[1:]                       # :144
        self.prev3[-1] = meta[0, HARD_BRAKE_3][0]              # :145
        return bool((self.prev5 > FCW_THRESHOLDS_5MS2).all() and (self.prev3 > FCW_THRESHOLDS_3MS2).all())   # :146-147


def onsets_from(t: np.ndarray, fcw: np.ndarray) -> list[float]:
    """Rising edges (False -> True) of the fcw series; a True first sample counts as an onset (previous state False, as selfdrived at start)."""
    out, prev = [], False
    for ti, f in zip(t, fcw):
        if f and not prev:
            out.append(float(ti))
        prev = bool(f)
    return out


# ---- model ----
class OpModel:
    """ORT session of driving_supercombo.onnx with the modeld state_pairs shift registers (OP:modeld.py:148, 162-164, 190-215)."""

    def __init__(self, onnx_path: Path = ONNX_PATH, providers: list[str] | None = None, threads: int = 0, rhd: bool = False,
                 lateral_delay: float = 0.2, long_delay: float = 0.3) -> None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        avail = ort.get_available_providers()
        prov = providers or [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in avail] + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=prov)
        self.providers = self.sess.get_providers()
        self.names = [i.name for i in self.sess.get_inputs()]
        self.state_pairs = {n: f"next_{n}" for n in self.names if f"next_{n}" in [o.name for o in self.sess.get_outputs()]}
        self.shapes = {i.name: tuple(i.shape) for i in self.sess.get_inputs()}
        md = self.sess.get_modelmeta().custom_metadata_map
        self.output_slices = pickle.loads(base64.b64decode(md["output_slices"]))   # OP:modeld.py:152
        assert self.output_slices["meta"] == META_SLICE and self.output_slices["lead"] == LEAD_SLICE \
            and self.output_slices["lead_prob"] == LEAD_PROB_SLICE, self.output_slices
        self.reset()
        # modeld.py:386-387: traffic_convention[int(is_rhd)] = 1 -> [1, 0] for left-hand drive (right-hand traffic)
        self.traffic = np.zeros((1, 2), np.float32)
        self.traffic[0, int(rhd)] = 1
        # modeld.py:405-408: action_t = [lat_delay + DT_MDL + DT_MDL/2, long_delay + DT_MDL + DT_MDL/2]; lat_delay = initial lagd value 0.2
        # (OP:selfdrive/locationd/lagd.py:185 steerActuatorDelay 0 + 0.2), long_delay = longitudinalActuatorDelay 0 + LONG_SMOOTH_SECONDS 0.3 (:47, :332)
        self.action_t = np.array([[lateral_delay + DT_MDL + DT_MDL / 2, long_delay + DT_MDL + DT_MDL / 2]], np.float32)
        self.desire = np.zeros(8, np.float32)       # no lane-change pulse (modeld.py:198-199 with desire_pulse zeros)
        self.hb = HardBrake()

    def reset(self) -> None:
        self.state = {n: np.zeros(self.shapes[n], np.uint8 if n == "state_img_q" else np.float32) for n in self.state_pairs}

    def step(self, img: np.ndarray, big_img: np.ndarray) -> dict:
        """img / big_img: uint8 [6,128,256]. Returns the parsed outputs + hardBrakePredicted."""
        feed = {"new_img": np.stack([img, big_img]), "desire": self.desire, "traffic_convention": self.traffic, "action_t": self.action_t}
        feed.update(self.state)
        outs = self.sess.run(None, feed)
        names = [o.name for o in self.sess.get_outputs()]
        by = dict(zip(names, outs))
        for n, nxt in self.state_pairs.items():
            self.state[n] = by[nxt]
        parsed = parse_outputs(by["outputs"])
        parsed["hard_brake_predicted"] = self.hb.update(parsed["meta"])
        return parsed


CSV_COLS = ["t_s", "src_t_s", "lead_x", "lead_y", "lead_v", "lead_a", "lead_prob", "hb3", "hb4", "hb5", "hardBrakePredicted", "fcw"]


def csv_row(t: float, src_t: float, p: dict) -> list:
    lead0 = p["lead"][0, 0, 0]          # lead slot 0 (probTime 0), LEAD_T_IDXS[0] = 0 s: x, y, v, a (fill_xyvat order, fill_model_msg.py:37-43/84-88)
    meta = p["meta"][0]
    hb = int(p["hard_brake_predicted"])
    return [round(t, 3), round(src_t, 3), *[round(float(x), 4) for x in lead0], round(float(p["lead_prob"][0, 0]), 4),
            round(float(meta[HARD_BRAKE_3][0]), 5), round(float(meta[HARD_BRAKE_4][0]), 5), round(float(meta[HARD_BRAKE_5][0]), 5), hb, hb]


def write_run(out_csv: Path, rows: list[list]) -> list[float]:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        w.writerows(rows)
    t = np.array([r[0] for r in rows], float)
    fcw = np.array([r[-1] for r in rows], bool)
    ons = onsets_from(t, fcw)
    with open(out_csv.with_name(out_csv.stem + "_onsets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["onset_t_s"])
        w.writerows([[round(o, 3)] for o in ons])
    return ons


def run_frames(model: OpModel, frames: Iterable[tuple[float, float, np.ndarray]], k: np.ndarray, euler_at,
               max_frames: int | None = None) -> list[list]:
    """frames yields (t_s, src_t_s, BGR image); euler_at(t_s) -> device_from_calib euler. Same image for img and big_img (disclosed)."""
    rows = []
    cache_key, m_main, m_big = None, None, None
    for n, (t, src_t, bgr) in enumerate(frames):
        if max_frames is not None and n >= max_frames:
            break
        e = euler_at(t)
        key = tuple(np.round(e, 7))
        if key != cache_key:
            cache_key = key
            m_main = get_warp_matrix(e, k, False)
            m_big = get_warp_matrix(e, k, True)
        img = pack_yuv420_6ch(warp_to_model(bgr, m_main))
        big = pack_yuv420_6ch(warp_to_model(bgr, m_big))
        rows.append(csv_row(t, src_t, model.step(img, big)))
    return rows


def video_frames(path: Path, grid_dt: float | None = DT_MDL) -> Iterator[tuple[float, float, np.ndarray]]:
    """mp4 / hevc via cv2. grid_dt: nearest-frame resampling (A73 ~30 fps -> 20 Hz); None = every frame (t = frame time)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")

    def raw() -> Iterator[tuple[float, object]]:
        i = 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if i and t <= 0.0:       # container without pts: fall back to index / fps
                t = i / fps
            i += 1
            yield t, (lambda: cap.retrieve()[1])
    try:
        if grid_dt:
            yield from iter_grid(raw(), grid_dt)
        else:
            for t, get in raw():
                yield t, t, get()
    finally:
        cap.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output csv, e.g. E:/week_runs/a58/op_a73/20261004_082052.csv")
    ap.add_argument("--source", choices=("a73", "c2k"), required=True)
    ap.add_argument("--calib-json", type=Path, help="a73: {seg: {cx, v0}} ; --seg selects the entry")
    ap.add_argument("--seg", help="a73 segment id, e.g. 20261004_082052")
    ap.add_argument("--c2k-calib", type=Path, help="c2k: <seg>_calib.csv from c2k_extract.py (liveCalibration extrinsicMatrix); absent -> zeros")
    ap.add_argument("--frame-times", type=Path, help="c2k: global_pose/frame_times (.npy-format file)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    model = OpModel(threads=a.threads)
    if a.source == "a73":
        c = json.loads(a.calib_json.read_text(encoding="utf-8"))[a.seg]
        e = euler_from_vp(float(c["cx"]), float(c["v0"]), A73_K)
        frames, k, euler_at = video_frames(a.video, DT_MDL), A73_K, (lambda t, e=e: e)
    else:
        ft = np.load(a.frame_times)
        tt = ft - ft[0]
        it = video_frames(a.video, None)
        frames = ((float(tt[i]), float(tt[i]), img) for i, (_, _, img) in enumerate(it) if i < len(tt))
        k = NEO_K
        if a.c2k_calib and a.c2k_calib.is_file():
            cal = np.loadtxt(a.c2k_calib, delimiter=",", skiprows=1, ndmin=2)
            eul = np.array([euler_from_extrinsic(r[1:13]) for r in cal])
            euler_at = lambda t: eul[max(int(np.searchsorted(cal[:, 0], t, side="right")) - 1, 0)]   # noqa: E731
        else:
            euler_at = lambda t: np.zeros(3)   # noqa: E731
    rows = run_frames(model, frames, k, euler_at, a.max_frames)
    ons = write_run(a.out, rows)
    print(json.dumps({"out": str(a.out), "frames": len(rows), "onsets": len(ons), "providers": model.providers, "wall_s": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
