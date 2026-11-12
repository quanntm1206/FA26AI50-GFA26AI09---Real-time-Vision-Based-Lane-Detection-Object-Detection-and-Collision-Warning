# vendored from ADAS_Pipeline_v1@c0e7743:src/adas/lane.py
"""Lane branch: CLRNet-R18 (ONNX) -> ego boundaries -> C16 marking (ONNX) -> LANE_CHANGE / VIOLATION_SOLID.

Thin wrapper around Quân's code at FA26AI71-vision-adas @ f4332e7 (`adas_baselines.app.*`), called exactly
like `scripts/validation/lane_events_a73.py run`, so lane outputs stay comparable with the Lane report.
"""

import json
from pathlib import Path

import numpy as np

from .config import file_sha256


def _add_nvidia_dll_dirs():
    """Windows: the pip `nvidia-*-cu13` wheels put DLLs in nvidia/<pkg>/bin/x86_64, which ort.preload_dlls() does not
    scan -> CUDA EP fails to load (cublasLt64_13.dll missing) and ORT silently falls back to CPU (lane 8 -> ~120 ms)."""
    import os
    import site

    if not hasattr(os, "add_dll_directory") or os.environ.get("ADAS_NO_NVIDIA_DLL_FIX") == "1":  # =1: repro of the pre-fix env
        return
    for sp in site.getsitepackages():
        for d in Path(sp, "nvidia").glob("*/bin*"):
            for b in (d, *d.glob("x86_64")):
                if b.is_dir() and any(b.glob("*.dll")):
                    os.add_dll_directory(str(b))
                    os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")


def ort_providers(wanted):
    """ORT >= 1.21 GPU wheels need the pip CUDA/cuDNN DLLs preloaded, else CUDA EP falls back to CPU."""
    import onnxruntime as ort

    _add_nvidia_dll_dirs()
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 - CPU still works
            pass
    avail = ort.get_available_providers()
    return [p for p in wanted if p in avail]


class SplitClrnet:
    """E4 phone-GPU split of CLRNet: backbone+neck as TFLite (NHWC in/out, run by LiteRT), head as ONNX (ORT CPU).
    Same `run(None, {"images": x})` call as an ORT session; head inputs are matched to TFLite outputs by shape."""

    def __init__(self, bn_tflite: str, head_onnx: str):
        import onnxruntime as ort
        from ai_edge_litert.interpreter import Interpreter

        self.it = Interpreter(model_path=bn_tflite)
        self.it.allocate_tensors()
        self.head = ort.InferenceSession(head_onnx, providers=["CPUExecutionProvider"])
        self.inp = self.it.get_input_details()[0]["index"]
        outs = self.it.get_output_details()
        self.map = {}
        for hi in (
            self.head.get_inputs()
        ):  # head NCHW (1, C, h, w) <- TFLite NHWC (1, h, w, C)
            _, c, h, w = hi.shape  # batch may be symbolic
            self.map[hi.name] = next(
                o["index"] for o in outs if list(o["shape"])[1:] == [h, w, c]
            )

    def run(self, _names, feed):
        self.it.set_tensor(
            self.inp, np.ascontiguousarray(feed["images"].transpose(0, 2, 3, 1))
        )
        self.it.invoke()
        fs = {
            k: self.it.get_tensor(i).transpose(0, 3, 1, 2) for k, i in self.map.items()
        }
        return self.head.run(None, fs)


def clrnet_session(path: str, providers):
    """`bn.tflite+head.onnx` -> SplitClrnet; int8 QDQ on the CPU EP (real int8 kernels, as on the phone); else ORT."""
    import onnxruntime as ort

    if "+" in path:
        return SplitClrnet(*path.split("+"))
    prov = ["CPUExecutionProvider"] if "int8" in Path(path).name else providers
    return ort.InferenceSession(path, providers=prov)


def model_sha256(path: str) -> str:
    return "+".join(file_sha256(p) for p in path.split("+"))


def kitti_profile(cfg: dict, calib_p2: np.ndarray, width: int, height: int) -> dict:
    """camera-profile-v1 mapping for a KITTI Tracking sequence (intrinsics from P2)."""
    k = cfg["kitti_camera"]
    return {
        "camera_id": "kitti_cam2",
        "image_width": width,
        "image_height": height,
        "fx": float(calib_p2[0, 0]),
        "fy": float(calib_p2[1, 1]),
        "cx": float(calib_p2[0, 2]),
        "cy": float(calib_p2[1, 2]),
        "distortion_coefficients": [0.0] * 5,
        "camera_height_m": k["camera_height_m"],
        "camera_pitch_deg": k["camera_pitch_deg"],
        "camera_yaw_deg": 0.0,
        "camera_roll_deg": 0.0,
        "camera_offset_from_vehicle_center_m": 0.0,
        "calibration_method": "kitti_calib_P2",
        "calibration_error": 0.0,
    }


def load_profile(path_or_mapping, frame_w: int):
    """CameraProfile from a camera-profile-v1 JSON (A73) or mapping (KITTI), scaled to frame width."""
    import dataclasses

    from adas_baselines.app.lane_events import (
        _profile_from_mapping,
        load_camera_profile,
    )

    if isinstance(path_or_mapping, dict):
        prof = _profile_from_mapping(path_or_mapping)
    else:
        prof = load_camera_profile(
            path_or_mapping
        )  # applies <stem>.calibration.json overrides
    s = frame_w / float(prof.image_width)
    return dataclasses.replace(
        prof,
        image_width=frame_w,
        image_height=int(round(prof.image_height * s)),
        fx=prof.fx * s,
        fy=prof.fy * s,
        cx=prof.cx * s,
        cy=prof.cy * s,
    )


class LaneModule:
    def __init__(self, cfg: dict, profile):
        import onnxruntime as ort

        from adas_baselines.app.lane_events import LaneEventEngine
        from adas_baselines.app.marking_ref import MarkingRef

        m = cfg["models"]
        sha = model_sha256(m["clrnet_onnx"])
        if not sha.startswith(m["clrnet_sha256_prefix"]) and not m.get(
            "clrnet_override"
        ):
            raise ValueError(f"CLRNet sha {sha[:8]} != {m['clrnet_sha256_prefix']}")
        prov = ort_providers(cfg["lane"]["providers"])
        self.clrnet = clrnet_session(m["clrnet_onnx"], prov)
        self.marking = ort.InferenceSession(m["marking_onnx"], providers=prov)
        self.providers = (
            ["LiteRT", "CPUExecutionProvider"]
            if isinstance(self.clrnet, SplitClrnet)
            else self.clrnet.get_providers()
        )
        self.sha256 = {"clrnet": sha, "marking": file_sha256(m["marking_onnx"])}
        self.engine = LaneEventEngine(profile)
        self.marking_ref = MarkingRef()
        self.every = int(cfg["lane"]["marking_every"])
        self.n = 0
        self.last_mark = None

    def step(self, bgr, t_ns: int) -> dict:
        from adas_baselines.app.marking_ref import ego_geometry_indices
        from adas_baselines.app.phone_lane import run_clrnet

        H, W = bgr.shape[:2]
        lanes = run_clrnet(self.clrnet, bgr)
        self.n += 1
        if (
            self.n % self.every == 1 and lanes
        ):  # C16 every 3rd frame; voter state carries over
            self.last_mark = self.marking_ref.process(
                bgr, lanes, onnx_session=self.marking
            )
        geo = ego_geometry_indices(lanes, W, H) if lanes else None
        ego = (geo[0], geo[1]) if geo is not None else (-1, -1)
        res = self.last_mark.results if self.last_mark else {}
        mk = {s: (res[s].voted if s in res else None) for s in ("left", "right")}
        fe = self.engine.update(t_ns, lanes, ego[0], ego[1], mk["left"], mk["right"])
        return {
            "lanes": lanes,
            "ego_idx": ego,
            "marking": {
                s: (None if v is None else getattr(v, "type", None))
                for s, v in mk.items()
            },
            "state": fe.to_dict(),
            "events": [e.to_dict() for e in fe.events],
        }


def lanes_to_json(lanes) -> list:
    return [np.round(np.asarray(ln["pts"], float), 1).tolist() for ln in lanes]


def read_profile_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
