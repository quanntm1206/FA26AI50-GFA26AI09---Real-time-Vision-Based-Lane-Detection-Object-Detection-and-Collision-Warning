"""v12: thin wrappers around the pipeline models that feed the ladder (detector D1, lane model CLRNet-R18).

Nothing is trained or modified here.
  * D1 = YOLOv8s fine-tuned on BDD100K, static 960x960 ONNX export (`d1_rfs_960.onnx`, same weights as `yolov8s_best.pt`).
    Run through ultralytics as ADAS_Pipeline_v1/src/adas/detect.py does (imgsz 960, conf 0.25), without a tracker.
  * CLRNet-R18 ONNX + decoder: `run_clrnet` of the lane repo of the team (FA26AI71-vision-adas @ f4332e7,
    `adas_baselines.app.phone_lane`), called as in ADAS_Pipeline_v1/src/adas/lane.py (`clrnet_session`, `LaneModule.step`).
    The repo is imported from its own checkout (env QUAN_REPO, default <drive>/adas/qrepo), put in front of sys.path.
  * ORT CUDA DLL path fix: same idea as ADAS_Pipeline_v1/src/adas/lane.py `_add_nvidia_dll_dirs` / `ort_providers`.
Paths: env D1_ONNX, CLRNET_ONNX, QUAN_REPO override the defaults (B1)."""

import hashlib
import os
import site
import sys
from pathlib import Path

import numpy as np

from ..config import root

# detector (BDD) class -> KITTI prior class; same table as ADAS_Pipeline_v1/config.yaml range.class_to_prior (bus / motorcycle /
# bicycle have no own KITTI prior there either). train / traffic light / traffic sign are dropped (collision classes only).
D1_TO_PRIOR = {
    "car": "Car",
    "truck": "Truck",
    "bus": "Truck",
    "pedestrian": "Pedestrian",
    "rider": "Cyclist",
    "motorcycle": "Cyclist",
    "bicycle": "Cyclist",
}
D1_IMGSZ, D1_CONF = 960, 0.25  # as ADAS_Pipeline_v1/config.yaml detector


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def d1_onnx_path() -> Path:
    return Path(
        os.environ.get(
            "D1_ONNX",
            Path(root().anchor)
            / "adas/Pipeline-material/models/object/d1_rfs_960.onnx",
        )
    )


def clrnet_onnx_path() -> Path:
    return Path(
        os.environ.get(
            "CLRNET_ONNX",
            root() / "07_KHANG_PIPELINE_HANDOFF/models/lane_onnx/clrnet-r18.onnx",
        )
    )


def quan_repo() -> Path:
    return Path(os.environ.get("QUAN_REPO", Path(root().anchor) / "adas/qrepo"))


def _add_nvidia_dll_dirs():
    if not hasattr(os, "add_dll_directory"):
        return
    for sp in site.getsitepackages():
        for d in Path(sp, "nvidia").glob("*/bin*"):
            for b in (d, *d.glob("x86_64")):
                if b.is_dir() and any(b.glob("*.dll")):
                    os.add_dll_directory(str(b))
                    os.environ["PATH"] = (
                        str(b) + os.pathsep + os.environ.get("PATH", "")
                    )


def ort_providers(want=("CUDAExecutionProvider", "CPUExecutionProvider")):
    import onnxruntime as ort

    _add_nvidia_dll_dirs()
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 - CPU still works
            pass
    avail = ort.get_available_providers()
    return [p for p in want if p in avail]


class LaneNet:
    """CLRNet-R18 ONNX; `lanes(bgr)` -> list of (N,2) float arrays [x, y] (original pixels, bottom -> top)."""

    def __init__(self, providers=None):
        import onnxruntime as ort

        q = str(quan_repo() / "src")
        if q not in sys.path:
            sys.path.insert(0, q)
        from adas_baselines.app.phone_lane import run_clrnet  # noqa: E402

        self._run = run_clrnet
        self.path = clrnet_onnx_path()
        self.sess = ort.InferenceSession(
            str(self.path), providers=providers or ort_providers()
        )

    def lanes(self, bgr) -> list:
        return [np.asarray(ln["pts"], float) for ln in self._run(self.sess, bgr)]


class D1Detector:
    """D1 through ultralytics on the ONNX file; `detect(bgr)` -> list of dict(box, det_cls, cls, conf), prior-class mapped."""

    def __init__(self, device=0):
        from ultralytics import YOLO

        ort_providers()  # preloads the pip CUDA DLLs so that ultralytics' own ORT session gets the CUDA EP
        self.path = d1_onnx_path()
        self.model = YOLO(str(self.path), task="detect")
        self.device = device

    def detect(self, bgr) -> list:
        r = self.model.predict(
            bgr, imgsz=D1_IMGSZ, conf=D1_CONF, device=self.device, verbose=False
        )[0]
        out = []
        if r.boxes is None:
            return out
        for b, c, k in zip(
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy(),
        ):
            name = self.model.names[int(k)]
            if name in D1_TO_PRIOR:
                out.append(
                    dict(
                        box=[float(v) for v in b],
                        det_cls=name,
                        cls=D1_TO_PRIOR[name],
                        conf=float(c),
                    )
                )
        return out
