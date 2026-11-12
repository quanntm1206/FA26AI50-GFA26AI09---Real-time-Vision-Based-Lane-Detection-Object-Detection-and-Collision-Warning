# vendored from ADAS_Pipeline_v1@009d7c4:src/adas/detect.py
"""Object branch: D1 detector (YOLOv8s fine-tuned at 960, Object report) + ByteTrack, 7 collision classes."""

from pathlib import Path

from .config import file_sha256



def _containment(inner, outer) -> float:
    """Fraction of `inner` box area inside `outer`."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return ix * iy / max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def vn_remap(objs: list) -> list:
    """Fixed VN class rule of the Object report (same as team `runtime/vn_class_remap.py`, fa26_d4):
    1. pedestrian with >= 50 % of its box inside a motorcycle/bicycle box -> rider;
    2. bicycle with box height >= 40 px -> motorcycle. Step 1 reads the original labels."""
    two_wheel = [o["box"] for o in objs if o["cls"] in ("motorcycle", "bicycle")]
    for o in objs:
        if o["cls"] == "pedestrian" and any(_containment(o["box"], b) >= 0.5 for b in two_wheel):
            o["cls"] = "rider"
        elif o["cls"] == "bicycle" and o["box"][3] - o["box"][1] >= 40.0:
            o["cls"] = "motorcycle"
    return objs


class Detector:
    def __init__(self, cfg: dict, device=None):
        import torch
        from ultralytics import YOLO

        d = cfg["detector"]
        onnx = d.get("backend", "pt") == "onnx"  # onnx = the static 960x960 export the phone app runs (parity)
        path = Path(cfg["models"]["detector_onnx" if onnx else "detector_pt"])
        self.sha256 = file_sha256(path)
        want = cfg["models"]["detector_onnx_sha256_prefix" if onnx else "detector_sha256_prefix"]
        if not self.sha256.startswith(want) and not (onnx and cfg["models"].get("detector_onnx_override")):
            raise ValueError(
                f"detector sha {self.sha256[:8]} != expected {want} ({path})"
            )
        self.model = YOLO(str(path), task="detect")
        self.device = (
            device
            if device is not None
            else (0 if torch.cuda.is_available() else "cpu")
        )
        self.half = bool(d["half"]) and self.device != "cpu" and not onnx
        self.imgsz, self.conf, self.tracker = d["imgsz"], d["conf"], d["tracker"]
        self.keep = set(d["keep_classes"])
        self.vn_remap = bool(d.get("vn_remap"))

    def step(self, bgr) -> list:
        """One frame -> list of {track_id, cls, conf, box}. Untracked boxes (no id yet) are dropped."""
        r = self.model.track(
            bgr,
            persist=True,
            tracker=self.tracker,
            imgsz=self.imgsz,
            conf=self.conf,
            half=self.half,
            device=self.device,
            verbose=False,
        )[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        out = []
        for box, tid, c, k in zip(
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.id.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy(),
        ):
            name = self.model.names[int(k)]
            if name not in self.keep:
                continue
            out.append(
                {
                    "track_id": int(tid),
                    "cls": name,
                    "conf": float(c),
                    "box": [float(v) for v in box],
                }
            )
        return vn_remap(out) if self.vn_remap else out
