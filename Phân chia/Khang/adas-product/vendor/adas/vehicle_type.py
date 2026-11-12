# vendored from ADAS_Pipeline_v1@c0e7743:src/adas/vehicle_type.py
"""Body-type classifier (Distance_TTC_v2 v8, VTID2 MobileNetV4/EfficientNet-Lite, ONNX) -> per-type height for the range.

Per track: classify the box crop when the track is new and then every `every_k` frames, sum the calibrated
probabilities (confidence-weighted vote), and give the track the arg-max type and its mean probability.
The type's nearest-face height (vt_heights_near.json of Distance_TTC_v2/scripts/73_distance_vtype.py) replaces the
class prior unless the vote is a reject class, below tau, or the box is smaller than min_box_px.
Off by default (range.vehicle_type.enabled): on KITTI it did not pass the v8 gates (see the Distance_TTC_v2 report)."""

import json
from pathlib import Path

import cv2
import numpy as np


class VehicleType:
    def __init__(self, vcfg: dict):
        import onnxruntime as ort

        self.meta = json.loads(Path(vcfg["meta_json"]).read_text(encoding="utf-8"))
        self.hts = json.loads(Path(vcfg["heights_json"]).read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(vcfg.get("threads", 1))
        self.sess = ort.InferenceSession(
            str(vcfg["onnx"]), so, providers=["CPUExecutionProvider"]
        )
        self.inp = self.sess.get_inputs()[0].name
        self.classes = self.meta["classes"]
        self.size = self.meta["input"]["shape"][-1]
        self.mean = np.array(self.meta["input"]["mean"], np.float32)
        self.std = np.array(self.meta["input"]["std"], np.float32)
        self.T = float(self.meta["temperature"])
        self.apply = set(vcfg["apply_to"])  # detector classes
        self.every_k = int(vcfg.get("every_k", 5))
        self.tracks = {}  # track_id -> dict(sum=probs, n, last)

    def _crop(self, bgr, box):
        H, W = bgr.shape[:2]
        x1, y1, x2, y2 = box
        pad = self.meta["crop_pad"]
        pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
        a, b = int(max(0, x1 - pw)), int(max(0, y1 - ph))
        c, d = int(min(W, x2 + pw + 1)), int(min(H, y2 + ph + 1))
        if c - a < 2 or d - b < 2:
            return None
        rgb = bgr[b:d, a:c, ::-1]
        interp = cv2.INTER_AREA if min(rgb.shape[:2]) > self.size else cv2.INTER_LINEAR
        x = (
            cv2.resize(rgb, (self.size, self.size), interpolation=interp).astype(
                np.float32
            )
            / 255.0
        )
        return ((x - self.mean) / self.std).transpose(2, 0, 1)

    def probs(self, crops: list) -> np.ndarray:
        z = (
            self.sess.run(None, {self.inp: np.stack(crops).astype(np.float32)})[0]
            / self.T
        )
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def update(self, frame: int, objects: list, bgr) -> None:
        """Adds vtype, vtype_conf and H_type_m (None = use the class prior) to the eligible objects, in place."""
        todo, who = [], []
        for o in objects:
            if o["cls"] not in self.apply:
                continue
            t = self.tracks.get(o["track_id"])
            if t is None or frame - t["last"] >= self.every_k:
                c = self._crop(bgr, o["box"])
                if c is not None:
                    todo.append(c)
                    who.append(o["track_id"])
        if todo:
            for tid, p in zip(who, self.probs(todo)):
                t = self.tracks.setdefault(
                    tid, dict(sum=np.zeros(len(self.classes)), n=0, last=frame)
                )
                t["sum"] += p
                t["n"] += 1
                t["last"] = frame
        hts = self.hts
        for o in objects:
            t = self.tracks.get(o["track_id"]) if o["cls"] in self.apply else None
            o["vtype"], o["vtype_conf"], o["H_type_m"] = None, None, None
            if t is None or t["n"] == 0:
                continue
            p = t["sum"] / t["n"]
            k = int(p.argmax())
            typ, conf = self.classes[k], float(p[k])
            o["vtype"], o["vtype_conf"] = typ, conf
            h_px = o["box"][3] - o["box"][1]
            Ht = hts["H_type_near"].get(typ)
            if (
                typ in hts["reject_classes"]
                or Ht is None
                or conf < hts["tau"]
                or h_px < hts["min_box_px"]
            ):
                continue
            o["H_type_m"] = float(Ht)
            if hts.get("mix"):
                o["H_type_m"] = (
                    None  # mixed with the class prior by RangeTTC (needs the class prior)
                )
                o["vtype_mix"] = (float(Ht), conf)
        alive = {o["track_id"] for o in objects}
        for tid in [
            t
            for t in self.tracks
            if t not in alive and frame - self.tracks[t]["last"] > 10 * self.every_k
        ]:
            del self.tracks[tid]
