"""Blur faces and licence plates on D4 training frames.

Usage:
  python a73_anonymize.py --a-root A --frames-list frames.txt --models-dir M --out-dir OUT
      [--device cuda] [--jpeg-quality 95] [--protect protect.json] [--protect protect.json]

Detection is the union of EgoBlur Gen1 (face and plate, score >= 0.3, NMS IoU 0.3)
and Gen2 (face >= 0.674, plate >= 0.745, NMS IoU 0.5, resize 1200/1200). Each box is
scaled by 1.15 about its centre, clipped to the frame, and blurred.

Gen2 ``camera-rgb`` constants are 0.67416 / 0.74475. This script uses the decision
values 0.674 and 0.745. EgoBlur filters with a strict ``>``; boxes are kept when
``score >= threshold`` after the same NMS. Gen2 is given ``score_threshold=0.0``
so that cutoff is applied here.

Blur kernel: ``max(3, odd(min(h, w) // 2))`` Gaussian on the whole frame, once.
``// 2`` matches EgoBlur ``visualize``'s ``cv2.blur`` ksize of ``(H//2, W//2)``,
which is large enough that a face filling its box is not recognisable. Pixels are
replaced only inside the union of filled ellipses inscribed in the scaled boxes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

MODEL_NAMES = (
    "ego_blur_face_gen1.jit",
    "ego_blur_lp_gen1.jit",
    "ego_blur_face_gen2.jit",
    "ego_blur_lp_gen2.jit",
)
GEN1_SCORE = 0.3
GEN1_NMS = 0.3
GEN2_FACE_SCORE = 0.674
GEN2_LP_SCORE = 0.745
GEN2_NMS = 0.5
BLUR_SCALE = 1.15


def scale_box(box, max_width: int, max_height: int, scale: float) -> list[float]:
    """Scale ``(x1, y1, x2, y2)`` about its centre and clip to the frame.

    Same geometry as EgoBlur ``scale_box``. ``max_width`` / ``max_height`` are
    the image width and height (the exclusive edge).
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    w = x2 - x1
    h = y2 - y1
    xc = x1 + w / 2
    yc = y1 + h / 2
    w = scale * w
    h = scale * h
    x1 = max(xc - w / 2, 0.0)
    y1 = max(yc - h / 2, 0.0)
    x2 = min(xc + w / 2, float(max_width))
    y2 = min(yc + h / 2, float(max_height))
    return [float(x1), float(y1), float(x2), float(y2)]


def centre_inside(box, protect: list[float]) -> bool:
    """True when the detection centre lies inside ``protect`` (edges included).

    ``box`` and ``protect`` are ``[x1, y1, x2, y2]``. The caller decides which
    regions to protect; this function does not look at class labels.
    """
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    x1, y1, x2, y2 = (float(v) for v in protect[:4])
    return x1 <= cx <= x2 and y1 <= cy <= y2


def split_protected(boxes, regions: list) -> tuple[list, list]:
    """Return ``(to_blur, protected)``. A centre inside any region is protected."""
    to_blur: list = []
    protected: list = []
    for box in boxes:
        if any(centre_inside(box, region) for region in regions):
            protected.append(list(box))
        else:
            to_blur.append(box)
    return to_blur, protected


def _load_protect(path: Path | None) -> dict[str, list]:
    if path is None:
        return {}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise SystemExit("protect file must be an object: %s" % path)
    return {str(frame_file): list(regions or []) for frame_file, regions in doc.items()}


def blur_kernel_size(height: int, width: int) -> int:
    """Odd Gaussian kernel ``max(3, odd(min(h, w) // 2))``.

    Divisor 2 is the EgoBlur crop-blur ksize (half the frame). On a short side
    of 1080 px the kernel is 541 (sigma about 81), so a face the size of its
    box is smeared. Smaller frames still get an odd kernel of at least 3.
    """
    short = min(int(height), int(width))
    kernel = short // 2
    if kernel % 2 == 0:
        kernel += 1
    return max(kernel, 3)


def blur_boxes(bgr: np.ndarray, boxes, scale: float = BLUR_SCALE) -> np.ndarray:
    """Return a copy with one Gaussian blur copied through the union ellipse mask.

    ``visualize`` blurs each crop in place. Here the frame is blurred once and
    only ellipse pixels are replaced, so pixels outside every scaled box stay
    identical to ``bgr``.
    """
    image = np.ascontiguousarray(bgr)
    out = image.copy()
    if len(boxes) == 0:
        return out
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    drew = False
    for box in boxes:
        x1, y1, x2, y2 = (int(v) for v in scale_box(box, width, height, scale))
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 0 or box_h <= 0:
            continue
        # Draw inside the half-open box so the ellipse cannot paint past x2/y2.
        roi = np.zeros((box_h, box_w), dtype=np.uint8)
        cv2.ellipse(
            roi,
            ((box_w // 2, box_h // 2), (box_w, box_h), 0),
            255,
            -1,
        )
        mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], roi)
        drew = True
    if not drew:
        return out
    kernel = blur_kernel_size(height, width)
    blurred = cv2.GaussianBlur(image, (kernel, kernel), 0)
    selected = mask > 0
    out[selected] = blurred[selected]
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``sha256sum`` lines (``digest  name`` or ``digest *name``)."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        name = name.strip()
        if name.startswith("*"):
            name = name[1:]
        found[Path(name).name] = digest.lower()
    return found


def verify_models(models_dir: Path) -> dict[str, str] | None:
    """Return ``{filename: sha256}`` or None when a model file does not match."""
    sums_path = models_dir / "SHA256SUMS"
    if not sums_path.is_file():
        print("missing %s" % sums_path, file=sys.stderr)
        return None
    expected = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
    actual: dict[str, str] = {}
    for name in MODEL_NAMES:
        path = models_dir / name
        if not path.is_file():
            print("missing %s" % path, file=sys.stderr)
            return None
        digest = sha256_file(path)
        if expected.get(name) != digest:
            print("SHA256SUMS mismatch: %s" % name, file=sys.stderr)
            return None
        actual[name] = digest
    return actual


def read_bgr(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode %s" % path)
    return image


def write_jpeg(path: Path, bgr: np.ndarray, quality: int) -> str:
    ok, encoded = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise ValueError("cannot encode %s" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))
    return hashlib.sha256(encoded.tobytes()).hexdigest()


def _keep(boxes, scores, kind: str, gen: int, threshold: float) -> list[tuple]:
    if boxes is None:
        return []
    box_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    kept = []
    for box, score in zip(box_arr, score_arr):
        if float(score) < threshold:
            continue
        kept.append(
            (
                float(box[0]),
                float(box[1]),
                float(box[2]),
                float(box[3]),
                float(score),
                kind,
                int(gen),
            )
        )
    return kept


class EgoBlurDetectors:
    """Gen1 jit modules plus Gen2 ``EgoblurDetector`` (face and plate)."""

    def __init__(self, models_dir: Path, device: str) -> None:
        import torch
        import torchvision
        from gen2.script.constants import RESIZE_MAX_GEN2, RESIZE_MIN_GEN2
        from gen2.script.detectron2.export.torchscript_patch import patch_instances
        from gen2.script.predictor import (
            PATCH_INSTANCES_FIELDS,
            ClassID,
            EgoblurDetector,
        )

        self._torch = torch
        self._nms = torchvision.ops.nms
        self._patch_instances = patch_instances
        self._patch_fields = PATCH_INSTANCES_FIELDS
        self._device_str = device
        self.device = torch.device(device)
        root = Path(models_dir)
        self._g1_face = self._load_jit(root / MODEL_NAMES[0])
        self._g1_lp = self._load_jit(root / MODEL_NAMES[1])
        resize = {"min_size_test": RESIZE_MIN_GEN2, "max_size_test": RESIZE_MAX_GEN2}
        # Threshold 0 keeps post-NMS scores; ``detect`` applies the decision cutoffs.
        self._g2_face = EgoblurDetector(
            model_path=str(root / MODEL_NAMES[2]),
            device=device,
            detection_class=ClassID.FACE,
            score_threshold=0.0,
            nms_iou_threshold=GEN2_NMS,
            resize_aug=resize,
        )
        self._g2_lp = EgoblurDetector(
            model_path=str(root / MODEL_NAMES[3]),
            device=device,
            detection_class=ClassID.LICENSE_PLATE,
            score_threshold=0.0,
            nms_iou_threshold=GEN2_NMS,
            resize_aug=resize,
        )

    def _load_jit(self, path: Path):
        model = self._torch.jit.load(str(path), map_location="cpu")
        model.to(self.device)
        model.eval()
        return model

    def _tensor(self, bgr: np.ndarray):
        array = np.ascontiguousarray(bgr)
        return self._torch.from_numpy(np.transpose(array, (2, 0, 1)))

    def _gen1(self, model, bgr: np.ndarray, kind: str, gen: int, threshold: float):
        tensor = self._tensor(bgr).to(self.device)
        with self._torch.no_grad():
            boxes, _labels, scores, _dims = model(tensor)
        if boxes.numel() == 0:
            return []
        keep = self._nms(boxes, scores, GEN1_NMS)
        boxes = boxes[keep].detach().cpu().numpy()
        scores = scores[keep].detach().cpu().numpy()
        return _keep(boxes, scores, kind, gen, threshold)

    def _gen2(self, detector, tensor, kind: str, gen: int, threshold: float):
        batched = tensor.unsqueeze(0)
        img_batch, orig_hw, model_hw = detector.pre_process(batched)
        preds = detector.inference(img_batch)
        frames = detector.get_detections(
            output_tensor=preds,
            timestamp_s=0.0,
            stream_id="",
            rotation_angle=0.0,
            model_input_hw_list=model_hw,
            target_img_hw_list=orig_hw,
        )
        found = []
        for frame in frames:
            if frame is None:
                continue
            if kind == "face":
                found.extend(_keep(frame.face_bboxes, frame.face_scores, kind, gen, threshold))
            else:
                found.extend(_keep(frame.lp_bboxes, frame.lp_scores, kind, gen, threshold))
        return found

    def detect(self, bgr: np.ndarray) -> list[tuple]:
        found = []
        found.extend(self._gen1(self._g1_face, bgr, "face", 1, GEN1_SCORE))
        found.extend(self._gen1(self._g1_lp, bgr, "lp", 1, GEN1_SCORE))
        with self._patch_instances(fields=self._patch_fields):
            tensor = self._tensor(bgr).to(self.device)
            found.extend(self._gen2(self._g2_face, tensor, "face", 2, GEN2_FACE_SCORE))
            found.extend(self._gen2(self._g2_lp, tensor.clone(), "lp", 2, GEN2_LP_SCORE))
        return found


def load_detectors(models_dir, device: str) -> EgoBlurDetectors:
    return EgoBlurDetectors(Path(models_dir), device)


def _read_frames(path: Path) -> list[str]:
    frames = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rel = line.strip()
        if rel:
            frames.append(rel)
    return frames


def _read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _summary(rows: list[dict], models_sha: dict[str, str], args: dict, elapsed: float,
             include_protected: bool = False) -> dict:
    per_gen = {"1": {"face": 0, "lp": 0}, "2": {"face": 0, "lp": 0}}
    for row in rows:
        for box in row["boxes"]:
            gen = str(box[6])
            kind = "lp" if box[5] == "lp" else "face"
            bucket = per_gen.setdefault(gen, {"face": 0, "lp": 0})
            bucket[kind] += 1
    summary = {
        "frames": len(rows),
        "faces": sum(int(row["n_face"]) for row in rows),
        "plates": sum(int(row["n_lp"]) for row in rows),
        "per_gen": per_gen,
        "models_sha256": models_sha,
        "args": args,
        "elapsed": elapsed,
    }
    if include_protected:
        summary["protected"] = sum(len(row.get("protected") or []) for row in rows)
    return summary


def anonymize(a_root: Path, frames_list: Path, models_dir: Path, out_dir: Path,
              device: str, jpeg_quality: int, protect: Path | None = None) -> int:
    if out_dir.exists() and not (out_dir / "manifest.jsonl").is_file():
        print("OUT exists without manifest: %s" % out_dir, file=sys.stderr)
        return 2
    models_sha = verify_models(models_dir)
    if models_sha is None:
        return 2

    started = time.perf_counter()
    detectors = load_detectors(models_dir, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    rows = _read_manifest(manifest_path)
    done = {row["frame_file"] for row in rows}
    protect_map = _load_protect(protect)
    args = {
        "a_root": str(a_root),
        "frames_list": str(frames_list),
        "models_dir": str(models_dir),
        "out_dir": str(out_dir),
        "device": device,
        "jpeg_quality": int(jpeg_quality),
    }
    if protect is not None:
        args["protect"] = str(protect)
    with manifest_path.open("a", encoding="utf-8", newline="\n") as handle:
        for rel in _read_frames(frames_list):
            out_image = out_dir / "images" / rel
            if rel in done and out_image.is_file():
                continue
            bgr = read_bgr(a_root / rel)
            boxes = detectors.detect(bgr)
            to_blur, protected_boxes = split_protected(boxes, protect_map.get(rel) or [])
            blurred = blur_boxes(bgr, to_blur, scale=BLUR_SCALE)
            out_sha = write_jpeg(out_image, blurred, jpeg_quality)
            record = {
                "frame_file": rel,
                "n_face": sum(1 for box in to_blur if box[5] == "face"),
                "n_lp": sum(1 for box in to_blur if box[5] == "lp"),
                "boxes": [list(box) for box in to_blur],
                "out_sha256": out_sha,
            }
            if protect is not None:
                record["protected"] = protected_boxes
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            rows.append(record)
            done.add(rel)
    summary = _summary(rows, models_sha, args, time.perf_counter() - started, protect is not None)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blur faces and licence plates on D4 frames")
    parser.add_argument("--a-root", type=Path, required=True)
    parser.add_argument("--frames-list", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--protect", type=Path, default=None)
    args = parser.parse_args(argv)
    return anonymize(
        a_root=args.a_root,
        frames_list=args.frames_list,
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        device=args.device,
        jpeg_quality=args.jpeg_quality,
        protect=args.protect,
    )


if __name__ == "__main__":
    raise SystemExit(main())
