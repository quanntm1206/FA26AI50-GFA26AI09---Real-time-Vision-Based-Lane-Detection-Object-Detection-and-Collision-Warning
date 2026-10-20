"""Task D4: face + licence-plate anonymizer. Synthetic images only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "dataset" / "a73")]

import a73_anonymize as AZ  # noqa: E402

MODEL_NAMES = (
    "ego_blur_face_gen1.jit",
    "ego_blur_lp_gen1.jit",
    "ego_blur_face_gen2.jit",
    "ego_blur_lp_gen2.jit",
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_models(directory: Path, *, corrupt: str | None = None) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    lines: list[str] = []
    for name in MODEL_NAMES:
        blob = ("model:" + name).encode("ascii")
        (directory / name).write_bytes(blob)
        digest = _sha_bytes(blob)
        if corrupt == name:
            digest = "0" * 64
        digests[name] = _sha_bytes(blob)
        lines.append("%s  %s" % (digest, name))
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return digests


def _jpg(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", bgr)
    assert ok
    buf.tofile(str(path))


def _spike(image: np.ndarray, y: int, x: int) -> None:
    image[y, x] = (0, 0, 0)
    image[max(0, y - 1), x] = (255, 255, 255)
    image[y, min(image.shape[1] - 1, x + 1)] = (255, 255, 255)


def test_blur_boxes_keeps_outside_pixels_and_changes_centre():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(80, 90, 3), dtype=np.uint8)
    box = [30, 20, 50, 48]
    _spike(image, 34, 40)
    original = image.copy()

    empty = AZ.blur_boxes(image, [], scale=1.15)
    assert empty.shape == image.shape
    assert np.array_equal(empty, original)
    assert np.array_equal(image, original)

    out = AZ.blur_boxes(image, [box], scale=1.0)
    assert np.array_equal(out[:20, :], original[:20, :])
    assert np.array_equal(out[:, :30], original[:, :30])
    assert np.array_equal(out[48:, :], original[48:, :])
    assert np.array_equal(out[:, 50:], original[:, 50:])
    assert not np.array_equal(out[34, 40], original[34, 40])


def test_blur_boxes_scale_clips_at_image_borders():
    # centre (5, 5), size 40 → unclipped [-15, -15, 25, 25]
    assert AZ.scale_box([0, 0, 10, 10], 100, 80, 4.0) == [0.0, 0.0, 25.0, 25.0]
    # centre (95, 75), size 40 → unclipped [75, 55, 115, 95] clipped to the frame
    assert AZ.scale_box([90, 70, 100, 80], 100, 80, 4.0) == [75.0, 55.0, 100.0, 80.0]

    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(60, 70, 3), dtype=np.uint8)
    height, width = image.shape[:2]

    def _centre(box: list[float]) -> tuple[int, int]:
        x1, y1, x2, y2 = (int(v) for v in AZ.scale_box(box, width, height, 8.0))
        return (y1 + y2) // 2, (x1 + x2) // 2

    top_left = [0, 0, 6, 6]
    bottom_right = [64, 54, 70, 60]
    _spike(image, *_centre(top_left))
    _spike(image, *_centre(bottom_right))
    original = image.copy()
    out = AZ.blur_boxes(image, [top_left, bottom_right], scale=8.0)
    cy0, cx0 = _centre(top_left)
    cy1, cx1 = _centre(bottom_right)
    # Negative-index slices would smear the opposite side of a border box.
    assert np.array_equal(out[30:40, 30:40], original[30:40, 30:40])
    assert not np.array_equal(out[cy0, cx0], original[cy0, cx0])
    assert not np.array_equal(out[cy1, cx1], original[cy1, cx1])


def test_union_manifest_summary_relative_path_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    detections = [
        (40.0, 40.0, 60.0, 60.0, 0.91, "face", 1),
        (8.0, 10.0, 28.0, 26.0, 0.4, "face", 2),
        (10.0, 70.0, 36.0, 90.0, 0.81, "lp", 2),
    ]
    calls = {"n": 0, "boxes": None, "scale": None}

    class _Fake:
        def detect(self, bgr: np.ndarray):
            calls["n"] += 1
            return list(detections)

    def _load(models_dir, device):
        assert Path(models_dir).is_dir()
        assert device == "cuda"
        return _Fake()

    _real = AZ.blur_boxes

    def _spy_blur(bgr, boxes, scale=1.15):
        calls["boxes"] = list(boxes)
        calls["scale"] = scale
        return _real(bgr, boxes, scale)

    monkeypatch.setattr(AZ, "load_detectors", _load)
    monkeypatch.setattr(AZ, "blur_boxes", _spy_blur)

    root = tmp_path / "a_root"
    frame = "cam/a.jpg"
    rng = np.random.default_rng(2)
    _jpg(root / frame, rng.integers(0, 256, size=(100, 120, 3), dtype=np.uint8))
    frames = tmp_path / "frames.txt"
    frames.write_text(frame + "\n", encoding="utf-8", newline="\n")
    models = _write_models(tmp_path / "models")
    out = tmp_path / "out"

    argv = [
        "--a-root", str(root),
        "--frames-list", str(frames),
        "--models-dir", str(tmp_path / "models"),
        "--out-dir", str(out),
        "--device", "cuda",
        "--jpeg-quality", "95",
    ]
    assert AZ.main(argv) == 0
    assert calls["n"] == 1
    assert calls["scale"] == 1.15
    assert calls["boxes"] == detections

    written = out / "images" / "cam" / "a.jpg"
    assert written.is_file()
    manifest_path = out / "manifest.jsonl"
    lines = [json.loads(s) for s in manifest_path.read_text(encoding="utf-8").splitlines() if s]
    assert len(lines) == 1
    row = lines[0]
    assert row["frame_file"] == frame
    assert row["n_face"] == 2
    assert row["n_lp"] == 1
    assert row["boxes"] == [list(b) for b in detections]
    assert row["out_sha256"] == _sha_bytes(written.read_bytes())

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["frames"] == 1
    assert summary["faces"] == 2
    assert summary["plates"] == 1
    assert summary["per_gen"]["1"]["face"] == 1
    assert summary["per_gen"]["1"]["lp"] == 0
    assert summary["per_gen"]["2"]["face"] == 1
    assert summary["per_gen"]["2"]["lp"] == 1
    assert summary["models_sha256"] == models
    assert summary["args"]["device"] == "cuda"
    assert summary["args"]["jpeg_quality"] == 95
    assert isinstance(summary["elapsed"], float) and summary["elapsed"] >= 0

    image_bytes = written.read_bytes()
    assert AZ.main(argv) == 0
    assert calls["n"] == 1
    assert written.read_bytes() == image_bytes
    again = [json.loads(s) for s in manifest_path.read_text(encoding="utf-8").splitlines() if s]
    assert again == lines


def test_protect_keeps_centre_inside_and_still_blurs_outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    inside = (10.0, 10.0, 30.0, 30.0, 0.9, "face", 2)
    outside = (70.0, 60.0, 90.0, 80.0, 0.8, "face", 1)
    frame = "cam/a.jpg"

    class _Fake:
        def detect(self, bgr: np.ndarray):
            return [inside, outside]

    monkeypatch.setattr(AZ, "load_detectors", lambda models_dir, device: _Fake())
    held: dict[str, np.ndarray] = {}
    real_write = AZ.write_jpeg

    def _capture(path, bgr, quality):
        held[str(path)] = np.ascontiguousarray(bgr).copy()
        return real_write(path, bgr, quality)

    monkeypatch.setattr(AZ, "write_jpeg", _capture)
    rng = np.random.default_rng(3)
    original = rng.integers(0, 256, size=(100, 120, 3), dtype=np.uint8)
    _spike(original, 20, 20)
    _spike(original, 70, 80)

    def _read(path):
        return original.copy()

    monkeypatch.setattr(AZ, "read_bgr", _read)
    frames = tmp_path / "frames.txt"
    frames.write_text(frame + "\n", encoding="utf-8", newline="\n")
    _write_models(tmp_path / "models")
    root = tmp_path / "a_root"
    root.mkdir()
    base = [
        "--a-root", str(root),
        "--frames-list", str(frames),
        "--models-dir", str(tmp_path / "models"),
        "--device", "cpu",
    ]
    plain = tmp_path / "plain"
    assert AZ.main(base + ["--out-dir", str(plain)]) == 0
    plain_row = json.loads((plain / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    plain_summary = json.loads((plain / "summary.json").read_text(encoding="utf-8"))
    assert "protected" not in plain_row
    assert "protected" not in plain_summary
    assert plain_row["n_face"] == 2 and plain_row["n_lp"] == 0
    assert plain_row["boxes"] == [list(inside), list(outside)]
    assert set(plain_summary) == {"frames", "faces", "plates", "per_gen", "models_sha256", "args", "elapsed"}
    plain_image = held[str(plain / "images" / frame)]
    assert not np.array_equal(plain_image[20, 20], original[20, 20])
    assert not np.array_equal(plain_image[70, 80], original[70, 80])

    protect = tmp_path / "protect.json"
    protect.write_text(
        json.dumps({frame: [[0, 0, 40, 40]]}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    guarded = tmp_path / "guarded"
    assert AZ.main(base + ["--out-dir", str(guarded), "--protect", str(protect)]) == 0
    row = json.loads((guarded / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    summary = json.loads((guarded / "summary.json").read_text(encoding="utf-8"))
    image = held[str(guarded / "images" / frame)]
    assert np.array_equal(image[20, 20], original[20, 20])
    assert not np.array_equal(image[70, 80], original[70, 80])
    assert row["protected"] == [list(inside)]
    assert row["boxes"] == [list(outside)]
    assert row["n_face"] == 1 and row["n_lp"] == 0
    assert summary["protected"] == 1
    assert summary["faces"] == 1


def test_sha256sums_mismatch_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _boom(models_dir, device):
        raise AssertionError("load_detectors must not run after a checksum mismatch")

    monkeypatch.setattr(AZ, "load_detectors", _boom)
    root = tmp_path / "a"
    root.mkdir()
    frames = tmp_path / "frames.txt"
    frames.write_text("a.jpg\n", encoding="utf-8", newline="\n")
    _write_models(tmp_path / "models", corrupt="ego_blur_lp_gen2.jit")
    out = tmp_path / "out"
    code = AZ.main([
        "--a-root", str(root),
        "--frames-list", str(frames),
        "--models-dir", str(tmp_path / "models"),
        "--out-dir", str(out),
    ])
    assert code == 2
    assert not out.exists()


def test_out_dir_without_manifest_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _boom(models_dir, device):
        raise AssertionError("load_detectors must not run when OUT has no manifest")

    monkeypatch.setattr(AZ, "load_detectors", _boom)
    root = tmp_path / "a"
    root.mkdir()
    frames = tmp_path / "frames.txt"
    frames.write_text("a.jpg\n", encoding="utf-8", newline="\n")
    _write_models(tmp_path / "models")
    out = tmp_path / "out"
    out.mkdir()
    (out / "images").mkdir()
    code = AZ.main([
        "--a-root", str(root),
        "--frames-list", str(frames),
        "--models-dir", str(tmp_path / "models"),
        "--out-dir", str(out),
    ])
    assert code == 2
