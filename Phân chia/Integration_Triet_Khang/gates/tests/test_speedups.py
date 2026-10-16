"""CPU-only tests for runtime/speedups.py and decode-thread (no dataset, no model download)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
REPO = PKG.parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "src"),
    str(REPO / "object_rv2" / "parallel_pipeline"),
    str(PKG / "machine"),
    str(RUNTIME),
    str(GATES),
]

import parallel_perception as PP  # noqa: E402
from speedups import GmcPrefetcher, letterbox_geometry  # noqa: E402


class _FakeGmc:
    """Deterministic warp from a frame counter; records call order."""

    def __init__(self, method: str = "sparseOptFlow"):
        self.method = method
        self.calls: list[int] = []
        self._n = 0

    def apply(self, img, detections=None):
        self._n += 1
        self.calls.append(self._n)
        # Warp encodes the call ordinal so FIFO equivalence is visible.
        H = np.eye(2, 3, dtype=np.float64)
        H[0, 2] = float(self._n)
        H[1, 2] = float(img.shape[0] + img.shape[1]) if img is not None else 0.0
        return H


def test_gmc_prefetcher_matches_sync_over_50_frames_with_lazy_install_and_reset():
    frames = [np.full((8, 12, 3), i % 255, dtype=np.uint8) for i in range(50)]

    pref = GmcPrefetcher()
    fake = _FakeGmc()
    tracker = SimpleNamespace(gmc=fake)
    model = SimpleNamespace(predictor=None)

    warps = []
    for i, f in enumerate(frames):
        if i == 0:
            # Lazy: tracker does not exist yet → no submit; apply uses orig synchronously.
            assert pref.try_install(model) is False
            pref.submit(f)  # no-op until installed
            warps.append(fake.apply(f))
            model.predictor = SimpleNamespace(trackers=[tracker])
            assert pref.try_install(model) is True
        elif i == 25:
            pref.drain()
            fake._n = 0  # simulate tracker reset clearing GMC state ordinal for visibility
            fake.calls.clear()
            # After reset, continue FIFO for remaining frames.
            pref.submit(f)
            warps.append(fake.apply(f, None))
        else:
            pref.submit(f)
            warps.append(fake.apply(f, None))

    pref.drain()
    pref.close()

    # Rebuild expected with the same reset-in-the-middle semantics.
    expected = []
    sync2 = _FakeGmc()
    for i, f in enumerate(frames):
        if i == 25:
            sync2._n = 0
            sync2.calls.clear()
        expected.append(sync2.apply(f))

    assert len(warps) == 50
    for a, b in zip(warps, expected):
        np.testing.assert_array_equal(a, b)


def test_gmc_prefetcher_noop_for_non_sparse():
    pref = GmcPrefetcher()
    gmc = _FakeGmc(method="orb")
    model = SimpleNamespace(predictor=SimpleNamespace(trackers=[SimpleNamespace(gmc=gmc)]))
    assert pref.try_install(model) is False
    assert pref.installed is False
    # Must not replace the instance attribute for non-sparseOptFlow.
    assert "apply" not in gmc.__dict__
    pref.submit(np.zeros((4, 4, 3), dtype=np.uint8))
    assert "apply" not in gmc.__dict__
    pref.close()


def test_gmc_prefetcher_identity_hit_and_skipped_update_miss():
    """Hit when apply gets the same buffer as submit; miss when a frame's update is skipped."""
    pref = GmcPrefetcher()
    fake = _FakeGmc()
    model = SimpleNamespace(predictor=SimpleNamespace(trackers=[SimpleNamespace(gmc=fake)]))
    assert pref.try_install(model) is True
    assert pref.stats() == {"hits": 0, "misses": 0}

    f0 = np.zeros((8, 12, 3), dtype=np.uint8)
    f1 = np.ones((8, 12, 3), dtype=np.uint8)

    # Identity hit: submit then apply with the same ndarray object.
    pref.submit(f0)
    w_hit = fake.apply(f0)
    assert pref.stats() == {"hits": 1, "misses": 0}
    sync = _FakeGmc()
    np.testing.assert_array_equal(w_hit, sync.apply(f0))

    # Skipped update: submit for frame k, apply for frame k+1 → miss; stale future
    # already advanced fake._n, so sync model is apply(k) then apply(k+1).
    pref.submit(f0)
    w_miss = fake.apply(f1)
    assert pref.stats() == {"hits": 1, "misses": 1}
    sync_miss = _FakeGmc()
    sync_miss.apply(f0)  # first hit already consumed ordinal 1 on `fake`
    sync_miss.apply(f0)  # stale prefetch for frame k
    expected_miss = sync_miss.apply(f1)  # sync fallback for frame k+1
    np.testing.assert_array_equal(w_miss, expected_miss)

    pref.close()


def test_letterbox_geometry_matches_ultralytics_letterbox():
    from ultralytics.data.augment import LetterBox

    cases = [
        (480, 640, 640, False, 32),
        (720, 1280, 960, False, 32),
        (480, 640, 640, True, 32),
        (1080, 1920, 960, True, 32),
        (100, 200, 320, False, 32),
        (64, 48, 64, True, 16),
    ]
    for h, w, imgsz, auto, stride in cases:
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        lb = LetterBox(new_shape=imgsz, auto=auto, stride=stride)
        params = lb.get_params({"img": img})
        got = letterbox_geometry(h, w, imgsz, auto=auto, stride=stride)
        assert got[0] == params["new_unpad"]
        assert got[1:] == (params["top"], params["bottom"], params["left"], params["right"])
        out = lb(image=img)
        assert out.shape == (params["top"] + params["new_unpad"][1] + params["bottom"],
                             params["left"] + params["new_unpad"][0] + params["right"], 3)


@pytest.mark.skipif(
    __import__("torch").cuda.is_available() is False,
    reason="CUDA required for GPU preprocess numeric compare",
)
def test_gpu_preprocess_close_to_cpu_when_cuda():
    import torch
    from speedups import install_gpu_preprocess
    from ultralytics.data.augment import LetterBox

    class _Model:
        fp16 = False
        format = "pt"
        stride = 32
        dynamic = False

    class _Pred:
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.model = _Model()
            self.args = SimpleNamespace(rect=False)
            self.imgsz = 64

        def preprocess(self, im):
            # Minimal CPU path mirroring Ultralytics list[np] branch.
            letterbox = LetterBox(self.imgsz, auto=False, stride=self.model.stride)
            im2 = [letterbox(image=x) for x in im]
            t = torch.from_numpy(im2[0]).unsqueeze(0)
            t = t.to(self.device)
            t = t.permute(0, 3, 1, 2).flip(1).contiguous()
            t = t.float() / 255.0
            return t

    model = SimpleNamespace(predictor=_Pred())
    img = np.random.randint(0, 255, (48, 64, 3), dtype=np.uint8)
    cpu = model.predictor.preprocess([img]).detach().float().cpu()
    install_gpu_preprocess(model)
    gpu = model.predictor.preprocess([img]).detach().float().cpu()
    assert cpu.shape == gpu.shape
    assert cpu.dtype == gpu.dtype
    assert float((cpu - gpu).abs().mean()) < 2.0 / 255.0


def _write_synthetic_video(path: Path, n: int = 30, wh=(64, 48)) -> None:
    w, h = wh
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    assert writer.isOpened()
    for i in range(n):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 7) % 255
        frame[:, :, 1] = (i * 13) % 255
        frame[i % h, i % w, 2] = 255
        writer.write(frame)
    writer.release()


def test_decode_thread_frames_match_and_max_frames(tmp_path: Path):
    video = tmp_path / "clip.avi"
    _write_synthetic_video(video, n=30)
    id_a: dict[int, str] = {}
    id_b: dict[int, str] = {}
    sync = list(PP._frame_iter_video(video, None, "seq", id_a, decode_thread=False))
    threaded = list(PP._frame_iter_video(video, None, "seq", id_b, decode_thread=True))
    assert len(sync) == len(threaded) == 30
    for a, b in zip(sync, threaded):
        assert a.frame_id == b.frame_id
        np.testing.assert_array_equal(a.image, b.image)

    id_c: dict[int, str] = {}
    capped = list(PP._frame_iter_video(video, 11, "seq", id_c, decode_thread=True))
    assert len(capped) == 11
    assert [f.frame_id for f in capped] == list(range(11))
