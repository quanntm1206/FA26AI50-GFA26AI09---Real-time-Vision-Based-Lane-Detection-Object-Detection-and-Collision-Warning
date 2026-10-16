"""CPU-only tests for runtime/proc_workers.py (no models, no dataset images)."""
from __future__ import annotations

import inspect
import sys
from multiprocessing import shared_memory
from pathlib import Path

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
import parallel_runner as PR  # noqa: E402
from proc_workers import (  # noqa: E402
    ProcessBackend,
    SharedFrameRing,
    decode_payload,
    encode_payload,
    hash_backend_factory,
)


def _frames(n: int, h: int = 8, w: int = 12, seq: str = "seq") -> tuple[list[PR.Frame], dict[int, str]]:
    id_map: dict[int, str] = {}
    frames: list[PR.Frame] = []
    for i in range(n):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = (i * 3) % 256
        img[:, :, 1] = (i * 7) % 256
        img[:, :, 2] = (i * 11) % 256
        id_map[i] = f"{seq}_{i:06d}"
        frames.append(PR.Frame(i, 0, img))
    return frames, id_map


def _collect_payloads(backends: list, frames: list[PR.Frame], every: dict[str, int] | None = None):
    got: dict[int, dict[str, object]] = {}

    def on_fused(fr, _rec, fresh):
        bucket = got.setdefault(int(fr.frame_id), {})
        for o in fresh:
            bucket[o.model] = o.payload

    PP.run_parallel_stream(backends, iter(frames), every=every or {}, on_fused=on_fused)
    return got


def _thread_backends(names: list[str], id_map: dict[int, str], args_dict: dict | None = None):
    ad = dict(args_dict or {})
    return [hash_backend_factory(n, ad, id_map) for n in names]


def test_encode_decode_ndarray_roundtrip():
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    payload = {"map": arr, "meta": [1, "x"]}
    restored = decode_payload(encode_payload(payload))
    assert restored["meta"] == [1, "x"]
    assert np.allclose(restored["map"], arr)


def test_process_backend_matches_thread_over_40_frames_with_every_and_small_ring():
    frames, id_map = _frames(40)
    every = {"object": 2, "mask": 3}
    names = ["object", "mask"]
    args_dict = {"sleep_s": 0.002}

    thread_got = _collect_payloads(_thread_backends(names, id_map, args_dict), frames, every=every)

    ring = SharedFrameRing(n_slots=2)  # K << frame count → forced reuse
    procs = [
        ProcessBackend(
            n,
            args_dict=args_dict,
            id_map=id_map,
            ring=ring,
            warmup_n=1,
            backend_factory=hash_backend_factory,
        )
        for n in names
    ]
    try:
        for pb in procs:
            pb.ensure_ready(frames[0])
        proc_got = _collect_payloads(procs, frames, every=every)
    finally:
        for pb in procs:
            pb.close()
        ring.close()

    assert thread_got.keys() == proc_got.keys()
    for fid in thread_got:
        assert thread_got[fid] == proc_got[fid], f"mismatch at frame {fid}"


def test_child_exception_propagates_to_parent():
    frames, id_map = _frames(5)
    args_dict = {"sleep_s": 0.001, "fail_on_frame": 2, "raise_child_exceptions": True}
    pb = ProcessBackend(
        "object",
        args_dict=args_dict,
        id_map=id_map,
        ring_slots=2,
        warmup_n=0,
        backend_factory=hash_backend_factory,
    )
    try:
        pb.ensure_ready(frames[0])
        # Frames 0,1 ok; frame 2 raises in child and must surface on parent.
        assert pb._infer_frame(frames[0])["frame_id"] == id_map[0]
        assert pb._infer_frame(frames[1])["frame_id"] == id_map[1]
        with pytest.raises(RuntimeError, match="deliberate fail|child error"):
            pb._infer_frame(frames[2])
    finally:
        pb.close()


def test_clean_shutdown_unlinks_shared_memory():
    frames, id_map = _frames(6)
    ring = SharedFrameRing(n_slots=2)
    pb = ProcessBackend(
        "object",
        args_dict={"sleep_s": 0.001},
        id_map=id_map,
        ring=ring,
        warmup_n=0,
        backend_factory=hash_backend_factory,
    )
    pb.ensure_ready(frames[0])
    names = list(ring.shm_names)
    assert names
    for fr in frames:
        pb._infer_frame(fr)
    pb.close()
    ring.close()
    for nm in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=nm)


def test_build_backends_only_default_unchanged():
    sig = inspect.signature(PP._build_backends)
    assert "only" in sig.parameters
    assert sig.parameters["only"].default is None


def test_cli_help_lists_worker_process_flags(capsys):
    with pytest.raises(SystemExit) as ei:
        PP._parse_cli(["--help"])
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert "--worker-processes" in out
    assert "--proc-workers" in out
