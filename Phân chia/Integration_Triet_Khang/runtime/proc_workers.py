"""Opt-in process workers for parallel_perception (GIL bypass).

ProcessBackend is a drop-in PR.Backend for run_parallel_stream: the parent thread
copies RGB frames into a shared_memory ring and the child runs inference.

Payload pickling
----------------
PR.Output crosses a multiprocessing Queue. Nested ``numpy.ndarray`` values are
converted to ``{"__ndarray__": True, "dtype": str, "shape": tuple, "data": bytes}``
(and restored on the parent). All other payload types must already be picklable
(dicts/lists/scalars). CUDA tensors are not supported — materialise to numpy first.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import tempfile
import threading
import time
import traceback
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Callable

import numpy as np

RING_SLOTS = 8
READY_TIMEOUT_S = 600.0


def _path_setup() -> list[str]:
    runtime = Path(__file__).resolve().parent
    pkg = runtime.parent
    repo = Path(__file__).resolve().parents[3]
    return [
        str(repo),
        str(repo / "src"),
        str(repo / "object_rv2" / "parallel_pipeline"),
        str(pkg / "machine"),
        str(runtime),
        str(pkg / "gates"),
    ]


def encode_payload(obj: Any) -> Any:
    """Make a payload Queue-safe: ndarray -> tagged bytes dict (recursive)."""
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            "__ndarray__": True,
            "dtype": str(arr.dtype),
            "shape": tuple(int(x) for x in arr.shape),
            "data": arr.tobytes(),
        }
    if isinstance(obj, dict):
        return {k: encode_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [encode_payload(v) for v in obj]
        return type(obj)(seq) if not isinstance(obj, list) else seq
    return obj


def decode_payload(obj: Any) -> Any:
    """Inverse of encode_payload."""
    if isinstance(obj, dict) and obj.get("__ndarray__") is True:
        return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"]).copy()
    if isinstance(obj, dict):
        return {k: decode_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode_payload(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(decode_payload(v) for v in obj)
    return obj


def hash_backend_factory(name: str, args_dict: dict, id_map: dict) -> Any:
    """Picklable fake backend for CPU-only tests: payload hashes pixels + frame id string."""
    import parallel_runner as PR

    sleep_s = float(args_dict.get("sleep_s", 0.001))
    fail_on = args_dict.get("fail_on_frame")

    def infer_with_frame(fr):
        time.sleep(sleep_s)
        if fail_on is not None and int(fr.frame_id) == int(fail_on):
            raise RuntimeError(f"hash_backend deliberate fail frame={fr.frame_id}")
        fid = id_map[fr.frame_id]
        digest = hashlib.sha256(fr.image.tobytes() + fid.encode("utf-8")).hexdigest()
        return {"hash": digest, "frame_id": fid}

    b = PR.Backend(name, lambda img: None)
    b.info = {"fake": True, "name": name}
    b._infer_frame = infer_with_frame  # type: ignore[attr-defined]
    return b


def _build_one_backend(name: str, args_dict: dict, id_map: dict):
    """Production factory: rebuild a single backend via parallel_perception._build_backends."""
    import parallel_perception as PP

    args = argparse.Namespace(**args_dict)
    sequence_id = str(args_dict.get("_sequence_id") or "seq")
    tracker_tmpdir = Path(tempfile.mkdtemp(prefix=f"proc_worker_{name}_"))
    backends, *_rest = PP._build_backends(
        args, sequence_id, id_map, tracker_tmpdir, only={name}
    )
    if len(backends) != 1 or backends[0].name != name:
        raise RuntimeError(f"only={name!r} built {[b.name for b in backends]}, expected one")
    backends[0]._proc_tracker_tmpdir = tracker_tmpdir  # type: ignore[attr-defined]
    return backends[0]


class SharedFrameRing:
    """Parent-side RGB ring in shared_memory; slot reuse after all consumers release."""

    def __init__(self, n_slots: int = RING_SLOTS):
        self.n_slots = int(n_slots)
        self._shm: list[shared_memory.SharedMemory] | None = None
        self._names: list[str] = []
        self._shape: tuple[int, int, int] | None = None
        self._nbytes = 0
        self._refcount = [0] * self.n_slots
        self._frame_ids: list[int | None] = [None] * self.n_slots
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

    @property
    def shm_names(self) -> list[str]:
        return list(self._names)

    @property
    def shape(self) -> tuple[int, int, int] | None:
        return self._shape

    def ensure_allocated(self, image: np.ndarray) -> None:
        with self._cond:
            self._ensure_locked(image)

    def _ensure_locked(self, image: np.ndarray) -> None:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"frame must be HxWx3 uint8 RGB, got shape={image.shape} dtype={image.dtype}")
        shape = (int(image.shape[0]), int(image.shape[1]), 3)
        if self._shm is not None:
            if shape != self._shape:
                raise ValueError(f"frame shape changed {self._shape} -> {shape}")
            return
        self._shape = shape
        self._nbytes = int(np.prod(shape))
        self._shm = []
        self._names = []
        for i in range(self.n_slots):
            shm = shared_memory.SharedMemory(create=True, size=self._nbytes)
            self._shm.append(shm)
            self._names.append(shm.name)

    def acquire(self, frame_index: int, image: np.ndarray) -> int:
        """Copy ``image`` into a free slot (or bump refcount if this frame is already resident)."""
        with self._cond:
            self._ensure_locked(image)
            for i, fid in enumerate(self._frame_ids):
                if fid == frame_index and self._refcount[i] > 0:
                    self._refcount[i] += 1
                    return i
            while True:
                for i in range(self.n_slots):
                    if self._refcount[i] == 0:
                        buf = np.ndarray(self._shape, dtype=np.uint8, buffer=self._shm[i].buf)
                        np.copyto(buf, np.ascontiguousarray(image))
                        self._frame_ids[i] = frame_index
                        self._refcount[i] = 1
                        return i
                # No free slot: wait until a consumer releases (caller may also drain IPC).
                self._cond.wait(timeout=0.05)

    def release(self, slot: int) -> None:
        with self._cond:
            self._refcount[slot] = max(0, self._refcount[slot] - 1)
            if self._refcount[slot] == 0:
                self._frame_ids[slot] = None
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            if self._shm is None:
                return
            for shm in self._shm:
                try:
                    shm.close()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    shm.unlink()
                except Exception:  # noqa: BLE001
                    pass
            self._shm = None
            self._names = []
            self._refcount = [0] * self.n_slots
            self._frame_ids = [None] * self.n_slots
            self._cond.notify_all()


def _child_main(
    name: str,
    args_dict: dict,
    factory_ref: tuple[str, str] | None,
    warmup_n: int,
    shm_names: list[str],
    shape: tuple[int, int, int],
    cmd_q,
    res_q,
    path_setup: list[str],
) -> None:
    sys.path[:0] = [p for p in path_setup if p not in sys.path]
    import parallel_runner as PR

    id_map: dict[int, str] = {}
    backend = None
    shms: list[shared_memory.SharedMemory] = []
    try:
        for nm in shm_names:
            shms.append(shared_memory.SharedMemory(name=nm))

        if factory_ref is None:
            factory: Callable = _build_one_backend
        else:
            mod = importlib.import_module(factory_ref[0])
            factory = getattr(mod, factory_ref[1])

        backend = factory(name, args_dict, id_map)

        # First message: warm-up frame (no Output). Then READY. Then normal frames.
        first = cmd_q.get()
        if first is None:
            res_q.put(("ready", dict(getattr(backend, "info", {}) or {})))
            return
        _kind, frame_index, timestamp_ns, frame_id_str, slot = first
        id_map[int(frame_index)] = str(frame_id_str)
        view = np.ndarray(shape, dtype=np.uint8, buffer=shms[int(slot)].buf)
        image = np.array(view, copy=True)
        fr0 = PR.Frame(int(frame_index), int(timestamp_ns), image)

        infer_frame = getattr(backend, "_infer_frame", None)
        n = int(warmup_n)
        if n > 0:
            for _ in range(n):
                if infer_frame is not None:
                    infer_frame(fr0)
                else:
                    backend.infer(fr0.image)
        reset = getattr(backend, "_reset_state", None)
        if callable(reset):
            reset()

        res_q.put(("ready", dict(getattr(backend, "info", {}) or {})))

        while True:
            msg = cmd_q.get()
            if msg is None:
                break
            _kind, frame_index, timestamp_ns, frame_id_str, slot = msg
            id_map[int(frame_index)] = str(frame_id_str)
            view = np.ndarray(shape, dtype=np.uint8, buffer=shms[int(slot)].buf)
            image = np.array(view, copy=True)
            fr = PR.Frame(int(frame_index), int(timestamp_ns), image)
            t0 = time.perf_counter()
            try:
                if infer_frame is not None:
                    payload, err = infer_frame(fr), None
                else:
                    payload, err = backend.infer(fr.image), None
            except Exception as exc:  # noqa: BLE001
                payload, err = None, f"{type(exc).__name__}: {exc}"[:300]
                # Propagate unexpected failures to parent as hard errors when not fail-closed.
                if args_dict.get("raise_child_exceptions"):
                    res_q.put(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))
                    break
            out = {
                "model": name,
                "frame_id": int(frame_index),
                "latency_ms": (time.perf_counter() - t0) * 1000,
                "done_ns": time.monotonic_ns(),
                "payload": encode_payload(payload),
                "error": err,
            }
            res_q.put(("output", out))
    except Exception as exc:  # noqa: BLE001
        res_q.put(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass
            td = getattr(backend, "_proc_tracker_tmpdir", None)
            if td is not None:
                import shutil

                shutil.rmtree(td, ignore_errors=True)
        for shm in shms:
            try:
                shm.close()
            except Exception:  # noqa: BLE001
                pass


class ProcessBackend:
    """Drop-in PR.Backend whose infer runs in a spawned child process."""

    def __init__(
        self,
        name: str,
        *,
        args_dict: dict | None = None,
        id_map: dict[int, str] | None = None,
        ring: SharedFrameRing | None = None,
        ring_slots: int = RING_SLOTS,
        warmup_n: int = 10,
        backend_factory: Callable[..., Any] | None = None,
        ready_timeout_s: float = READY_TIMEOUT_S,
    ):
        self.name = name
        self.info: dict = {}
        self.infer = self._infer_image_unused
        self._args_dict = dict(args_dict or {})
        self._id_map = id_map if id_map is not None else {}
        self._ring = ring if ring is not None else SharedFrameRing(ring_slots)
        self._owns_ring = ring is None
        self._warmup_n = int(warmup_n)
        self._ready_timeout_s = float(ready_timeout_s)
        if backend_factory is None:
            self._factory_ref: tuple[str, str] | None = None
        else:
            self._factory_ref = (backend_factory.__module__, backend_factory.__name__)
        self._ctx = __import__("multiprocessing").get_context("spawn")
        self._cmd_q = None
        self._res_q = None
        self._proc = None
        self._ready = False
        self._closed = False
        self._pending_slot: dict[int, int] = {}
        self._lock = threading.Lock()

    def _infer_image_unused(self, img):
        raise RuntimeError(f"ProcessBackend {self.name!r} requires frame-aware infer")

    def ensure_ready(self, first: Any) -> None:
        """Allocate shm, spawn child, send warm-up frame, wait for READY (+ info)."""
        if self._ready:
            return
        image = first.image
        self._ring.ensure_allocated(image)
        assert self._ring.shape is not None
        self._cmd_q = self._ctx.Queue()
        self._res_q = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_child_main,
            args=(
                self.name,
                self._args_dict,
                self._factory_ref,
                self._warmup_n,
                self._ring.shm_names,
                self._ring.shape,
                self._cmd_q,
                self._res_q,
                _path_setup(),
            ),
            name=f"proc-{self.name}",
            daemon=True,
        )
        self._proc.start()
        frame_id_str = self._id_map.get(int(first.frame_id), str(first.frame_id))
        slot = self._ring.acquire(int(first.frame_id), image)
        try:
            self._cmd_q.put(("frame", int(first.frame_id), int(first.timestamp_ns), frame_id_str, slot))
            msg = self._res_q.get(timeout=self._ready_timeout_s)
        except Exception:
            self._ring.release(slot)
            self.close()
            raise
        self._ring.release(slot)
        if not isinstance(msg, tuple) or not msg or msg[0] != "ready":
            self.close()
            if isinstance(msg, tuple) and msg and msg[0] == "error":
                raise RuntimeError(f"ProcessBackend {self.name!r} child failed during start: {msg[1]}")
            raise RuntimeError(f"ProcessBackend {self.name!r} expected READY, got {msg!r}")
        self.info = dict(msg[1] or {})
        self._ready = True

    def _infer_frame(self, fr: Any) -> Any:
        if not self._ready:
            raise RuntimeError(f"ProcessBackend {self.name!r}: call ensure_ready() before infer")
        frame_id_str = self._id_map.get(int(fr.frame_id), str(fr.frame_id))
        # Ring.acquire waits/drains via Condition until a slot is free (K reuse).
        slot = self._ring.acquire(int(fr.frame_id), fr.image)
        self._cmd_q.put(("frame", int(fr.frame_id), int(fr.timestamp_ns), frame_id_str, slot))
        self._pending_slot[int(fr.frame_id)] = slot
        try:
            msg = self._res_q.get(timeout=120.0)
            if msg[0] == "error":
                raise RuntimeError(f"ProcessBackend {self.name!r} child error: {msg[1]}")
            if msg[0] != "output":
                raise RuntimeError(f"ProcessBackend {self.name!r} unexpected message: {msg!r}")
            out = msg[1]
            if int(out["frame_id"]) != int(fr.frame_id):
                raise RuntimeError(
                    f"ProcessBackend {self.name!r} frame mismatch: want {fr.frame_id}, got {out['frame_id']}"
                )
            if out.get("error"):
                # Re-raise so run_one_frame_aware fail-closes into Output.error.
                raise RuntimeError(out["error"])
            return decode_payload(out.get("payload"))
        finally:
            s = self._pending_slot.pop(int(fr.frame_id), slot)
            self._ring.release(s)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._cmd_q is not None:
                try:
                    self._cmd_q.put(None)
                except Exception:  # noqa: BLE001
                    pass
            if self._proc is not None:
                self._proc.join(timeout=10)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=5)
        finally:
            if self._owns_ring:
                self._ring.close()
            self._ready = False

    # Alias used by parallel_perception finally / Backend protocol
    def __call_close__(self):
        self.close()


def wrap_backends(
    backends: list,
    *,
    enabled: bool,
    worker_names: set[str],
    args_dict: dict,
    id_map: dict[int, str],
    warmup_n: int,
    ring_slots: int = RING_SLOTS,
) -> tuple[list, SharedFrameRing | None, list[str]]:
    """Replace selected backends with ProcessBackend; close the originals in-parent."""
    if not enabled:
        return backends, None, []
    present = {b.name for b in backends}
    selected = sorted(worker_names & present)
    if not selected:
        return backends, None, []
    ring = SharedFrameRing(ring_slots)
    out = []
    for b in backends:
        if b.name in worker_names:
            try:
                b.close()
            except Exception:  # noqa: BLE001
                pass
            out.append(
                ProcessBackend(
                    b.name,
                    args_dict=args_dict,
                    id_map=id_map,
                    ring=ring,
                    warmup_n=warmup_n,
                )
            )
        else:
            out.append(b)
    return out, ring, selected
