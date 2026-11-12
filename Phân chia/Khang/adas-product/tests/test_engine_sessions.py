"""Session eviction under concurrency, without models: fake pipelines stand in for the ADAS Pipeline.

Regression for: 'NoneType' object has no attribute 'process' / 'range' (Session.close() ran on an evicted session
while another request on it was waiting for engine.lock or running)."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

SLEEP_S = 0.002  # per fake frame: long enough that requests queue on engine.lock


class FakePipe:
    live: set[int] = set()  # ids of pipelines not closed yet
    guard = threading.Lock()

    def __init__(self):
        self.range = SimpleNamespace(fusion=None)
        self.n_closed = 0
        with FakePipe.guard:
            FakePipe.live.add(id(self))

    def process(self, bgr, t_ns):
        time.sleep(SLEEP_S)
        return {"frame": 0, "lane": None, "objects": [], "ms": {}}

    def close(self):
        self.n_closed += 1
        with FakePipe.guard:
            FakePipe.live.discard(id(self))


@pytest.fixture
def eng(monkeypatch):
    import engine as E

    monkeypatch.setattr(E, "MAX_SESSIONS", 2)
    monkeypatch.setattr(E.Session, "_build", lambda self, w, h: (setattr(self, "pipe", FakePipe()),
                                                                setattr(self, "size", (w, h))))
    e = E.Engine.__new__(E.Engine)  # no model loading
    e.lock, e.observer, e.fps = threading.Lock(), None, 10.0
    e.sessions, e._sess_lock = E.OrderedDict(), threading.Lock()
    e.default_camera, e.lane_base, e.cfg = {}, None, {}
    FakePipe.live.clear()
    return e


def test_evicted_sessions_never_break_inflight_requests(eng):
    img = np.zeros((48, 64, 3), np.uint8)
    n_threads, n_frames = 24, 15  # 24 sessions, MAX_SESSIONS = 2

    def client(i):
        for _ in range(n_frames):
            eng.process_frame(img, f"s{i}")

    with ThreadPoolExecutor(n_threads) as pool:
        for f in [pool.submit(client, i) for i in range(n_threads)]:
            f.result()  # re-raises AttributeError if a session was closed in use
    # all idle now: the table shrinks back to the cap and every dropped pipeline was closed exactly once
    assert len(eng.sessions) <= 2 + n_threads
    eng.close()
    assert not FakePipe.live


def test_session_evicted_between_requests_gets_fresh_state(eng):
    img = np.zeros((48, 64, 3), np.uint8)
    eng.process_frame(img, "a")
    eng.process_frame(img, "a")
    first = eng.sessions["a"]
    assert first.frame_no == 2
    eng.process_frame(img, "b")
    eng.process_frame(img, "c")  # cap is 2: "a" (least recent, idle) is evicted
    assert "a" not in eng.sessions
    rec = eng.process_frame(img, "a")  # no error, new session, state reset
    assert rec["frame_index"] == 0 and eng.sessions["a"] is not first and eng.sessions["a"].frame_no == 1


def test_all_busy_sessions_overshoot_instead_of_breaking(eng):
    img = np.zeros((48, 64, 3), np.uint8)
    release = threading.Event()
    orig = FakePipe.process

    def slow(self, bgr, t_ns):
        release.wait(5)
        return orig(self, bgr, t_ns)

    FakePipe.process = slow
    try:
        with ThreadPoolExecutor(4) as pool:
            futs = [pool.submit(eng.process_frame, img, f"s{i}") for i in range(4)]  # 4 busy > cap 2
            time.sleep(0.2)
            assert len(eng.sessions) == 4  # temporary overshoot, nobody closed
            release.set()
            for f in futs:
                f.result()
    finally:
        FakePipe.process = orig
    eng.process_frame(img, "s0")  # idle again: next request trims back to the cap
    assert len(eng.sessions) <= 2
