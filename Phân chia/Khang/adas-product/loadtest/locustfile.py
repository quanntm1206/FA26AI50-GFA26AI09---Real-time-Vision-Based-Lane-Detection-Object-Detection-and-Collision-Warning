"""Locust scenario for the adas-product stack (through the frontend proxy, like a browser).

Each simulated user owns one tracking session (`session_id` query parameter of POST /api/frame) and walks through the
KITTI Tracking sequence in order, so tracker/TTC state of different users never mixes. Frames are read once at startup.
Everything tunable comes from the environment (names below); defaults are the named constants.
"""
from __future__ import annotations

import os
import uuid
from itertools import cycle

from frames import frames_from_env
from locust import HttpUser, between, task

WEIGHT_FRAME = 10                  # frame : healthz = 10 : 1 (healthz is the light background traffic)
WEIGHT_HEALTHZ = 1
DEFAULT_WAIT_MIN_S = 0.5           # think time between two requests of one user
DEFAULT_WAIT_MAX_S = 1.5
REQUEST_TIMEOUT_S = 60.0           # B5: client side, above the gateway INFERENCE_TIMEOUT_S

FRAMES = frames_from_env()


class AdasUser(HttpUser):
    wait_time = between(float(os.environ.get("LOAD_WAIT_MIN_S", DEFAULT_WAIT_MIN_S)),
                        float(os.environ.get("LOAD_WAIT_MAX_S", DEFAULT_WAIT_MAX_S)))

    def on_start(self):
        self.session_id = uuid.uuid4().hex
        self._frames = cycle(FRAMES)

    @task(int(os.environ.get("LOAD_WEIGHT_FRAME", WEIGHT_FRAME)))
    def frame(self):
        data = next(self._frames)
        with self.client.post("/api/frame", params={"session_id": self.session_id}, name="/api/frame",
                              files={"file": ("frame.png", data, "image/png")}, timeout=REQUEST_TIMEOUT_S,
                              catch_response=True) as r:
            # the failure message carries the status code so failures.csv gives a status-code breakdown
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")

    @task(int(os.environ.get("LOAD_WEIGHT_HEALTHZ", WEIGHT_HEALTHZ)))
    def healthz(self):
        with self.client.get("/healthz", name="/healthz", timeout=REQUEST_TIMEOUT_S, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
