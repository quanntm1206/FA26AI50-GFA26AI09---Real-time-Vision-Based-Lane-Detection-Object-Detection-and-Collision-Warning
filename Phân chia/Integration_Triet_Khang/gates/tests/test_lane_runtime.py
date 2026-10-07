"""Tests for portable lane runtime, lane_frame_v1 schema, and lane_frames_check."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

GATES = Path(__file__).resolve().parents[1]
PKG = GATES.parent
RUNTIME = PKG / "runtime"
sys.path.insert(0, str(GATES))
sys.path.insert(0, str(RUNTIME))

from lane_frames_check import validate_lane_file  # noqa: E402
from jsonschema_lite import validate  # noqa: E402
import lane_runtime as LR  # noqa: E402
from lane_runtime import (  # noqa: E402
    LaneRuntime,
    _interpolate_lane_xs,
    _run_cli,
    assign_ego_sides,
    clrnet_crop_top,
    decode_clrnet,
    decode_clrnet_with_scores,
    CLRNET_NUM_PRIORS,
    CLRNET_PRED_DIM,
)

FIXTURES_COPIED = Path(__file__).resolve().parent / "fixtures_lane" / "clrnet"
FIXTURES_SOURCE = Path(
    "E:/FA26AI71_Quan/artifacts/lane/export/validation_review1/"
    "clrnet_bestval_20260928_r4/fixtures"
)
ROLES_PATH = PKG / "quan_provides" / "lane_roles.json"
SCHEMA = json.loads((PKG / "contracts" / "lane_frame_v1.schema.json").read_text(encoding="utf-8"))


def _fixture_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "raw_outputs.npz").is_file())


def _mean_abs_dx(pred_lanes: list[np.ndarray], gt_lanes: list[list]) -> list[float]:
    assert len(pred_lanes) == len(gt_lanes)
    out: list[float] = []
    for pred, gt in zip(pred_lanes, gt_lanes):
        gt_arr = np.asarray(gt, dtype=np.float64)
        by_y = {int(round(y)): x for x, y in pred}
        diffs = [
            abs(by_y[int(round(y))] - x)
            for x, y in gt_arr
            if int(round(y)) in by_y
        ]
        assert diffs, "no matching rows between pred and fixture"
        out.append(float(np.mean(diffs)))
    return out


def _parity_on_root(root: Path) -> list[dict]:
    results = []
    dirs = _fixture_dirs(root)
    if not dirs:
        pytest.skip(f"CLRNet fixture dir absent: {root}")
    for fixture_dir in dirs:
        raw = np.load(fixture_dir / "raw_outputs.npz")
        decoded = json.loads((fixture_dir / "decoded_lanes.json").read_text(encoding="utf-8"))
        pred = decode_clrnet(raw["onnx_0"], 1640, 590, 270)
        gt = decoded["onnx"]
        assert len(pred) == len(gt), f"{fixture_dir.name}: lane count {len(pred)} != {len(gt)}"
        dx = _mean_abs_dx(pred, gt)
        for value in dx:
            assert value <= 1.0, f"{fixture_dir.name}: mean |dx|={value} > 1.0"
        results.append(
            {
                "fixture": fixture_dir.name,
                "lane_count": len(pred),
                "mean_abs_dx": dx,
                "mean_abs_dx_max": max(dx),
            }
        )
    return results


def test_clrnet_parity_copied_fixtures():
    results = _parity_on_root(FIXTURES_COPIED)
    assert len(results) == 5


def test_clrnet_parity_source_fixtures():
    results = _parity_on_root(FIXTURES_SOURCE)
    assert len(results) >= 1


def test_ego_side_assignment():
    img_w = 100
    lanes = [
        np.array([[20.0, 90.0], [22.0, 50.0]], dtype=np.float64),
        np.array([[40.0, 90.0], [42.0, 50.0]], dtype=np.float64),
        np.array([[60.0, 90.0], [58.0, 50.0]], dtype=np.float64),
        np.array([[80.0, 90.0], [78.0, 50.0]], dtype=np.float64),
    ]
    sides = assign_ego_sides(lanes, img_w)
    assert sides == ["other", "ego_left", "ego_right", "other"]


def test_crop_top_scaling():
    assert clrnet_crop_top(590) == 270
    assert clrnet_crop_top(1180) == 540
    assert clrnet_crop_top(295) == 135


def _valid_record(**overrides) -> dict:
    row = {
        "schema": "lane-frame-v1",
        "frame_id": "seq_000000",
        "timestamp_ns": 0,
        "image_wh": [100, 100],
        "model": {
            "model_id": "clrnet-r18",
            "role": "desktop_accuracy",
            "onnx_sha256": "a" * 64,
            "provider": "CPUExecutionProvider",
            "fallback_reason": None,
        },
        "status": "ok",
        "lanes": [
            {
                "lane_index": 0,
                "ego_side": "ego_left",
                "confidence": 0.9,
                "points_px": [[40.0, 90.0], [41.0, 50.0]],
            },
            {
                "lane_index": 1,
                "ego_side": "ego_right",
                "confidence": 0.8,
                "points_px": [[60.0, 90.0], [59.0, 50.0]],
            },
        ],
        "domain_note": "Validated on CULane only.",
        "timing_ms": {"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5},
    }
    row.update(overrides)
    return row


def test_schema_accepts_valid_record():
    assert validate(_valid_record(), SCHEMA) == []


@pytest.mark.parametrize(
    "corrupt",
    [
        {"schema": "wrong"},
        {"status": "maybe"},
        {"lanes": [{"lane_index": 0, "ego_side": "ego_left", "confidence": 0.1, "points_px": [[1, 2]]}]},
        {"model": {"model_id": "x", "role": "desktop_accuracy", "onnx_sha256": "dead", "provider": "cpu", "fallback_reason": None}},
        {"timestamp_ns": -1},
    ],
)
def test_schema_rejects_invalid_records(corrupt):
    row = _valid_record()
    row.update(corrupt)
    assert validate(row, SCHEMA), f"expected schema errors for {corrupt}"


def test_validator_valid_and_invalid_cases(tmp_path: Path):
    good = tmp_path / "good.jsonl"
    rows = [
        _valid_record(frame_id="s_000000", timestamp_ns=0),
        _valid_record(frame_id="s_000001", timestamp_ns=100),
    ]
    good.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    errs, stats = validate_lane_file(good)
    assert errs == []
    assert stats["frames"] == 2

    bad_status = tmp_path / "bad_status.jsonl"
    row = _valid_record(lanes=[], status="ok")
    bad_status.write_text(json.dumps(row) + "\n", encoding="utf-8")
    errs, _ = validate_lane_file(bad_status)
    assert any("inconsistent" in e for e in errs)

    bad_y = tmp_path / "bad_y.jsonl"
    row = _valid_record()
    row["lanes"][0]["points_px"] = [[40.0, 50.0], [41.0, 90.0]]
    bad_y.write_text(json.dumps(row) + "\n", encoding="utf-8")
    errs, _ = validate_lane_file(bad_y)
    assert any("strictly decreasing" in e for e in errs)

    bad_pt = tmp_path / "bad_pt.jsonl"
    row = _valid_record()
    row["lanes"][0]["points_px"] = [[40.0, 90.0], [200.0, 50.0]]
    bad_pt.write_text(json.dumps(row) + "\n", encoding="utf-8")
    errs, _ = validate_lane_file(bad_pt)
    assert any("outside image" in e for e in errs)

    bad_ego = tmp_path / "bad_ego.jsonl"
    row = _valid_record()
    row["lanes"][1]["ego_side"] = "ego_left"
    bad_ego.write_text(json.dumps(row) + "\n", encoding="utf-8")
    errs, _ = validate_lane_file(bad_ego)
    assert any("ego_left" in e for e in errs)

    bad_ts = tmp_path / "bad_ts.jsonl"
    bad_ts.write_text(
        "\n".join(
            [
                json.dumps(_valid_record(frame_id="a", timestamp_ns=10)),
                json.dumps(_valid_record(frame_id="b", timestamp_ns=10)),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    errs, _ = validate_lane_file(bad_ts)
    assert any("timestamp" in e for e in errs)


def test_fallback_when_clrnet_sha_wrong(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Wrong CLRNet sha -> UFLD fallback (tiny fake ONNX + monkeypatch; no real model)."""

    class FakeSession:
        def __init__(self, *args, **kwargs):
            self._providers = ["CPUExecutionProvider"]

        def get_providers(self):
            return list(self._providers)

        def get_inputs(self):
            class I:
                name = "images"
                shape = [1, 3, 288, 800]

            return [I()]

        def run(self, *_args, **_kwargs):
            return [np.zeros((1, 201, 18, 4), dtype=np.float32)]

    class FakeOrt:
        @staticmethod
        def InferenceSession(*args, **kwargs):
            return FakeSession()

    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)

    wrong_clr = tmp_path / "clrnet-r18.onnx"
    good_ufld = tmp_path / "ufld-r18.onnx"
    wrong_clr.write_bytes(b"fake-clrnet")
    good_ufld.write_bytes(b"fake-ufld")

    import hashlib

    ufld_sha = hashlib.sha256(b"fake-ufld").hexdigest()
    roles = {
        "schema": "quan-lane-roles-for-integration-v1",
        "fallback_policy": {"activate": "test", "fail_closed": "test"},
        "roles": {
            "desktop_accuracy": {
                "model_id": "clrnet-r18",
                "onnx": str(wrong_clr),
                "onnx_sha256": "0" * 64,
                "input_resolution": {"height": 320, "width": 800},
                "crop_top_px": 270,
            },
            "fallback": {
                "model_id": "ufld-r18",
                "onnx": str(good_ufld),
                "onnx_sha256": ufld_sha,
                "input_resolution": {"height": 288, "width": 800},
                "crop_top_px": None,
            },
        },
    }
    roles_path = tmp_path / "roles.json"
    roles_path.write_text(json.dumps(roles), encoding="utf-8")

    runtime = LaneRuntime.from_roles(roles_path)
    assert runtime.backend is not None
    assert runtime.backend.model_id == "ufld-r18"
    assert runtime.backend.role == "fallback"
    assert runtime.fallback_reason is not None
    assert (
        "sha256" in runtime.fallback_reason.lower()
        or "unavailable" in runtime.fallback_reason.lower()
    )

    frame = np.zeros((288, 800, 3), dtype=np.uint8)
    record = runtime.infer(frame, frame_id="t_000000", timestamp_ns=0)
    assert record["model"]["role"] == "fallback"
    assert record["model"]["fallback_reason"] is not None
    assert record["status"] in {"ok", "no_lanes"}
    assert validate(record, SCHEMA) == []


def test_model_unavailable_when_both_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class FakeOrt:
        @staticmethod
        def InferenceSession(*args, **kwargs):
            raise RuntimeError("no session")

    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)

    roles = {
        "schema": "quan-lane-roles-for-integration-v1",
        "fallback_policy": {"activate": "test", "fail_closed": "test"},
        "roles": {
            "desktop_accuracy": {
                "model_id": "clrnet-r18",
                "onnx": str(tmp_path / "missing-clr.onnx"),
                "onnx_sha256": "a" * 64,
            },
            "fallback": {
                "model_id": "ufld-r18",
                "onnx": str(tmp_path / "missing-ufld.onnx"),
                "onnx_sha256": "b" * 64,
            },
        },
    }
    roles_path = tmp_path / "roles.json"
    roles_path.write_text(json.dumps(roles), encoding="utf-8")
    runtime = LaneRuntime.from_roles(roles_path)
    assert runtime.backend is None
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    record = runtime.infer(frame, frame_id="t_000000", timestamp_ns=0)
    assert record["status"] == "model_unavailable"
    assert record["lanes"] == []

def test_interpolate_lane_xs_matches_scipy_interpolated_univariate_spline():
    pytest.importorskip("scipy")
    from scipy.interpolate import InterpolatedUnivariateSpline

    max_diff = 0.0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(2, 73))
        ys = np.sort(rng.uniform(0.05, 0.95, size=n))
        ys = np.maximum.accumulate(ys + np.arange(n, dtype=np.float64) * 1e-9)
        xs = np.sin(3.0 * ys) + 0.15 * ys * ys
        k = min(3, n - 1)
        query = np.concatenate(
            [
                np.linspace(float(ys.min()), float(ys.max()), 24),
                np.asarray([ys.min() - 0.01, ys.max() + 0.01], dtype=np.float64),
            ]
        )
        mine = _interpolate_lane_xs(ys, xs, query)
        ref = InterpolatedUnivariateSpline(ys, xs, k=k)(query)
        diff = float(np.max(np.abs(mine - ref)))
        max_diff = max(max_diff, diff)
        assert diff <= 1e-6, f"seed={seed} n={n} k={k} diff={diff}"
    assert max_diff <= 1e-6
    print(f"SPLINE_VS_SCIPY_MAX_DIFF={max_diff:.6e}")


def test_decode_clrnet_scores_align_when_nms_survivor_drops():
    """One NMS survivor has >=2 xs but <2 sampled points; scores follow kept lanes."""
    pred = np.zeros((CLRNET_NUM_PRIORS, CLRNET_PRED_DIM), dtype=np.float64)
    pred[:, 0] = 5.0
    pred[:, 1] = -5.0

    # Bad survivor: offsets outside [0,1) so sampling yields no points.
    pred[0, 0] = 0.0
    pred[0, 1] = 3.0
    pred[0, 2] = 0.1
    pred[0, 3] = 0.5
    pred[0, 4] = 0.0
    pred[0, 5] = 0.3
    pred[0, 6:] = 1.5

    # Good survivor: valid horizontal-ish lane.
    pred[1, 0] = 0.0
    pred[1, 1] = 2.5
    pred[1, 2] = 0.2
    pred[1, 3] = 0.4
    pred[1, 4] = 0.0
    pred[1, 5] = 0.5
    pred[1, 6:] = 0.4

    lanes, scores = decode_clrnet_with_scores(pred, 1640, 590, 270)
    assert len(lanes) == 1
    assert len(scores) == 1
    expected = float(1.0 / (1.0 + np.exp(-2.5)))
    assert abs(scores[0] - expected) < 1e-9
    assert len(lanes[0]) >= 2


def test_cli_reads_non_ascii_image_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import cv2

    img_dir = tmp_path / "ảnh"
    img_dir.mkdir()
    img_path = img_dir / "frame.png"
    bgr = np.zeros((32, 48, 3), dtype=np.uint8)
    bgr[:] = (0, 128, 255)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    buf.tofile(str(img_path))

    roles = {
        "schema": "quan-lane-roles-for-integration-v1",
        "fallback_policy": {"activate": "test", "fail_closed": "test"},
        "roles": {
            "desktop_accuracy": {
                "model_id": "clrnet-r18",
                "onnx": str(tmp_path / "missing-clr.onnx"),
                "onnx_sha256": "a" * 64,
            },
            "fallback": {
                "model_id": "ufld-r18",
                "onnx": str(tmp_path / "missing-ufld.onnx"),
                "onnx_sha256": "b" * 64,
            },
        },
    }
    roles_path = tmp_path / "roles.json"
    roles_path.write_text(json.dumps(roles), encoding="utf-8")
    out_path = tmp_path / "out.jsonl"

    class FakeRuntime:
        sequence_id = "seq"

        @classmethod
        def from_roles(cls, *args, **kwargs):
            return cls()

        def infer(self, bgr_in, *, frame_id=None, timestamp_ns=None):
            assert bgr_in is not None and bgr_in.ndim == 3
            return {
                "schema": "lane-frame-v1",
                "frame_id": frame_id,
                "timestamp_ns": int(timestamp_ns),
                "image_wh": [int(bgr_in.shape[1]), int(bgr_in.shape[0])],
                "model": {
                    "model_id": "clrnet-r18",
                    "role": "desktop_accuracy",
                    "onnx_sha256": "0" * 64,
                    "provider": "none",
                    "fallback_reason": "test",
                },
                "status": "model_unavailable",
                "lanes": [],
                "domain_note": "test",
                "timing_ms": {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0},
            }

    monkeypatch.setattr("lane_runtime.LaneRuntime", FakeRuntime)
    rc = _run_cli(
        [
            "--images",
            str(img_dir),
            "--roles",
            str(roles_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 1
    assert rows[0]["image_wh"] == [48, 32]


def test_cli_video_timestamps_strictly_increasing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    roles = {
        "schema": "quan-lane-roles-for-integration-v1",
        "fallback_policy": {"activate": "test", "fail_closed": "test"},
        "roles": {
            "desktop_accuracy": {
                "model_id": "clrnet-r18",
                "onnx": str(tmp_path / "missing-clr.onnx"),
                "onnx_sha256": "a" * 64,
            },
            "fallback": {
                "model_id": "ufld-r18",
                "onnx": str(tmp_path / "missing-ufld.onnx"),
                "onnx_sha256": "b" * 64,
            },
        },
    }
    roles_path = tmp_path / "roles.json"
    roles_path.write_text(json.dumps(roles), encoding="utf-8")
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    out_path = tmp_path / "vid.jsonl"

    class FakeCap:
        def __init__(self):
            self._i = 0
            self._frames = [
                np.zeros((16, 20, 3), dtype=np.uint8),
                np.zeros((16, 20, 3), dtype=np.uint8),
                np.zeros((16, 20, 3), dtype=np.uint8),
            ]
            self._msec = [0.0, 5.0, 5.0]

        def isOpened(self):
            return True

        def get(self, prop):
            import cv2

            if prop == cv2.CAP_PROP_FPS:
                return 0.0
            if prop == cv2.CAP_PROP_POS_MSEC:
                idx = max(0, self._i - 1)
                return self._msec[min(idx, len(self._msec) - 1)]
            return 0.0

        def read(self):
            if self._i >= len(self._frames):
                return False, None
            frame = self._frames[self._i]
            self._i += 1
            return True, frame

        def release(self):
            return None

    class FakeRuntime:
        sequence_id = "seq"

        @classmethod
        def from_roles(cls, *args, **kwargs):
            return cls()

        def infer(self, bgr_in, *, frame_id=None, timestamp_ns=None):
            return {
                "schema": "lane-frame-v1",
                "frame_id": frame_id,
                "timestamp_ns": int(timestamp_ns),
                "image_wh": [int(bgr_in.shape[1]), int(bgr_in.shape[0])],
                "model": {
                    "model_id": "clrnet-r18",
                    "role": "desktop_accuracy",
                    "onnx_sha256": "0" * 64,
                    "provider": "none",
                    "fallback_reason": "test",
                },
                "status": "model_unavailable",
                "lanes": [],
                "domain_note": "test",
                "timing_ms": {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0},
            }

    monkeypatch.setattr("lane_runtime.LaneRuntime", FakeRuntime)
    monkeypatch.setattr("lane_runtime.cv2.VideoCapture", lambda *_a, **_k: FakeCap())
    rc = _run_cli(
        [
            "--video",
            str(video_path),
            "--roles",
            str(roles_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 3
    stamps = [r["timestamp_ns"] for r in rows]
    assert stamps[0] == 0
    assert stamps[1] == int(5.0 * 1e6)
    assert stamps[2] == stamps[1] + 1
    assert stamps[0] < stamps[1] < stamps[2]

def test_ort_preload_once_and_cuda_fallback_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """preload_dlls once per process; warn when CUDA is available but session is on CPU."""
    calls = {"preload": 0}

    class FakeSession:
        def __init__(self, *args, **kwargs):
            self._providers = ["CPUExecutionProvider"]

        def get_providers(self):
            return list(self._providers)

        def get_inputs(self):
            class I:
                name = "input"
                shape = [1, 3, 320, 800]

            return [I()]

        def run(self, *_args, **_kwargs):
            return [np.zeros((1, 192, 78), dtype=np.float32)]

    class FakeOrt:
        @staticmethod
        def preload_dlls():
            calls["preload"] += 1

        @staticmethod
        def get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        @staticmethod
        def InferenceSession(*args, **kwargs):
            return FakeSession()

    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)
    LR._ORT_DLLS_PRELOADED = False

    onnx_a = tmp_path / "a.onnx"
    onnx_b = tmp_path / "b.onnx"
    onnx_a.write_bytes(b"fake-a")
    onnx_b.write_bytes(b"fake-b")
    import hashlib
    from lane_runtime import ClrnetLane

    sha_a = hashlib.sha256(b"fake-a").hexdigest()
    sha_b = hashlib.sha256(b"fake-b").hexdigest()
    b1 = ClrnetLane(onnx_a, sha_a, role="desktop_accuracy")
    b2 = ClrnetLane(onnx_b, sha_b, role="desktop_accuracy")
    assert b1.provider == "CPUExecutionProvider"
    assert b2.provider == "CPUExecutionProvider"
    assert calls["preload"] == 1
    err = capsys.readouterr().err
    assert err.count("lane runtime: CUDA EP requested but session runs on CPUExecutionProvider") == 2

