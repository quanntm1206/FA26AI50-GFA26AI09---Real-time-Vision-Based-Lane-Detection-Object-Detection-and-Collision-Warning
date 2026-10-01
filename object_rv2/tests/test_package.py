"""CPU-only tests for Object RV2 package logic (no GPU, no real dataset, no Ultralytics needed)."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "parallel_pipeline")]

import compare_results  # noqa: E402
import parallel_runner as pr  # noqa: E402
import setup_dataset  # noqa: E402

PROTOCOL = json.loads((ROOT / "common/protocol.json").read_text(encoding="utf-8"))
OFFICIAL_PARAMS_M = {"yolov10n": 2.3, "yolo11n": 2.6, "yolov8n": 3.2, "yolov10s": 7.2, "yolo11s": 9.4, "yolov8s": 11.2}


def test_machines_ordered_light_to_heavy_at_every_scale():
    machines = ["machine_1_light", "machine_2_medium", "machine_3_heavy"]
    for i in range(len(PROTOCOL["scales_order"])):
        params = [OFFICIAL_PARAMS_M[Path(PROTOCOL["machines"][m]["weights"][i]).stem] for m in machines]
        assert params == sorted(params) and len(set(params)) == 3


def test_protocol_has_no_test_split_and_same_hparams_for_all():
    assert PROTOCOL["dataset"]["test_used"] is False
    assert PROTOCOL["val"]["split"] == "val"
    assert PROTOCOL["train"]["seed"] == 17 and PROTOCOL["train"]["imgsz"] == 640


def make_pack(tmp: Path, n_train=3, n_val=2, corrupt=False) -> Path:
    z = tmp / "bdd100k_det_yolo_v1.zip"
    with zipfile.ZipFile(z, "w") as f:
        for split, n in (("train", n_train), ("val", n_val)):
            for i in range(n):
                f.writestr(f"bdd100k_det_yolo/images/{split}/{i}.jpg", b"jpg")
                if not (corrupt and split == "val" and i == 0):
                    f.writestr(f"bdd100k_det_yolo/labels/{split}/{i}.txt", "2 0.5 0.5 0.1 0.1\n")
        f.writestr("bdd100k_det_yolo/data_template.yaml", "path: __DATASET_ROOT__\ntrain: images/train\nval: images/val\n")
        f.writestr("bdd100k_det_yolo/PACK_MANIFEST.json", json.dumps({"counts": {"train": n_train, "val": n_val}}))
    (tmp / "bdd100k_det_yolo_v1.zip.sha256.json").write_text(json.dumps({"sha256": setup_dataset.sha256(z)}))
    return z


def test_setup_dataset_extracts_verifies_and_is_idempotent(tmp_path):
    z = make_pack(tmp_path)
    y = setup_dataset.setup(z, tmp_path / "ds")
    text = y.read_text()
    assert "__DATASET_ROOT__" not in text and "bdd100k_det_yolo" in text
    assert setup_dataset.setup(z, tmp_path / "ds") == y


def test_setup_dataset_rejects_hash_mismatch(tmp_path):
    z = make_pack(tmp_path)
    (tmp_path / "bdd100k_det_yolo_v1.zip.sha256.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="mismatch"):
        setup_dataset.setup(z, tmp_path / "ds")


def test_setup_dataset_rejects_missing_labels(tmp_path):
    z = make_pack(tmp_path, corrupt=True)
    with pytest.raises(SystemExit, match="val: expected"):
        setup_dataset.setup(z, tmp_path / "ds")


def fake_result(model: str, m: float, smoke=False) -> dict:
    return {"model": model, "smoke": smoke, "run_name": model + "_seed17", "params": int(OFFICIAL_PARAMS_M[model] * 1e6),
            "gflops": 6.5, "best_pt": {"bytes": 5_000_000, "path": "x"}, "environment": {"gpu": "test"}, "overrides": {},
            "metrics_val": {"mAP50": m + 0.2, "mAP50_95": m, "precision": 0.6, "recall": 0.5,
                            "per_class_mAP50_95": {"car": m + 0.1, "rider": m - 0.1}}}


def test_compare_results_reports_missing_and_ignores_smoke(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    for model, m in (("yolov10n", 0.30), ("yolo11n", 0.31)):
        (res / f"result_{model}.json").write_text(json.dumps(fake_result(model, m)))
    (res / "result_yolov8n_smoke.json").write_text(json.dumps(fake_result("yolov8n", 0.99, smoke=True)))
    rows = compare_results.build_rows(compare_results.load_results(res), None)
    assert [r["model"] for r in rows] == ["yolov10n", "yolo11n"]
    assert rows[0]["latency_p50_ms"] is None
    assert rows[0]["params_basis"] == "as_loaded"
    compare_results.write_outputs(rows, compare_results.load_results(res), tmp_path / "cmp")
    md = (tmp_path / "cmp/comparison.md").read_text()
    assert "Missing models: yolov10s, yolo11s, yolov8n, yolov8s" in md and "not measured" in md


def test_compare_results_prefers_fused_counts(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    r = fake_result("yolov10n", 0.3)
    r.update(params=2_775_520, gflops=8.8, params_fused=2_299_264, gflops_fused=6.76)
    (res / "result_yolov10n.json").write_text(json.dumps(r))
    row = compare_results.build_rows(compare_results.load_results(res), None)[0]
    assert row["params_M"] == 2.3 and row["gflops"] == 6.76 and row["params_basis"] == "fused"


def test_compare_results_rejects_duplicates(tmp_path):
    res = tmp_path / "results"
    (res / "a").mkdir(parents=True)
    (res / "b").mkdir()
    for sub in ("a", "b"):
        (res / sub / "result_yolov10n.json").write_text(json.dumps(fake_result("yolov10n", 0.3)))
    with pytest.raises(SystemExit, match="duplicate"):
        compare_results.load_results(res)


def dummy_backends():
    return [pr.dummy_backend("lane", 8), pr.dummy_backend("object", 10), pr.dummy_backend("depth", 25)]


def test_parallel_processes_every_frame_in_order_and_beats_sequential():
    frames = list(pr.frame_source(None, 30, dummy=True))
    import time
    t = time.perf_counter(); seq = pr.run_sequential(dummy_backends(), frames); ts = time.perf_counter() - t
    t = time.perf_counter(); par = pr.run_parallel(dummy_backends(), frames); tp = time.perf_counter() - t
    assert [r["frame_id"] for r in par] == list(range(30)) == [r["frame_id"] for r in seq]
    assert all(set(r["models"]) == {"lane", "object", "depth"} for r in par)
    assert tp < ts * 0.75  # GIL-releasing work overlaps; slowest model (25 ms) bounds throughput


def test_failing_model_is_fail_closed_not_dropped():
    def boom(_):
        raise RuntimeError("cuda oom")
    backends = [pr.dummy_backend("lane", 1), pr.Backend("object", boom)]
    out = pr.run_parallel(backends, list(pr.frame_source(None, 5, dummy=True)))
    assert len(out) == 5 and all(r["status"] == "degraded" and "OBJECT_ERROR" in r["reason_codes"] for r in out)


def test_stale_output_is_flagged():
    fr = pr.Frame(0, 0, None)  # captured at t=0 -> any fusion now is far older than 300 ms
    o = pr.Output("slow", 0, 1.0, done_ns=1)
    rec = pr.fuse(fr, [o], stale_ms=300.0)
    assert rec["reason_codes"] == ["SLOW_STALE"] and rec["status"] == "degraded"


def test_multirate_reuses_latest_output_and_marks_reuse():
    frames = list(pr.frame_source(None, 9, dummy=True))
    for runner in (pr.run_sequential, pr.run_parallel):
        out = runner(dummy_backends(), [pr.Frame(f.frame_id, 0, None) for f in frames], 300.0, 0.0, {"depth": 3})
        reused = [r["models"]["depth"]["reused"] for r in out]
        assert reused == [False, True, True] * 3
        assert all(r["models"]["depth"]["age_ms"] is not None for r in out)
        assert [r["frame_id"] for r in out] == list(range(9))


def test_pacing_holds_frames_to_camera_rate():
    import time
    frames = list(pr.frame_source(None, 10, dummy=True))
    t = time.perf_counter()
    pr.run_sequential([pr.dummy_backend("fast", 1)], frames, 300.0, fps=50.0)
    assert time.perf_counter() - t >= 9 / 50.0 * 0.95


def test_live_admission_control_drops_instead_of_queueing():
    slow = [pr.dummy_backend("slow", 40)]  # 25 fps capacity vs 100 fps camera
    frames = list(pr.frame_source(None, 40, dummy=True))
    for runner in (pr.run_sequential, pr.run_parallel):
        dropped: list[int] = []
        out = runner(slow, [pr.Frame(f.frame_id, 0, None) for f in frames], 300.0, 100.0, {}, 1, dropped)
        assert dropped and len(out) + len(dropped) == 40
        e2e = sorted(r["e2e_ms"] for r in out)
        assert e2e[len(e2e) // 2] < 150  # bounded latency instead of an ever-growing queue


def test_parallel_live_e2e_not_inflated_by_frame_wait():
    frames = [pr.Frame(i, 0, None) for i in range(15)]
    out = pr.run_parallel(dummy_backends(), frames, 300.0, 20.0, {}, 2, [])  # 50 ms period, slowest model 25 ms
    e2e = sorted(r["e2e_ms"] for r in out)
    assert e2e[len(e2e) // 2] < 40  # ~25 ms work; a fusion that waited for the next frame would show ~50 ms


def test_cli_dummy_writes_report_and_refuses_overwrite(tmp_path):
    out = tmp_path / "r.json"
    assert pr.main(["--dummy", "--frames", "20", "--warmup", "2", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["runs"]["parallel"]["frames"] == 20 and rep["speedup_throughput"] > 1.3
    assert rep["schema"] == "object-rv2-parallel-v3" and "e2e_ms_from_capture" in rep["runs"]["sequential"]
    with pytest.raises(SystemExit):
        pr.main(["--dummy", "--out", str(out)])
    with pytest.raises(SystemExit, match="unknown models"):
        pr.main(["--dummy", "--every", "nope=2", "--out", str(tmp_path / "x.json")])
