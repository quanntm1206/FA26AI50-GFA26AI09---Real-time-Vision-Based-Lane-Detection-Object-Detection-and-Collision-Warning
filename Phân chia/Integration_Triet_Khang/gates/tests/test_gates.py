"""Gate tests: synthetic PASS submissions must be READY; each targeted corruption must flip exactly the intended REQ.
Run: python -m pytest -q gates/tests
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

GATES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GATES))
import gate_handoff  # noqa: E402
import make_fixtures  # noqa: E402
from common import PACKAGE, THRESHOLDS, load_json  # noqa: E402
from jsonschema_lite import validate  # noqa: E402

_PACKS = load_json(PACKAGE / "protocol" / "dataset_registry_v1.json")["packs"]
PENDING_PACK = _PACKS["bdd100k_insseg_yolo_v1"]["sha256"] == "PENDING_PACK_BUILD"
PENDING_DET_PACK = _PACKS["bdd100k_det_yolo_v2"]["sha256"] == "PENDING_PACK_BUILD"
PENDING_VT_PACK = any(_PACKS[k]["sha256"] == "PENDING_PACK_BUILD" for k in ("car_type_cls_v2", "truck_type_cls_v2"))


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("fx") / "pass"
    make_fixtures.main(["--out", str(root)])
    return root


def _copy(base: Path, role: str, tmp_path: Path) -> Path:
    dst = tmp_path / role
    shutil.copytree(base / role, dst)
    return dst


def _status(report: dict) -> dict:
    return {r["req"]: r["status"] for r in report["results"]}


def _rehash(sub: Path, role: str) -> None:
    (sub / "manifest.json").unlink()
    make_fixtures.manifest(sub, role)


def _edit_jsonl(path: Path, fn) -> None:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    fn(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _edit_json(path: Path, fn) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    fn(d)
    path.write_text(json.dumps(d), encoding="utf-8")


@pytest.mark.parametrize("role", ["triet", "khang", "integration"])
def test_synthetic_pass_fixture(base, role):
    st = _status(gate_handoff.run(role, base / role))
    expected_not_pass = (({"SEG-01"} if PENDING_PACK else set()) | ({"DET-01"} if PENDING_DET_PACK else set())
                         | ({"VTC-01"} if PENDING_VT_PACK else set())) if role == "triet" else set()
    assert {k for k, v in st.items() if v != "PASS"} == expected_not_pass, st


def test_empty_submission_is_pending_not_crash(tmp_path):
    for role in ("triet", "khang", "integration"):
        rep = gate_handoff.run(role, tmp_path)
        assert rep["overall"] == "INCOMPLETE"
        assert set(_status(rep).values()) == {"PENDING"}


def test_tampered_file_fails_art(base, tmp_path):
    sub = _copy(base, "khang", tmp_path)
    (sub / "fusion" / "distance_eval.json").write_text("{}", encoding="utf-8")
    assert _status(gate_handoff.run("khang", sub))["ART-01"] == "FAIL"


def test_unlisted_file_fails_art(base, tmp_path):
    sub = _copy(base, "khang", tmp_path)
    (sub / "extra.txt").write_text("x", encoding="utf-8")
    assert _status(gate_handoff.run("khang", sub))["ART-01"] == "FAIL"


def test_wrong_ultralytics_and_smoke_fail_det(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)
    _edit_json(sub / "detection" / "result_yolov8s_seed17.json", lambda d: d["environment"].update(ultralytics="8.3.0"))
    _edit_json(sub / "detection" / "result_yolo11s_seed17.json", lambda d: d.update(smoke=True))
    _rehash(sub, "triet")
    st = _status(gate_handoff.run("triet", sub))
    assert st["DET-01"] == "FAIL" and st["ART-01"] == "PASS"


def test_missing_model_is_pending(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)
    (sub / "detection" / "result_yolov10s_seed17.json").unlink()
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["DET-01"] == "PENDING"


def test_letterbox_bbox_and_contact_point_fail_out(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)

    def bad(rows):
        rows[0]["detections"][0]["bbox_xyxy_px"] = [600, 380, 1500, 470]   # x2 beyond 1280 px image
        rows[1]["detections"][0]["contact_point_px"] = [0.0, 0.0]
    _edit_jsonl(sub / "tracks" / "yolov10s" / "track_frames.jsonl", bad)
    _rehash(sub, "triet")
    st = _status(gate_handoff.run("triet", sub))
    assert st["OUT-01"] == "FAIL"


def test_zero_timing_fails_out(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)
    _edit_jsonl(sub / "tracks" / "yolov10s" / "track_frames.jsonl",
                lambda rows: [r.update(timing_ms={"preprocess": 0, "inference": 0, "postprocess": 0, "tracking": 0}) for r in rows])
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["OUT-01"] == "FAIL"


def test_seg_without_masks_fails_out03(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)

    def strip(rows):
        for r in rows:
            for d in r["detections"]:
                d["mask"], d["mask_source"] = None, "none"
    _edit_jsonl(sub / "tracks" / "yolo11s-seg" / "track_frames.jsonl", strip)
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["OUT-03"] == "FAIL"


def test_unstable_track_ids_fail_out02(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)

    def churn(rows):
        for i, r in enumerate(rows):
            for d in r["detections"]:
                if d["track_id"]:
                    d["track_id"] = f"{d['track_id']}_{i}"
    _edit_jsonl(sub / "tracks" / "yolov10s" / "track_frames.jsonl", churn)
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["OUT-02"] == "FAIL"


def test_latency_over_budget_fails_and_non4060_is_provisional(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)
    _edit_json(sub / "env" / "gate_env.json", lambda d: d["info"].update(gpu_name="NVIDIA GeForce RTX 5060 Ti"))
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["RT-01"] == "PROVISIONAL"
    _edit_json(sub / "latency" / "latency.json", lambda d: d["models"]["yolov8s"]["total"].update(p95=THRESHOLDS["model_total_p95_ms_max"] + 1))
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["RT-01"] == "FAIL"


def test_fusion_fail_closed_rules(base, tmp_path):
    sub = _copy(base, "khang", tmp_path)

    def bad(rows):
        rows[2]["depth_age_ms"] = 500.0                       # stale depth but depth cues still used
        rows[3]["fused"].update(range_longitudinal_m=None, range_sigma_m=None, reason_codes=[])  # abstain w/o reason
        rows[4]["risk"].update(in_ego_path=None, level="warning")  # warning without ego-path evidence
        rows[5]["timestamp_ns"] = rows[4]["timestamp_ns"]      # non-increasing per-track history
    _edit_jsonl(sub / "fusion" / "track_range_risk.jsonl", bad)
    _rehash(sub, "khang")
    rep = gate_handoff.run("khang", sub)
    fus = next(r for r in rep["results"] if r["req"] == "FUS-02")
    assert fus["status"] == "FAIL"
    text = " ".join(fus["details"])
    for needle in ("stale", "without reason_codes", "fail-closed", "strictly increasing"):
        assert needle in text, needle


def test_uncited_size_prior_fails(base, tmp_path):
    sub = _copy(base, "khang", tmp_path)
    _edit_json(sub / "fusion" / "size_prior_v1.json", lambda d: d["classes"]["car"].update(citation=""))
    _rehash(sub, "khang")
    st = _status(gate_handoff.run("khang", sub))
    assert st["FUS-01"] == "FAIL" and st["FUS-03"] == "FAIL"  # FUS-03 pins the prior sha


def test_parallel_runtime_and_cpu_lane_fail_int01(base, tmp_path):
    sub = _copy(base, "integration", tmp_path)

    def bad(d):
        d["runs"]["parallel"]["throughput_fps"] = 24.0
        d["backend_info"]["lane_clrnet_onnx"]["onnx_providers_active"] = ["CPUExecutionProvider"]
    _edit_json(sub / "parallel" / "parallel_D.json", bad)
    _rehash(sub, "integration")
    rep = gate_handoff.run("integration", sub)
    r = next(x for x in rep["results"] if x["req"] == "INT-01")
    assert r["status"] == "FAIL" and any("CPU fallback" in d for d in r["details"])


def test_contract_schemas_are_supported_and_fixtures_valid(base):
    for p in (PACKAGE / "contracts").glob("*.schema.json"):
        validate({}, load_json(p))  # raises on unsupported keywords
    row = json.loads((base / "triet" / "tracks" / "yolo11s-seg" / "track_frames.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert validate(row, load_json(PACKAGE / "contracts" / "track_frame_v1.schema.json")) == []


def test_requirements_doc_mirrors_registry_and_thresholds():
    doc = (PACKAGE / "REQUIREMENTS.md").read_text(encoding="utf-8")
    from checks import REGISTRY
    for reqs in REGISTRY.values():
        for req, _ in reqs:
            assert req in doc, req
    for key, val in THRESHOLDS.items():
        assert re.search(rf"`{key}`\s*\|\s*`?{re.escape(str(val))}`?", doc), key


def test_gate_never_overwrites_report(base, tmp_path):
    out = tmp_path / "r.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        gate_handoff.main(["--role", "khang", "--submission", str(base / "khang"), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == "{}"  # untouched


def test_machine_assignment_covers_each_model_once():
    from checks import REGISTRY
    from common import DET_MODELS, SEG_MODELS, VT_MODELS
    ma = load_json(PACKAGE / "protocol" / "machine_assignment_v1.json")["machines"]
    trained = [m for mach in ma.values() for m in mach["train"]]
    assert sorted(trained) == sorted(DET_MODELS + SEG_MODELS + VT_MODELS)
    known = {req for reqs in REGISTRY.values() for req, _ in reqs}
    assert {r for mach in ma.values() for r in mach["requirements"]} <= known
    assert list(ma)[:3] == ["machine_1_light", "machine_2_medium", "machine_3_heavy"]
    rv2 = PACKAGE.parents[1] / "object_rv2"
    if rv2.is_dir():  # inside the repo; the standalone zip has no object_rv2/ next to it
        for name in list(ma)[:3]:
            assert (rv2 / name).is_dir(), name


def _registry_with_det_sha(tmp_path: Path, monkeypatch, sha: str) -> None:
    import common
    reg = load_json(common.REGISTRY_FILE)
    reg["packs"]["bdd100k_det_yolo_v2"]["sha256"] = sha
    p = tmp_path / "registry.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    monkeypatch.setattr(common, "REGISTRY_FILE", p)


def test_det01_requires_registered_det_pack(base, tmp_path, monkeypatch):
    """Results trained on another pack (e.g. the INVALID v1 without pedestrian/motorcycle/bicycle) must FAIL DET-01."""
    sub = _copy(base, "triet", tmp_path)
    used = load_json(sub / "detection" / "result_yolov10s_seed17.json")["dataset_pack_sha256"]
    _registry_with_det_sha(tmp_path, monkeypatch, used)
    assert _status(gate_handoff.run("triet", sub))["DET-01"] == "PASS"
    _registry_with_det_sha(tmp_path, monkeypatch, "f" * 64)
    st = _status(gate_handoff.run("triet", sub))
    assert st["DET-01"] == "FAIL" and st["ART-01"] == "PASS"
    _registry_with_det_sha(tmp_path, monkeypatch, "PENDING_PACK_BUILD")
    assert _status(gate_handoff.run("triet", sub))["DET-01"] == "PENDING"


def test_registry_marks_det_v1_invalid():
    v1, v2 = _PACKS["bdd100k_det_yolo_v1"], _PACKS["bdd100k_det_yolo_v2"]
    assert v1["status"].startswith("INVALID") and v2["instances_train_val"]["pedestrian"] > 100000
    proto = load_json(PACKAGE / "protocol" / "train_protocol_v1.json")["detection"]["dataset_pack"]
    assert proto["registry_key"] == "bdd100k_det_yolo_v2" and "49948bc8" not in json.dumps(proto["registry_key"])


def test_vtc01_checks_per_class_accuracy_and_pack(base, tmp_path, monkeypatch):
    import common
    sub = _copy(base, "triet", tmp_path)
    reg = load_json(common.REGISTRY_FILE)
    for m in common.VT_MODELS:
        used = load_json(sub / "vehicle_type" / f"result_{m}_seed17.json")["dataset_pack_sha256"]
        reg["packs"][common.vt_head(m)["pack_registry_key"]]["sha256"] = used
    p = tmp_path / "reg_vt.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    monkeypatch.setattr(common, "REGISTRY_FILE", p)
    assert _status(gate_handoff.run("triet", sub))["VTC-01"] == "PASS"
    f = sub / "vehicle_type" / "result_yolo11s-cls-car_seed17.json"
    _edit_json(f, lambda d: d["metrics_val"]["per_class_accuracy"].pop("tall"))
    _rehash(sub, "triet")
    st = _status(gate_handoff.run("triet", sub))
    assert st["VTC-01"] == "FAIL" and st["ART-01"] == "PASS"


def test_v1_single_classifier_result_no_longer_counts(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)
    _edit_json(sub / "vehicle_type" / "result_yolo11s-cls-car_seed17.json", lambda d: d.update(schema="vehicle-type-result-v1"))
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["VTC-01"] == "FAIL"


def test_frozen_detection_protocol_sha():
    """Finished detection results record this sha; any edit of train_protocol_v1.json would FAIL their DET-01."""
    from common import PROTOCOL, sha256
    assert sha256(PROTOCOL) == "3f9e68ada796bffcafae2dc1180a441e4285d36035299a63f7c85714644bd042"


def test_vehicle_type_field_in_tracks_is_checked(base, tmp_path):
    sub = _copy(base, "triet", tmp_path)
    f = sub / "tracks" / "yolov10s" / "track_frames.jsonl"
    def bad(rows):
        for r in rows:
            for d in r["detections"]:
                if d["label"] == "car" and d.get("vehicle_type"):
                    d["vehicle_type"]["label"] = "articulated_truck"      # a car-head result can never be a truck type
    _edit_jsonl(f, bad)
    _rehash(sub, "triet")
    assert _status(gate_handoff.run("triet", sub))["OUT-01"] == "FAIL"
