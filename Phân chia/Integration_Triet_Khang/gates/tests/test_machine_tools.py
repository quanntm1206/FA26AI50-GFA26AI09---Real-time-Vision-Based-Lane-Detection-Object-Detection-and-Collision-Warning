"""machine/: pack setup, result building (fake Ultralytics metrics), per-machine submission + gate, merge into Triết."""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG / "machine"), str(PKG / "gates")]
import gate_handoff  # noqa: E402
import setup_pack  # noqa: E402
import submission_tools as ST  # noqa: E402
from common import BDD_CLASSES, SEG_CLASSES, role_models, role_vt_models  # noqa: E402


def _zip(tmp: Path, stem: str, root: str, sha_override: str | None = None, names: tuple[str, ...] = ("a",)) -> Path:
    z = tmp / f"{stem}.zip"
    with zipfile.ZipFile(z, "w") as f:
        for split in ("train", "val"):
            f.writestr(f"{root}/images/{split}/a.jpg", b"x")
            f.writestr(f"{root}/labels/{split}/a.txt", "0 0.1 0.1 0.2 0.1 0.2 0.2\n")
        f.writestr(f"{root}/data_template.yaml", "path: __DATASET_ROOT__\ntrain: images/train\nval: images/val\nnames:\n"
                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
        f.writestr(f"{root}/PACK_MANIFEST.json", json.dumps({"counts": {"train": 1, "val": 1}}))
    sha = sha_override or hashlib.sha256(z.read_bytes()).hexdigest()
    z.with_suffix(".zip.sha256.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    return z


def _registry(tmp: Path, monkeypatch, insseg_sha: str, det_sha: str | None = None) -> None:
    reg = json.loads(setup_pack.REGISTRY.read_text(encoding="utf-8"))
    reg["packs"]["bdd100k_insseg_yolo_v1"]["sha256"] = insseg_sha
    if det_sha:
        reg["packs"]["bdd100k_det_yolo_v2"]["sha256"] = det_sha
    p = tmp / "registry.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    monkeypatch.setattr(setup_pack, "REGISTRY", p)


def test_registry_pins_built_insseg_pack():
    reg = json.loads(setup_pack.REGISTRY.read_text(encoding="utf-8"))["packs"]["bdd100k_insseg_yolo_v1"]
    assert reg["sha256"] == "a9e7505614cf46cd4305d325f3c2ade1e5f50e494308ba04f2fa8cdf42d562bf" and "DERIVED" in reg["label_source"]


def test_setup_pack_extracts_and_is_idempotent(tmp_path, monkeypatch):
    z = _zip(tmp_path, "bdd100k_insseg_yolo_v1", "bdd100k_insseg_yolo")
    _registry(tmp_path, monkeypatch, hashlib.sha256(z.read_bytes()).hexdigest())
    y = setup_pack.setup(z, tmp_path / "ds")
    assert y.read_text(encoding="utf-8").startswith("path: ") and "__DATASET_ROOT__" not in y.read_text(encoding="utf-8")
    assert setup_pack.setup(z, tmp_path / "ds") == y


def test_setup_pack_rejects_unregistered_sha_and_corruption(tmp_path, monkeypatch):
    z = _zip(tmp_path, "bdd100k_det_yolo_v2", "bdd100k_det_yolo")
    _registry(tmp_path, monkeypatch, "PENDING_PACK_BUILD", det_sha="ab" * 32)   # zip sidecar != registered sha
    with pytest.raises(SystemExit, match="registered"):
        setup_pack.setup(z, tmp_path / "ds")
    other = tmp_path / "x"
    other.mkdir()
    z2 = _zip(other, "bdd100k_insseg_yolo_v1", "bdd100k_insseg_yolo", sha_override="00" * 32)
    _registry(tmp_path, monkeypatch, "PENDING_PACK_BUILD")  # sidecar trusted -> actual zip sha mismatches it
    with pytest.raises(SystemExit, match="mismatch"):
        setup_pack.setup(z2, tmp_path / "ds2")


def test_setup_pack_refuses_invalid_v1_pack(tmp_path):
    z = _zip(tmp_path, "bdd100k_det_yolo_v1", "bdd100k_det_yolo")
    with pytest.raises(SystemExit, match="INVALID"):
        setup_pack.setup(z, tmp_path / "ds")


def test_setup_pack_refuses_pack_missing_classes(tmp_path, monkeypatch):
    """The v1 failure mode: a class of data_template.yaml has no training box -> refuse before any training."""
    z = _zip(tmp_path, "bdd100k_det_yolo_v2", "bdd100k_det_yolo", names=("pedestrian", "car"))
    _registry(tmp_path, monkeypatch, "PENDING_PACK_BUILD", det_sha=hashlib.sha256(z.read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match="1:car"):
        setup_pack.setup(z, tmp_path / "ds")


def test_setup_pack_never_reuses_unverified_folder(tmp_path, monkeypatch):
    z = _zip(tmp_path, "bdd100k_insseg_yolo_v1", "bdd100k_insseg_yolo")
    _registry(tmp_path, monkeypatch, hashlib.sha256(z.read_bytes()).hexdigest())
    stale = tmp_path / "ds" / "bdd100k_insseg_yolo"
    stale.mkdir(parents=True)                                     # e.g. a folder copied/symlinked from an older pack
    with pytest.raises(SystemExit, match="move that folder away"):
        setup_pack.setup(z, tmp_path / "ds")


def test_train_handoff_refuses_unverified_data_and_foreign_runs(tmp_path):
    th = pytest.importorskip("train_handoff")
    root = tmp_path / "bdd100k_det_yolo"
    root.mkdir()
    (root / "data.yaml").write_text("x", encoding="utf-8")
    zp = tmp_path / "bdd100k_det_yolo_v2.zip"
    zp.with_suffix(".zip.sha256.json").write_text(json.dumps({"sha256": "ab" * 32}), encoding="utf-8")
    args = ["--model", "yolov10s", "--data", str(root / "data.yaml"), "--pack-zip", str(zp), "--out", str(tmp_path / "res")]
    with pytest.raises(SystemExit, match="not set up from"):
        th.main(args)
    (root / ".pack_sha256").write_text("ab" * 32, encoding="utf-8")
    res = tmp_path / "res"
    res.mkdir()
    (res / "result_yolov10s_seed17.json").write_text(json.dumps({"dataset_pack_sha256": "cd" * 32}), encoding="utf-8")
    with pytest.raises(SystemExit, match="trained on another pack"):
        th.main(args)
    (res / "result_yolov10s_seed17.json").unlink()
    (res / "runs" / "yolov10s_seed17").mkdir(parents=True)        # old run dir without a pack marker
    with pytest.raises(SystemExit, match="was not trained on"):
        th.main(args)


def _metric(v):
    return SimpleNamespace(map50=v, map=v / 2, mp=v, mr=v, maps=[v / 2] * 10)


def test_build_result_matches_gate_schemas(tmp_path):
    th = pytest.importorskip("train_handoff")
    best = tmp_path / "best.pt"
    best.write_bytes(b"w")
    env = {"python": "3.11.9", "torch": "2.11.0+cu128", "ultralytics": "8.4.171", "cuda_available": True, "gpu": "X"}
    common = dict(smoke=False, overrides={}, pretrained_sha=None, data_yaml="d", pack_sha="ab" * 32, best=best,
                  params={"params": 1, "gflops": 1.0, "params_fused": 1, "gflops_fused": 1.0}, speed={}, train_s=1.0, env=env)
    det = SimpleNamespace(box=SimpleNamespace(**vars(_metric(0.6)), ap_class_index=list(range(10))))
    r = th.build_result(model="yolo11s", name="yolo11s_seed17", metrics=det, names=dict(enumerate(BDD_CLASSES)), **common)
    assert r["schema"] == "object-rv2-result-v1" and set(r["metrics_val"]["per_class_mAP50_95"]) == set(BDD_CLASSES)
    seg = SimpleNamespace(box=_metric(0.6), seg=_metric(0.5), ap_class_index=list(range(8)))
    r2 = th.build_result(model="yolo11s-seg", name="yolo11s-seg_seed17", metrics=seg, names=dict(enumerate(SEG_CLASSES)), **common)
    from common import schema_errors
    assert schema_errors(r2, "seg_result_v1") == []
    assert set(r2["metrics_val"]["per_class_mask_mAP50_95"]) == set(SEG_CLASSES)


def _fake_results(base: Path, machine: str) -> Path:
    """Copy the synthetic Triết fixture results that belong to this machine into a results dir (+ a smoke file to ignore)."""
    fx = PKG / "gates" / "fixtures" / "example_pass" / "triet"
    res = base / f"results_{machine}"
    res.mkdir(parents=True)
    det, seg = role_models(machine)
    for m in det:
        (res / f"result_{m}_seed17.json").write_bytes((fx / "detection" / f"result_{m}_seed17.json").read_bytes())
    for m in seg:
        (res / f"result_{m}_seed17.json").write_bytes((fx / "segmentation" / f"result_{m}_seed17.json").read_bytes())
    for m in role_vt_models(machine):
        (res / f"result_{m}_seed17.json").write_bytes((fx / "vehicle_type" / f"result_{m}_seed17.json").read_bytes())
    (res / f"result_{(det + seg)[0]}_seed17_smoke.json").write_text(json.dumps({"smoke": True}), encoding="utf-8")
    return res


@pytest.fixture
def det_pack_registered(tmp_path, monkeypatch):
    """Register the fixture's det pack sha so DET-01 can PASS (the real v2 sha is PENDING until the pack is built)."""
    import common
    fx = PKG / "gates" / "fixtures" / "example_pass" / "triet" / "detection" / "result_yolov10s_seed17.json"
    reg = json.loads(common.REGISTRY_FILE.read_text(encoding="utf-8"))
    reg["packs"]["bdd100k_det_yolo_v2"]["sha256"] = json.loads(fx.read_text(encoding="utf-8"))["dataset_pack_sha256"]
    import common as _c
    for m in _c.VT_MODELS:
        vt = fx.parents[1] / "vehicle_type" / f"result_{m}_seed17.json"
        reg["packs"][_c.vt_head(m)["pack_registry_key"]]["sha256"] = json.loads(vt.read_text(encoding="utf-8"))["dataset_pack_sha256"]
    p = tmp_path / "registry_gate.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    monkeypatch.setattr(common, "REGISTRY_FILE", p)


@pytest.mark.parametrize("machine", ["machine_1_light", "machine_2_medium", "machine_3_heavy"])
def test_machine_submission_gate(tmp_path, machine, det_pack_registered):
    env = PKG / "gates" / "fixtures" / "example_pass" / "triet" / "env" / "gate_env.json"
    sub = ST.make(machine, _fake_results(tmp_path, machine), env, tmp_path / f"handoff_{machine}", "test")
    rep = gate_handoff.run(machine, sub)
    st = {r["req"]: r["status"] for r in rep["results"]}
    assert st["ART-01"] == "PASS" and st["DET-01"] == "PASS" and st["DET-02"] == "PASS"
    assert ("SEG-01" in st) == bool(role_models(machine)[1])          # light machine has no segmentation REQs
    assert not list(sub.rglob("*_smoke.json"))


def test_merge_three_machines_into_triet(tmp_path, det_pack_registered):
    env = PKG / "gates" / "fixtures" / "example_pass" / "triet" / "env" / "gate_env.json"
    subs = [ST.make(m, _fake_results(tmp_path, m), env, tmp_path / f"handoff_{m}", "test")
            for m in ("machine_1_light", "machine_2_medium", "machine_3_heavy")]
    out = ST.merge(subs, env, tmp_path / "triet_run", "test")
    st = {r["req"]: r["status"] for r in gate_handoff.run("triet", out)["results"]}
    assert st["ART-01"] == "PASS" and st["DET-01"] == "PASS"
    assert st["TRK-01"] == st["OUT-01"] == st["RT-01"] == "PENDING"   # Triết still has to add tracking/tracks/latency
    assert len(list((out / "env" / "machines").glob("*.json"))) == 3


def test_base_branch_has_no_machine():
    assert json.loads((PKG / "machine" / "THIS_MACHINE.json").read_text(encoding="utf-8"))["machine"] in (
        None, "machine_1_light", "machine_2_medium", "machine_3_heavy")


def test_setup_pack_classification_pack(tmp_path, monkeypatch):
    z = tmp_path / "vehicle_type_cls_v1.zip"
    with zipfile.ZipFile(z, "w") as f:
        for sp in ("train", "val"):
            for c in ("sedan", "suv"):
                f.writestr(f"vehicle_type_cls/{sp}/{c}/a.jpg", b"x")
        f.writestr("vehicle_type_cls/PACK_MANIFEST.json", json.dumps({"schema": "vehicle-type-cls-pack-v1",
                   "counts": {f"{sp}/{c}": 1 for sp in ("train", "val") for c in ("sedan", "suv")}}))
    sha = hashlib.sha256(z.read_bytes()).hexdigest()
    z.with_suffix(".zip.sha256.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    reg = json.loads(setup_pack.REGISTRY.read_text(encoding="utf-8"))
    reg["packs"]["vehicle_type_cls_v1"]["sha256"] = sha
    p = tmp_path / "r.json"
    p.write_text(json.dumps(reg), encoding="utf-8")
    monkeypatch.setattr(setup_pack, "REGISTRY", p)
    root = setup_pack.setup(z, tmp_path / "ds")
    assert root.name == "vehicle_type_cls" and (root / ".pack_sha256").read_text(encoding="utf-8") == sha
    assert setup_pack.setup(z, tmp_path / "ds") == root               # idempotent reuse of the verified folder
