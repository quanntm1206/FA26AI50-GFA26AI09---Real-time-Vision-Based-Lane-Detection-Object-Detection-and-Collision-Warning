"""D4 blurred pack and train_d4 list/yaml/OOM. Synthetic images only; YOLO is monkeypatched."""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(PKG / "dataset" / "a73"),
    str(PKG / "machine" / "exp"),
    str(PKG / "machine"),
]

import a73_d4_pack as PACK  # noqa: E402
import a73_d4_pack_subset as SUB  # noqa: E402
import a73_silver_v3 as SV  # noqa: E402
import train_d4 as TD  # noqa: E402
from a73_human_pack import label_filename  # noqa: E402
from a73_silver_pack import BDD_10  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jpeg(path: Path, image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))
    return _sha(path)


def _manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")


def _json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def _decode(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    assert image is not None
    return image


def test_pack_refuses_and_lists_frames(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    human_ff = "sessA/h.jpg"
    silver_ff = "sessA/s.jpg"
    missing_ff = "sessA/missing.jpg"
    human = tmp_path / "H"
    silver = tmp_path / "S"
    anon_h = tmp_path / "AH"
    anon_s = tmp_path / "AS"
    _json(human / "frames.json", {"frames": {
        human_ff: {"group": "sessA", "fold": "A"},
        missing_ff: {"group": "sessA", "fold": "A"},
    }})
    _json(human / "folds.json", {"A": ["sessA"], "B": []})
    _json(silver / "frames.json", [{
        "stem": SV.frame_stem(silver_ff),
        "frame_file": silver_ff,
        "session_group": "sessA",
        "image_wh": [8, 8],
        "n_labels": 0,
        "n_ignore": 0,
        "excluded_from_folds": ["B"],
    }])
    (human / "labels").mkdir(parents=True)
    (silver / "labels").mkdir(parents=True)
    (silver / "ignore").mkdir(parents=True)
    digest = _jpeg(anon_h / "images" / human_ff, np.zeros((8, 8, 3), np.uint8))
    _jpeg(anon_s / "images" / silver_ff, np.full((8, 8, 3), 7, np.uint8))
    _manifest(anon_h / "manifest.jsonl", [{"frame_file": human_ff, "out_sha256": digest}])
    _manifest(anon_s / "manifest.jsonl", [{"frame_file": silver_ff, "out_sha256": "f" * 64}])
    rfs = tmp_path / "rfs.txt"
    rfs.write_text("a.jpg\n", encoding="utf-8", newline="\n")
    out = tmp_path / "PACK"
    with pytest.raises(SystemExit) as exc:
        PACK.main([
            "--human", str(human), "--silver", str(silver),
            "--anon-h", str(anon_h), "--anon-s", str(anon_s),
            "--bdd-rfs-list", str(rfs), "--out", str(out),
        ])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert missing_ff in err
    assert silver_ff in err
    assert not out.exists()


def test_resize_long_side_and_ignore_fill_only_inside_boxes(monkeypatch: pytest.MonkeyPatch):
    seen = {}
    real = cv2.resize

    def spy(image, size, interpolation=None):
        seen["interpolation"] = interpolation
        return real(image, size, interpolation=interpolation)

    monkeypatch.setattr(PACK.cv2, "resize", spy)
    wide = np.zeros((40, 80, 3), np.uint8)
    resized, scale_x, scale_y = PACK.resize_long_side(wide, 20)
    assert resized.shape == (10, 20, 3)
    assert scale_x == pytest.approx(0.25)
    assert scale_y == pytest.approx(0.25)
    assert seen["interpolation"] == cv2.INTER_AREA
    small = np.zeros((8, 16, 3), np.uint8)
    same, sx, sy = PACK.resize_long_side(small, 100)
    assert same.shape == small.shape and sx == 1.0 and sy == 1.0

    image = np.zeros((8, 8, 3), np.uint8)
    image[:, :] = (0, 0, 0)
    image[0:2, :] = (255, 255, 255)
    original = image.copy()
    masked = PACK.apply_ignore_mask(image, [[4, 4, 8, 8]])
    assert np.array_equal(image, original)
    colour = np.round(original.reshape(-1, 3).astype(np.float64).mean(axis=0)).astype(np.uint8)
    assert np.array_equal(masked[4:8, 4:8], np.broadcast_to(colour, (4, 4, 3)))
    assert np.array_equal(masked[0:4, :], original[0:4, :])
    assert np.array_equal(masked[:, 0:4], original[:, 0:4])
    assert not np.array_equal(masked[4:8, 4:8], original[4:8, 4:8])


def _pack_tree(tmp_path: Path, *, long_side: int, zip_pack: bool) -> Path:
    h_a = "sessA/h.jpg"
    h_b = "sessB/h.jpg"
    s_a = "sessA/s.jpg"
    s_b = "sessB/s.jpg"
    s_free = "free/s.jpg"
    human = tmp_path / "H"
    silver = tmp_path / "S"
    anon_h = tmp_path / "AH"
    anon_s = tmp_path / "AS"
    _json(human / "frames.json", {"frames": {
        h_a: {"group": "sessA", "fold": "A", "image_wh": [80, 40]},
        h_b: {"group": "sessB", "fold": "B", "image_wh": [8, 8]},
    }})
    _json(human / "folds.json", {"A": ["sessA"], "B": ["sessB"], "frame_counts": {"A": 1, "B": 1}})
    stored_exclusion = {s_a: ["B"], s_b: ["A"], s_free: ["A"]}
    silver_rows = []
    for frame_file, group in ((s_a, "sessA"), (s_b, "sessB"), (s_free, "free")):
        silver_rows.append({
            "stem": SV.frame_stem(frame_file),
            "frame_file": frame_file,
            "session_group": group,
            "image_wh": [32, 32],
            "n_labels": 1,
            "n_ignore": 1 if frame_file == s_a else 0,
            "excluded_from_folds": stored_exclusion[frame_file],
        })
    _json(silver / "frames.json", silver_rows)
    label = "2 0.500000 0.500000 0.250000 0.250000\n"
    for frame_file in (h_a, h_b):
        path = human / "labels" / label_filename(frame_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(label, encoding="utf-8", newline="\n")
    for frame_file in (s_a, s_b, s_free):
        stem = SV.frame_stem(frame_file)
        (silver / "labels").mkdir(parents=True, exist_ok=True)
        (silver / "labels" / (stem + ".txt")).write_text(label, encoding="utf-8", newline="\n")
        ignore = [[0, 0, 16, 16]] if frame_file == s_a else []
        _json(silver / "ignore" / (stem + ".json"), ignore)
    rows_h = []
    for frame_file, image in (
        (h_a, np.full((40, 80, 3), 30, np.uint8)),
        (h_b, np.full((8, 8, 3), 40, np.uint8)),
    ):
        rows_h.append({"frame_file": frame_file, "out_sha256": _jpeg(anon_h / "images" / frame_file, image)})
    _manifest(anon_h / "manifest.jsonl", rows_h)
    rows_s = []
    ignore_image = np.zeros((32, 32, 3), np.uint8)
    ignore_image[:, :] = (10, 20, 30)
    ignore_image[0:8, 0:8] = (200, 10, 10)
    for frame_file, image in (
        (s_a, ignore_image),
        (s_b, np.full((16, 8, 3), 5, np.uint8)),
        (s_free, np.full((8, 16, 3), 9, np.uint8)),
    ):
        rows_s.append({"frame_file": frame_file, "out_sha256": _jpeg(anon_s / "images" / frame_file, image)})
    _manifest(anon_s / "manifest.jsonl", rows_s)
    rfs = tmp_path / "train_rfs.txt"
    rfs.write_text("subdir/a.jpg\nb.jpg\na.jpg\n", encoding="utf-8", newline="\n")
    out = tmp_path / "PACK"
    argv = [
        "--human", str(human), "--silver", str(silver),
        "--anon-h", str(anon_h), "--anon-s", str(anon_s),
        "--bdd-rfs-list", str(rfs), "--long-side", str(long_side), "--out", str(out),
    ]
    if zip_pack:
        argv.append("--zip")
    assert PACK.main(argv) == 0
    return out


def test_pack_layout_resize_mask_and_train_items(tmp_path: Path):
    out = _pack_tree(tmp_path, long_side=20, zip_pack=True)
    human = _decode(out / "images" / "h" / "sessA__h.jpg")
    assert max(human.shape[:2]) == 20
    assert human.shape == (10, 20, 3)
    free = _decode(out / "images" / "s" / "free__s.jpg")
    assert free.shape == (8, 16, 3)
    plain = (out / "images" / "s" / "sessA__s.jpg").read_bytes()
    masked = (out / "images" / "s_maskon" / "sessA__s.jpg").read_bytes()
    assert plain != masked
    label = "2 0.500000 0.500000 0.250000 0.250000\n"
    assert (out / "labels" / "h" / "sessA__h.txt").read_text(encoding="utf-8") == label
    assert (out / "labels" / "s" / "sessA__s.txt").read_text(encoding="utf-8") == label
    assert (out / "labels" / "s_maskon" / "sessA__s.txt").read_text(encoding="utf-8") == label
    assert (out / "bdd_rfs_names.txt").read_text(encoding="utf-8") == "a.jpg\nb.jpg\na.jpg\n"
    index = json.loads((out / "pack_index.json").read_text(encoding="utf-8"))
    assert index["schema"] == "d4-pack-v1"
    assert index["folds"] == {"A": ["sessA"], "B": ["sessB"]}
    by_s = {row["stem"]: row["excluded_from_folds"] for row in index["silver"]}
    assert by_s["sessA__s"] == ["B"]
    assert by_s["sessB__s"] == ["A"]
    # "free" is not a fold group; the stored list is what the pack must copy.
    assert by_s["free__s"] == ["A"]
    side = json.loads((out / "pack_index.json.sha256.json").read_text(encoding="utf-8"))
    assert side["sha256"] == _sha(out / "pack_index.json")
    h_a, s_a = PACK.train_items(index, "A", True)
    h_a2, s_a2 = PACK.train_items(index, "A", False)
    assert (h_a, s_a) == (h_a2, s_a2)
    assert h_a == ["sessA__h"]
    assert s_a == ["sessA__s"]
    assert "free__s" not in s_a
    assert "sessB__h" not in h_a and "sessB__s" not in s_a
    h_b, s_b = PACK.train_items(index, "B", False)
    assert h_b == ["sessB__h"]
    assert "sessA__h" not in h_b and "sessA__s" not in s_b
    assert "sessB__s" in s_b and "free__s" in s_b
    assert PACK.silver_subdir(True) == "s_maskon"
    assert PACK.silver_subdir(False) == "s"
    zip_path = Path(str(out) + ".zip")
    zip_meta = json.loads(Path(str(out) + ".zip.sha256.json").read_text(encoding="utf-8"))
    assert zip_meta["sha256"] == _sha(zip_path)
    assert zip_meta["bytes"] == zip_path.stat().st_size
    assert zip_meta["counts"]["human"] == 2
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.infolist()
        assert all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist())


def _recipe(mask: bool, seed: int = 17) -> dict:
    return {
        "epochs": 12,
        "lr0": 0.002,
        "imgsz": 960,
        "batch": 16,
        "patience": 5,
        "optimizer": "SGD",
        "seed": seed,
        "deterministic": True,
        "h_repeat": 10,
        "s_repeat": 2,
        "ignore_mask": mask,
    }


def _fake_pack(root: Path) -> Path:
    pack = root / "pack"
    pack.mkdir()
    (pack / "bdd_rfs_names.txt").write_text("a.jpg\nb.jpg\na.jpg\n", encoding="utf-8", newline="\n")
    index = {
        "schema": "d4-pack-v1",
        "folds": {"A": ["gA"], "B": ["gB"]},
        "human": [
            {"stem": "hA", "group": "gA", "fold": "A"},
            {"stem": "hB", "group": "gB", "fold": "B"},
        ],
        "silver": [
            {"stem": "sA", "group": "gA", "excluded_from_folds": ["B"]},
            {"stem": "sB", "group": "gB", "excluded_from_folds": ["A"]},
            {"stem": "sX", "group": "gX", "excluded_from_folds": []},
        ],
        "counts": {"human": 2, "silver": 3, "bdd_rfs": 3},
    }
    raw = json.dumps(index, indent=2) + "\n"
    (pack / "pack_index.json").write_text(raw, encoding="utf-8", newline="\n")
    side = {"file": "pack_index.json", "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()}
    (pack / "pack_index.json.sha256.json").write_text(json.dumps(side) + "\n", encoding="utf-8", newline="\n")
    for row in index["human"]:
        stem = row["stem"]
        (pack / "images" / "h").mkdir(parents=True, exist_ok=True)
        (pack / "labels" / "h").mkdir(parents=True, exist_ok=True)
        (pack / "images" / "h" / ("%s.jpg" % stem)).write_bytes(b"img-h-" + stem.encode())
        (pack / "labels" / "h" / ("%s.txt" % stem)).write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8", newline="\n")
    for row in index["silver"]:
        stem = row["stem"]
        for split in ("s", "s_maskon"):
            (pack / "images" / split).mkdir(parents=True, exist_ok=True)
            (pack / "labels" / split).mkdir(parents=True, exist_ok=True)
            (pack / "images" / split / ("%s.jpg" % stem)).write_bytes(("img-%s-" % split).encode() + stem.encode())
            (pack / "labels" / split / ("%s.txt" % stem)).write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8", newline="\n")
    return pack


def _jobs(path: Path, mask: bool) -> None:
    job = {
        "id": "d4_foldA_s17_maskon" if mask else "d4_foldA_s17_maskoff",
        "fold": "A",
        "recipe": _recipe(mask),
    }
    path.write_text(json.dumps({"jobs": [job]}) + "\n", encoding="utf-8", newline="\n")


def _patch_side(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TD, "environment", lambda: {"python": "3.11", "gpu": "cpu"})
    monkeypatch.setattr(TD, "pip_freeze_sha256", lambda: "pipsha")
    monkeypatch.setattr(TD, "gpu_name", lambda: "TestGPU")
    monkeypatch.setattr(TD, "git_commit", lambda: "abc123")


def _names():
    return {i: name for i, name in enumerate(BDD_10)}


def test_train_list_yaml_and_refuses_existing_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack = _fake_pack(tmp_path)
    bdd = tmp_path / "bdd"
    jobs = tmp_path / "jobs.json"
    _jobs(jobs, True)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent-weights")
    calls = []

    class Fake:
        def __init__(self, weights):
            calls.append(("init", str(weights)))
            self.names = _names()

        def train(self, **kwargs):
            calls.append(("train", kwargs))
            if not kwargs.get("resume"):
                weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
                weights.mkdir(parents=True, exist_ok=True)
                (weights / "best.pt").write_bytes(b"best")
                (weights / "last.pt").write_bytes(b"last")
            return self

        def val(self, **kwargs):
            calls.append(("val", kwargs))
            box = SimpleNamespace(map50=0.5, map=0.25, mp=0.4, mr=0.3, maps=[0.1] * 10, ap_class_index=[2])
            return SimpleNamespace(box=box)

    monkeypatch.setattr(TD, "load_yolo", Fake)
    _patch_side(monkeypatch)
    out = tmp_path / "results" / "job"
    assert TD.main([
        "--job", "d4_foldA_s17_maskon",
        "--jobs", str(jobs),
        "--pack", str(pack),
        "--bdd", str(bdd),
        "--parent", str(parent),
        "--out", str(out),
    ]) == 0
    lines = (out / "train_list.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 + 10 * 1 + 2 * 2
    assert lines[:3] == [
        "%s/images/train/a.jpg" % bdd.as_posix(),
        "%s/images/train/b.jpg" % bdd.as_posix(),
        "%s/images/train/a.jpg" % bdd.as_posix(),
    ]
    assert lines.count("%s/images/h/hA.jpg" % pack.as_posix()) == 10
    assert lines.count("%s/images/s_maskon/sA.jpg" % pack.as_posix()) == 2
    assert lines.count("%s/images/s_maskon/sX.jpg" % pack.as_posix()) == 2
    assert not any("hB" in line or "sB" in line for line in lines)
    assert not any("/images/s/" in line for line in lines)
    text = (out / "data.yaml").read_text(encoding="utf-8")
    assert text.startswith("train: %s\n" % (out / "train_list.txt").as_posix())
    assert "val: %s/images/val\n" % bdd.as_posix() in text
    assert "nc: 10\n" in text
    for i, name in enumerate(BDD_10):
        assert "  %d: %s\n" % (i, name) in text
    train_kw = next(item[1] for item in calls if item[0] == "train")
    val_kw = next(item[1] for item in calls if item[0] == "val")
    assert train_kw["epochs"] == 12 and train_kw["lr0"] == 0.002 and train_kw["imgsz"] == 960
    assert train_kw["batch"] == 16 and train_kw["patience"] == 5 and train_kw["optimizer"] == "SGD"
    assert train_kw["seed"] == 17 and train_kw["deterministic"] is True and train_kw["workers"] == 4
    assert "fraction" not in train_kw
    assert val_kw["split"] == "val"
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["schema"] == "object-rv2-result-v1"
    assert result["smoke"] is False
    assert result["experiment"] == {
        "name": "d4",
        "job": "d4_foldA_s17_maskon",
        "fold_train": "A",
        "fold_test": "B",
        "ignore_mask": True,
        "h_repeat": 10,
        "s_repeat": 2,
        "n_train_lines": 17,
        "n_h": 1,
        "n_s": 2,
        "classes": None,
    }
    assert "classes" not in train_kw and "classes" not in val_kw
    assert result["dataset_pack_sha256"] == json.loads((pack / "pack_index.json.sha256.json").read_text(encoding="utf-8"))["sha256"]
    assert result["parent_best_pt_sha256"] == _sha(parent)
    assert result["best_pt"]["sha256"] == hashlib.sha256(b"best").hexdigest()
    assert result["gpu"] == "TestGPU" and result["git_commit"] == "abc123"
    assert result["pip_freeze_sha256"] == "pipsha"
    assert result["overrides"] == {}
    assert result["metrics_val"]["mAP50"] == pytest.approx(0.5)
    off_lines, _, _ = TD.compose_train_lines(pack, bdd, "A", False, 10, 2)
    assert any(line.endswith("/images/s/sA.jpg") for line in off_lines)
    assert all("s_maskon" not in line for line in off_lines)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        TD.main([
            "--job", "d4_foldA_s17_maskon",
            "--jobs", str(jobs),
            "--pack", str(pack),
            "--bdd", str(bdd),
            "--parent", str(parent),
            "--out", str(out),
        ])


def test_recipe_classes_subset_passed_to_train_and_val(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack = _fake_pack(tmp_path)
    bdd = tmp_path / "bdd"
    jobs = tmp_path / "jobs.json"
    seven = [0, 1, 2, 3, 4, 6, 7]
    recipe = dict(_recipe(True), classes=[7, 6, 4, 3, 2, 1, 0])
    jobs.write_text(json.dumps({"jobs": [{"id": "d4_foldA_s17_maskon", "fold": "A", "recipe": recipe}]}), encoding="utf-8")
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent-weights")
    calls = []

    class Fake:
        def __init__(self, weights):
            self.names = _names()

        def train(self, **kwargs):
            calls.append(("train", kwargs))
            weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"best")
            return self

        def val(self, **kwargs):
            calls.append(("val", kwargs))
            box = SimpleNamespace(map50=0.5, map=0.25, mp=0.4, mr=0.3, maps=[0.1] * 10, ap_class_index=[2])
            return SimpleNamespace(box=box)

    monkeypatch.setattr(TD, "load_yolo", Fake)
    _patch_side(monkeypatch)
    out = tmp_path / "results" / "job"
    assert TD.main(["--job", "d4_foldA_s17_maskon", "--jobs", str(jobs), "--pack", str(pack), "--bdd", str(bdd),
                    "--parent", str(parent), "--out", str(out)]) == 0
    train_kw = next(item[1] for item in calls if item[0] == "train")
    val_kw = next(item[1] for item in calls if item[0] == "val")
    assert train_kw["classes"] == seven and val_kw["classes"] == seven
    assert "nc: 10\n" in (out / "data.yaml").read_text(encoding="utf-8")
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["experiment"]["classes"] == seven


def test_recipe_model_yaml_builds_architecture_then_loads_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack = _fake_pack(tmp_path)
    bdd = tmp_path / "bdd"
    jobs = tmp_path / "jobs.json"
    recipe = dict(_recipe(True), model_yaml="yolov8s-p2.yaml", imgsz=1280)
    jobs.write_text(json.dumps({"jobs": [{"id": "w2_r2_foldA_s17", "fold": "A", "recipe": recipe}]}), encoding="utf-8")
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent-weights")
    calls = []

    class Fake:
        def __init__(self, weights):
            calls.append(("init", str(weights)))
            self.names = _names()

        def load(self, weights):
            calls.append(("load", weights))
            return self

        def train(self, **kwargs):
            calls.append(("train", kwargs))
            weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"best")
            return self

        def val(self, **kwargs):
            calls.append(("val", kwargs))
            box = SimpleNamespace(map50=0.5, map=0.25, mp=0.4, mr=0.3, maps=[0.1] * 10, ap_class_index=[2])
            return SimpleNamespace(box=box)

    monkeypatch.setattr(TD, "load_yolo", Fake)
    _patch_side(monkeypatch)
    out = tmp_path / "results" / "job"
    assert TD.main(["--job", "w2_r2_foldA_s17", "--jobs", str(jobs), "--pack", str(pack), "--bdd", str(bdd),
                    "--parent", str(parent), "--out", str(out)]) == 0
    assert calls[0] == ("init", "yolov8s-p2.yaml") and calls[1] == ("load", str(parent))
    assert next(c[1] for c in calls if c[0] == "train")["imgsz"] == 1280
    exp = json.loads((out / "result.json").read_text(encoding="utf-8"))["experiment"]
    assert exp["model_yaml"] == "yolov8s-p2.yaml"


def test_small_car_lines_selects_images_with_many_small_cars(tmp_path: Path):
    lab = tmp_path / "bdd" / "labels" / "train"
    lab.mkdir(parents=True)
    (lab / "many.txt").write_text("2 0.5 0.5 0.01 0.02\n2 0.4 0.5 0.01 0.03\n2 0.3 0.5 0.1 0.2\n", encoding="utf-8")
    (lab / "big.txt").write_text("2 0.5 0.5 0.1 0.2\n2 0.4 0.5 0.1 0.3\n", encoding="utf-8")
    (lab / "ped.txt").write_text("0 0.5 0.5 0.01 0.02\n0 0.4 0.5 0.01 0.02\n", encoding="utf-8")
    names = ["many.jpg", "many.jpg", "big.jpg", "ped.jpg", "nolabel.jpg"]
    out = TD.small_car_lines(tmp_path / "bdd", names, 2, 0.035, 2)
    assert out == ["%s/images/train/many.jpg" % (tmp_path / "bdd").as_posix()] * 2
    assert TD.small_car_lines(tmp_path / "bdd", names, 0, 0.035, 2) == []


def test_finalize_writes_result_from_existing_best_without_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack = _fake_pack(tmp_path)
    bdd = tmp_path / "bdd"
    jobs = tmp_path / "jobs.json"
    _jobs(jobs, True)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent-weights")
    calls = []

    class Fake:
        def __init__(self, weights):
            self.names = _names()

        def train(self, **kwargs):
            calls.append(("train", kwargs))
            raise AssertionError("finalize must not train")

        def val(self, **kwargs):
            calls.append(("val", kwargs))
            box = SimpleNamespace(map50=0.5, map=0.25, mp=0.4, mr=0.3, maps=[0.1] * 10, ap_class_index=[2])
            return SimpleNamespace(box=box)

    monkeypatch.setattr(TD, "load_yolo", Fake)
    _patch_side(monkeypatch)
    out = tmp_path / "results" / "job"
    argv = ["--job", "d4_foldA_s17_maskon", "--jobs", str(jobs), "--pack", str(pack), "--bdd", str(bdd),
            "--parent", str(parent), "--out", str(out), "--finalize", "--workers", "2"]
    with pytest.raises(SystemExit, match="finalize needs"):
        TD.main(argv)
    lines, _, _ = TD.compose_train_lines(pack, bdd, "A", True, 10, 2)
    (out / "weights").mkdir(parents=True)
    (out / "weights" / "best.pt").write_bytes(b"best")
    (out / "results.csv").write_text("epoch,x\n1,0\n2,0\n", encoding="utf-8")
    (out / "train_list.txt").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    TD.write_data_yaml(out / "data.yaml", out / "train_list.txt", bdd)
    assert TD.main(argv) == 0
    assert [c[0] for c in calls] == ["val"] and calls[0][1]["workers"] == 2
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["train_wall_s"] is None and result["finalized"]["epochs_in_results_csv"] == 2
    assert result["best_pt"]["sha256"] == hashlib.sha256(b"best").hexdigest()


@pytest.mark.parametrize("bad", [[], [1, 1], [10], [-1], ["car"], True, [True]])
def test_recipe_classes_rejects_bad_values(bad):
    with pytest.raises(SystemExit, match="bad recipe classes"):
        TD.recipe_classes({"classes": bad})
    assert TD.recipe_classes({}) is None and TD.recipe_classes({"classes": None}) is None


def test_oom_batch_plan_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert TD.next_oom_batch(16) == 12
    assert TD.next_oom_batch(12) == 8
    assert TD.next_oom_batch(8) is None
    assert TD.oom_batch_plan(16) == [16, 12, 8]
    assert TD.oom_batch_plan(20) == [20, 16, 12, 8]
    pack = _fake_pack(tmp_path)
    jobs = tmp_path / "jobs.json"
    _jobs(jobs, False)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    batches = []

    class Fake:
        def __init__(self, weights):
            self.names = _names()

        def train(self, **kwargs):
            batches.append(kwargs["batch"])
            if len(batches) == 1:
                raise RuntimeError("CUDA out of memory")
            weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"best2")
            return self

        def val(self, **kwargs):
            box = SimpleNamespace(map50=0.2, map=0.1, mp=0.1, mr=0.1, maps=[0.1] * 10, ap_class_index=[0])
            return SimpleNamespace(box=box)

    monkeypatch.setattr(TD, "load_yolo", Fake)
    _patch_side(monkeypatch)
    out = tmp_path / "oom"
    TD.train_d4(
        job_id="d4_foldA_s17_maskoff",
        jobs_path=jobs,
        pack=pack,
        bdd=tmp_path / "bdd",
        parent=parent,
        out=out,
        workers=4,
    )
    assert batches == [16, 12]
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["overrides"]["batch"] == {"protocol": 16, "used": 12, "reason": "CUDA OOM"}
    lines = (out / "train_list.txt").read_text(encoding="utf-8").splitlines()
    assert any(line.endswith("/images/s/sA.jpg") for line in lines)
    assert all("s_maskon" not in line for line in lines)


def test_smoke_sets_one_epoch_and_fraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack = _fake_pack(tmp_path)
    jobs = tmp_path / "jobs.json"
    _jobs(jobs, True)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"parent")
    seen = {}

    class Fake:
        def __init__(self, weights):
            self.names = _names()

        def train(self, **kwargs):
            seen.update(kwargs)
            weights = Path(kwargs["project"]) / kwargs["name"] / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"best")
            return self

        def val(self, **kwargs):
            box = SimpleNamespace(map50=0.0, map=0.0, mp=0.0, mr=0.0, maps=[0.0] * 10, ap_class_index=[])
            return SimpleNamespace(box=box)

    monkeypatch.setattr(TD, "load_yolo", Fake)
    _patch_side(monkeypatch)
    out = tmp_path / "smoke"
    TD.main([
        "--job", "d4_foldA_s17_maskon", "--jobs", str(jobs), "--pack", str(pack),
        "--bdd", str(tmp_path / "bdd"), "--parent", str(parent), "--out", str(out), "--smoke",
    ])
    assert seen["epochs"] == 1 and seen["fraction"] == 0.01
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["smoke"] is True


def _list_tails(lines: list[str], pack: Path) -> list[str]:
    prefix = pack.as_posix().rstrip("/") + "/"
    return [line[len(prefix):] if line.startswith(prefix) else line for line in lines]


def _subset_jobs(path: Path) -> None:
    doc = {
        "machines": {"m1_quan": {"fold": "A"}, "m2_friend": {"fold": "B"}},
        "jobs": [
            {"id": "d4_foldB_s17_maskon", "fold": "B", "machine": "m2_friend", "recipe": {"ignore_mask": True}},
            {"id": "d4_foldB_s17_maskoff", "fold": "B", "machine": "m2_friend", "recipe": {"ignore_mask": False}},
            {"id": "d4_foldA_s17_maskon", "fold": "A", "machine": "m1_quan", "recipe": {"ignore_mask": True}},
            {"id": "smoke_m2_friend", "machine": "m2_friend", "kind": "smoke"},
        ],
    }
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8", newline="\n")


def test_subset_train_list_matches_full_fold_and_refuses_missing(tmp_path: Path):
    jobs = tmp_path / "jobs.json"
    _subset_jobs(jobs)
    broken_root = tmp_path / "broken"
    broken_root.mkdir()
    broken = _fake_pack(broken_root)
    (broken / "images" / "h" / "hB.jpg").unlink()
    with pytest.raises(SystemExit, match="missing needed file: images/h/hB.jpg"):
        SUB.build_subset(broken, jobs, "m2_friend", tmp_path / "broken_out", zip_pack=False)

    full_root = tmp_path / "full"
    full_root.mkdir()
    full = _fake_pack(full_root)
    out = tmp_path / "d4_pack_foldB"
    summary = SUB.build_subset(full, jobs, "m2_friend", out, zip_pack=True)
    assert summary["machine"] == "m2_friend"
    assert summary["train_folds"] == ["B"]
    assert summary["excluded_categories"] == ["human_fold_A", "silver_excluded_from_B"]
    assert summary["file_counts"]["human_images"] == 1
    assert summary["file_counts"]["silver_s_images"] == 2
    assert summary["file_counts"]["silver_s_maskon_images"] == 2
    copied = [path for path in out.rglob("*") if path.is_file() and path.name != "subset_manifest.json"]
    assert summary["total_bytes"] == sum(path.stat().st_size for path in copied)
    assert summary["source_pack_sha256"] == json.loads((full / "pack_index.json.sha256.json").read_text(encoding="utf-8"))["sha256"]
    assert (out / "pack_index.json").read_bytes() == (full / "pack_index.json").read_bytes()
    assert (out / "pack_index.json.sha256.json").read_bytes() == (full / "pack_index.json.sha256.json").read_bytes()
    for rel in (
        "images/h/hB.jpg",
        "labels/h/hB.txt",
        "images/s/sB.jpg",
        "images/s/sX.jpg",
        "images/s_maskon/sB.jpg",
        "images/s_maskon/sX.jpg",
        "labels/s_maskon/sX.txt",
        "bdd_rfs_names.txt",
    ):
        assert (out / rel).is_file()
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == hashlib.sha256((full / rel).read_bytes()).hexdigest()
    for rel in ("images/h/hA.jpg", "labels/h/hA.txt", "images/s/sA.jpg", "labels/s/sA.txt",
                "images/s_maskon/sA.jpg", "labels/s_maskon/sA.txt"):
        assert not (out / rel).exists()
    bdd = tmp_path / "bdd"
    for mask in (True, False):
        full_lines, _, _ = TD.compose_train_lines(full, bdd, "B", mask, 10, 2)
        sub_lines, _, _ = TD.compose_train_lines(out, bdd, "B", mask, 10, 2)
        assert _list_tails(full_lines, full) == _list_tails(sub_lines, out)
    assert TD.dataset_pack_sha256(out) == TD.dataset_pack_sha256(full)
    (out / "images" / "h" / "hB.jpg").unlink()
    with pytest.raises(SystemExit, match="missing needed file: images/h/hB.jpg"):
        TD.compose_train_lines(out, bdd, "B", True, 10, 2)
    zip_path = Path(str(out) + ".zip")
    side = json.loads(Path(str(out) + ".zip.sha256.json").read_text(encoding="utf-8"))
    assert side["zip"] == zip_path.name
    assert side["bytes"] == zip_path.stat().st_size
    assert side["sha256"] == hashlib.sha256(zip_path.read_bytes()).hexdigest()
    assert side["counts"] == summary["file_counts"]
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.infolist()
        assert all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist())
