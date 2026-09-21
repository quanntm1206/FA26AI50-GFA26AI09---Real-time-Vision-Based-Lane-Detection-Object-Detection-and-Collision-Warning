import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.audit_lane_legal_candidate_leakage import audit_candidate_leakage


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _scene(path: Path, *, offset: int = 0, color: str = "white") -> None:
    image = Image.new("RGB", (320, 180), (90, 150, 210))
    draw = ImageDraw.Draw(image)
    draw.polygon(((30, 180), (130, 70), (190, 70), (290, 180)), fill=(55, 55, 55))
    draw.line((95 + offset, 180, 145 + offset, 75), fill=color, width=6)
    draw.line((225 + offset, 180, 175 + offset, 75), fill="yellow", width=6)
    image.save(path)


def test_audit_flags_scene_cluster_overlap_without_image_guessing(tmp_path: Path) -> None:
    _scene(tmp_path / "a.jpg")
    _scene(tmp_path / "b.jpg", offset=25)
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(
        manifest,
        [
            {"image_id": "a", "image_path": "a.jpg", "proposed_split": "train", "scene_cluster": "scene-1"},
            {"image_id": "b", "image_path": "b.jpg", "proposed_split": "val", "scene_cluster": "scene-1"},
        ],
    )

    report = audit_candidate_leakage(manifest, tmp_path, tmp_path / "report.json")

    assert report["status"] == "FAIL"
    assert report["reason_counts"]["SCENE_CLUSTER_OVERLAP"] == 1


def test_audit_flags_cross_split_visual_near_duplicate(tmp_path: Path) -> None:
    _scene(tmp_path / "a.jpg")
    _scene(tmp_path / "b.png")
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(
        manifest,
        [
            {"image_id": "a", "image_path": "a.jpg", "proposed_split": "train", "scene_cluster": "scene-a"},
            {"image_id": "b", "image_path": "b.png", "proposed_split": "test", "scene_cluster": "scene-b"},
        ],
    )

    report = audit_candidate_leakage(manifest, tmp_path, tmp_path / "report.json", max_dhash_distance=8)

    assert report["status"] == "FAIL"
    assert report["reason_counts"]["VISUAL_NEAR_DUPLICATE"] == 1
    assert report["pairs"][0]["first_image_path"] == "a.jpg"
    assert report["pairs"][0]["second_image_path"] == "b.png"
    assert (tmp_path / "report.csv").is_file()
    assert Path(report["pair_contact_sheet"]).is_file()


def test_audit_passes_distinct_splits(tmp_path: Path) -> None:
    _scene(tmp_path / "a.jpg")
    Image.new("RGB", (320, 180), "black").save(tmp_path / "b.jpg")
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(
        manifest,
        [
            {"image_id": "a", "image_path": "a.jpg", "proposed_split": "train", "scene_cluster": "scene-a"},
            {"image_id": "b", "image_path": "b.jpg", "proposed_split": "val", "scene_cluster": "scene-b"},
        ],
    )

    report = audit_candidate_leakage(manifest, tmp_path, tmp_path / "report.json", max_dhash_distance=2)

    assert report["status"] == "PASS"
    assert report["cross_split_pair_count"] == 0


def test_audit_reads_images_from_unicode_windows_paths(tmp_path: Path) -> None:
    data_root = tmp_path / "Đồ án"
    data_root.mkdir()
    _scene(data_root / "a.jpg")
    manifest = data_root / "manifest.jsonl"
    _write_manifest(
        manifest,
        [{"image_id": "a", "image_path": "a.jpg", "proposed_split": "train", "scene_cluster": "scene-a"}],
    )

    report = audit_candidate_leakage(manifest, data_root, data_root / "report.json")

    assert report["status"] == "PASS"
