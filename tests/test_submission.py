import json

from geodepth.integration.submission import build_manifest, merge_track_rows


def test_manifest_lists_every_file_with_sha(tmp_path):
    (tmp_path / "fusion").mkdir()
    (tmp_path / "fusion" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.json").write_text("old", encoding="utf-8")
    m = build_manifest(tmp_path, run_id="r1", author="Khang", git_revision="abc1234", created_utc="2026-10-08T00:00:00Z")
    assert m["role"] == "khang" and list(m["files"]) == ["fusion/a.json"] and len(m["files"]["fusion/a.json"]) == 64


def test_merge_prefixes_track_ids_by_sequence():
    rows = merge_track_rows({"0000": [{"track_id": "7", "timestamp_ns": 1}], "0001": [{"track_id": "7", "timestamp_ns": 2}]})
    assert [r["track_id"] for r in rows] == ["0000:7", "0001:7"]
