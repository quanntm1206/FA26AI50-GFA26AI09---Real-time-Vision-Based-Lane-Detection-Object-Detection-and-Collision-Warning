import pytest
from geodepth.io import new_run_dir, read_jsonl, write_json, write_jsonl


def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1}, {"b": [1.5, None]}]
    write_jsonl(tmp_path / "x.jsonl", rows)
    assert read_jsonl(tmp_path / "x.jsonl") == rows


def test_run_dir_write_once(tmp_path):
    d = new_run_dir(tmp_path, "exp")
    assert d.is_dir() and d.name.endswith("_exp")
    write_json(d / "m.json", {"x": 1})
    with pytest.raises(FileExistsError):
        write_json(d / "m.json", {"x": 2})
