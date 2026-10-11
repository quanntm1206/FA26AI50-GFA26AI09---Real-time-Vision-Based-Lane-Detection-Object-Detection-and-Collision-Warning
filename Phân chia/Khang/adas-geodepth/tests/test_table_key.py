from pathlib import Path

from geodepth.data import table


def test_load_table_reads_the_requested_type_probs_run(monkeypatch):
    requested = []

    def fake_run_path(key):
        requested.append(key)
        return Path(key)

    def fake_read(path):
        if Path(path).parts[0] == "objects_run":
            return [{"object_id": "a"}]
        return [{"object_id": "a", "head": "car", "probs": {"low": 1.0}}]

    monkeypatch.setattr(table, "run_path", fake_run_path)
    monkeypatch.setattr(table, "read_jsonl", fake_read)
    rows = table.load_table(type_probs_key="type_probs_min24_run")
    assert requested == ["objects_run", "type_probs_min24_run"] and rows[0]["type_probs"] == {"low": 1.0}
