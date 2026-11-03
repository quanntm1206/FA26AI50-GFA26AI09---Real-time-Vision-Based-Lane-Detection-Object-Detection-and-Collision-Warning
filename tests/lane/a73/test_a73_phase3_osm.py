import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import requests


SPEC = importlib.util.spec_from_file_location(
    "a73_phase2_osm", Path(__file__).resolve().parents[3] / "scripts/lane/a73_phase2_osm.py"
)
osm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(osm)


def split_csv(path, n=204):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "source", "lat", "lon", "frame_file"])
        writer.writeheader()
        for i in range(n):
            writer.writerow({"split": "eval", "source": "A73", "lat": "10.8", "lon": "106.8",
                             "frame_file": f"session/{i:06d}.jpg"})


def test_overpass_stops_immediately_on_429(tmp_path, monkeypatch):
    split = tmp_path / "split.csv"
    split_csv(split)
    calls = []

    class TooMany:
        status_code = 429

        def raise_for_status(self):
            raise requests.HTTPError("429 Too Many Requests", response=self)

    monkeypatch.setattr(osm.requests, "post", lambda *a, **k: calls.append((a, k)) or TooMany())
    result = osm.run(SimpleNamespace(split=split, out=tmp_path / "osm"))
    assert len(calls) == 1
    assert result["failed_batches"][0]["batch"] == 0
    assert result["matched_within_40m"] == 0


def test_overpass_waits_at_least_ten_seconds_between_requests(tmp_path, monkeypatch):
    split = tmp_path / "split.csv"
    split_csv(split)
    calls, sleeps = [], []

    class OK:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": []}

    monkeypatch.setattr(osm.requests, "post", lambda *a, **k: calls.append((a, k)) or OK())
    monkeypatch.setattr(osm.time, "sleep", sleeps.append)
    osm.run(SimpleNamespace(split=split, out=tmp_path / "osm"))
    assert len(calls) == 3
    assert sleeps == [10, 10]
