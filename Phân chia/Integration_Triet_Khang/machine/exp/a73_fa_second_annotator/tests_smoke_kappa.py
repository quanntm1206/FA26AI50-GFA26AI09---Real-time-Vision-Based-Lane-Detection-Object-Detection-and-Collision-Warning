"""Smoke: kappa on synthetic agreement."""
from pathlib import Path
import json, tempfile, csv, subprocess, sys

HERE = Path(__file__).resolve().parent

def test_kappa_perfect(tmp_path: Path):
    private = [
        {"clip_id": "C0000", "llm_label": {"label": "FALSE"}},
        {"clip_id": "C0001", "llm_label": {"label": "TRUE_HAZARD"}},
        {"clip_id": "C0002", "llm_label": {"label": "FALSE"}},
        {"clip_id": "C0003", "llm_label": {"label": "UNCLEAR"}},
    ]
    mp = tmp_path / "map.json"
    mp.write_text(json.dumps(private), encoding="utf-8")
    hum = tmp_path / "human.csv"
    with hum.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "label", "category", "notes"])
        w.writeheader()
        for p in private:
            w.writerow({"clip_id": p["clip_id"], "label": p["llm_label"]["label"], "category": "", "notes": ""})
    out = tmp_path / "kappa.json"
    subprocess.check_call([sys.executable, str(HERE / "score_kappa.py"), "--human-labels", str(hum), "--map", str(mp), "--out", str(out)])
    k = json.loads(out.read_text(encoding="utf-8"))
    assert abs(k["kappa"] - 1.0) < 1e-9

if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        test_kappa_perfect(Path(d))
        print("smoke_ok")
