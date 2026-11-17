"""MANIFEST.json for docs/reports/final/report_inputs (README_CHO_QUAN.md 'Cach nop'): path, sha256, bytes for every file.
  python scripts/report/make_report_inputs_manifest.py [--root docs/reports/final/report_inputs] [--check]
--check recomputes and exits 1 on any mismatch or missing file."""
import argparse, datetime, hashlib, json, sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="docs/reports/final/report_inputs"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(); root = Path(a.root); man = root / "MANIFEST.json"
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    if a.check:
        m = json.loads(man.read_text(encoding="utf-8")); bad = [e["path"] for e in m["files"] if not (root / e["path"]).is_file() or sha256(root / e["path"]) != e["sha256"]]
        print(json.dumps({"files": len(m["files"]), "bad": bad})); return 1 if bad else 0
    out = {"generated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"), "root": a.root,
           "files": [{"path": p.relative_to(root).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size} for p in files]}
    man.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8"); print(json.dumps({"files": len(files)})); return 0


if __name__ == "__main__":
    sys.exit(main())
