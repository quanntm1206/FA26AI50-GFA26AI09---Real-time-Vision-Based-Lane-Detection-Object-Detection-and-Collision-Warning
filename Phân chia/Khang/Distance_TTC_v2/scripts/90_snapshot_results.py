"""Copy the result files listed in protocols/inputs.json ("snapshot") from outputs/ into the committed results/ folder.

  python scripts/90_snapshot_results.py [--check]

Writes results/MANIFEST.json (path, bytes, sha256). --check only verifies that results/ matches outputs/ (no copy).
outputs/ stays gitignored; results/ is what a fresh clone has, and dtt.config.latest_run falls back to it."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PINS_PATH, RESULTS_DIR, load_config, path_of


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = path_of(cfg, "outputs")
    snap = json.loads(PINS_PATH.read_text(encoding="utf-8"))["snapshot"]
    manifest, bad = [], []
    for folder, files in snap.items():
        for f in files:
            src, dst = out / folder / f, RESULTS_DIR / folder / f
            if args.check:
                if not dst.exists() or (src.exists() and sha(src) != sha(dst)):
                    bad.append(str(dst.relative_to(RESULTS_DIR)))
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest.append(
                dict(
                    path=str(dst.relative_to(RESULTS_DIR)).replace("\\", "/"),
                    bytes=dst.stat().st_size,
                    sha256=sha(dst),
                )
            )
    if args.check:
        print("results/ matches outputs/" if not bad else f"MISMATCH: {bad}")
        sys.exit(1 if bad else 0)
    (RESULTS_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    print(
        f"{len(manifest)} files, {sum(m['bytes'] for m in manifest) / 1e6:.1f} MB -> {RESULTS_DIR}"
    )


if __name__ == "__main__":
    main()
