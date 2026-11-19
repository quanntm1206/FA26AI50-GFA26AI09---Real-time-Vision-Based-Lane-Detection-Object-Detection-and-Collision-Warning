"""Put the phone-prototype model files (downloaded from Google Drive ADAS/data/packages/phone_proto_20261110/models/) into the
Android asset folders of this repository and check every sha256 against MODELS_SHA256.json. Models are not in git (weights, size,
BDD100K research licence).
  python scripts/phone/install_proto_models.py --from <folder with the downloaded files>
Exit 1 if a file is missing or a hash differs."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "apps" / "android" / "app" / "src"
MANIFEST = REPO / "apps" / "android" / "MODELS_SHA256.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, required=True)
    a = ap.parse_args()
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = 0
    for name, e in doc["files"].items():
        src, dst = a.src / name, APP / e["asset_dir"] / name
        if not src.is_file():
            print(f"MISSING {name}"); bad += 1; continue
        if sha256(src) != e["sha256"]:
            print(f"SHA MISMATCH {name}"); bad += 1; continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"ok {name} -> {dst.relative_to(REPO)}")
    print("all model files installed" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
