"""addendum 75c: copy the Lyne-ADAS L1 pipeline sources + bundled models (commit 09da6dc, MIT) byte-for-byte into apps/android/lynebench.

The copied files are not committed (gitignored); this script + the pinned commit make the module reproducible. Excluded: UI, CameraX
(CameraController / FrameAnalyzer / FrameConverter), sensors, recording, startup, pipeline/AdasController, audio alerts, CrashReporter,
IntrinsicsReader, CalibrationStore (Android-only parts the video harness does not use).

  python scripts/ext75/lynebench_sync.py --src F:/ext75/Lyne-ADAS
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

COMMIT = "09da6dc762e6364ada2c5d7a1a3458cee5bd9ad0"
PKG = Path("app/src/main/java/com/lyne/adas/l1")
DIRS = ["fusion", "inference", "config", "perf"]
FILES = ["calibration/CameraGeometry.kt", "calibration/CameraIntrinsics.kt", "calibration/MountEstimator.kt",
         "logging/Log.kt", "logging/AccuracyLogger.kt", "logging/RovixEventWriter.kt", "logging/RangeCheck.kt",
         "camera/ImageBuffers.kt", "camera/FrameStats.kt", "camera/CameraHealthMonitor.kt", "alerts/MutePolicy.kt"]
MODELS = Path("app/src/main/assets/models")
ROOT = Path(__file__).resolve().parents[2]
DST = ROOT / "apps/android/lynebench/src/main"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan(src: Path) -> list[tuple[Path, Path]]:
    out = []
    for d in DIRS:
        out += [(f, DST / "java/com/lyne/adas/l1" / d / f.name) for f in sorted((src / PKG / d).glob("*.kt"))]
    out += [(src / PKG / f, DST / "java/com/lyne/adas/l1" / f) for f in FILES]
    out += [(f, DST / "assets/models" / f.name) for f in sorted((src / MODELS).iterdir()) if f.is_file()]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    a = ap.parse_args(argv)
    head = (a.src / ".git/HEAD").read_text().strip()
    ref = (a.src / ".git" / head[5:]).read_text().strip() if head.startswith("ref: ") else head
    if ref != COMMIT:
        print(f"source at {ref}, expected {COMMIT}", file=sys.stderr)
        return 2
    manifest = {}
    for s, d in plan(a.src):
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s, d)
        manifest[str(d.relative_to(DST)).replace("\\", "/")] = sha(d)
    shutil.copyfile(a.src / "LICENSE", DST / "assets/LYNE_LICENSE")
    (ROOT / "apps/android/lynebench/lyne_manifest.json").write_text(json.dumps({"commit": COMMIT, "files": manifest}, indent=1), encoding="utf-8")
    print(json.dumps({"commit": COMMIT, "files": len(manifest)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
