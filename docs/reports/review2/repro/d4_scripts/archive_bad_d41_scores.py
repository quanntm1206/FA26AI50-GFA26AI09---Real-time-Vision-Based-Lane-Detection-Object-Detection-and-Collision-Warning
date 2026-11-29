"""Move zeroed d41 scores/unjudged aside so score can rewrite them."""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path("/mnt/d/FA26AI71_d4/eval_d41")
STEMS = (
    "d41_foldA_s17_maskon",
    "d41_foldA_s29_maskon",
    "d41_foldA_s43_maskon",
)
REMAPS = ("off", "on", "rider-only")


def main() -> int:
    dest = ROOT / "scores_d41_zero_old"
    dest.mkdir(parents=True, exist_ok=True)
    uj_dest = ROOT / "unjudged_d41_zero_old"
    uj_dest.mkdir(parents=True, exist_ok=True)
    moved = []
    for stem in STEMS:
        for remap in REMAPS:
            src = ROOT / "scores" / ("%s_remap%s.json" % (stem, remap))
            if src.is_file():
                target = dest / src.name
                if target.exists():
                    target.unlink()
                shutil.move(str(src), str(target))
                moved.append(str(target))
        uj = ROOT / "unjudged" / ("%s.jsonl" % stem)
        if uj.exists():
            target = uj_dest / uj.name
            if target.exists():
                target.unlink()
            shutil.move(str(uj), str(target))
            moved.append(str(target))
    print({"moved": len(moved), "dest": str(dest), "uj_dest": str(uj_dest)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
