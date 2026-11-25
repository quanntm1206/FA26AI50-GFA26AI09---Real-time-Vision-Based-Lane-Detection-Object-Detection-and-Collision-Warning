"""amendment 69 grid driver (WSL): arms S17u / S17s / S18 / S4 on top of B12 (= S0 + S12:m=2) -> <out>/<arm>/<point>.

B12 itself is linked from the amendment 68 replay (same inputs, same code path for the base). Grids: app_fps_protocol_v1 amendment_69.

  python scripts/phone/a69_grid.py --out /mnt/e/week_runs/a69/replay [--workers 6]
"""
from __future__ import annotations

import argparse
import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from a68_grid import COMMON, PY, REPO, RUNS, run

B12 = "S12:m=2"
ROAD2 = "/mnt/e/week_runs/a69/road2"
A68_B12 = Path("/mnt/e/week_runs/a68/replay/B12")


def grids() -> dict[str, list[tuple[str, str]]]:
    return {
        "S17u": [(f"L{L}", f"S17u:m=2,lanes={L}") for L in (3, 4)],
        "S17s": [(f"d{d}v{v}", f"S17s:d={d},v={v}") for d, v in itertools.product((30, 60), (15, 25))],
        "S18": [(f"w{w}a{a}", f"S18:w={w},a={a}") for w, a in itertools.product((0.5, 1.0), (0.5, 1.0, 1.5))],
        "S4": [(f"a{a}", f"S4:a_brake={a}") for a in (1, 2)],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    link = a.out / "B12"
    if not (link.exists() or link.is_symlink()):
        os.symlink(A68_B12, link)
    jobs = []
    for arm, pts in grids().items():
        for pt, spec in pts:
            jobs.append((f"{arm}/{pt}", [PY, str(REPO / "scripts/phone/warn_rules_replay.py"), "--runs", str(RUNS), "--out", str(a.out / arm / pt),
                                         *COMMON, "--road2-dir", ROAD2, "--suppress", f"{B12};{spec}"]))
    with ThreadPoolExecutor(a.workers) as ex:
        for name, rc in ex.map(lambda j: (j[0], run(j[1], a.out / (j[0].replace("/", "_") + ".log"))), jobs):
            print(name, rc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
