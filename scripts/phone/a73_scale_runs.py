"""amendment 73: copy run folders with the rider range rescaled (range_m and v2m_m of cls == rider rows x H_rider / 1.761); every other file
is symlinked (or copied when symlinks are not possible). Exact for the v2m range (z = fy * H / h).

  python scripts/phone/a73_scale_runs.py --runs /mnt/e/week_runs/a58/t11/runs --prior /mnt/e/week_runs/a73/rider_prior.json \
      --out /mnt/e/week_runs/a73/runs_rider
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

OLD = 1.7609398183829443


def scale_tracks(src: Path, dst: Path, k: float) -> int:
    tr = pd.read_csv(src, low_memory=False)
    m = tr["cls"] == "rider"
    for c in ("range_m", "v2m_m"):
        if c in tr.columns:
            tr.loc[m, c] = pd.to_numeric(tr.loc[m, c], errors="coerce") * k
    tr.to_csv(dst, index=False)
    return int(m.sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    for k in ("--runs", "--prior", "--out"):
        ap.add_argument(k, type=Path, required=True)
    a = ap.parse_args(argv)
    k = json.loads(a.prior.read_text(encoding="utf-8"))["H_rider_m"] / OLD
    summary = {"scale": k, "runs": {}}
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        dst = a.out / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in run.resolve().iterdir():
            if f.name == "tracks.csv" or (dst / f.name).exists():
                continue
            try:
                os.symlink(f, dst / f.name)
            except OSError:
                shutil.copy2(f, dst / f.name) if f.is_file() else None
        summary["runs"][run.name] = scale_tracks(run / "tracks.csv", dst / "tracks.csv", k)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
