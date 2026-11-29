"""Lane RV3 H3: sample a contiguous record range of a BDD100K label file with the frozen RV2 sampler (rv2.bdd_marking.cmd_sample).

The frozen sampler only supports "first N records"; here its record stream is sliced (start..stop, 1-based, inclusive) and
everything else (lane parsing, edge merging, ego geometry, strip sampling, GT mapping, output format) is the frozen code.

  python -m adas_baselines.lane.rv3.bdd_range --labels JSON --images DIR --start 20001 --stop 60000 --f 800 --out S.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
from argparse import Namespace
from pathlib import Path

from adas_baselines.lane.rv2 import bdd_marking as B
from adas_baselines.lane.rv2 import bdd_stream


def sample_range(labels: str, images: str, start: int, stop: int, f: float, out: str) -> None:
    if start < 1 or stop < start:
        raise ValueError("1 <= start <= stop")
    original = B.iter_images

    def sliced(path, limit=None):
        return itertools.islice(bdd_stream.iter_images(path), start - 1, stop)

    B.iter_images = sliced
    try:
        B.cmd_sample(Namespace(labels=labels, images=images, out=out, f=f, limit=None, overlay_dir=None, overlays=0))
    finally:
        B.iter_images = original
    meta_path = Path(str(out) + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["records"] = {"start": start, "stop": stop, "sampler": "rv3.bdd_range (frozen rv2.bdd_marking.cmd_sample on a sliced stream)"}
    meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("--labels", "--images", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--stop", type=int, required=True)
    ap.add_argument("--f", type=float, required=True)
    a = ap.parse_args()
    sample_range(a.labels, a.images, a.start, a.stop, a.f, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
