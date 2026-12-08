"""v12 part A: nuScenes CAM_FRONT ground truth (objects.csv, tracks.csv) for the on-disk scenes of the official train/val split.

  python scripts/100_v12_nusc_gt.py --make-splits      # once, needs nuscenes-devkit (venv_nusc): writes protocols/v12_nusc_splits_official.json
  python scripts/100_v12_nusc_gt.py                    # GT for every on-disk scene (existence-based) -> outputs/<utc>_v12_nusc_gt/

Output: objects.csv (one row per annotation projected into CAM_FRONT), tracks.csv (TTC GT per row), slim_meta.json (reused by 101/102),
summary.json. NO distance/TTC method is evaluated here."""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "protocols" / "v12_nusc_splits_official.json"
DEFAULT_ROOT = os.environ.get("NUSC_ROOT", str(REPO.parent / "data" / "nuScenes"))


def make_splits():
    import nuscenes
    from nuscenes.utils.splits import create_splits_scenes

    sp = create_splits_scenes()
    ver = getattr(nuscenes, "__version__", None)
    if ver is None:
        from importlib.metadata import version

        ver = version("nuscenes-devkit")
    SPLITS.write_text(
        json.dumps(
            dict(
                source="nuscenes.utils.splits.create_splits_scenes",
                devkit_version=ver,
                train=sp["train"],
                val=sp["val"],
            ),
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        "wrote",
        SPLITS,
        {k: len(v) for k, v in sp.items() if k in ("train", "val")},
        "devkit",
        ver,
    )


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-splits", action="store_true")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--max-scenes", type=int, default=0, help="debug: first N scenes per split"
    )
    a = ap.parse_args()
    if a.make_splits:
        return make_splits()
    import pandas as pd
    from dtt.v12 import nusc  # lazy: --make-splits runs in the devkit venv without the repo deps

    root = Path(a.root)
    sp = json.loads(SPLITS.read_text(encoding="utf-8"))
    out = (
        Path(a.out)
        if a.out
        else REPO
        / "outputs"
        / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_v12_nusc_gt")
    )
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    avail = {}
    for split in ("train", "val"):
        av = nusc.available_scenes(root, sp[split])
        names = list(av)[: a.max_scenes or None]
        avail[split] = names
        print(
            split,
            "available scenes (all CAM_FRONT keyframes on disk):",
            len(av),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    split_of = {n: s for s, ns in avail.items() for n in ns}
    slim = nusc.build_slim(root, list(split_of))
    (out / "slim_meta.json").write_text(json.dumps(slim), encoding="utf-8")
    print("slim meta built", f"{time.time() - t0:.0f}s", flush=True)
    meta = nusc.Meta(slim, root)
    rows = []
    for si, (sc, spl) in enumerate(split_of.items()):
        for st in slim["scenes"][sc]["samples"]:
            rows += nusc.keyframe_rows(meta, st, spl)
        if si % 5 == 0:
            print(
                f"scene {si + 1}/{len(split_of)} rows={len(rows)} {time.time() - t0:.0f}s",
                flush=True,
            )
    obj = pd.DataFrame(rows)
    obj.to_csv(out / "objects.csv", index=False)
    print("objects", len(obj), f"{time.time() - t0:.0f}s", flush=True)
    trk = pd.DataFrame(nusc.track_rows(meta, obj, Path(root) / "can_bus"))
    trk.to_csv(out / "tracks.csv", index=False)
    print("tracks", len(trk), f"{time.time() - t0:.0f}s", flush=True)
    summ = dict(
        root=str(root),
        splits_file=str(SPLITS.relative_to(REPO)),
        n_scenes={s: len(v) for s, v in avail.items()},
        scenes=avail,
        n_keyframes={
            s: int(sum(len(slim["scenes"][n]["samples"]) for n in v))
            for s, v in avail.items()
        },
        n_objects_by_split=obj.groupby("split").size().to_dict(),
        n_objects_by_split_cls={
            f"{k[0]}/{k[1]}": int(v)
            for k, v in obj.groupby(["split", "kitti_cls"]).size().items()
        },
        sha256=dict(
            objects=sha256(out / "objects.csv"), tracks=sha256(out / "tracks.csv")
        ),
        runtime_s=round(time.time() - t0, 1),
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                k: summ[k]
                for k in ("n_scenes", "n_keyframes", "n_objects_by_split", "sha256")
            },
            indent=1,
        )
    )
    print("OUT", out)


if __name__ == "__main__":
    main()
