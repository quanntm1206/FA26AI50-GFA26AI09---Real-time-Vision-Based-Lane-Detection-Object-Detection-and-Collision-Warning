"""v10 step 1: near-duplicate audit between KITTI Scene Flow 2015, KITTI Object and the KITTI Tracking sequences (8x8 dHash).

  /d/adas_work/.venv/Scripts/python.exe scripts/76_sf15_overlap.py

Writes outputs/<utc>_sf15_overlap/overlap.json:
  - SF2015 scene -> tracking sequences it matches (frame 10 or 11), per K-40 / K-160;
  - KITTI Object frames that match any tracking EVAL frame -> excluded from OX-M stage-1 training;
  - tracking hashes cached (tracking_dhash.npz) for later runs.
Why: checkpoints fine-tuned on KITTI SF (P3 exp-kitti-train, OX-P) must not have seen the tracking eval frames, and the
synthetic stage of OX-M must not train on Object images that are the same photos as the eval sequences."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    root,
    write_json,
)
from dtt.sf15_io import N_SCENES, k40_ids
from dtt.split import _POPCOUNT, dhash


def cross_pairs(a, b, max_dist, chunk=512):
    """(i, j, d) with Hamming(a_i, b_j) <= max_dist."""
    out = []
    for s in range(0, len(a), chunk):
        d = _POPCOUNT[a[s : s + chunk, None, :] ^ b[None, :, :]].sum(axis=2)
        ii, jj = np.nonzero(d <= max_dist)
        out += [(int(i + s), int(j), int(d[i, j])) for i, j in zip(ii, jj)]
    return out


def main():
    cfg = load_config()
    v10, kf = cfg["v10"], cfg["v8"]["kf"]
    hmax = v10["dhash_max_dist"]
    trk = path_of(cfg, "kitti_tracking")
    seqs = sorted(p.name for p in (trk / "image_02").iterdir() if p.is_dir())
    t_paths = [
        (s, p) for s in seqs for p in sorted((trk / "image_02" / s).glob("*.png"))
    ]
    th = np.stack([dhash(p) for _, p in t_paths])
    t_seq = np.array([s for s, _ in t_paths])
    t_frame = np.array([int(p.stem) for _, p in t_paths])

    sf = root() / v10["sf15_dir"] / "training" / "image_2"
    sf_paths = [
        (i, t, sf / f"{i:06d}_{t}.png") for i in range(N_SCENES) for t in (10, 11)
    ]
    sh = np.stack([dhash(p) for *_, p in sf_paths])

    split_run = latest_run(cfg, "split")
    oh = np.load(split_run / "dhash.npy")
    import json

    frames = json.loads((split_run / "split.json").read_text())["frames"]
    o_ids = sorted(frames)
    assert len(o_ids) == len(oh), "dhash.npy order = sorted frame ids"

    k40 = set(k40_ids())
    sf_hits = {}
    for i, j, d in cross_pairs(sh, th, hmax):
        sc = sf_paths[i][0]
        sf_hits.setdefault(sc, set()).add(str(t_seq[j]))
    eval_set, dev_set = set(kf["eval_sequences"]), set(kf["dev_sequences"])
    sf_summary = {
        "scenes_matching_any_tracking": len(sf_hits),
        "k40_matching_eval": sorted(
            s for s, q in sf_hits.items() if s in k40 and q & eval_set
        ),
        "k160_matching_eval": sorted(
            s for s, q in sf_hits.items() if s not in k40 and q & eval_set
        ),
        "k160_matching_dev": sorted(
            s for s, q in sf_hits.items() if s not in k40 and q & dev_set
        ),
        "per_scene": {int(s): sorted(q) for s, q in sorted(sf_hits.items())},
    }
    is_eval = np.isin(t_seq, sorted(eval_set))
    o_hits = cross_pairs(oh, th[is_eval], hmax)
    o_excl = sorted({o_ids[i] for i, _, _ in o_hits})
    o_dev = sorted(
        {
            o_ids[i]
            for i, _, _ in cross_pairs(oh, th[np.isin(t_seq, sorted(dev_set))], hmax)
        }
    )
    by_day = {}
    for fr in o_excl:
        by_day[frames[fr]["day"]] = by_day.get(frames[fr]["day"], 0) + 1

    run = out_dir(cfg, "sf15_overlap")
    np.savez_compressed(run / "tracking_dhash.npz", hash=th, seq=t_seq, frame=t_frame)
    write_json(
        run / "overlap.json",
        dict(
            dhash_max_dist=hmax,
            n_tracking_frames=int(len(th)),
            sequences=seqs,
            sf15=sf_summary,
            object_frames_matching_tracking_eval=o_excl,
            object_frames_matching_tracking_eval_by_day=by_day,
            n_object_frames_matching_tracking_dev=len(o_dev),
            split_run=str(split_run.name),
        ),
        cfg,
    )
    print(
        "SF15 scenes matching tracking:",
        len(sf_hits),
        "| K-40 vs eval:",
        sf_summary["k40_matching_eval"],
        "| K-160 vs eval:",
        len(sf_summary["k160_matching_eval"]),
    )
    print(
        "Object frames matching tracking eval:",
        len(o_excl),
        by_day,
        "| vs dev:",
        len(o_dev),
    )
    print("wrote", run)


if __name__ == "__main__":
    main()
