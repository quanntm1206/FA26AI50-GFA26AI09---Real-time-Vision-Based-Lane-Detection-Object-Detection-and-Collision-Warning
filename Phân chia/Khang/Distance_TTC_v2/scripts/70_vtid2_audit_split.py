"""v8 step 2: audit VTID2 (exact and near duplicates) and split it by near-duplicate cluster, stratified by class.

  /d/adas_work/.venv/Scripts/python.exe scripts/70_vtid2_audit_split.py

Writes protocols/vtid2_split.json (file -> split) and outputs/<utc>_vtid2_audit/{vtid2_audit.json, dup_pairs_sample.jpg}.
A cluster = connected component of 'dHash 8x8 Hamming <= v8.dup_hamming_max' over ALL images (any class); a whole cluster
goes to one split, so the same vehicle seen in consecutive CCTV frames never sits in two splits."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, root, write_json
from dtt.split import dhash, dup_components, hamming_pairs


def main():
    cfg = load_config()
    v8 = cfg["v8"]
    base = root() / v8["vtid2_dir"]
    files = sorted((c, p) for c in v8["classes"] for p in (base / c).glob("*.jpg"))
    rel = [f"{c}/{p.name}" for c, p in files]
    labels = np.array([c for c, _ in files])
    md5 = [hashlib.md5(p.read_bytes()).hexdigest() for _, p in files]
    hashes = np.stack([dhash(p) for _, p in files])
    exact = [k for k, n in Counter(md5).items() if n > 1]
    exact_cross = sum(
        len(set(labels[[i for i, m in enumerate(md5) if m == k]])) > 1 for k in exact
    )
    pairs = hamming_pairs(hashes, v8["dup_hamming_max"])
    comp = dup_components(hashes, v8["dup_hamming_max"])
    sizes = Counter(comp)
    cross_pairs = [(i, j, d) for i, j, d in pairs if labels[i] != labels[j]]
    # cluster label = majority class; clusters with mixed labels are reported (label noise or same car, two labels)
    clusters = {}
    for i, c in enumerate(comp):
        clusters.setdefault(c, []).append(i)
    mixed = {
        c: Counter(labels[m]).most_common()
        for c, m in clusters.items()
        if len(set(labels[m])) > 1
    }
    # stratified split of clusters by majority class, greedy to hit the image fractions
    rng = np.random.default_rng(cfg["seed"])
    frac = v8["split_frac"]
    split_of = {}
    for cls in v8["classes"]:
        cl = [
            c
            for c, m in clusters.items()
            if Counter(labels[m]).most_common(1)[0][0] == cls
        ]
        rng.shuffle(cl)
        total = sum(len(clusters[c]) for c in cl)
        acc = {"train": 0, "val": 0, "test": 0}
        for c in sorted(
            cl, key=lambda c: -len(clusters[c])
        ):  # big clusters first so they cannot overshoot small splits late
            need = {s: frac[s] * total - acc[s] for s in acc}
            s = max(need, key=need.get)
            split_of[c] = s
            acc[s] += len(clusters[c])
    split = {
        rel[i]: dict(
            split=split_of[comp[i]], cluster=int(comp[i]), label=str(labels[i])
        )
        for i in range(len(rel))
    }
    counts = {
        s: dict(Counter(v["label"] for v in split.values() if v["split"] == s))
        for s in ("train", "val", "test")
    }
    assert all(len({split_of[comp[i]] for i in m}) == 1 for m in clusters.values())
    (PROJECT_DIR / "protocols" / "vtid2_split.json").write_text(
        json.dumps(
            dict(
                dataset="VTID2, Mendeley Data doi:10.17632/htsngg9tpc (CC BY 4.0)",
                rule=f"dHash 8x8 Hamming <= {v8['dup_hamming_max']} clusters, "
                "stratified by majority class, seed " + str(cfg["seed"]),
                counts=counts,
                files=split,
            ),
            indent=1,
        ),
        encoding="utf-8",
    )
    run = out_dir(cfg, "vtid2_audit")
    # visual check of near-duplicate pairs (first 12 at the largest allowed distance)
    show = [p for p in pairs if p[2] == v8["dup_hamming_max"]][:6] + cross_pairs[:6]
    tiles = []
    for i, j, d in show:
        a, b = (cv2.resize(cv2.imread(str(files[k][1])), (200, 150)) for k in (i, j))
        row = np.hstack([a, b])
        cv2.putText(
            row,
            f"d={d} {labels[i]}/{labels[j]}",
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )
        tiles.append(row)
    if tiles:
        cv2.imwrite(str(run / "dup_pairs_sample.jpg"), np.vstack(tiles))
    write_json(
        run / "vtid2_audit.json",
        dict(
            n_images=len(rel),
            per_class=dict(Counter(labels.tolist())),
            paper_counts={
                "Seden": 1230,
                "Pickup": 1240,
                "SUV": 680,
                "Hatchback": 606,
                "Other": 600,
            },
            exact_duplicate_groups=len(exact),
            exact_duplicate_groups_with_two_labels=int(exact_cross),
            near_duplicate_pairs=len(pairs),
            near_duplicate_pairs_two_labels=len(cross_pairs),
            n_clusters=len(sizes),
            largest_clusters=[(int(c), int(n)) for c, n in sizes.most_common(10)],
            images_in_clusters_ge2=int(sum(n for n in sizes.values() if n > 1)),
            mixed_label_clusters=len(mixed),
            mixed_examples=[
                [(str(a), int(b)) for a, b in v] for v in list(mixed.values())[:10]
            ],
            split_counts=counts,
        ),
        cfg,
        n_samples=len(rel),
    )
    print(
        json.dumps(
            dict(
                n=len(rel),
                exact=len(exact),
                exact_two_labels=int(exact_cross),
                pairs=len(pairs),
                cross=len(cross_pairs),
                clusters=len(sizes),
                largest=[(int(c), int(n)) for c, n in sizes.most_common(5)],
                mixed=len(mixed),
                counts=counts,
            ),
            indent=1,
        )
    )
    print("wrote", run)


if __name__ == "__main__":
    main()
