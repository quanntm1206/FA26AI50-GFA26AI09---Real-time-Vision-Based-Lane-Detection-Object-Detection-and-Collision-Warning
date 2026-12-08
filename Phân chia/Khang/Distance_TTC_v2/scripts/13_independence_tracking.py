"""v4: which KITTI Tracking sequences are independent enough to serve as SECONDARY evidence? (dHash near-duplicate check)

For every Tracking frame: smallest Hamming distance (8x8 dHash, same function as split.py) to any Object Train frame (D1), to any
Object Val frame and to the Test day D3. The D3 hashes come only from the saved dhash.npy of the split run (rows with split == test):
no Test image or label is read. A sequence is excluded if its near-duplicate share (distance <= dup_check.hamming_max) vs D3 or vs
Object Train exceeds v4.independence.max_dup_frame_share, or if its calibration P2 equals the D3 P2. Overlap with Val is allowed
but flagged (overlaps_val). If fewer than min_sequences sequences or min_objects eligible objects remain,
tracking_secondary_available is false (G4/G5 NOT EVALUATED). Primary evidence is always LODO. The result is written into
protocols/protocol_v4.json (confirmation_sequences, primary_evidence, an `amendments` entry) and a run JSON.

  /d/adas_work/.venv_paper/Scripts/python.exe scripts/13_independence_tracking.py
Controls that show whether the check has power: recomputed Object hashes (index mapping), blurred / brightened copies,
consecutive-frame distances, chance level of random pairs."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt import tracking_io as tio
from dtt.config import (
    PROJECT_DIR,
    latest_run,
    load_config,
    out_dir,
    path_of,
    write_json,
)
from dtt.confirm import dhash_gray, min_hamming, pair_hamming
from dtt.reference import z_nearest
from dtt.split import dhash, load_split

QUANTILES = [0, 5, 25, 50, 75, 100]


def p2_numbers(line: str) -> np.ndarray:
    return np.array([float(x) for x in line.split()[1:]])


def main():
    cfg = load_config()
    ind, hmax, banned = (
        cfg["v4"]["independence"],
        cfg["dup_check"]["hamming_max"],
        cfg["v4"]["fit_splits_exclude_day"],
    )
    split_run = latest_run(cfg, "split")
    sp = json.loads((split_run / "split.json").read_text())
    frames_all = sorted(sp["frames"])
    hashes = np.load(split_run / "dhash.npy")
    assert hashes.shape[0] == len(frames_all)
    # Test day: only its saved hashes are used (D3 check); nothing of it remains in the Train/Val reference hashes
    is_d3 = np.array(
        [
            sp["frames"][f]["split"] == "test" or sp["frames"][f]["day"] == banned
            for f in frames_all
        ]
    )
    keep = ~is_d3
    dropped = int(is_d3.sum())
    H_d3 = hashes[is_d3]
    frames_obj = [f for f, k in zip(frames_all, keep) if k]
    H_obj = hashes[keep]
    split_of = np.array([sp["frames"][f]["split"] for f in frames_obj])
    day_of = np.array([sp["frames"][f]["day"] for f in frames_obj])
    assert not (split_of == "test").any() and not (day_of == banned).any()
    H_train, H_val = H_obj[split_of == "train"], H_obj[split_of == "val"]
    print(
        f"Object frames used: train {len(H_train)}, val {len(H_val)}; Test frames dropped: {dropped}",
        flush=True,
    )

    obj_img = path_of(cfg, "kitti_object") / "image_2"
    days = {d: v for d, v in sp["summary"]["days"].items() if d != banned}
    d3_p2 = p2_numbers(sp["summary"]["days"][banned]["p2_line"])  # calibration only, from the split summary
    day_p2 = {d: p2_numbers(v["p2_line"]) for d, v in days.items()}

    # ---- hash every Tracking frame
    seqs = tio.list_sequences(cfg)
    seq_hash, seq_files = {}, {}
    for seq in seqs:
        seq_files[seq] = sorted(
            (tio.tracking_dir(cfg) / "image_02" / seq).glob("*.png")
        )
        seq_hash[seq] = np.stack([dhash(p) for p in seq_files[seq]])
    print(
        "hashed",
        sum(len(v) for v in seq_hash.values()),
        "Tracking frames in",
        len(seqs),
        "sequences",
        flush=True,
    )

    # ---- per sequence
    rows, labels_count = [], {}
    for seq in seqs:
        h = seq_hash[seq]
        d_tr, d_va = min_hamming(h, H_train), min_hamming(h, H_val)
        s_tr, s_va = float((d_tr <= hmax).mean()), float((d_va <= hmax).mean())
        s_d3 = float((min_hamming(h, H_d3) <= hmax).mean())
        s_all = float((np.minimum(d_tr, d_va) <= hmax).mean())
        p2 = next(
            l
            for l in (tio.tracking_dir(cfg) / "calib" / f"{seq}.txt")
            .read_text()
            .splitlines()
            if l.startswith("P2:")
        )
        p2n = p2_numbers(p2)
        same = [d for d, v in day_p2.items() if np.allclose(v, p2n, atol=1e-3)]
        same_d3 = bool(np.allclose(d3_p2, p2n, atol=1e-3))
        reasons = []
        if s_d3 > ind["max_dup_frame_share"]:
            reasons.append(f"D3 near-duplicate share {s_d3:.3f} > {ind['max_dup_frame_share']}")
        if same_d3:
            reasons.append("calibration P2 equals the D3 P2")
        if s_tr > ind["max_dup_frame_share"]:
            reasons.append(f"Object Train (D1) near-duplicate share {s_tr:.3f} > {ind['max_dup_frame_share']}")
        nearest = min(day_p2, key=lambda d: abs(day_p2[d][5] - p2n[5]))
        # eligible filtered objects (label rows), near reference
        lab = tio.read_labels(cfg, seq)
        lab = lab[lab.type.isin(cfg["filter"]["classes"])]
        lab = lab[tio.passes_filter(lab, cfg)]
        z_near = z_nearest(lab.Z, lab.l, lab.w, lab.ry)
        n_obj = int((z_near >= cfg["filter"]["min_z_m"]).sum())
        mn = np.minimum(d_tr, d_va)
        rows.append(
            dict(
                seq=seq,
                n_frames=len(h),
                share_dup_train=s_tr,
                share_dup_val=s_va,
                share_dup_d3=s_d3,
                share_dup_combined=s_all,
                min_hamming_quantiles={
                    f"p{q}": float(np.percentile(mn, q)) for q in QUANTILES
                },
                fy=float(p2n[5]),
                same_p2_object_day=same,
                same_p2_d3=same_d3,
                nearest_fy_object_day=nearest,
                eligible_objects=n_obj,
                overlaps_val=bool(s_va > 0),
                excluded=bool(reasons),
                reasons=reasons,
            )
        )
    df = pd.DataFrame(rows)

    # ---- controls
    rng = np.random.RandomState(cfg["seed"])
    ctl = {}
    pick = rng.choice(len(frames_obj), 40, replace=False)
    redo = np.stack([dhash(obj_img / f"{frames_obj[i]}.png") for i in pick])
    ctl["object_hash_recomputed_vs_saved_max_distance"] = int(
        pair_hamming(redo, H_obj[pick]).max()
    )  # 0 = index mapping correct
    ctl["tracking_hash_vs_itself_max_distance"] = int(
        pair_hamming(seq_hash[seqs[0]], seq_hash[seqs[0]]).max()
    )
    # degraded copies of Tracking frames: do they still hash within hamming_max of the original?
    samples = [
        (s, i) for s in seqs for i in rng.choice(len(seq_files[s]), 3, replace=False)
    ]
    blur, bright = [], []
    for s, i in samples:
        g = cv2.imread(str(seq_files[s][i]), cv2.IMREAD_GRAYSCALE)
        o = dhash_gray(g)
        assert (o == seq_hash[s][i]).all(), "dhash_gray differs from split.dhash"
        blur.append(
            int(
                pair_hamming(o[None], dhash_gray(cv2.GaussianBlur(g, (5, 5), 0))[None])[
                    0
                ]
            )
        )
        bright.append(
            int(
                pair_hamming(
                    o[None],
                    dhash_gray(cv2.convertScaleAbs(g, alpha=1.0, beta=10))[None],
                )[0]
            )
        )
    ctl["blur5_distance_to_original"] = dict(
        max=max(blur), share_within_threshold=float(np.mean(np.array(blur) <= hmax))
    )
    ctl["brightness_plus10_distance_to_original"] = dict(
        max=max(bright), share_within_threshold=float(np.mean(np.array(bright) <= hmax))
    )
    lag = {}
    for k in (1, 10):
        d = np.concatenate(
            [pair_hamming(h[:-k], h[k:]) for h in seq_hash.values() if len(h) > k]
        )
        lag[f"lag{k}"] = dict(
            median=float(np.median(d)),
            p90=float(np.percentile(d, 90)),
            share_within_threshold=float((d <= hmax).mean()),
        )
    ctl["consecutive_tracking_frames"] = lag
    all_h = np.concatenate(list(seq_hash.values()))
    chance = pair_hamming(
        all_h[rng.randint(0, len(all_h), 20000)],
        H_obj[rng.randint(0, len(H_obj), 20000)],
    )
    ctl["random_tracking_vs_object_pair"] = dict(
        median=float(np.median(chance)),
        p1=float(np.percentile(chance, 1)),
        min=int(chance.min()),
        share_within_threshold=float((chance <= hmax).mean()),
    )
    overall_min = np.concatenate([min_hamming(h, H_obj) for h in seq_hash.values()])
    ctl["tracking_vs_object_min_distance_overall"] = {
        f"p{q}": float(np.percentile(overall_min, q)) for q in QUANTILES
    } | dict(
        share_within_threshold=float((overall_min <= hmax).mean()),
        n_frames=len(overall_min),
    )

    # ---- decision
    kept = df[~df.excluded]
    n_seq, n_obj = len(kept), int(kept.eligible_objects.sum())
    primary = "lodo"  # amendment: LODO is the primary evidence, Tracking is secondary
    available = bool(n_seq >= ind["min_sequences"] and n_obj >= ind["min_objects"])
    # power comment, from the numbers above (no free text claims)
    flagged = int(df.excluded.sum())
    power = dict(
        n_sequences_flagged=flagged,
        n_sequences=len(df),
        min_distance_p50=ctl["tracking_vs_object_min_distance_overall"]["p50"],
        chance_median=ctl["random_tracking_vs_object_pair"]["median"],
        note="Low power if (a) nothing is flagged AND the degraded-copy controls fail, or (b) everything is flagged. The controls show whether "
        "small image changes keep the hash within the threshold, and the chance level shows how far unrelated frames are.",
    )
    run = out_dir(cfg, "independence_tracking")
    result = dict(
        object_frames_used=dict(train=int(len(H_train)), val=int(len(H_val))),
        d3_hashes_used=int(len(H_d3)),
        test_frames_dropped=dropped,
        hamming_max=hmax,
        max_dup_frame_share=ind["max_dup_frame_share"],
        sequences=rows,
        controls=ctl,
        power=power,
        kept_sequences=list(kept.seq),
        excluded_sequences=list(df[df.excluded].seq),
        n_sequences_kept=n_seq,
        n_eligible_objects_kept=n_obj,
        min_sequences=ind["min_sequences"],
        min_objects=ind["min_objects"],
        primary_evidence=primary,
        tracking_secondary_available=available,
    )
    write_json(
        run / "independence_tracking.json",
        result,
        cfg,
        n_samples=int(df.n_frames.sum()),
    )

    # ---- protocol
    pp = PROJECT_DIR / cfg["v4"]["protocol_path"]
    proto = json.loads(pp.read_text(encoding="utf-8"))
    today = datetime.now(timezone.utc).date().isoformat()
    assert not any(a.get("date") == today for a in proto.get("amendments", [])), (
        f"protocol already has an amendment dated {today} (never written twice)"
    )
    prev_kept = list(proto["confirmation_sequences"]["kept"])
    by_seq = {r["seq"]: r for r in rows}
    found = [
        f"{q}: {by_seq[q]['share_dup_d3']:.0%} of frames near-duplicate of D3 (Test day), {by_seq[q]['share_dup_train']:.0%} vs Train"
        for q in prev_kept
    ]
    proto.pop("_meta", None)
    proto["confirmation_sequences"] = dict(
        kept=list(kept.seq),
        excluded=[dict(seq=r["seq"], reasons=r["reasons"]) for r in rows if r["excluded"]],
        overlaps_val=[r["seq"] for r in rows if r["overlaps_val"] and not r["excluded"]],
        shares=[
            {k: r[k] for k in ("seq", "share_dup_train", "share_dup_val", "share_dup_d3", "same_p2_d3", "eligible_objects")}
            for r in rows
        ],
        not_scored_for_learned_methods=prev_kept,
        tracking_secondary_available=available,
        primary_evidence=primary,
        n_eligible_objects_kept=n_obj,
        rule=f"exclude if share of frames within Hamming {hmax} of a D3 frame or of an Object Train frame > {ind['max_dup_frame_share']}, "
        "or if the calibration equals the D3 P2; overlap with Val is allowed and flagged",
        control_stats=ctl,
        run=run.name,
    )
    proto["primary_evidence"] = primary
    proto["tracking_secondary_available"] = available
    pe = proto["primary_endpoint"]
    old_bootstrap = pe["bootstrap"]
    pe["description"] = (
        "delta AbsRel CAND - V2-M, near, YOLO boxes, LODO pooled (folds D1, D2, D4), dHash-cluster bootstrap"
    )
    pe["evidence"] = "lodo"
    pe["bootstrap"] = "cluster bootstrap over dHash near-duplicate components (Object frames, Test day excluded)"
    tracking_ev = "secondary Tracking set; NOT EVALUATED if tracking_secondary_available is false"
    for g, ev in (("G1", "pooled LODO"), ("G2", "pooled LODO"), ("G3", "LODO folds"), ("G4", tracking_ev), ("G5", tracking_ev)):
        proto["gates"][g]["evidence"] = ev
    proto.setdefault("amendments", []).append(
        dict(
            date=today,
            found="Tracking sequences " + " and ".join(prev_kept) + " were the only ones that passed the independence check against Object Train/Val, "
            "but they share the P2 calibration of the Test day D3 and are near-duplicates of D3 frames: " + "; ".join(found)
            + f" (Hamming <= {hmax}, saved hashes of the split run only; no Test image or label was read).",
            numbers={
                q: dict(
                    share_dup_d3=by_seq[q]["share_dup_d3"],
                    share_dup_train=by_seq[q]["share_dup_train"],
                    share_dup_val=by_seq[q]["share_dup_val"],
                    same_p2_d3=by_seq[q]["same_p2_d3"],
                )
                for q in prev_kept
            },
            reason="Scoring learned methods on these sequences would effectively reopen the Test split.",
            new_rules=[
                f"Tracking secondary set: exclude a sequence if its D3 near-duplicate share > {ind['max_dup_frame_share']}, or its calibration equals the D3 P2, "
                f"or its share vs Object Train (D1) > {ind['max_dup_frame_share']}; overlap with Val is allowed and flagged overlaps_val.",
                "primary_evidence = lodo: G1 and G2 use the pooled LODO delta (dHash-cluster bootstrap), G3 uses the LODO folds, "
                "G4, G5, G6 use the secondary Tracking set; Tracking distance deltas are secondary_descriptive.",
                f"If fewer than {ind['min_sequences']} sequences or {ind['min_objects']} eligible objects remain, tracking_secondary_available is false "
                "and G4/G5 are NOT EVALUATED, so CAND cannot be recommended.",
                "scripts/14_confirm.py refuses to score " + ", ".join(prev_kept) + " or any sequence whose calibration equals the D3 P2.",
                f"primary_endpoint.bootstrap changed from '{old_bootstrap}' to dHash near-duplicate components.",
            ],
            statement=f"written before any learned method was scored on Tracking; {' and '.join(prev_kept)} are not scored for learned methods",
            earlier_use="The earlier audit R4/A5 and the V2 TTC runs included " + "/".join(prev_kept)
            + " for geometric methods only and no selection used them.",
            tracking_secondary_available=available,
            n_sequences_kept=n_seq,
            n_eligible_objects_kept=n_obj,
            run=run.name,
        )
    )
    write_json(pp, proto, cfg, n_samples=int(df.n_frames.sum()))
    print(
        df[
            [
                "seq",
                "n_frames",
                "share_dup_train",
                "share_dup_val",
                "share_dup_d3",
                "same_p2_d3",
                "overlaps_val",
                "eligible_objects",
                "excluded",
            ]
        ].to_string()
    )
    print(json.dumps(ctl, indent=1))
    print(
        "kept",
        n_seq,
        "sequences,",
        n_obj,
        "objects -> primary_evidence =",
        primary,
        "| tracking_secondary_available =",
        available,
        "| run",
        run,
        "| protocol",
        pp,
    )


if __name__ == "__main__":
    main()
