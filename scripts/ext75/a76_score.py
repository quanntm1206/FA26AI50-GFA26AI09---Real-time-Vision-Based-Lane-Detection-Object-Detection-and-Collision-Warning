"""amendment 76: score OURS, OURS_PC and the lead-swap variants V1 / V2 on the 11 A73 segments with the reviewed labels (addendum 75f),
using the amendment 75 functions unchanged (score_all.new_labels / estimated / secondary_75d, compare_score.per_segment / summary / paired).

Variants take the 75b label share of their parent system for the estimate (V1 -> OURS, V2 -> OURS_PC). Unlabelled onsets (no label within
1.0 s) are listed and clustered as label_blind.cluster; each cluster is marked when it lies within 1.0 s of a cluster already on a label page
(main map + batches b2 / b3). Nothing is labelled here and no map is modified.

  python scripts/ext75/a76_score.py --label-export /mnt/e/week_runs/a75_label_rev/labels.csv \
      --label-map docs/reports/final_RP_data/a75_labels/label_map_private.csv --out /mnt/e/week_runs/a76/score_a76.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import label_blind as lb  # noqa: E402
import score_all as sa  # noqa: E402

SYS = {"OURS": (sa.FILLED / "OURS", "OURS"), "OURS_PC": (sa.FILLED / "OURS_PC", "OURS_PC"),
       "V1_OURS_corridor": (Path("/mnt/e/week_runs/a76/V1/filled"), "OURS"),
       "V2_OURS_PC_geo_hold_lanes": (Path("/mnt/e/week_runs/a76/V2/filled"), "OURS_PC")}
PAIRS = [("OURS", "V1_OURS_corridor"), ("OURS_PC", "V2_OURS_PC_geo_hold_lanes"), ("OURS", "OURS_PC"),
         ("V1_OURS_corridor", "OURS_PC"), ("OURS", "V2_OURS_PC_geo_hold_lanes")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--label-export", type=Path, required=True)
    ap.add_argument("--label-map", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels-csv", type=Path, default=Path("/mnt/e/week_runs/a76/labels_a75_new_reviewed.csv"),
                    help="where new_labels writes its labels csv (never the a75 one)")
    ap.add_argument("--extra-batch", action="append", default=[], metavar="EXPORT=MAP",
                    help="addendum 76a: further label batch (owner export + its private map), e.g. the V1 / V2 batch b4; repeatable")
    a = ap.parse_args(argv)
    assert "/a75/" not in str(a.labels_csv), "must not overwrite the a75 labels csv"
    new_csv, shares = sa.new_labels(a.label_export, a.label_map, a.labels_csv)
    paths = list(sa.st.LABELS) + ([new_csv] if new_csv else [])
    extra_maps = []
    for i, spec in enumerate(a.extra_batch):          # addendum 76a: same new_labels logic; shares of OURS / OURS_PC unchanged (batch has V1 / V2 only)
        ex, mp_ = (Path(x) for x in spec.split("=", 1))
        csv_i, sh_i = sa.new_labels(ex, mp_, a.labels_csv.with_name(a.labels_csv.stem + f"_extra{i + 1}.csv"))
        if csv_i:
            paths.append(csv_i)
        extra_maps.append(mp_)
        for k, v in sh_i.items():
            if k in shares:
                raise SystemExit(f"extra batch has clusters of {k}: would change its 75b share")
            shares[k] = v
    lab_lvl = sa.le.load_labels(paths)
    lab_t = sa.te.attach_tiers(sa.te.load_label_table(paths), sa.te.load_tiers(sa.st.TIERS))
    maps = [a.label_map] + [a.label_map.with_name(a.label_map.stem + f"_{b}" + a.label_map.suffix) for b in ("b2", "b3")] + extra_maps
    mp = pd.concat([pd.read_csv(p, dtype={"segment": str}) for p in maps if p.is_file()], ignore_index=True)
    res = {"labels": [str(p) for p in paths], "maps": [str(p) for p in maps if p.is_file()], "systems": {}, "paired": {}}
    seg = {}
    for name, (d, parent) in SYS.items():
        seg[name] = sa.cs.per_segment(d, lab_lvl, lab_t)
        r = sa.cs.summary(seg[name])
        cls = sa.le.classify(sa.le.load_point(d), lab_lvl)
        r["onsets"] = sum(c["n"] for c in cls.values())
        r["unlabelled_onsets"] = sum(len(c["unlabelled"]) for c in cls.values())
        sh = shares.get(parent)
        p_inv = sh["invalid"] / sh["n"] if sh and sh["n"] else None
        if p_inv is not None:
            est = sa.estimated(seg[name], p_inv)
            h = sum(v["hours"] for v in est.values())
            r["p_invalid_share_of"] = {"system": parent, "p": round(p_inv, 3), "n_labelled_clusters": sh["n"]}
            for k in ("l1", "aud"):
                r[f"{k}_false_per_h_est"] = round(sum(v[f"{k}_invalid_est"] for v in est.values()) / h, 2)
        r["secondary_75d"] = sa.secondary_75d(d, lab_lvl, sh, r["hours"])
        items = lb.unlabelled(name, d, lab_lvl)
        cl = lb.cluster(items)
        for c in cl:
            m = mp[(mp.segment.astype(str) == c["segment"]) & ((mp.t_s - c["t_s"]).abs() <= lb.MERGE_S)]
            c["on_page"] = None if m.empty else str(m.onset_id.iloc[0])
            c["systems"] = sorted(c["systems"])
            c["t_s"] = round(c["t_s"], 3)
            c.pop("box", None)
        r["unlabelled_clusters"] = cl
        r["unlabelled_new_clusters"] = sum(c["on_page"] is None for c in cl)
        res["systems"][name] = r
    for x, y in PAIRS:
        res["paired"][f"{x}_minus_{y}"] = sa.cs.paired(seg[x], seg[y], seed=75)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"{'system':28s} {'onsets':>6s} {'unl':>4s} {'newcl':>5s} {'inv':>4s} {'vthr':>4s} {'caught':>6s}  l1 pess  opt   est   aud pess  opt   est  sPPV")
    for name, r in res["systems"].items():
        sec = r["secondary_75d"]
        print(f"{name:28s} {r['onsets']:6d} {r['unlabelled_onsets']:4d} {r['unlabelled_new_clusters']:5d} {sec['invalid'] + sec['unlabelled_onsets']:4d} "
              f"{sec['valid_threat']:4d} {r['valid_threats_caught']:6d}  {r['l1_false_per_h_pess']['value']:6.1f} {r['l1_false_per_h_opt']['value']:5.1f} "
              f"{r.get('l1_false_per_h_est', float('nan')):5.1f}  {r['aud_false_per_h_pess']['value']:6.1f} {r['aud_false_per_h_opt']['value']:5.1f} "
              f"{r.get('aud_false_per_h_est', float('nan')):5.1f}  {sec['strict_ppv']['value']}")
    for k, v in res["paired"].items():
        print(f"  {k:52s} l1 {v['l1_claim']:26s} pess {v['l1_invalid']['ci95']}  opt {v['l1_invalid_opt']['ci95']}  "
              f"aud {v['aud_claim']}  valid diff {v['valid_caught_diff']['point']} {v['valid_caught_diff']['ci95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
