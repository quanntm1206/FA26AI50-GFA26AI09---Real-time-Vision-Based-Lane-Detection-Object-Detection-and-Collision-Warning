"""v12 part C step 3: paper-style tables from the result JSON of the locked run + protocols/paper_numbers_v12.json (+ protocols/protocol_v12.json for
the latency numbers). No number is computed from data here; nothing else is read.

  /d/adas_work/.venv/Scripts/python.exe scripts/121_v12_tables.py --results outputs/<utc>_v12_locked/results.json [--out results/v12]
Writes <out>/compare.md and <out>/sources.json (sha256 of every input file)."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEPTH_RUNGS = ["D0", "D1", "D2", "D3", "D4", "L1", "L2"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return p.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(p)


def ci(c, nd=4, sign=False):
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(c['est'])} [{f.format(c['lo'])}, {f.format(c['hi'])}]"


def get(res, *path):
    for p in path:
        if res is None or p not in res:
            return None
        res = res[p]
    return res


def ar(cond, rung):
    c = get(cond, "rungs", rung)
    return None if c is None else c["ci"]["abs_rel"]


def cell(c, nd=4):
    return "n/a" if c is None else ci(c, nd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument(
        "--protocol", default=str(PROJECT_DIR / "protocols" / "protocol_v12.json")
    )
    ap.add_argument(
        "--paper", default=str(PROJECT_DIR / "protocols" / "paper_numbers_v12.json")
    )
    ap.add_argument(
        "--paper-v11", default=str(PROJECT_DIR / "protocols" / "paper_numbers_v11.json")
    )
    ap.add_argument("--out", default=str(PROJECT_DIR / "results" / "v12"))
    a = ap.parse_args()
    R = json.loads(Path(a.results).read_text(encoding="utf-8"))
    proto = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
    paper = json.loads(Path(a.paper).read_text(encoding="utf-8"))
    p11 = json.loads(Path(a.paper_v11).read_text(encoding="utf-8"))
    ND, KD = R["nusc_depth"]["conditions"], R["kitti_depth"]["conditions"]
    split = R["kitti_depth"]["info"]["split"]
    L = [
        f"# v12 ladder, KITTI -> nuScenes: comparison tables ({R['meta']['mode']} run {R['meta']['utc']})",
        "",
    ]
    L += [
        f"Source: `{a.results}`; code commit `{R['meta']['head']}`, protocol commit `{R['meta']['protocol_commit']}`. Bootstrap: cluster bootstrap, 2000 resamples, seed 17, paired; clusters = scene (nuScenes, {R['nusc_depth']['population']['n_scenes']}), dHash cluster (KITTI Object), GT track (B1-eval). Numbers are copied from the result JSON.",
        "",
    ]
    nu = R["nusc_depth"]["population"]
    L += [
        f"nuScenes val population: {nu['n']} objects ({nu['n_primary']} Car/Pedestrian/Cyclist) in {nu['n_scenes']} scenes, {nu['yolo_matched']} matched by D1 boxes; KITTI Object {split}: {R['kitti_depth']['info']['n']} objects.",
        "",
    ]
    # ---- table 1: depth
    L += [
        "## Table 1. Depth ladder, KITTI vs nuScenes (paired delta AbsRel, negative = better)",
        "",
        "KITTI evidence = part-B selection number stored in the protocol (train OOF / DEV). nuScenes primary = D1 (YOLOv8s) boxes, GT = z_near, Car/Pedestrian/Cyclist. KITTI Object val = descriptive (D1 boxes, z_near, 6 classes); for D5 (track level) the descriptive column is the B1-eval tracks.",
        "",
        "| comparison | KITTI evidence (part B) | KITTI Object val (desc.) | nuScenes val primary | margin | label | adopted | nuScenes GT boxes / df_exact / all classes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in R["decisions"]:
        if d["kind"] != "depth":
            continue
        kv = get(KD, "yolo|z_near|all6", "paired", d["name"], "abs_rel")
        if d["name"] == "D5-D4":
            kv = get(R["kitti_b1"], "depth_tracks", "paired", d["name"], "abs_rel")
        alt = d["alt_nusc"]
        alts = " / ".join(
            "n/a" if v is None else f"{v['est']:+.4f} (hi {v['hi']:+.4f})"
            for v in alt.values()
        )
        L.append(
            f"| {d['name']} | {ci(d['kitti'], 4, True)} | {cell(kv) if kv is None else ci(kv, 4, True)} | "
            + ("n/a" if d["nusc"] is None else ci(d["nusc"], 4, True))
            + f" | +{d['margin']} | {d['decision']['label']} | {d['decision']['adopted']} | {alts} |"
        )
    L += [
        "",
        "Rung accuracy (AbsRel [CI95]):",
        "",
        f"| rung | KITTI {split} D1 boxes z_near | KITTI {split} GT boxes z_near | KITTI {split} D1 boxes df_exact | nuScenes D1 boxes z_near | nuScenes GT boxes z_near | nuScenes D1 boxes df_exact | nuScenes median AbsRel (D1, z_near) | nuScenes delta1 (D1, z_near) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in DEPTH_RUNGS + ["L2-int8"]:
        mm = get(ND, "yolo|z_near|primary", "rungs", r, "metrics")
        L.append(
            f"| {r} | {cell(ar(KD['yolo|z_near|all6'], r))} | {cell(ar(KD['gt|z_near|all6'], r))} | {cell(ar(KD['yolo|df_exact|all6'], r))} | {cell(ar(ND['yolo|z_near|primary'], r))} | {cell(ar(ND['gt|z_near|primary'], r))} | {cell(ar(ND['yolo|df_exact|primary'], r))} | "
            + ("n/a" if mm is None else f"{mm['med_abs_rel']:.4f} | {mm['d1']:.3f}")
            + " |"
        )
    d5 = R["nusc_d5"].get("primary")
    kd5 = get(R["kitti_b1"], "depth_tracks", "rungs")
    if d5:
        L += [
            "",
            f"D5 (track level) on nuScenes tracked boxes matched to GT (n={d5['n']}, {d5['n_clusters']} scenes): D4 AbsRel {d5['D4']['abs_rel']:.4f}, D5 AbsRel {d5['D5']['abs_rel']:.4f}, delta {ci(d5['D5-D4']['abs_rel'], 4, True)}."
            + (
                ""
                if not kd5
                else f" KITTI B1 tracks: D4 {kd5['D4']['metrics']['abs_rel']:.4f}, D5 {kd5['D5']['metrics']['abs_rel']:.4f}."
            ),
        ]
    # ---- table 2: TTC
    L += [
        "",
        "## Table 2. TTC ladder, KITTI vs nuScenes (MiD x1e4, paired delta, negative = better)",
        "",
        "nuScenes: D1 + ByteTrack tracks, GT TTC from the 3D annotations (keyframes), cluster = scene. KITTI B1-eval: D1 + ByteTrack tracks of the pipeline, cluster = GT track. Descriptive columns are not part of the rule.",
        "",
        "| comparison | KITTI evidence (DEV, part B / scripts/119) | KITTI B1-eval (desc.) | nuScenes primary | margin | label | adopted | label with leakage-free DEV evidence | nuScenes all classes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in R["decisions"]:
        if d["kind"] != "ttc":
            continue
        kb = get(R["kitti_b1"], "paired", d["name"])
        sens = d.get("alt_kitti_sensitivity", {}).get("leakage_free_dev_tracks", {})
        al = d["alt_nusc"].get("all_classes")
        L.append(
            f"| {d['name']} | {ci(d['kitti'], 2, True)} | "
            + ("n/a" if kb is None else ci(kb, 2, True))
            + " | "
            + ("n/a" if d["nusc"] is None else ci(d["nusc"], 2, True))
            + f" | +{d['margin']} | {d['decision']['label']} | {d['decision']['adopted']} | {sens.get('decision', 'n/a')} | "
            + ("n/a" if al is None else f"{al['est']:+.2f} (hi {al['hi']:+.2f})")
            + " |"
        )
    L += [
        "",
        "Method accuracy:",
        "",
        "| method | nuScenes MiD [CI95] (n) | nuScenes coverage | nuScenes RTE median % | nuScenes bins 0-3 / 3-6 / 6-20 | B1-eval MiD [CI95] (n) | B1-eval coverage | B1-eval false events/h | B1-eval bins 0-3 / 3-6 / 6-20 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    npm, kbm = R["nusc_ttc"]["primary"]["methods"], R["kitti_b1"]["methods"]
    for m in ["T0", "T1", "T2", "T3", "T4", "OX-M"]:
        a_, b_ = npm.get(m), kbm.get(m)
        bins = lambda v: " / ".join(
            f"{v['bins'][k]['mid_mean']:.1f}" if k in v["bins"] else "-"
            for k in ("0-3", "3-6", "6-20")
        )  # noqa: E731
        fe = get(R["kitti_b1"], "v8_metrics", m, "false_events_per_hour")
        L.append(
            f"| {m} | "
            + ("n/a" if a_ is None else f"{ci(a_['mid'], 1)} ({a_['n']})")
            + " | "
            + ("n/a" if a_ is None else f"{a_['coverage']:.3f}")
            + " | "
            + ("n/a" if a_ is None else f"{a_['rte_median_pct']:.1f}")
            + " | "
            + ("n/a" if a_ is None else bins(a_))
            + " | "
            + ("n/a" if b_ is None else f"{ci(b_['mid'], 1)} ({b_['n']})")
            + " | "
            + ("n/a" if b_ is None else f"{b_['coverage']:.3f}")
            + f" | {fe if fe is None else round(fe, 2)} | "
            + ("n/a" if b_ is None else bins(b_))
            + " |"
        )
    L += [
        "",
        f"nuScenes false alerts per hour: {R['nusc_ttc']['hysteresis_false_alerts']}.",
        "",
    ]
    # ---- table 3: nuScenes paper comparison
    pn = paper["nuscenes_table2"]["methods"]
    L += [
        "## Table 3. nuScenes, paper protocol (GT boxes, GT = z_center; ours = near-face estimate + 1/2 class length prior)",
        "",
        "Paper rows are trained ON nuScenes (their val split); ours are zero-shot from KITTI on 23 val scenes of blob 01 (Car/Pedestrian/Cyclist with LiDAR points in the box), so the rows are NOT like for like.",
        "",
        "| method | AbsRel | RMSE (m) | delta1 | training data | source |",
        "|---|---|---|---|---|---|",
    ]
    for r in ("D0", "D2", "D4", "L1", "L2"):
        c = get(ND, "gt|z_center|primary", "rungs", r)
        if c:
            L.append(
                f"| ours {r} | {ci(c['ci']['abs_rel'])} | {c['metrics']['rmse']:.3f} | {c['metrics']['d1']:.3f} | KITTI only (zero-shot) | this run |"
            )
    for n_, v in pn.items():
        L.append(
            f"| {n_} | {v['abs_rel']:.4f} | {v['rmse']:.3f} | {v['d1']:.4f} | nuScenes | {paper['source']} |"
        )
    zs = paper["nuscenes_zero_shot_table5"]
    k_, v_ = next(iter((k, v) for k, v in zs.items() if k != "protocol"))
    L += [
        f"| {k_} | {v_['abs_rel']:.4f} | - | - | MOTSynth (zero-shot) | {paper['source']} |",
        "",
    ]
    L += [
        "Pedestrian only (the zero-shot paper row is Pedestrian only), GT boxes, z_center:",
        "",
        "| method | n | AbsRel [CI95] |",
        "|---|---|---|",
    ]
    for r in ("D0", "D2", "D4", "L1", "L2"):
        c = get(ND, "gt|z_center|ped", "rungs", r)
        if c:
            L.append(f"| ours {r} | {c['n']} | {ci(c['ci']['abs_rel'])} |")
    L += [f"| {k_} | - | {v_['abs_rel']:.4f} |", ""]
    lp = R["nusc_depth"].get("l_prior_kitti_train")
    L += [f"L_prior (KITTI train median 3D length per class, m): {json.dumps(lp)}.", ""]
    # ---- table 4: KITTI paper comparison
    pk = paper["kitti_table3"]["methods"]
    car11 = p11["distance_kitti_3dop"]["methods"]
    L += [
        f"## Table 4. KITTI Object {split}, paper protocol (GT boxes, GT = df_exact = LiDAR p10)",
        "",
        "Ours = near-face estimates scored against df_exact exactly as in v11; classes: all 6 prior classes ('All' row of the paper has all non-DontCare classes).",
        "",
        "| method | AbsRel (All) | AbsRel (Car) | RMSE (Car) | delta1 (Car) | source |",
        "|---|---|---|---|---|---|",
    ]
    for r in ("D0", "D2", "D4", "L1", "L2"):
        c, cc = (
            get(KD, "gt|df_exact|all6", "rungs", r),
            get(KD, "gt|df_exact|car", "rungs", r),
        )
        if c:
            L.append(
                f"| ours {r} | {ci(c['ci']['abs_rel'])} | "
                + (
                    "n/a"
                    if not cc
                    else f"{ci(cc['ci']['abs_rel'])} | {cc['metrics']['rmse']:.3f} | {cc['metrics']['d1']:.3f}"
                )
                + " | this run |"
            )
    carmap = {
        "DisNet": car11["DisNet (re-run by DistFormer)"]["Car"],
        "Zhu & Fang": car11["Zhu & Fang, enhanced (re-run by DistFormer)"]["Car"],
        "DistFormer": car11["DistFormer (+MoM)"]["Car"],
    }
    for n_, v in pk.items():
        cv = carmap.get(n_)
        L.append(
            f"| {n_} | {v['abs_rel']:.4f} | "
            + (
                "- | - | -"
                if not cv
                else f"{cv['abs_rel']:.4f} | {cv.get('rmse', '-')} | {cv.get('d1', '-')}"
            )
            + f" | {paper['source']} |"
        )
    # ---- table 5: cost
    lat = proto["latency_ms_cpu_1thread"]
    L += [
        "",
        "## Table 5. Cost, ms per object (CPU, 1 thread, this desktop; copied from part B / v11 / v10 exports)",
        "",
        "| rung | ms / object | note |",
        "|---|---|---|",
        f"| D0-D4 (numpy, batch amortised) | {lat['ladder_D0_D4_per_object']['batch_amortised_ms']:.4f} | single pandas row call {lat['ladder_D0_D4_per_object']['single_row_pandas_call_ms']:.3f} ms (upper bound); a phone port is plain floats |",
        f"| D3 vanishing point | {lat['D3_vp_per_frame']['ms']:.3f} per frame | line fits only; CLRNet runs anyway for the lane module |",
        f"| D5 / T4 filter step | {lat['D5_step']['ms']:.4f} | HybridEKF step |",
        f"| L1 head (v11, int8 backbone + fp32 MLP) | {lat['v11_head_int8_ms']:.3f} | v11 final.json |",
        f"| L2 head int8 | {lat['l2_head_int8']['mean_ms']:.3f} | fp32 {lat['l2_head_fp32']['mean_ms']:.3f} |",
        f"| T3 KLT scale cue | {lat['klt_per_object']['mean']:.3f} | median {lat['klt_per_object']['median']:.3f}, p95 {lat['klt_per_object']['p95']:.3f} |",
        f"| OX-M int8 (pair) | {lat['oxm_int8_median_ms']:.3f} | v10 export, median |",
        "",
    ]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.md").write_text("\n".join(L), encoding="utf-8")
    inputs = [a.results, a.protocol, a.paper, a.paper_v11]
    (out / "sources.json").write_text(
        json.dumps(
            {
                "inputs": {rel(p): sha256(p) for p in inputs},
                "script": "scripts/121_v12_tables.py",
                "script_sha256": sha256(Path(__file__)),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print("wrote", out / "compare.md")


if __name__ == "__main__":
    sys.exit(main())
