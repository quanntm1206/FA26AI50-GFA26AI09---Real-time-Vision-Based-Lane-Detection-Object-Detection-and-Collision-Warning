#!/usr/bin/env python3
"""Consolidated module validation report (validation_protocol_v1): Lane / Object / Depth on PC and phone.

Reads the per-module result JSONs under --root (artifacts/validation_v1) plus the depth artifacts under --risk-root,
writes validation_summary.json, summary.md and charts drawn from that data (charts as code). Offline research analysis;
not a real-vehicle safety system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

NOTE = "offline research analysis; not a real-vehicle safety system"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def opt(path: Path) -> Any:
    return load(path) if path.is_file() else None


def g(d: Any, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def collect(root: Path, risk: Path, protocol: dict) -> dict:
    lane = opt(root / "lane/culane_test/phone_lane_culane.json") or {}
    bdd_lane = opt(root / "lane/bdd_val/bdd_lane_eval.json") or {}
    par = {s: opt(root / f"phone/{s}/parity.json") for s in ("culane_test", "bdd_val", "kitti_object")}
    par_fp32 = opt(root / "phone/bdd_val/fp32_parity.json")
    pc_models = []
    for f in sorted((root / "object/pc_bdd_val/per_model").glob("*.json")):
        r = load(f)
        pc_models.append({k: r.get(k) for k in ("name", "imgsz", "mAP50", "mAP50_95", "mAP50_shared8", "mAP50_95_shared8", "precision", "recall")}
                         | {"inference_ms": g(r, "speed", "inference")})
    phone_obj = {p: opt(root / f"object/phone_{p}_val/result.json") for p in ("fp32", "int8")}
    xdom = {d.name: g(opt(d / "result.json") or {}, "mAP50") for d in sorted((root / "object/kitti_xdomain").glob("*")) if d.is_dir()}
    trk = opt(root / "object/tracking_repro/tracking/tracking_metrics.json") or opt(root / "object/tracking_repro/tracking_metrics.json") or {}
    kitti_full = opt(risk / "kitti_full_v1/decision_kitti_full_v1.json") or {}
    dav2 = opt(risk / "dav2_size_v1/test_result.json") or {}
    rng_k = opt(root / "depth/phone_range_kitti_object/phone_range_kitti_object.json") or {}
    rng_c = opt(root / "depth/carla_v5/phone_range_carla_v5.json") or {}

    rec = g(protocol, "object", "pc_recorded", default={})
    by_name = {m["name"]: m for m in pc_models}
    reproduce = {}
    for name, key, recorded in (("yolov8s@640", "mAP50_95", g(rec, "yolov8s@640", "mAP50_95")),
                                ("yolov8s@960", "mAP50_95", g(rec, "yolov8s@960", "mAP50_95")),
                                ("yolov10s@640", "mAP50_95", g(rec, "yolov10s", "mAP50_95"))):
        v = g(by_name, name, key)
        reproduce[name] = {"value": v, "recorded": recorded, "pass": None if v is None or recorded is None else abs(v - recorded) <= 0.01}
    trk_f = trk.get("metrics_kitti_filtered") or {}
    reproduce["tracking_IDF1"] = {"value": trk_f.get("IDF1"), "recorded": 0.7117,
                                  "pass": None if trk_f.get("IDF1") is None else abs(trk_f["IDF1"] - 0.7117) <= 0.01}
    reproduce["tracking_MOTA"] = {"value": trk_f.get("MOTA"), "recorded": 0.6419,
                                  "pass": None if trk_f.get("MOTA") is None else abs(trk_f["MOTA"] - 0.6419) <= 0.01}
    fp32_50, int8_50 = g(phone_obj, "fp32", "mAP50"), g(phone_obj, "int8", "mAP50")
    gates = {
        "lane_phone_clrnet_culane_test": g(lane, "gate", "models", "clrnet"),
        "lane_phone_ufld_culane_test": g(lane, "gate", "models", "ufld"),
        "object_reproduce_recorded": reproduce,
        "object_int8_vs_fp32_mAP50": {"int8": int8_50, "fp32": fp32_50, "threshold": None if fp32_50 is None else fp32_50 - 0.03,
                                      "pass": None if None in (fp32_50, int8_50) else int8_50 >= fp32_50 - 0.03},
        "depth_phone_range_kitti_object": rng_k.get("gate"),
        "depth_dav2_input_size_test": {"decision": dav2.get("decision"), **(dav2.get("gate") or {})},
        "parity_lane_clrnet": g(par, "culane_test", "gates", "lane_clrnet"),
        "parity_lane_ufld": g(par, "culane_test", "gates", "lane_ufld"),
        "parity_object_int8": g(par, "bdd_val", "gates", "object"),
        "parity_range": g(par, "kitti_object", "gates", "range"),
    }
    return {
        "lane": {
            "culane_test_phone": {m: {k: g(lane, "models", m, "overall", k) for k in ("f_measure", "precision", "recall")}
                                  | {"latency_ms_p50": g(lane, "models", m, "latency_ms_p50"), "scenarios": {s: g(v, "f_measure") for s, v in (g(lane, "models", m, "scenarios", default={}) or {}).items()}}
                                  for m in ("clrnet", "ufld")},
            "culane_test_pc_recorded": g(protocol, "lane", "pc_recorded_culane_test"),
            "paper": g(protocol, "paper_references_verified_2026_10_14"),
            "provider_equivalence_cpu_cuda": lane.get("provider_equivalence"),
            "bdd_val_phone": {m: {"overall": g(bdd_lane, "models", m, "overall"), "overall_w15": g(bdd_lane, "models", m, "overall_w15") or g(bdd_lane, "models", m, "sensitivity_w15"),
                                  "groups": {k: g(v, "f_measure") for k, v in (g(bdd_lane, "models", m, "groups", default={}) or {}).items()}}
                              for m in ("clrnet", "ufld")},
            "bdd_merges": bdd_lane.get("n_merges"),
        },
        "object": {"pc_bdd_val": pc_models, "phone_bdd_val": {p: None if r is None else {k: r.get(k) for k in ("mAP50", "mAP50_95", "operating_point", "latency_ms")} for p, r in phone_obj.items()},
                   "kitti_cross_domain_mAP50": xdom, "tracking_kitti_0011_0020": {"raw": trk.get("metrics"), "filtered": {k: trk_f.get(k) for k in ("IDF1", "MOTA", "ID_switches")}}},
        "depth": {"kitti_full": {k: kitti_full.get(k) for k in ("decision_system", "decision_depth", "per_cue_clean_absrel_p50")},
                  "dav2_input_size": {"baseline": dav2.get("baseline"), "selected": dav2.get("selected"), "metrics": {s: {k: g(dav2, "metrics", s, k) for k in ("absrel_p50", "delta1", "latency_p50")} for s in (g(dav2, "metrics", default={}) or {})}},
                  "phone_range_kitti_object": {m: {k: v.get(k) for k in ("n", "absrel_p50", "delta1", "signed_median_log_ratio")} for m, v in (rng_k.get("methods") or {}).items()},
                  "carla_v5_lead_range_0_40": {m: g(v, "all", "0-40") for m, v in (rng_c.get("methods") or {}).items()},
                  "carla_v5_lead_range_40_80": {m: g(v, "all", "40-80") for m, v in (rng_c.get("methods") or {}).items()}},
        "phone_on_device": {s: None if p is None else {"gates": p.get("gates"), "latency": g(p, "latency_phone")} for s, p in par.items()}
                           | {"bdd_val_fp32_diagnostic": None if par_fp32 is None else {"gates": par_fp32.get("gates"), "object": {k: g(par_fp32, "object", k) for k in ("match_rate", "matched", "replica_boxes")}}},
        "gates": gates,
    }


def charts(s: dict, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    # Lane CULane test: phone vs PC recorded vs paper
    pc = s["lane"]["culane_test_pc_recorded"] or {}
    paper = {"CLRNet-R18": 0.7958, "UFLD-R18": 0.684, "LaneATT-R18": 0.7513, "RESA-R50": 0.753}
    names = ["CLRNet-R18", "UFLD-R18", "LaneATT-R18", "RESA-R50", "LSTR", "Canny-Hough"]
    phone = {"CLRNet-R18": s["lane"]["culane_test_phone"]["clrnet"]["f_measure"], "UFLD-R18": s["lane"]["culane_test_phone"]["ufld"]["f_measure"]}
    fig, ax = plt.subplots(figsize=(9, 4))
    x = range(len(names))
    w = 0.27
    ax.bar([i - w for i in x], [paper.get(n, 0) or 0 for n in names], w, label="paper")
    ax.bar(list(x), [pc.get(n, 0) or 0 for n in names], w, label="PC (project, recorded)")
    ax.bar([i + w for i in x], [phone.get(n, 0) or 0 for n in names], w, label="phone ONNX path")
    ax.set_xticks(list(x), names, rotation=15)
    ax.set_ylabel("CULane test F1@IoU0.5")
    ax.set_title("Lane — CULane test (34,680 images)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "lane_culane_f1.png", dpi=120)
    plt.close(fig)
    files.append("lane_culane_f1.png")
    # Object BDD val mAP50-95
    rows = sorted(s["object"]["pc_bdd_val"], key=lambda r: -(r["mAP50_95"] or 0))
    for p in ("fp32", "int8"):
        r = s["object"]["phone_bdd_val"].get(p)
        if r:
            rows.append({"name": f"phone ONNX 320 {p}", "mAP50_95": r["mAP50_95"], "mAP50": r["mAP50"]})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh([r["name"] for r in rows][::-1], [r["mAP50_95"] or 0 for r in rows][::-1])
    ax.set_xlabel("BDD100K val mAP50-95 (10,000 images)")
    ax.set_title("Object detection — PC checkpoints vs phone build")
    fig.tight_layout()
    fig.savefig(out / "object_bdd_map.png", dpi=120)
    plt.close(fig)
    files.append("object_bdd_map.png")
    # Depth: range AbsRel by method (KITTI Object g1, CARLA v5 0-40 m)
    k = s["depth"]["phone_range_kitti_object"]
    c = s["depth"]["carla_v5_lead_range_0_40"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(list(k), [v.get("absrel_p50") or 0 for v in k.values()])
    axes[0].set_title("KITTI Object g1 GT boxes (LiDAR 3D GT)")
    axes[0].set_ylabel("range AbsRel p50")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(list(c), [(v or {}).get("absrel_p50") or 0 for v in c.values()])
    axes[1].set_title("CARLA v5 selected lead, 0-40 m")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out / "depth_range_absrel.png", dpi=120)
    plt.close(fig)
    files.append("depth_range_absrel.png")
    # Phone parity rates
    gt = s["gates"]
    items = [("lane CLRNet", g(gt, "parity_lane_clrnet", "rate")), ("lane UFLD", g(gt, "parity_lane_ufld", "rate")),
             ("object int8", g(gt, "parity_object_int8", "rate")),
             ("object fp32 (diag.)", g(s, "phone_on_device", "bdd_val_fp32_diagnostic", "object", "match_rate")),
             ("range", 1.0 if g(gt, "parity_range", "pass") else 0.0)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar([i[0] for i in items], [i[1] or 0 for i in items])
    ax.axhline(0.95, color="k", ls="--", lw=1, label="gate 0.95")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("match rate A73 vs PC replica")
    ax.set_title("On-device parity (200 images per dataset)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "phone_parity.png", dpi=120)
    plt.close(fig)
    files.append("phone_parity.png")
    return files


def fmt(v, nd=4):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_md(s: dict, out: Path, files: list[str]) -> None:
    L = ["# Module validation v1 — Lane / Object / Depth on PC and phone", "", f"_{NOTE}_", "", "## Gates (pre-registered, validation_protocol_v1)", "",
         "| gate | value | threshold | result |", "|---|---|---|---|"]
    gt = s["gates"]
    for name in ("lane_phone_clrnet_culane_test", "lane_phone_ufld_culane_test"):
        v = gt.get(name) or {}
        L.append(f"| {name} | {fmt(v.get('f1'))} | {fmt(v.get('threshold'))} | {'PASS' if v.get('pass') else 'FAIL'} |")
    for k, v in gt["object_reproduce_recorded"].items():
        L.append(f"| reproduce {k} | {fmt(v['value'])} | {fmt(v['recorded'])} ± 0.01 | {'PASS' if v['pass'] else 'FAIL'} |")
    v = gt["object_int8_vs_fp32_mAP50"]
    L.append(f"| object int8 mAP50 ≥ fp32 − 0.03 | {fmt(v['int8'])} | {fmt(v['threshold'])} | {'PASS' if v['pass'] else 'FAIL'} |")
    v = gt.get("depth_phone_range_kitti_object") or {}
    L.append(f"| depth phone range ≤ PC size cue + 0.02 (KITTI g1) | {fmt(v.get('value'))} | {fmt(v.get('threshold'))} | {'PASS' if v.get('pass') else 'FAIL'} |")
    v = gt.get("depth_dav2_input_size_test") or {}
    L.append(f"| DAv2 1218x364 AbsRel improvement ≥ 20 %, δ1 not worse | {fmt(v.get('absrel_p50_relative_improvement'))} | 0.20 | {v.get('decision')} |")
    for name in ("parity_lane_clrnet", "parity_lane_ufld", "parity_object_int8"):
        v = gt.get(name) or {}
        L.append(f"| on-device {name} | {fmt(v.get('rate'))} | 0.95 | {'PASS' if v.get('pass') else 'FAIL'} |")
    v = gt.get("parity_range") or {}
    L.append(f"| on-device parity_range (all boxes ≤ 1 %) | {v.get('all_within_1pct')} | true | {'PASS' if v.get('pass') else 'FAIL'} |")
    L += ["", "## Lane — CULane test (official evaluator, F1@IoU0.5)", "", "| model | phone path F1 | PC recorded | paper |", "|---|---|---|---|"]
    pc = s["lane"]["culane_test_pc_recorded"] or {}
    L.append(f"| CLRNet-R18 | {fmt(s['lane']['culane_test_phone']['clrnet']['f_measure'])} | {fmt(pc.get('CLRNet-R18'))} | 0.7958 |")
    L.append(f"| UFLD-R18 | {fmt(s['lane']['culane_test_phone']['ufld']['f_measure'])} | {fmt(pc.get('UFLD-R18'))} | 0.684 |")
    for n in ("LaneATT-R18", "RESA-R50", "LSTR", "Canny-Hough"):
        L.append(f"| {n} | - | {fmt(pc.get(n))} | - |")
    L += ["", "Per scenario (phone path): " + ", ".join(f"{k} {fmt(v, 3)}" for k, v in s["lane"]["culane_test_phone"]["clrnet"]["scenarios"].items()),
          "(crossroad has no GT lanes; the official evaluator only counts false positives there, so F1 is 0 by definition)", "",
          "## Lane — BDD100K val (report, CULane-style F1 at 1280x720, app crop)", ""]
    for m, v in s["lane"]["bdd_val_phone"].items():
        o = v.get("overall") or {}
        L.append(f"- {m}: F1 {fmt(o.get('f_measure'))} (P {fmt(o.get('precision'))}, R {fmt(o.get('recall'))})")
    L += ["", "## Object — BDD100K val 10,000 (mAP, conf 0.001)", "", "| model | mAP50 | mAP50-95 | mAP50-95 (8 shared classes) | GPU inference ms |", "|---|---|---|---|---|"]
    for r in sorted(s["object"]["pc_bdd_val"], key=lambda r: -(r["mAP50_95"] or 0)):
        L.append(f"| {r['name']} | {fmt(r['mAP50'])} | {fmt(r['mAP50_95'])} | {fmt(r['mAP50_95_shared8'])} | {fmt(r['inference_ms'], 1)} |")
    for p, r in s["object"]["phone_bdd_val"].items():
        if r:
            op = r.get("operating_point") or {}
            L.append(f"| phone ONNX 320 {p} (app decode) | {fmt(r['mAP50'])} | {fmt(r['mAP50_95'])} | - | CPU p50 {fmt(g(r, 'latency_ms', 'threads_4', 'p50'), 1)} (4 thr) |")
            L.append(f"|   ↳ app operating point conf 0.30 | P {fmt(op.get('precision'), 3)} | R {fmt(op.get('recall'), 3)} | | |")
    L += ["", "KITTI Tracking cross-domain mAP50: " + ", ".join(f"{k} {fmt(v)}" for k, v in s["object"]["kitti_cross_domain_mAP50"].items()), "",
          "Tracking KITTI 0011-0020 (yolov8s@960 + BoT-SORT, filtered): " + ", ".join(f"{k} {fmt(v)}" for k, v in s["object"]["tracking_kitti_0011_0020"]["filtered"].items()), "",
          "## Depth / range", "", f"- KITTI full (21 seq, LiDAR GT): {s['depth']['kitti_full'].get('decision_system')}", f"- {s['depth']['kitti_full'].get('decision_depth')}", ""]
    L += ["| KITTI Object g1 GT boxes | n | AbsRel p50 | δ1 | signed log |", "|---|---|---|---|---|"]
    for m, v in s["depth"]["phone_range_kitti_object"].items():
        L.append(f"| {m} | {v.get('n')} | {fmt(v.get('absrel_p50'))} | {fmt(v.get('delta1'), 3)} | {fmt(v.get('signed_median_log_ratio'), 3)} |")
    L += ["", "| CARLA v5 lead 0-40 m | coverage | AbsRel p50 | signed median |", "|---|---|---|---|"]
    for m, v in s["depth"]["carla_v5_lead_range_0_40"].items():
        v = v or {}
        L.append(f"| {m} | {fmt(v.get('coverage'), 3)} | {fmt(v.get('absrel_p50'))} | {fmt(v.get('signed_median_rel'), 3)} |")
    L += ["", "| DAv2 box-core (KITTI Object g1) | AbsRel p50 | δ1 | latency p50 ms |", "|---|---|---|---|"]
    for size, v in s["depth"]["dav2_input_size"]["metrics"].items():
        L.append(f"| {size} | {fmt(v.get('absrel_p50'))} | {fmt(v.get('delta1'), 3)} | {fmt(v.get('latency_p50'), 1)} |")
    L += ["", "## Phone on-device (A73, 200 images per dataset)", ""]
    for sname, v in s["phone_on_device"].items():
        if v:
            L.append(f"- {sname}: gates {json.dumps(v.get('gates'))}")
            for task, lat in ((v.get("latency") or {}).get("tasks") or {}).items():
                L.append(f"  - {task}: infer p50/p95 {fmt(lat.get('infer_ms_p50'), 1)}/{fmt(lat.get('infer_ms_p95'), 1)} ms, "
                         f"total p50/p95 {fmt(lat.get('total_ms_p50'), 1)}/{fmt(lat.get('total_ms_p95'), 1)} ms")
            lat = v.get("latency") or {}
            if lat.get("thermal_status_hist") is not None:
                L.append(f"  - thermal status histogram {json.dumps(lat.get('thermal_status_hist'))}, battery °C {json.dumps(lat.get('battery_temp_c'))}")
    L += ["", "## Charts", ""] + [f"![{f}]({f})" for f in files] + ["", f"_{NOTE}_"]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="artifacts/validation_v1")
    ap.add_argument("--risk-root", required=True, help="artifacts/risk")
    ap.add_argument("--protocol", default=str(Path(__file__).resolve().parents[2] / "configs/validation/validation_protocol_v1.json"))
    ap.add_argument("--git-commit", default=None)
    a = ap.parse_args(argv)
    root, proto_path = Path(a.root), Path(a.protocol)
    s = collect(root, Path(a.risk_root), load(proto_path))
    s["protocol_sha256"] = hashlib.sha256(proto_path.read_bytes()).hexdigest()
    s["git_commit"] = a.git_commit
    s["note"] = NOTE
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    files = charts(s, out)
    (out / "validation_summary.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    write_md(s, out, files)
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
