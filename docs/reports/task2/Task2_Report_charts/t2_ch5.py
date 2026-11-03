"""Task 2 report — Chương V (prototype v1 + validation v1/v2/v3, 13–15/10).

All inputs are copied into ch5_assets/ (images, result JSON, the original chart scripts), so the report never links to an
outside drive; every number is read from those copies. New figures are drawn here with matplotlib.
"""
from __future__ import annotations

import json
import re
import shutil
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import t2_data as D  # noqa: E402
import t2_figs as F  # noqa: E402

A = D.HERE / "ch5_assets"
DEMO = Path(r"G:\My Drive\ADAS\demo version 1")
V1 = Path(r"E:\FA26AI71_Quan\artifacts\validation_v1")
V2 = Path(r"E:\FA26AI71_Quan\artifacts\validation_v2")
V3 = Path(r"E:\FA26AI71_Quan\artifacts\validation_v3\lane_events")
PROTO = Path(r"E:\wt_cursor_proto")

COPY = {  # key -> (source, name inside ch5_assets)
    # demo v1 (D1-D4)
    "c5_demo_readme": (DEMO / "README.md", "demo/README.md"),
    "c5_d4_readme": (DEMO / "D4_lane_events/README.md", "demo/D4_README.md"),
    "c5_d1_summary": (DEMO / "D1_pc_live_phone_stream/d1_summary.json", "demo/d1_summary.json"),
    "c5_d1_metrics": (DEMO / "D1_pc_live_phone_stream/d1_metrics.jsonl", "demo/d1_metrics.jsonl"),
    "c5_profile_yaml": (Path(r"E:\wt_khang_proto\Phân chia\Khang\adas-geodepth\configs\data\kitti_tracking.yaml"), "pipeline/kitti_tracking.yaml"),
    "c5_d2_summary": (DEMO / "D2_phone_video_replay/d2_summary.json", "demo/d2_summary.json"),
    "c5_d3_summary": (DEMO / "D3_carla_live/live_ep5_summary.json", "demo/d3_live_ep5_summary.json"),
    "c5_d3_metrics": (DEMO / "D3_carla_live/live_ep5_metrics.jsonl", "demo/d3_live_ep5_metrics.jsonl"),
    "c5_d4_pc_metrics": (DEMO / "D4_lane_events/pc/pc_094055_lanechange_160s/metrics.jsonl", "demo/d4_pc_094055_metrics.jsonl"),
    "c5_d4_phone_events": (DEMO / "D4_lane_events/phone/solid_082052/run_20261015_025957/events.csv", "demo/d4_phone_082052_events.csv"),
    "c5_evidence_index": (Path(r"C:\adas_demo\evidence\index.md"), "demo/evidence_index.md"),
    "c5_img_d1": (DEMO / "D1_pc_live_phone_stream/dashboard_t20s_too_close.jpg", "img/d1_dashboard_too_close.jpg"),
    "c5_img_d2": (DEMO / "D2_phone_video_replay/d2_t60s.png", "img/d2_phone_t60s.png"),
    "c5_img_d3": (DEMO / "D3_carla_live/dashboard_t40s_safe_braking.jpg", "img/d3_carla_dashboard.jpg"),
    "c5_img_d4_lc": (DEMO / "D4_lane_events/pc/pc_094055_lanechange_160s/still_1_LANE_CHANGE_RIGHT.jpg", "img/d4_pc_lane_change_right.jpg"),
    "c5_img_d4_solid": (DEMO / "D4_lane_events/pc/pc_082052_solid_left_50s/still_0_VIOLATION_SOLID_LEFT.jpg", "img/d4_pc_violation_solid_left.jpg"),
    "c5_img_d4_phone": (DEMO / "D4_lane_events/phone/solid_082052/shot_t28s.png", "img/d4_phone_crossing_left.png"),
    # validation v1
    "c5_v1_summary_md": (V1 / "report/summary.md", "validation_v1/summary.md"),
    "c5_v1_summary": (V1 / "report/validation_summary.json", "validation_v1/validation_summary.json"),
    "c5_v1_png_lane": (V1 / "report/lane_culane_f1.png", "validation_v1/lane_culane_f1.png"),
    "c5_v1_png_obj": (V1 / "report/object_bdd_map.png", "validation_v1/object_bdd_map.png"),
    "c5_v1_png_depth": (V1 / "report/depth_range_absrel.png", "validation_v1/depth_range_absrel.png"),
    "c5_v1_png_parity": (V1 / "report/phone_parity.png", "validation_v1/phone_parity.png"),
    "c5_v1_script": (PROTO / "scripts/validation/build_validation_report.py", "validation_v1/build_validation_report.py"),
    "c5_v1_protocol": (PROTO / "configs/validation/validation_protocol_v1.json", "validation_v1/validation_protocol_v1.json"),
    # validation v2
    "c5_v2_summary_md": (V2 / "summary.md", "validation_v2/summary.md"),
    "c5_v2_vtype": (V2 / "vehicle_type/decision/decision.json", "validation_v2/vtype_decision.json"),
    "c5_v2_g4": (V2 / "vehicle_type/g4_parity/g4_parity.json", "validation_v2/vtype_g4_parity.json"),
    "c5_v2_ufld_parity": (V2 / "ufld/test_parity.json", "validation_v2/ufld_test_parity.json"),
    "c5_v2_ufld_test": (V2 / "ufld/culane_test_local1/phone_lane_culane.json", "validation_v2/ufld_culane_test_local1.json"),
    "c5_v2_ufld_sel": (V2 / "ufld/selection.json", "validation_v2/ufld_selection.json"),
    "c5_v2_int8": (V2 / "int8/int8_accuracy_parity.json", "validation_v2/int8_accuracy_parity.json"),
    "c5_v2_prot_vtype": (PROTO / "configs/validation/phone_vehicle_type_protocol_v1.json", "validation_v2/phone_vehicle_type_protocol_v1.json"),
    "c5_v2_prot_ufld": (PROTO / "configs/validation/ufld_decode_protocol_v1.json", "validation_v2/ufld_decode_protocol_v1.json"),
    "c5_v2_prot_int8": (PROTO / "configs/validation/int8_accuracy_parity_protocol_v1.json", "validation_v2/int8_accuracy_parity_protocol_v1.json"),
    # validation v3 lane events
    "c5_le_summary_md": (V3 / "summary.md", "lane_events/summary.md"),
    "c5_le_metrics": (V3 / "score_test_v2/metrics.json", "lane_events/metrics_test_v2.json"),
    "c5_le_spot": (V3 / "review_test/user_spotcheck.json", "lane_events/user_spotcheck.json"),
    "c5_le_relabel": (V3 / "review_test/silver_relabel_log.json", "lane_events/silver_relabel_log.json"),
    "c5_le_protocol": (PROTO / "configs/validation/lane_events_protocol_v1.json", "lane_events/lane_events_protocol_v1.json"),
    "c5_le_png_gates": (V3 / "charts/gates_g1_g4.png", "lane_events/gates_g1_g4.png"),
    "c5_le_png_g5": (V3 / "charts/g5_parity_before_after.png", "lane_events/g5_parity_before_after.png"),
    "c5_le_png_sessions": (V3 / "charts/per_session_counts.png", "lane_events/per_session_counts.png"),
    "c5_le_script": (V3 / "charts/make_charts.py", "lane_events/make_charts.py"),
}
for s in ("20261004_094055", "20261004_132657"):
    COPY[f"c5_g5_before_{s[-6:]}"] = (V3 / f"g5/parity_{s}.json", f"lane_events/parity_{s}.json")
    COPY[f"c5_g5_after_{s[-6:]}"] = (V3 / f"g5/parity_v2_{s}.json", f"lane_events/parity_v2_{s}.json")


def copy_assets() -> None:
    for key, (src, name) in COPY.items():
        dst = A / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copyfile(src, dst)
        D.SRC[key] = dst


def J(k):
    return json.loads(D.SRC[k].read_text(encoding="utf-8"))


def jsonl(k):
    return [json.loads(l) for l in D.SRC[k].read_text(encoding="utf-8").splitlines() if l.strip()]


def stream_stats(k) -> dict:
    """fps and e2e latency of a live run, computed from its metrics.jsonl."""
    rows = jsonl(k)
    t = np.array([r["t_ns"] for r in rows], float)
    e = np.array([r["e2e_latency_ms"] for r in rows if r.get("e2e_latency_ms") is not None], float)
    ev = [r["lane_events"] for r in rows if r.get("lane_events")]
    return {"frames": len(rows), "fps": (len(rows) - 1) / ((t.max() - t.min()) / 1e9), "e2e_p50": float(np.percentile(e, 50)),
            "e2e_p95": float(np.percentile(e, 95)), "event_rows": ev}


def md(k, pat):
    m = re.search(pat, D.SRC[k].read_text(encoding="utf-8"))
    assert m, (k, pat)
    return m


def load() -> dict:
    copy_assets()
    d = {"d1": J("c5_d1_summary"), "d2": J("c5_d2_summary"), "d3": J("c5_d3_summary"), "d3s": stream_stats("c5_d3_metrics"),
         "d4pc": stream_stats("c5_d4_pc_metrics"), "v1": J("c5_v1_summary"), "vtype": J("c5_v2_vtype"), "g4": J("c5_v2_g4"),
         "ufld_par": J("c5_v2_ufld_parity"), "ufld_test": J("c5_v2_ufld_test"), "ufld_sel": J("c5_v2_ufld_sel"), "int8": J("c5_v2_int8"), "le": J("c5_le_metrics"),
         "spot": J("c5_le_spot"), "relabel": J("c5_le_relabel"), "prot": J("c5_le_protocol")}
    d["g5"] = {s: (J(f"c5_g5_before_{s}"), J(f"c5_g5_after_{s}")) for s in ("094055", "132657")}
    # before/after table (summary.md, rows "Before both changes" / "After relabel only" / "Final")
    rows = re.findall(r"^\| (Before both changes|After relabel only|Final) \| ([^|]+)\| ([^|]+)\| ([^|]+)\| ([^|]+)\|$",
                      D.SRC["c5_le_summary_md"].read_text(encoding="utf-8"), re.M)
    assert len(rows) == 3, rows
    d["le_hist"] = [[c.strip().replace("*", "") for c in r] for r in rows]
    d["d4_phone_fps"] = md("c5_le_summary_md", r"Phone on-device replay\*\* at ~([\d.]+) fps").group(1)
    d["d4_phone_lc"] = md("c5_le_summary_md", r"094055: (\d) of the (\d) lane changes")
    ev = [l.split(",") for l in D.SRC["c5_d4_phone_events"].read_text(encoding="utf-8").splitlines()[1:]]
    t0 = int(ev[0][0])
    d["d4_phone_violation_s"] = [(int(t) - t0) / 1e9 for t, k, det in ev if k == "lane_event" and det.startswith("VIOLATION_SOLID_LEFT")]
    # D1 (real PC run) per-stage latency p50 from metrics.jsonl
    st = [r["stage_ms"] for r in jsonl("c5_d1_metrics") if r.get("stage_ms")]
    d["d1_stage_p50"] = {k: float(np.percentile([s[k] for s in st if s.get(k) is not None], 50)) for k in ("object", "lane", "depth", "mask")}
    D.SRC["c5_pipeline_modules"] = A / "pipeline_modules.json"
    d["modules"] = J("c5_pipeline_modules")
    d["pvp"] = phone_vs_pc(d)
    return d


def phone_vs_pc(d) -> dict:
    """Numbers of the phone-vs-PC figure/table, all read from the copied JSON (written to ch5_assets/phone_vs_pc.json)."""
    v1, pod = d["v1"], d["v1"]["phone_on_device"]
    clr = next(r for r in D.lane_val() if r["model"].startswith("CLRNet"))
    vt = d["vtype"]["gates"]
    m = md("c5_v2_summary_md", r"CARLA v6 \(new, 8 lead models, 32 ep\), lead 0-40 m AbsRel p50 \| ([\d.]+) \| \*\*([\d.]+)\*\* \| ([\d.]+) \| ([\d.]+) \|")
    out = {
        "accuracy": [
            {"metric": "Lane CLRNet F1 (CULane test)", "pc": v1["lane"]["culane_test_pc_recorded"]["CLRNet-R18"], "phone": v1["lane"]["culane_test_phone"]["clrnet"]["f_measure"]},
            {"metric": "Lane UFLD F1 (CULane test)", "pc": v1["lane"]["culane_test_pc_recorded"]["UFLD-R18"], "phone": d["ufld_test"]["models"]["ufld"]["overall"]["f_measure"]},
            {"metric": "Object mAP50 (BDD 1k, int8)", "pc": d["int8"]["gates"]["A_map_equivalence"]["pc_int8"]["mAP50"], "phone": d["int8"]["device_int8"]["mAP50"],
             "pc_fp32": d["int8"]["gates"]["B_vs_fp32"]["pc_fp32_mAP50"]},
            {"metric": "Khoảng cách AbsRel KITTI g1 (↓)", "pc": float(md("c5_v2_summary_md", r"KITTI Object g1 GT boxes, 0-40 m AbsRel p50 \| [\d.]+ \| \*\*[\d.]+\*\* \| ([\d.]+)").group(1)),
             "phone": vt["G3_kitti_no_regression"]["phone_type"], "lower_better": True},
            {"metric": "Khoảng cách AbsRel CARLA v6 (↓)", "pc": vt["G2_carla_close_to_pc"]["pc_size_cue"], "phone": vt["G2_carla_close_to_pc"]["phone_type"],
             "pc_fused": float(m.group(4)), "lower_better": True},
        ],
        "latency_ms_p50": [
            {"stage": "Lane CLRNet", "pc": d["d1_stage_p50"]["lane"], "pc_src": "D1 stage_ms", "phone": pod["culane_test"]["latency"]["tasks"]["lane_clrnet"]["total_ms_p50"]},
            {"stage": "Object", "pc": d["d1_stage_p50"]["object"], "pc_src": "D1 stage_ms (YOLOv8s@960)", "phone": pod["bdd_val"]["latency"]["tasks"]["object"]["total_ms_p50"]},
            {"stage": "Lane CLRNet (offline, batch 1)", "pc": float(clr["p50_latency_ms"]), "pc_src": "BASELINE_STATUS_MATRIX", "phone": None},
            {"stage": "Lane events (CLRNet + engine)", "pc": None, "phone": d["g5"]["094055"][1]["phone_latency_ms_p50"]},
        ],
        "fps": [{"run": "D1 PC live", "fps": d["d1"]["fps_out"]}, {"run": "D3 CARLA (PC)", "fps": d["d3s"]["fps"]},
                {"run": "D2 phone", "fps": d["d2"]["fps"]}, {"run": "D4 phone replay", "fps": float(d["d4_phone_fps"])}],
        "parity_on_device": {"lane_clrnet": v1["gates"]["parity_lane_clrnet"]["rate"], "lane_ufld_v2": d["ufld_par"]["match_rate"],
                             "object_int8_v2": d["int8"]["detection_agreement_iou50"]["rate"], "vehicle_type_top1": d["g4"]["top1_identical_rate"],
                             "lane_events_marking": d["g5"]["094055"][1]["marking_rate"]},
    }
    (A / "phone_vs_pc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    D.SRC["c5_phone_vs_pc"] = A / "phone_vs_pc.json"
    return out


# ------------------------------------------------------------------ figures
PERCEPTION = ("Object", "Mask", "Loại xe", "Lane", "Depth")


def fig_pipeline_detail(d):
    """Pipeline of prototype v1 with module + model names for PC and phone (labels from pipeline_modules.json)."""
    mods = d["modules"]
    fig, axs = plt.subplots(2, 1, figsize=(8.4, 7.4), gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.12})
    for ax, key, title, col in ((axs[0], "pc", "PC backend (RTX 5060 Ti) — D1 PC live, D3 CARLA", F.LANE_C),
                                (axs[1], "phone", "Điện thoại Samsung A73 on-device — D2 (CPU, ONNX Runtime)", F.DEP_C)):
        rows = mods[key]
        per = [r for r in rows if r["module"] in PERCEPTION]
        post = [r for r in rows if r["module"] not in PERCEPTION and r["module"] != "Input"]
        inp = next(r for r in rows if r["module"] == "Input")
        H = max(len(per), 3) * 10 + 4
        ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.axis("off"); ax.set_title(title, fontsize=8.5, loc="left")

        def label(r, w=60):
            body = textwrap.fill(r["model"], w) + (("\n" + textwrap.fill(r["detail"], w)) if r["detail"] else "")
            return f"{r['module']}\n{body}"
        F.box(ax, 0.5, H / 2 - 6, 14, 12, label(inp, 17), "#f0efec", fs=5.9)
        ys = [H - 2 - (i + 1) * 10 + 1 for i in range(len(per))]
        for r, y in zip(per, ys):
            F.box(ax, 20, y, 27, 8.4, label(r), F.tint(col, 0.22), ec=col, fs=6.0)
            F.arrow(ax, 14.9, H / 2, 19.7, y + 4.2)
        xs = [52, 69.5, 87]
        for i, r in enumerate(post):
            x = xs[min(i, len(xs) - 1)]
            F.box(ax, x, H / 2 - 8, 15.5 if i < 2 else 12.5, 16, label(r, 17 if i < 2 else 14), "#f0efec", fs=5.7)
            if i == 0:
                for y in ys:
                    F.arrow(ax, 47.3, y + 4.2, 51.7, H / 2)
            else:
                F.arrow(ax, xs[i - 1] + 15.7, H / 2, x - 0.3, H / 2)
    fig.text(0.5, 0.005, "Prototype nghiên cứu — KHÔNG phải hệ thống an toàn. Tên module/model và nguồn trích: ch5_assets/pipeline_modules.json",
             ha="center", fontsize=6.8, color=F.INK2, style="italic")
    F.save(fig, "c5_a_proto_arch", "Pipeline prototype v1 trên PC và trên điện thoại: tên module, mô hình, input và tần suất chạy.",
           ["c5_pipeline_modules", "c5_demo_readme", "c5_profile_yaml", "c5_le_protocol"])


def fig_phone_vs_pc(d):
    p = d["pvp"]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.6, 1.25, 0.8], "wspace": 0.5})
    # (a) accuracy, PC vs phone (same metric, same data)
    acc = p["accuracy"]; y = np.arange(len(acc))
    pc = [a["pc"] for a in acc]; ph = [a["phone"] for a in acc]
    axs[0].barh(y - 0.2, pc, 0.38, color=F.LANE_C, label="PC")
    axs[0].barh(y + 0.2, ph, 0.38, color=F.DEP_C, label="Điện thoại A73")
    for i, a in enumerate(acc):
        axs[0].text(a["pc"] + 0.01, i - 0.2, f"{a['pc']:.3f}", va="center", fontsize=6.2, color=F.INK2)
        axs[0].text(a["phone"] + 0.01, i + 0.2, f"{a['phone']:.3f}", va="center", fontsize=6.2, color=F.INK2)
    axs[0].set_yticks(y, [a["metric"] for a in acc], fontsize=6.4); axs[0].invert_yaxis(); axs[0].set_xlim(0, 1.0)
    axs[0].legend(loc="lower right", fontsize=6.5); axs[0].set_title("(a) Độ chính xác (cùng metric, cùng dữ liệu)")
    # (b) latency p50, log scale
    lat = [l for l in p["latency_ms_p50"] if l["pc"] is not None and l["phone"] is not None]
    y = np.arange(len(lat))
    axs[1].barh(y - 0.2, [l["pc"] for l in lat], 0.38, color=F.LANE_C, label="PC")
    axs[1].barh(y + 0.2, [l["phone"] for l in lat], 0.38, color=F.DEP_C, label="Điện thoại")
    for i, l in enumerate(lat):
        axs[1].text(l["pc"] * 1.12, i - 0.2, f"{l['pc']:.0f} ms", va="center", fontsize=6.2, color=F.INK2)
        axs[1].text(l["phone"] * 1.12, i + 0.2, f"{l['phone']:.0f} ms (×{l['phone'] / l['pc']:.0f})", va="center", fontsize=6.2, color=F.INK2)
    axs[1].set_xscale("log"); axs[1].set_xlim(5, 4000); axs[1].set_yticks(y, [l["stage"] for l in lat], fontsize=6.6); axs[1].invert_yaxis()
    axs[1].set_xlabel("ms / frame (p50, log)"); axs[1].set_title("(b) Độ trễ từng stage")
    # (c) fps of the whole pipeline
    fp = p["fps"]; y = np.arange(len(fp))
    cols = [F.LANE_C if "PC" in f["run"] else F.DEP_C for f in fp]
    axs[2].barh(y, [f["fps"] for f in fp], 0.55, color=cols)
    for i, f in enumerate(fp):
        axs[2].text(f["fps"] + 0.4, i, f"{f['fps']:.1f}", va="center", fontsize=6.4, color=F.INK2)
    axs[2].set_yticks(y, [f["run"] for f in fp], fontsize=6.6); axs[2].invert_yaxis(); axs[2].set_xlim(0, 26); axs[2].set_xlabel("fps")
    axs[2].set_title("(c) fps toàn pipeline")
    F.save(fig, "c5_h_phone_vs_pc", "Điện thoại (A73) vs PC: cùng model thì độ chính xác gần như giữ nguyên (detector so int8 @320 với chính nó; "
           "so với PC triển khai @960 thì phone mất ~55% mAP50-95, xem Nhận xét), nhưng chậm hơn hàng chục lần. "
           "F1 lane 'điện thoại' = model ONNX + bộ giải mã của app chấm trên PC; trên máy thật đo bằng parity (mục 4.3–4.4).",
           ["c5_phone_vs_pc", "c5_v1_summary", "c5_v2_int8", "c5_v2_vtype", "c5_d1_metrics", "c5_d2_summary"])


def fig_proto_arch():
    fig, ax = plt.subplots(figsize=(7.8, 3.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    g, b, c = F.tint(F.S[3], 0.25), F.tint(F.LANE_C), F.tint(F.DEP_C)
    F.box(ax, 0.5, 31, 15, 9, "D1 · A73 camera\n(video + GPS)", g)
    F.box(ax, 0.5, 17.5, 15, 9, "D2 · A73\n(camera / replay)", g)
    F.box(ax, 0.5, 4, 15, 9, "D3 · CARLA 0.9.16\n(Town04, 10 fps)", g)
    F.box(ax, 22, 27, 26, 13, "PC backend (RTX 5060 Ti)\nObject YOLOv8s@960 + BoT-SORT\nLane CLRNet-R18 + C16 marking\nDepth DAv2 + GeoDepth (Khang)", b, fs=6.6)
    F.box(ax, 22, 6, 26, 15, "Phone on-device (A73)\nint8 YOLOv8s 320 · CLRNet lanes\nvehicle-type heads · C16 marking\nthermal guard (giới hạn fps)", c, fs=6.6)
    F.box(ax, 54, 27, 20, 13, "Safe-gap rule\n(TT 38/2024) + lead\n+ lane events", "#f0efec", fs=6.6)
    F.box(ax, 54, 7, 20, 13, "Safe-gap + lane events\ntrên phone\n(cùng luật)", "#f0efec", fs=6.6)
    F.box(ax, 80, 27, 19.5, 13, "Dashboard trình duyệt\n+ overlay video\nSAFE / TOO_CLOSE", "#f0efec", fs=6.6)
    F.box(ax, 80, 7, 19.5, 13, "Màn hình phone\n+ log metrics/thermal", "#f0efec", fs=6.6)
    F.arrow(ax, 15.6, 35.5, 21.7, 34); F.arrow(ax, 15.6, 9, 21.7, 31); F.arrow(ax, 15.6, 22, 21.7, 14)
    F.arrow(ax, 48.3, 33.5, 53.7, 33.5); F.arrow(ax, 48.3, 13.5, 53.7, 13.5); F.arrow(ax, 74.3, 33.5, 79.7, 33.5); F.arrow(ax, 74.3, 13.5, 79.7, 13.5)
    ax.text(50, 1.2, "Prototype nghiên cứu — KHÔNG phải hệ thống an toàn; cảnh báo chỉ hiển thị", ha="center", fontsize=7, color=F.INK2, style="italic")
    F.save(fig, "c5_a_proto_arch", "Kiến trúc prototype v1: D1 (PC live, phone làm camera), D2 (phone on-device), D3 (CARLA → PC).",
           ["c5_demo_readme", "c5_evidence_index"])


def montage(name, keys_titles, caption, ncols=2, width=7.8, row_h=2.4):
    def rd(p):
        return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), 1), cv2.COLOR_BGR2RGB)
    n = len(keys_titles); nrows = (n + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, row_h * nrows), gridspec_kw={"hspace": 0.18, "wspace": 0.04})
    axs = np.atleast_1d(axs).ravel()
    for a in axs:
        a.axis("off")
    for a, (k, t) in zip(axs, keys_titles):
        a.imshow(rd(D.SRC[k])); a.set_title(t, fontsize=7, fontweight="normal")
    F.save(fig, name, caption, [k for k, _ in keys_titles])


def fig_val1_margin(d):
    """Validation v1 gates on one readable axis: relative margin to the threshold (+ = pass side), raw value vs threshold as labels."""
    g = d["v1"]["gates"]
    rows = []  # (label, value, threshold, higher_is_better)
    for k, lab in (("lane_phone_clrnet_culane_test", "Lane CLRNet F1 (CULane test)"), ("lane_phone_ufld_culane_test", "Lane UFLD F1 (CULane test)")):
        if k in g:
            rows.append((lab, g[k]["f1"], g[k]["threshold"], True))
    o = g["object_int8_vs_fp32_mAP50"]; rows.append(("Object int8 mAP50 (BDD val)", o["int8"], o["threshold"], True))
    r = g["depth_phone_range_kitti_object"]; rows.append(("Range AbsRel p50 (KITTI, thấp = tốt)", r["value"], r["threshold"], False))
    for k, lab in (("parity_lane_clrnet", "Parity CLRNet phone↔PC"), ("parity_lane_ufld", "Parity UFLD phone↔PC"), ("parity_object_int8", "Parity box int8 phone↔PC")):
        rows.append((lab, g[k]["rate"], g[k]["threshold"], True))
    m = [((v - t) / t if hib else (t - v) / t) * 100 for _, v, t, hib in rows]
    fig, ax = plt.subplots(figsize=(7.8, 0.42 * len(rows) + 0.8))
    y = np.arange(len(rows))
    ax.barh(y, m, 0.55, color=[F.LANE_C if x >= 0 else "#c0504d" for x in m])
    ax.axvline(0, color=F.INK2, lw=0.8)
    for i, ((lab, v, t, hib), x) in enumerate(zip(rows, m)):
        ax.text(x + (1 if x >= 0 else -1), i, f"{v:.3f} vs ngưỡng {t:.3f} → {'PASS' if x >= 0 else 'FAIL'}", va="center",
                ha="left" if x >= 0 else "right", fontsize=7, color=F.INK2)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.4); ax.invert_yaxis()
    lo, hi = min(m + [0]), max(m + [0])
    ax.set_xlim(lo - 45, hi + 45); ax.set_xlabel("biên so với ngưỡng (%, dương = đạt)", fontsize=7.4)
    F.save(fig, "c5_c_val1", "Validation v1: mỗi gate vẽ theo biên tương đối so với ngưỡng (vẽ lại trực tiếp từ validation_summary.json; "
           "nhãn ghi giá trị thật và ngưỡng). Hai gate parity UFLD và box int8 không đạt.", ["c5_v1_summary"])


def build_figs(d):
    fig_pipeline_detail(d)
    fig_phone_vs_pc(d)
    montage("c5_b_demo", [("c5_img_d1", "(a) D1 dashboard PC — TOO_CLOSE"), ("c5_img_d2", "(b) D2 phone on-device (replay)"),
                          ("c5_img_d3", "(c) D3 CARLA live — có panel ground truth")],
            "Demo prototype v1 (ảnh A73 do nhóm tự quay và CARLA).", ncols=3, width=9.6, row_h=2.2)
    fig_val1_margin(d)
    F.reuse("c5_d_gates", "c5_le_png_gates", "Lane events G1–G4 trên 11 phiên test A73 (run test_v2); đường đỏ = ngưỡng.")
    F.reuse("c5_e_sessions", "c5_le_png_sessions", "Số lần đổi làn theo phiên: nhãn silver vs detector.")
    F.reuse("c5_f_g5", "c5_le_png_g5", "G5 parity phone ↔ PC trước/sau bản sửa 76a4993 (cùng kết quả phone, PC tham chiếu mới).")
    montage("c5_g_d4", [("c5_img_d4_lc", "(a) PC live: LANE_CHANGE_RIGHT qua vạch đứt"), ("c5_img_d4_solid", "(b) PC live: VIOLATION_SOLID_LEFT"),
                        ("c5_img_d4_phone", "(c) Phone: CROSSING_LEFT (vạch liền tô đặc)")],
            "Demo D4 lane events trên clip A73 (PC sau bản sửa f4332e7; phone replay on-device).", ncols=3, width=9.6, row_h=2.2)
    return F.figs
