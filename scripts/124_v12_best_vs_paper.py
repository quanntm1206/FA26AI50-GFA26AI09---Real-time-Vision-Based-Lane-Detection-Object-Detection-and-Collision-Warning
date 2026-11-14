"""v12 report tables: baseline + 'accuracy'-labelled rungs + best module of each of the two modules vs paper numbers, best value per column in bold.
Reads only JSON: results/v12/locked_results.json, results/v12/ttc_filter_latency.json (scripts/123), protocols/paper_numbers_v11.json,
protocols/paper_numbers_v12.json, protocols/paper_authors_v12.json. No number is computed from data here.

  /d/adas_work/.venv/Scripts/python.exe scripts/124_v12_best_vs_paper.py [--out results/v12/best_vs_paper.md]
"""

import argparse
import hashlib
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEPTH_ROWS = [  # (rung key in the JSON, label) — D0 baseline + rungs labelled 'accuracy' (L1-D2, L2-D4) + deployed int8 L2
    ("D0", "D0 — tam giác đồng dạng (gốc)"),
    ("L1", "L1 — head dư FUc+R"),
    ("L2", "L2 — head bất biến camera (fp32)"),
    ("L2-int8", "**L2-int8 — module chọn (điện thoại)**"),
]
TTC_ROWS = [  # T0 baseline + rungs labelled 'accuracy' (T1-T0, T2-T1, T3-T2)
    ("T0", "T0 — tỉ lệ box 2 frame (gốc)", "T0_box_ratio"),
    ("T1", "T1 — LS5", "T1_ls5"),
    ("T2", "T2 — EKF-h", "T2_ekf_h"),
    ("T3", "**T3 — EKF-h + scale KLT (module chọn)**", "T3_filter_only"),
]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def get(d, *path):
    for p in path:
        if d is None or p not in d:
            return None
        d = d[p]
    return d


def table(header, rows, cols):
    """rows: list of (label, [cell, ...]); cell = None | float | dict(est, lo, hi) | str.
    cols: list of (nd, better) with better in {'low', 'high', None}. Best displayed estimate per column -> bold (ties all bold)."""
    best = []
    for j, (nd, better) in enumerate(cols):
        vals = []
        for _, cells in rows:
            c = cells[j]
            v = c["est"] if isinstance(c, dict) else c
            if isinstance(v, (int, float)):
                vals.append(round(v, nd))
        best.append(
            None
            if not vals or better is None
            else (min(vals) if better == "low" else max(vals))
        )
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for label, cells in rows:
        s = []
        for j, c in enumerate(cells):
            nd = cols[j][0]
            if c is None:
                s.append("–")
                continue
            if isinstance(c, str):
                s.append(c)
                continue
            v = c["est"] if isinstance(c, dict) else c
            txt = f"{v:.{nd}f}"
            if best[j] is not None and round(v, nd) == best[j]:
                txt = f"**{txt}**"
            if isinstance(c, dict) and c.get("lo") is not None:
                txt += f" [{c['lo']:.{nd}f}; {c['hi']:.{nd}f}]"
            s.append(txt)
        out.append(f"| {label} | " + " | ".join(s) + " |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default=str(PROJECT_DIR / "results" / "v12" / "locked_results.json"),
    )
    ap.add_argument(
        "--ttc-lat",
        default=str(PROJECT_DIR / "results" / "v12" / "ttc_filter_latency.json"),
    )
    ap.add_argument(
        "--out", default=str(PROJECT_DIR / "results" / "v12" / "best_vs_paper.md")
    )
    a = ap.parse_args()
    P = PROJECT_DIR / "protocols"
    inputs = {
        "results": Path(a.results),
        "ttc_lat": Path(a.ttc_lat),
        "paper_v11": P / "paper_numbers_v11.json",
        "paper_v12": P / "paper_numbers_v12.json",
        "authors": P / "paper_authors_v12.json",
    }
    J = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in inputs.items()}
    R, AU, P11, P12 = J["results"], J["authors"], J["paper_v11"], J["paper_v12"]
    KD, ND = R["kitti_depth"]["conditions"], R["nusc_depth"]["conditions"]
    LAT = R["latency_ms_cpu_1thread"]
    ms_depth = {
        "D0": LAT["ladder_D0_D4_per_object"]["batch_amortised_ms"],
        "L1": LAT["v11_head_int8_ms"],
        "L2": LAT["l2_head_fp32"]["mean_ms"],
        "L2-int8": LAT["l2_head_int8"]["mean_ms"],
    }

    def ci(cond, rung, m):
        return get(cond, "rungs", rung, "ci", m)

    def met(cond, rung, m):
        return get(cond, "rungs", rung, "metrics", m)

    L = [
        "# v12 — Module tốt nhất của mỗi module vs paper (bảng cho báo cáo)",
        "",
        f"Sinh bởi `scripts/124_v12_best_vs_paper.py` từ JSON (run khoá {R['meta']['utc']}, protocol commit `{R['meta']['protocol_commit'][:7]}`). "
        "Số của mình đọc từ `results/v12/locked_results.json`; số paper chép tay trong `protocols/paper_numbers_v1{1,2}.json`, tên tác giả trong `protocols/paper_authors_v12.json`. "
        "**In đậm = tốt nhất cả cột** (AbsRel/SqRel/RMSE/MiD/RTE/ms: thấp hơn tốt hơn; δ1: cao hơn tốt hơn). Ngoặc vuông = CI95 bootstrap cụm (2000 lần, seed 17); paper không báo CI → '–'. "
        "Hàng của mình: D0/T0 = phương pháp gốc, cộng các bậc mang nhãn **accuracy** của bậc thang v12 (tốt hơn có ý nghĩa trên KITTI VÀ trên nuScenes). "
        "ms/object: CPU desktop 1 luồng.",
        "",
        "**Module chọn:** depth = **L2-int8** — tốt nhất ở điều kiện triển khai (box YOLO, GT mặt gần) trên cả KITTI lẫn nuScenes (Bảng J.3) "
        "và với box YOLO trên nuScenes theo protocol paper (Bảng J.2, L2 fp32). "
        "**L1** tốt nhất khi chấm bằng box GT (J.1, J.2) và trên KITTI theo GT LiDAR p10 kể cả box YOLO (J.1) → thứ hạng L1/L2 phụ thuộc định nghĩa GT và loại box. "
        "Riêng Pedestrian trên nuScenes, D0 gốc tốt nhất (J.2b). TTC = **T3** (EKF-h + scale KLT), tốt nhất ở mọi cột sai số (J.4).",
        "",
    ]

    # ---------------- J.1 KITTI
    rows = []
    for k, lab in DEPTH_ROWS:
        rows.append(
            (
                lab,
                [
                    ci(KD["gt|df_exact|all6"], k, "abs_rel"),
                    ci(KD["gt|df_exact|car"], k, "abs_rel"),
                    met(KD["gt|df_exact|car"], k, "rmse"),
                    met(KD["gt|df_exact|car"], k, "d1"),
                    ci(KD["yolo|df_exact|all6"], k, "abs_rel"),
                    ms_depth[k],
                ],
            )
        )
    car11 = P11["distance_kitti_3dop"]["methods"]
    car_key = {
        "DisNet": "DisNet (re-run by DistFormer)",
        "Zhu & Fang": "Zhu & Fang, enhanced (re-run by DistFormer)",
        "DistFormer": "DistFormer (+MoM)",
    }
    for m, v in P12["kitti_table3"]["methods"].items():
        car = get(car11, car_key.get(m, "-"), "Car") or {}
        rows.append(
            (
                AU[m]["label"],
                [
                    v["abs_rel"],
                    car.get("abs_rel"),
                    car.get("rmse"),
                    car.get("d1"),
                    None,
                    None,
                ],
            )
        )
    L += [
        "## Bảng J.1. Depth trên KITTI 3DOP val — protocol của paper (box GT, GT = LiDAR p10 kiểu DistFormer)",
        "",
        *table(
            [
                "Phương pháp",
                "AbsRel All ↓ (box GT)",
                "AbsRel Car ↓",
                "RMSE Car (m) ↓",
                "δ1 Car ↑",
                "AbsRel All ↓ (box YOLO)",
                "ms/object ↓",
            ],
            rows,
            [(4, "low"), (4, "low"), (2, "low"), (3, "high"), (4, "low"), (3, "low")],
        ),
        "",
        f"Mình: 6 lớp có prior, n = {get(KD, 'gt|df_exact|all6', 'rungs', 'L2', 'n')} object (box GT), {get(KD, 'gt|df_exact|car', 'rungs', 'L2', 'n')} Car. "
        "Paper: số trong DistFormer Table 3/C (DisNet, Zhu & Fang do DistFormer chạy lại; Depth Anything V2 dùng trọng số metric gốc). "
        "Hàng 'All' của paper gồm mọi lớp khác DontCare. KITTI val đã mở nhiều lần ở v6–v11 nên cột này là mô tả, không phải test sạch.",
        "",
    ]

    # ---------------- J.2 nuScenes paper protocol
    rows = []
    for k, lab in DEPTH_ROWS:
        rows.append(
            (
                lab,
                [
                    ci(ND["gt|z_center|primary"], k, "abs_rel"),
                    met(ND["gt|z_center|primary"], k, "rmse"),
                    met(ND["gt|z_center|primary"], k, "d1"),
                    ci(ND["yolo|z_center|primary"], k, "abs_rel"),
                    ms_depth[k],
                ],
            )
        )
    for m, v in P12["nuscenes_table2"]["methods"].items():
        base = m.split(" (")[0]
        lab = AU[base]["label"] + (m[len(base) :] if m != base else "") + " †"
        rows.append((lab, [v["abs_rel"], v["rmse"], v["d1"], None, None]))
    L += [
        "## Bảng J.2. Depth trên nuScenes val — protocol của paper (box GT, GT = Z tâm box 3D)",
        "",
        *table(
            [
                "Phương pháp",
                "AbsRel ↓ (box GT)",
                "RMSE (m) ↓",
                "δ1 ↑",
                "AbsRel ↓ (box YOLO)",
                "ms/object ↓",
            ],
            rows,
            [(4, "low"), (3, "low"), (3, "high"), (4, "low"), (3, "low")],
        ),
        "",
        "† Train trên nuScenes (val chính thức đầy đủ). Mình **zero-shot** (chỉ train KITTI) trên 23 scene val của blob 01, Car/Pedestrian/Cyclist có điểm LiDAR trong box, "
        f"n = {get(ND, 'gt|z_center|primary', 'rungs', 'L2', 'n')} object (box GT). Dự đoán của mình = mặt gần + ½ chiều dài prior của lớp (prior fit trên KITTI train). "
        "→ Không cùng điều kiện; in đậm chỉ để đọc nhanh, không phải tuyên bố thắng.",
        "",
    ]

    # pedestrian zero-shot
    rows = []
    for k, lab in DEPTH_ROWS:
        rows.append(
            (
                lab,
                [
                    ci(ND["gt|z_center|ped"], k, "abs_rel"),
                    ci(ND["yolo|z_center|ped"], k, "abs_rel"),
                ],
            )
        )
    zs = P12["nuscenes_zero_shot_table5"]
    zk = [x for x in zs if x != "protocol"][0]
    rows.append(
        (
            AU["DistFormer"]["label"] + " — MOTSynth → nuScenes",
            [zs[zk]["abs_rel"], None],
        )
    )
    L += [
        "### Bảng J.2b. nuScenes, chỉ Pedestrian, so với mốc zero-shot của paper",
        "",
        *table(
            ["Phương pháp", "AbsRel ↓ (box GT)", "AbsRel ↓ (box YOLO)"],
            rows,
            [(4, "low"), (4, "low")],
        ),
        "",
        f"Mình: KITTI → nuScenes, n = {get(ND, 'gt|z_center|ped', 'rungs', 'L2', 'n')} Pedestrian (box GT). Paper: train dữ liệu tổng hợp MOTSynth → nuScenes (DistFormer Table 5). "
        "Cùng kiểu zero-shot nhưng tập object khác → chỉ tham khảo.",
        "",
    ]

    # ---------------- J.3 deployment condition
    rows = []
    for k, lab in DEPTH_ROWS:
        rows.append(
            (
                lab,
                [
                    ci(KD["yolo|z_near|all6"], k, "abs_rel"),
                    ci(ND["yolo|z_near|primary"], k, "abs_rel"),
                    met(ND["yolo|z_near|primary"], k, "rmse"),
                    met(ND["yolo|z_near|primary"], k, "d1"),
                    ms_depth[k],
                ],
            )
        )
    dec = (
        {d["name"]: d for d in R["decisions"]}
        if isinstance(R["decisions"], list)
        else R["decisions"]
    )
    pr = ND["yolo|z_near|primary"]["paired"]
    L += [
        "## Bảng J.3. Depth ở điều kiện triển khai (box YOLOv8s D1, GT = mặt gần) — không có số paper",
        "",
        *table(
            [
                "Phương pháp",
                "KITTI val AbsRel ↓",
                "nuScenes val AbsRel ↓",
                "nuScenes RMSE (m) ↓",
                "nuScenes δ1 ↑",
                "ms/object ↓",
            ],
            rows,
            [(4, "low"), (4, "low"), (3, "low"), (3, "high"), (3, "low")],
        ),
        "",
        "Δ nuScenes (bậc − bậc liền trước) và nhãn: "
        + "; ".join(
            f"{n}: {pr[n]['abs_rel']['est']:+.4f} [{pr[n]['abs_rel']['lo']:+.4f}; {pr[n]['abs_rel']['hi']:+.4f}] ({get(dec, n, 'decision', 'label')})"
            for n in ("L1-D2", "L2-D4")
        )
        + ". KITTI val ở đây là mô tả (đã mở nhiều lần).",
        "",
    ]

    # ---------------- J.4 TTC ladder
    TL = J["ttc_lat"]
    npm, kbm, kv8 = (
        R["nusc_ttc"]["primary"]["methods"],
        R["kitti_b1"]["methods"],
        R["kitti_b1"]["v8_metrics"],
    )
    klt = LAT["klt_per_object"]["mean"]
    rows = []
    for k, lab, lk in TTC_ROWS:
        ms = TL[lk]["mean_ms"] + (klt if k == "T3" else 0.0)
        rows.append(
            (
                lab,
                [
                    npm[k]["mid"],
                    npm[k]["rte_median_pct"],
                    kbm[k]["mid"],
                    kbm[k]["rte_median_pct"],
                    kv8[k]["false_events_per_hour"],
                    ms,
                ],
            )
        )
    pt = R["nusc_ttc"]["primary"]["paired"]
    L += [
        "## Bảng J.4. TTC theo object — bậc gốc + các bậc accuracy (MiD ×1e4)",
        "",
        *table(
            [
                "Phương pháp",
                "nuScenes MiD ↓",
                "nuScenes RTE trung vị (%) ↓",
                "KITTI B1-eval MiD ↓",
                "KITTI B1-eval RTE trung vị (%) ↓",
                "Báo động sai/giờ (B1) ↓",
                "ms/object ↓",
            ],
            rows,
            [(1, "low"), (1, "low"), (1, "low"), (1, "low"), (1, "low"), (4, "low")],
        ),
        "",
        "nuScenes: 23 scene val, track D1 + ByteTrack, GT TTC từ chú thích 3D tại keyframe; KITTI B1-eval: 8 chuỗi Tracking (mô tả). "
        "ms/object: bước filter (`scripts/123`, Python 1 luồng); T3 = filter + KLT ("
        f"{klt:.3f} ms, run khoá). Δ nuScenes: "
        + "; ".join(
            f"{n} {pt[n]['est']:+.1f} [{pt[n]['lo']:+.1f}; {pt[n]['hi']:+.1f}]"
            for n in ("T1-T0", "T2-T1", "T3-T2")
        )
        + " — cả 3 nhãn accuracy. Không paper nào báo TTC trên nuScenes hay KITTI Tracking → bảng này chỉ so nội bộ.",
        "",
    ]

    # ---------------- J.5 TTC papers (separate)
    k40 = P11["ttc_k40_pixel"]["methods"]
    ts = P11["ttc_tsttc"]["methods"]["Deep Scale"]
    rows = [
        (
            AU["Yang & Ramanan"]["label"],
            [k40["Yang & Ramanan (optical expansion)"]["mid"], "KITTI K-40, pixel"],
        ),
        (AU["TPCV"]["label"], [k40["TPCV"]["mid"], "KITTI K-40, pixel"]),
        (AU["ScaleFlow++"]["label"], [k40["ScaleFlow++"]["mid"], "KITTI K-40, pixel"]),
        (AU["Deep Scale"]["label"], [ts["mid_val"], "TSTTC val, box"]),
    ]
    L += [
        "## Bảng J.5. TTC của paper (tham khảo, KHÔNG cùng tập/metric với Bảng J.4)",
        "",
        *table(
            ["Phương pháp (paper)", "MiD ×1e4 ↓", "Tập / mức"],
            rows,
            [(2, None), (0, None)],
        ),
        "",
        "K-40 chấm MiD trên từng pixel (dense optical expansion), còn module của mình chấm trên từng object qua track → khác metric, không in đậm và không xếp hạng chung. "
        "TSTTC (Deep Scale) chấm cấp box, gần nhất với cách của mình, nhưng dataset chưa tải nên chưa chạy được.",
        "",
        "## Tài liệu tham khảo (hàng paper)",
        "",
        *[f"- {v['ref']}" for k, v in AU.items() if not k.startswith("_")],
        "",
        "## Nguồn (sha256)",
        "",
        *[
            f"- `{Path(p).resolve().relative_to(PROJECT_DIR).as_posix()}` `{sha256(p)[:12]}`"
            for p in inputs.values()
        ],
        "",
    ]
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
