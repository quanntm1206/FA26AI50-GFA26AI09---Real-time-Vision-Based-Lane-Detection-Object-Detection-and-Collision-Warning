"""v11: paper-style comparison tables for distance and TTC.

Every number of "ours" is read from a committed/locked result JSON; paper numbers
come only from protocols/paper_numbers_v11.json. Nothing is typed here.

Usage:
  python scripts/98_v11_compare_tables.py --tpcv-dir <worktree of exp/v11-tpcv>
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SRC = {
    "step2": "outputs/20261112T152726Z_v11_step2/results.json",
    "ttc_depth": "outputs/20261112T182351Z_v11_ttc_depth/results.json",
    "tflite": "outputs/20261113_v11_tflite/results.json",
    "yr_k40": "results/20261110T101722Z_exp_p3_kitti_sf15/summary.json",
    "paper": "protocols/paper_numbers_v11.json",
}
TPCV_SRC = {
    "tpcv_k40": "results/v11_tpcv/v11_tpcv_k40.json",
    "tpcv_b1": "results/v11_tpcv/v11_b1_descriptive.json",
}

# display name -> key in step-2 results
DIST_METHODS = [
    ("B1 (class-height prior)", "B1"),
    ("V2-M (near-face prior)", "V2-M"),
    ("B2e (DisNet-style MLP, ours)", "B2e"),
    ("FUc (prior + ground plane)", "FUc"),
    ("FUc+R geometry-only (ablation)", "FUc+R-geom"),
    ("FUc+R single seed 17", "FUc+R-s17"),
    ("FUc+R seed 17, ONNX int8", "FUc+R-s17-onnx-int8"),
    ("**FUc+R (3-seed ensemble)**", "FUc+R"),
]


def load(p: Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pct(x, nd=2):
    return "–" if x is None else f"{100 * x:.{nd}f}"


def num(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def ci_pct(ci):
    return f"[{100 * ci['lo']:.2f}, {100 * ci['hi']:.2f}]"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def dist_overall(step2, boxes, filt, key):
    m = step2["results"][boxes]["df_exact"][filt]["overall"][key]
    return m["point"], m["ci"]


def dist_class(step2, cls, key):
    pc = step2["results"]["gt"]["df_exact"]["df_code"]["per_class"]
    if cls not in pc or key not in pc[cls]["methods"]:
        return None
    return pc[cls]["methods"][key]["point"]["abs_rel"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tpcv-dir",
        default=os.environ.get("DTT_V11_TPCV_DIR"),
        help="worktree holding exp/v11-tpcv results (or env DTT_V11_TPCV_DIR)",
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not a.tpcv_dir:
        ap.error("--tpcv-dir (or DTT_V11_TPCV_DIR) is required")

    paths = {k: ROOT / v for k, v in SRC.items()}
    paths.update({k: Path(a.tpcv_dir) / v for k, v in TPCV_SRC.items()})
    J = {k: load(p) for k, p in paths.items()}
    paper = J["paper"]
    step2 = J["step2"]
    md: list[str] = []

    # ---------- Table 1: distance, Car, GT boxes ----------
    dp = paper["distance_kitti_3dop"]["methods"]
    rows = []
    for name, d in dp.items():
        c = d["Car"]
        rows.append(
            [
                f"{name} [paper]",
                pct(c["abs_rel"]),
                "–",
                num(c.get("sq_rel")),
                num(c.get("rmse")),
                pct(c.get("d1")),
            ]
        )
    for name, key in DIST_METHODS:
        p, ci = dist_overall(step2, "gt", "car_only", key)
        rows.append(
            [
                f"{name} [ours]",
                pct(p["abs_rel"]),
                ci_pct(ci["abs_rel"]),
                num(p["sq_rel"]),
                num(p["rmse"]),
                pct(p["d1"]),
            ]
        )
    n_car = step2["results"]["gt"]["df_exact"]["car_only"]["n"]
    md += [
        "## Bảng 1. Ước lượng khoảng cách, KITTI 3DOP val, lớp Car, box GT",
        f"GT = định nghĩa của DistFormer (df_exact). n = {n_car} xe. CI95 bootstrap theo cụm ảnh (dHash), 2000 lần.",
        "",
        md_table(
            [
                "Phương pháp",
                "AbsRel (%) ↓",
                "CI95 AbsRel",
                "SqRel ↓",
                "RMSE (m) ↓",
                "δ<1.25 (%) ↑",
            ],
            rows,
        ),
        "",
    ]

    # ---------- Table 2: per class ----------
    rows = []
    for name, d in dp.items():
        rows.append(
            [
                f"{name} [paper]",
                pct(d.get("Car", {}).get("abs_rel")),
                pct(d.get("Pedestrian", {}).get("abs_rel")),
                pct(d.get("Cyclist", {}).get("abs_rel")),
                "–",
                pct(d.get("All", {}).get("abs_rel")),
            ]
        )
    for name, key in DIST_METHODS:
        if key in ("FUc+R-s17-onnx-int8",):
            continue
        p3, _ = dist_overall(step2, "gt", "df_paper3", key)
        pa, _ = dist_overall(step2, "gt", "df_code", key)
        rows.append(
            [
                f"{name} [ours]",
                pct(dist_class(step2, "Car", key)),
                pct(dist_class(step2, "Pedestrian", key)),
                pct(dist_class(step2, "Cyclist", key)),
                pct(p3["abs_rel"]),
                pct(pa["abs_rel"]),
            ]
        )
    r = step2["results"]["gt"]["df_exact"]
    md += [
        "## Bảng 2. AbsRel (%) theo lớp, box GT",
        f"“3 lớp” = Car/Ped/Cyc (theo chữ của paper, n = {r['df_paper3']['n']}); “All” = mọi lớp có prior (mặc định code tác giả, bỏ Misc/Person_sitting, n = {r['df_code']['n']}).",
        "",
        md_table(["Phương pháp", "Car", "Pedestrian", "Cyclist", "3 lớp", "All"], rows),
        "",
    ]

    # ---------- Table 3: YOLO boxes (deployment) ----------
    rows = []
    for name, key in DIST_METHODS:
        if key == "FUc+R-s17-onnx-int8":
            continue
        pc_, cic = dist_overall(step2, "yolo", "car_only", key)
        pa, cia = dist_overall(step2, "yolo", "df_code", key)
        rows.append(
            [
                name,
                pct(pc_["abs_rel"]),
                ci_pct(cic["abs_rel"]),
                pct(pa["abs_rel"]),
                ci_pct(cia["abs_rel"]),
                pct(pa["d1"]),
            ]
        )
    ry = step2["results"]["yolo"]["df_exact"]
    md += [
        "## Bảng 3. Khoảng cách với box YOLOv10s (điều kiện triển khai, paper không báo)",
        f"Chỉ object được YOLO khớp: Car n = {ry['car_only']['n']}, All n = {ry['df_code']['n']}.",
        "",
        md_table(
            [
                "Phương pháp",
                "Car AbsRel (%)",
                "CI95",
                "All AbsRel (%)",
                "CI95",
                "All δ<1.25 (%)",
            ],
            rows,
        ),
        "",
    ]

    # ---------- Table 4: TTC K-40 pixel ----------
    tp = paper["ttc_k40_pixel"]["methods"]
    k40 = J["tpcv_k40"]["results"]
    rows = [
        [
            "Yang & Ramanan (CVPR'20)",
            num(tp["Yang & Ramanan (optical expansion)"]["mid"], 1),
            num(J["yr_k40"]["pixel_mid_k40"], 1),
            "checkpoint công khai exp-kitti-train",
        ],
        [
            "TPCV (CVPR'23)",
            num(tp["TPCV"]["mid"], 2),
            num(k40["original"]["pixel_mid_k40"], 2),
            "checkpoint công khai cscv_kitti_42.08",
        ],
        [
            "TPCV fine-tune lại, bỏ 18 scene trùng B1 (ours v11)",
            "–",
            num(k40["new"]["pixel_mid_k40"], 2),
            "18k step (paper 60k), init Demo.pth",
        ],
        [
            "ScaleFlow++ (arXiv'24)",
            num(tp["ScaleFlow++"]["mid"], 2),
            "–",
            "checkpoint KITTI không công khai",
        ],
    ]
    md += [
        "## Bảng 4. TTC ở mức pixel, KITTI Scene Flow K-40, MiD (×1e4) ↓",
        "",
        md_table(["Phương pháp", "Paper", "Nhóm chạy lại", "Ghi chú"], rows),
        "",
    ]

    # ---------- Table 5: TTC K-40 object ----------
    td = J["ttc_depth"]["K40"]["results"]
    rows = [
        [
            "TPCV gốc, mask",
            num(td["all"]["TPCV-orig-mask"]["mid_mean"], 1),
            num(td["clean"]["TPCV-orig-mask"]["mid_mean"], 1),
        ],
        [
            "TPCV gốc, box",
            num(td["all"]["TPCV-orig-box"]["mid_mean"], 1),
            num(td["clean"]["TPCV-orig-box"]["mid_mean"], 1),
        ],
        ["TPCV v11, mask", num(k40["new"]["object"]["mask"]["mid_mean"], 1), "–"],
        ["TPCV v11, box", num(k40["new"]["object"]["box"]["mid_mean"], 1), "–"],
        [
            "Tỉ lệ box (robust)",
            num(td["all"]["box-ratio-robust"]["mid_mean"], 1),
            num(td["clean"]["box-ratio-robust"]["mid_mean"], 1),
        ],
        [
            "Tỉ lệ depth FUc",
            num(td["all"]["FUc-robust"]["mid_mean"], 1),
            num(td["clean"]["FUc-robust"]["mid_mean"], 1),
        ],
        [
            "Tỉ lệ depth FUc+R",
            num(td["all"]["FUc+R-robust"]["mid_mean"], 1),
            num(td["clean"]["FUc+R-robust"]["mid_mean"], 1),
        ],
    ]
    n_all, n_clean = (
        J["ttc_depth"]["K40"]["n_objects"],
        J["ttc_depth"]["K40"]["n_clean"],
    )
    md += [
        "## Bảng 5. TTC ở mức object, K-40, MiD (×1e4) ↓ (paper không báo mức object)",
        f"“Sạch” = object không trùng ảnh train của head (n = {n_clean}/{n_all}).",
        "",
        md_table(["Phương pháp", f"Tất cả (n={n_all})", f"Sạch (n={n_clean})"], rows),
        "",
    ]

    # ---------- Table 6: B1-eval sequences ----------
    b1 = J["tpcv_b1"]["results"]
    dd = J["ttc_depth"]["B1"]["yolo"]
    dec = J["ttc_depth"]["decision"]

    def b1row(name, m):
        return [
            name,
            num(m["mid_mean"], 1),
            num(m["tsttc_bins"]["0-3"]["mid_mean"], 1) if "tsttc_bins" in m else "–",
            num(m["hyst"]["false_events_per_hour"], 1),
            f"{m['hyst']['detected']}/{m['hyst']['gt_events']}",
        ]

    rows = [
        b1row(n, b1[k])
        for n, k in [
            ("Tỉ lệ box (P0)", "P0-box-ratio"),
            ("LS5 (cũ)", "LS5"),
            ("**EKF-h (mặc định)**", "EKF-h"),
            ("OX-M", "OX-M"),
            ("OX-P (TPCV gốc)", "OX-P"),
            ("OX-MP", "OX-MP"),
            ("OX-P-v11", "OX-P-v11"),
            ("TPCV raw (gốc)", "tpcv-raw"),
        ]
    ]
    for n, k in [("DepthEKF (v11)", "DepthEKF"), ("HybridEKF (v11)", "HybridEKF")]:
        m = dd["all_frames"][k]
        rows.append(
            [
                n,
                num(m["mid_mean"], 1),
                num(m["tsttc_bins"]["0-3"]["mid_mean"], 1)
                if "tsttc_bins" in m
                else "–",
                num(m["hyst"]["false_events_per_hour"], 1) if "hyst" in m else "–",
                f"{m['hyst']['detected']}/{m['hyst']['gt_events']}"
                if "hyst" in m
                else "–",
            ]
        )
    d2 = dec["D2:yolo:leakage_free"]
    d1 = dec["D1:yolo:leakage_free"]
    md += [
        "## Bảng 6. TTC trên chuỗi KITTI Tracking (B1-eval, 8 chuỗi, YOLO track), MiD (×1e4) ↓",
        "Benchmark nội bộ, paper không có. B1-eval đã dùng nhiều lần nên chỉ mang tính mô tả.",
        "",
        md_table(
            ["Phương pháp", "MiD", "MiD bin 0–3 s", "Báo sai/giờ", "Sự kiện bắt được"],
            rows,
        ),
        "",
        f"Phần không trùng dữ liệu train của head: DepthEKF − EKF-h = {d1['est']:+.1f} [{d1['ci95'][0]:+.1f}, {d1['ci95'][1]:+.1f}]; "
        f"HybridEKF − EKF-h = {d2['est']:+.1f} [{d2['ci95'][0]:+.1f}, {d2['ci95'][1]:+.1f}].",
        "",
    ]

    # ---------- Table 7: deployment cost ----------
    tl = J["tflite"]["latency_desktop_cpu"]
    lat = J["ttc_depth"]["latency_dev"]
    md += ["## Bảng 7. Chi phí suy luận trên CPU PC (ms/crop, mean / p95)", ""]
    rows = []
    bases = sorted(
        {k.rsplit("_", 1)[0] for k in tl if k.endswith(("_1t", "_2t", "_4t"))}
    )
    for base in bases:
        cells = []
        for t in ("1t", "2t", "4t"):
            v = tl.get(f"{base}_{t}")
            cells.append(
                "–" if v is None else f"{v['mean_ms']:.2f} / {v['p95_ms']:.2f}"
            )
        rows.append([base, *cells])
    if rows:
        md += [
            md_table(
                ["Model (tflite_* = chỉ backbone)", "1 thread", "2 thread", "4 thread"],
                rows,
            ),
            "",
        ]
    md += [
        f"Đường đầy đủ mỗi detection (crop + FUc + head int8 + EKF): {lat['total']['mean_ms']:.2f} ms (p95 {lat['total']['p95_ms']:.2f}). "
        f"TFLite int8 − ONNX fp32 AbsRel = {J['tflite']['gate']['int8_delta']:+.6f} (gate ≤ 0.003).",
        "",
    ]

    # ---------- sources ----------
    src = {k: {"path": str(p), "sha256": sha(p)} for k, p in paths.items()}
    md += ["## Nguồn", ""] + [
        f"- `{k}`: `{v['path']}` (sha256 `{v['sha256'][:12]}…`)" for k, v in src.items()
    ]

    utc = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.out) if a.out else ROOT / "outputs" / f"{utc}_v11_compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.md").write_text(
        "# So sánh v11 với các paper\n\n" + "\n".join(md) + "\n", encoding="utf-8"
    )
    (out / "sources.json").write_text(
        json.dumps({"utc": utc, "sources": src}, indent=1), encoding="utf-8"
    )
    print(out / "compare.md")


if __name__ == "__main__":
    main()
